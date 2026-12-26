"""One stretch of an agent's foreground work, as the events the runner reads.

ACP v2 reports a session as a stream of updates. The runner thinks in turns, each a
sequence of ``response.*`` events that ends in one terminal event. :class:`Turn` holds
that sequence; :class:`Transcript` turns updates into its events.
"""

from __future__ import annotations

import asyncio
import base64
import json
import time
import uuid
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from pydantic import ValidationError

from omnigent.acp import extension as ext
from omnigent.acp import protocol as acp
from omnigent.acp.connection import ConnectionClosed, JsonObject
from omnigent.inner.executor import NativeTurnAcceptance
from omnigent.server.schemas import (
    CancelledEvent,
    CompactionCompletedEvent,
    CompactionInProgressEvent,
    CompletedEvent,
    CreatedEvent,
    ErrorDetail,
    FailedEvent,
    HarnessStreamEvent,
    HeartbeatEvent,
    InProgressEvent,
    OutputItemDoneEvent,
    OutputTextDeltaEvent,
    ReasoningStartedEvent,
    ReasoningSummaryTextDeltaEvent,
    ReasoningTextDeltaEvent,
    ResponseObject,
    RetryEvent,
    SubagentCompletedEvent,
    SubagentStartedEvent,
    SubagentToolCallEvent,
    Usage,
)


class HarnessCompletedEvent(CompletedEvent):
    """``response.completed`` with the delivery receipts only the runner reads."""

    native_acceptance: NativeTurnAcceptance | None = None
    framework_context_injected: bool | None = None
    framework_context_ids: list[str] | None = None


class HarnessFailedEvent(FailedEvent):
    """``response.failed`` that keeps context the harness took before it failed."""

    framework_context_injected: bool | None = None


class Turn:
    """The events of one turn, from ``response.created`` to its terminal event."""

    def __init__(self, response_id: str, model: str) -> None:
        self.response_id = response_id
        self.model = model
        self.cancelled = False  # interrupted: takes no more messages
        self.finished = False
        self.last_activity = time.monotonic()
        self._queue: asyncio.Queue[HarnessStreamEvent | BaseException | None] = asyncio.Queue()
        self._sequence = 0
        self._last_event_seq: int | None = None
        response = self._response("queued")
        self.emit(CreatedEvent(type="response.created", response=response))
        self.emit(
            InProgressEvent(
                type="response.in_progress",
                response=response.model_copy(update={"status": "in_progress"}),
            )
        )

    def _response(self, status: str, **fields: Any) -> ResponseObject:
        return ResponseObject(
            id=self.response_id,
            status=status,
            model=self.model,
            created_at=int(time.time()),
            **fields,
        )

    def emit(self, event: HarnessStreamEvent) -> None:
        """Queue *event* with its place in the sequence. Dropped once the turn ended."""
        if self.finished:
            return
        event.sequence_number = self._sequence
        if isinstance(event, HeartbeatEvent):
            event.server_time = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
            event.last_event_seq = self._last_event_seq
        else:
            self._last_event_seq = self._sequence
            self.last_activity = time.monotonic()
        self._sequence += 1
        self._queue.put_nowait(event)

    def finish(self, idle: Mapping[str, Any], usage: Usage | None) -> None:
        """End the turn as the idle ``state_update`` *idle* says it ended."""
        details = acp.meta_value(idle, ext.META_TURN)
        details = details if isinstance(details, dict) else {}
        reported = details.get("usage")
        if isinstance(reported, dict):
            usage = Usage.model_validate(reported)
        stop = idle.get("stopReason")
        if stop == acp.STOP_CANCELLED or (self.cancelled and stop != acp.STOP_ERROR):
            self._end(
                CancelledEvent(
                    type="response.cancelled", response=self._response("cancelled", usage=usage)
                )
            )
        elif stop == acp.STOP_ERROR:
            response = self._response("failed", usage=usage, error=error_detail(idle.get("error")))
            self._end(
                HarnessFailedEvent(
                    type="response.failed",
                    source="harness",
                    response=response,
                    framework_context_injected=details.get("framework_context_injected"),
                )
            )
        else:
            self._end(
                HarnessCompletedEvent.model_validate(
                    {
                        **details,
                        "type": "response.completed",
                        "response": self._response("completed", usage=usage),
                    }
                )
            )

    def _end(self, event: HarnessStreamEvent) -> None:
        self.emit(event)
        self.finished = True
        self._queue.put_nowait(None)

    def lose(self) -> None:
        """End the turn without a terminal event: the agent is gone."""
        if not self.finished:
            self.finished = True
            self._queue.put_nowait(ConnectionClosed("the harness closed the connection"))

    async def events(self) -> AsyncIterator[HarnessStreamEvent]:
        """The turn's events, in order.

        :raises ConnectionClosed: The agent went away before the turn ended.
        """
        while (event := await self._queue.get()) is not None:
            if isinstance(event, BaseException):
                raise event
            yield event


def error_detail(error: object) -> ErrorDetail:
    """The failure an idle update or an error response reports."""
    error = error if isinstance(error, dict) else {}
    try:
        return ErrorDetail.model_validate(error.get("data"))
    except ValidationError:
        code = (
            "authentication_required"
            if error.get("code") == acp.AUTHENTICATION_REQUIRED
            else "agent_error"
        )
        return ErrorDetail(code=code, message=str(error.get("message") or "The turn failed"))


@dataclass
class _ToolCall:
    """A tool call as its updates have left it."""

    fields: JsonObject = field(default_factory=dict)
    agent: str | None = None
    arguments: str | None = None  # as the model wrote them, when that is known
    shown: tuple[str, str] | None = None  # name and arguments last sent to the runner
    ended: bool = False

    @property
    def name(self) -> str:
        fields = self.fields
        name = str(fields.get("name") or fields.get("title") or fields.get("kind") or "tool")
        # Omnigent shows the bare name of an MCP tool.
        parts = name.split("__", 2)
        return parts[2] if parts[0] == "mcp" and len(parts) == 3 else name

    def arguments_json(self) -> str:
        if self.arguments is not None:
            return self.arguments
        given = self.fields.get("rawInput")
        return json.dumps({} if given is None else given)


class Transcript:
    """What a session has shown so far: enough to turn its next update into events."""

    def __init__(self, session_id: str) -> None:
        self._session_id = session_id
        self._tools: dict[tuple[str, str], _ToolCall] = {}
        self._messages: dict[str, str] = {}
        self._terminals: dict[str, bytearray] = {}
        self._subagents: set[str] = set()
        self._summaries: dict[str, str] = {}
        self._last_message: str | None = None

    def end_turn(self) -> None:
        """What comes next is a new answer: nothing sets it off from the last one."""
        self._last_message = None

    def tool_call(self, call_id: str, session_id: str | None = None) -> JsonObject:
        """The merged fields of a tool call, empty if it has not been reported."""
        known = self._tools.get((session_id or self._session_id, call_id))
        return dict(known.fields) if known is not None else {}

    def dispatched(self, params: Mapping[str, Any], response_id: str) -> HarnessStreamEvent:
        """The event that asks the runner to run one of Omnigent's own tools."""
        call_id = str(params.get("toolCallId") or "")
        call = self._tools.setdefault((self._session_id, call_id), _ToolCall())
        call.fields["name"] = params.get("name")
        call.arguments = str(params.get("arguments") or "{}")
        call.agent = params.get("agent") or response_id
        return self._function_call(call_id, call, "action_required", response_id)

    def read(
        self, session_id: str, update: Mapping[str, Any], response_id: str
    ) -> list[HarnessStreamEvent]:
        """The events that *update* stands for. State and usage updates have none."""
        kind = update.get("sessionUpdate")
        if session_id != self._session_id:
            return self._read_child(session_id, kind, update)
        match kind:
            case "agent_message_chunk":
                return self._text(update, acp.text_of(update.get("content")), append=True)
            case "agent_message" if "content" in update:
                return self._text(update, acp.text_of(update.get("content")), append=False)
            case "agent_thought" | "agent_thought_chunk":
                return self._thought(update)
            case "tool_call_update" | "tool_call_content_chunk":
                self._last_message = None
                return self._tool(update, response_id)
            case "terminal_update" | "terminal_output_chunk":
                self._terminal(update)
            case "subagent_update":
                return self._subagent(update)
            case "notice":
                return self._notice(update)
            case "compaction_update":
                return self._compaction(update)
        return []

    def _text(
        self, update: Mapping[str, Any], text: str, *, append: bool
    ) -> list[HarnessStreamEvent]:
        message_id = str(update.get("messageId"))
        shown = self._messages.get(message_id, "")
        full = shown + text if append else text
        # What was shown cannot be taken back, so a rewritten message is shown again.
        new = full[len(shown) :] if full.startswith(shown) else "\n\n" + full
        self._messages[message_id] = full
        if not new:
            return []
        if not shown and self._last_message not in (None, message_id):
            new = "\n\n" + new
        self._last_message = message_id
        return [OutputTextDeltaEvent(type="response.output_text.delta", delta=new)]

    def _thought(self, update: Mapping[str, Any]) -> list[HarnessStreamEvent]:
        if "content" not in update:
            return [ReasoningStartedEvent(type="response.reasoning.started")]
        text = acp.text_of(update.get("content"))
        if not text:
            return []
        if acp.meta_value(update, ext.META_REASONING) == "summary":
            return [
                ReasoningSummaryTextDeltaEvent(
                    type="response.reasoning_summary_text.delta", delta=text
                )
            ]
        return [ReasoningTextDeltaEvent(type="response.reasoning_text.delta", delta=text)]

    def patch_tool(self, session_id: str, update: Mapping[str, Any]) -> tuple[_ToolCall, bool]:
        """Apply a tool call update; the call, and whether it is a new one."""
        key = (session_id, str(update.get("toolCallId")))
        call = self._tools.get(key)
        new = call is None
        if call is None:
            call = self._tools[key] = _ToolCall()
        if update.get("sessionUpdate") == "tool_call_content_chunk":
            call.fields.setdefault("content", []).append(update.get("content"))
            return call, new
        for name in ("name", "title", "kind", "status", "content", "rawInput", "rawOutput"):
            if name not in update:
                continue
            if update[name] is None:
                call.fields.pop(name, None)
            else:
                value = update[name]
                call.fields[name] = list(value) if name == "content" else value
        details = acp.meta_value(update, ext.META_TOOL)
        if isinstance(details, dict):
            call.agent = details.get("agent") or call.agent
            if isinstance(details.get("arguments"), str):
                call.arguments = details["arguments"]
        elif "rawInput" in update:
            call.arguments = None
        return call, new

    def _tool(self, update: Mapping[str, Any], response_id: str) -> list[HarnessStreamEvent]:
        call, _ = self.patch_tool(self._session_id, update)
        call_id = str(update.get("toolCallId"))
        if call.ended:
            return []
        final = call.fields.get("status") in acp.FINAL_TOOL_STATUSES
        events: list[HarnessStreamEvent] = []
        if not final and call.shown != (call.name, call.arguments_json()):
            events.append(self._function_call(call_id, call, "in_progress", response_id))
        if final:
            call.ended = True
            events.append(self._function_call(call_id, call, "completed", response_id))
            details = acp.meta_value(update, ext.META_TOOL)
            details = details if isinstance(details, dict) else {}
            if details.get("hasOutput") is False:
                return events
            item: JsonObject = {
                "id": f"fco_{uuid.uuid4().hex[:12]}",
                "type": "function_call_output",
                "call_id": call_id,
                "output": self._output(call.fields),
            }
            if "outputArguments" in details:
                item["arguments"] = details["outputArguments"]
            events.append(OutputItemDoneEvent(type="response.output_item.done", item=item))
        return events

    @staticmethod
    def _function_call(
        call_id: str, call: _ToolCall, status: str, response_id: str
    ) -> HarnessStreamEvent:
        name, arguments = call.shown = (call.name, call.arguments_json())
        return OutputItemDoneEvent(
            type="response.output_item.done",
            item={
                "id": f"fc_{uuid.uuid4().hex[:12]}",
                "type": "function_call",
                "status": status,
                "name": name,
                "arguments": arguments,
                "call_id": call_id,
                "agent": call.agent or response_id,
            },
        )

    def _output(self, fields: Mapping[str, Any]) -> str:
        """A finished tool call's output as text."""
        parts: list[str] = []
        for entry in fields.get("content") or []:
            if not isinstance(entry, dict):
                continue
            match entry.get("type"):
                case "content":
                    parts.append(acp.text_of(entry.get("content")))
                case "terminal":
                    output = self._terminals.get(str(entry.get("terminalId")), b"")
                    parts.append(bytes(output).decode("utf-8", errors="replace"))
                case "diff":
                    patch = entry.get("patch")
                    text = patch.get("text") if isinstance(patch, dict) else None
                    parts.append(text if isinstance(text, str) else _changes(entry))
        text = "".join(parts)
        if text:
            return text
        raw = fields.get("rawOutput")
        if raw is None:
            return "" if fields.get("status") == "completed" else str(fields.get("status"))
        return raw if isinstance(raw, str) else json.dumps(raw)

    def _terminal(self, update: Mapping[str, Any]) -> None:
        output = self._terminals.setdefault(str(update.get("terminalId")), bytearray())
        if update.get("sessionUpdate") == "terminal_output_chunk":
            output += _bytes(update.get("data"))
        elif "output" in update:
            snapshot = update["output"]
            output[:] = _bytes(snapshot.get("data")) if isinstance(snapshot, dict) else b""

    def _notice(self, update: Mapping[str, Any]) -> list[HarnessStreamEvent]:
        retry = acp.meta_value(update, ext.META_RETRY)
        if not isinstance(retry, dict):
            return []
        try:
            return [RetryEvent.model_validate({**retry, "type": "response.retry"})]
        except ValidationError:
            return []

    def _compaction(self, update: Mapping[str, Any]) -> list[HarnessStreamEvent]:
        status = update.get("status")
        if status in (None, "in_progress"):
            return [CompactionInProgressEvent(type="response.compaction.in_progress")]
        details = acp.meta_value(update, ext.META_COMPACTION)
        if not isinstance(details, dict):
            # The agent compacted its own context; Omnigent's history is not its concern.
            return [CompactionCompletedEvent(type="response.compaction.completed")]
        summary = acp.text_of(update.get("summary")) or None
        return [
            CompactionCompletedEvent.model_validate(
                {**details, "type": "response.compaction.completed", "summary": summary}
            )
        ]

    # ── Child sessions ─────────────────────────────────────────────

    def _subagent(self, update: Mapping[str, Any]) -> list[HarnessStreamEvent]:
        child = str(update.get("sessionId"))
        state = update.get("state")
        events: list[HarnessStreamEvent] = []
        if child not in self._subagents:
            self._subagents.add(child)
            title = str(update.get("title") or "Subagent")
            events.append(
                SubagentStartedEvent(
                    type="subagent.started",
                    child_key=child,
                    title=title,
                    task=str(
                        acp.meta_value(update, ext.META_TASK) or update.get("description") or ""
                    ),
                )
            )
        if isinstance(state, dict) and state.get("state") == acp.STATE_IDLE:
            events.append(
                SubagentCompletedEvent(
                    type="subagent.completed",
                    child_key=child,
                    ok=state.get("stopReason") not in (acp.STOP_ERROR, acp.STOP_CANCELLED),
                    summary=self._summaries.pop(child, ""),
                )
            )
        return events

    def _read_child(
        self, session_id: str, kind: object, update: Mapping[str, Any]
    ) -> list[HarnessStreamEvent]:
        if session_id not in self._subagents:
            return []
        match kind:
            case "agent_message":
                self._summaries[session_id] = acp.text_of(update.get("content"))
            case "agent_message_chunk":
                text = acp.text_of(update.get("content"))
                self._summaries[session_id] = self._summaries.get(session_id, "") + text
            case "tool_call_update":
                call, new = self.patch_tool(session_id, update)
                if new:
                    return [
                        SubagentToolCallEvent(
                            type="subagent.tool_call",
                            child_key=session_id,
                            call_id=str(update.get("toolCallId")),
                            name=call.name,
                            arguments=call.arguments_json(),
                        )
                    ]
        return []


def _bytes(data: object) -> bytes:
    try:
        return base64.b64decode(data) if isinstance(data, str) else b""
    except ValueError:
        return b""


def _changes(diff: Mapping[str, Any]) -> str:
    changes = [change for change in diff.get("changes") or [] if isinstance(change, dict)]
    return "\n".join(f"{change.get('operation')} {change.get('path')}" for change in changes)
