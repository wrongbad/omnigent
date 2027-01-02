"""Drive an ACP v2 agent, whose work is not tied to one prompt.

In v1 a prompt request stays open until the agent is done. In v2 a prompt is only
inserted: it may be sent at any time, the agent reports ``running`` and ``idle``
itself, can start work on its own, and can leave work running after it is idle.

One task (:meth:`AcpV2Executor._pump`) therefore reads the agent for as long as
it lives and queues events. A turn takes them from when it attaches until the
agent is idle with every prompt settled. With no turn attached,
:meth:`AcpV2Executor.session_activity` takes the ones that need no turn and asks
for a turn when the agent has started work.

Process handling, permissions, models and the MCP relay are the v1 executor's.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import contextlib
import hashlib
import json
import logging
import secrets
from collections import deque
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from omnigent.install_ledger import atomic_write_json
from omnigent.native.input_diagnostics import current_input_attributes
from omnigent.process_logging import data_dir

from .acp_executor import (
    _ACP_RESOURCE_NOT_FOUND_CODE,
    _AGENT_METHOD_INITIALIZE,
    _AGENT_METHOD_SESSION_PROMPT,
    _AGENT_REQUEST_REQUEST_PERMISSION,
    _CLIENT_NOTIFICATION_SESSION_UPDATE,
    AcpExecutor,
    _AcpJsonObject,
    _is_auth_required_error,
)
from .executor import (
    CONVERSATION_ID_EXTRA_KEY,
    AgentNotice,
    AgentPlan,
    BetweenTurnEvent,
    CompactionEnded,
    CompactionStarted,
    EnqueuedContent,
    ExecutorConfig,
    ExecutorError,
    ExecutorEvent,
    Message,
    ModelOptionsReported,
    ReasoningChunk,
    SessionActivity,
    TaskControls,
    TextChunk,
    ToolCallComplete,
    ToolCallRequest,
    ToolCallStatus,
    ToolSpec,
    TurnCancelled,
    TurnComplete,
)
from .sandbox import HarnessSandboxPreparationError, HarnessSandboxValidationError

logger = logging.getLogger(__name__)

_PROTOCOL_VERSION = 2
_REQUEST_CANCELLED = -32800
_INTERNAL_ERROR = -32603
_METHOD_NOT_FOUND = -32601
# How long an idle agent has to start on a prompt it has just inserted.
_START_GRACE_SECONDS = 2.0
_MAX_IDEMPOTENCY_KEY_LENGTH = 255
_MAX_TERMINAL_BYTES = 256 * 1024
_FINAL_TOOL_STATUSES = {
    "completed": ToolCallStatus.SUCCESS,
    "failed": ToolCallStatus.ERROR,
    "cancelled": ToolCallStatus.CANCELLED,
}
# Put on the incoming queue by the reader when the agent's output ends.
_AGENT_GONE: _AcpJsonObject = {"type": "agent_gone"}


class _PromptRejected(Exception):
    """The agent answered a prompt with an error, so it was never inserted."""

    def __init__(self, error: object) -> None:
        detail = error if isinstance(error, dict) else {}
        super().__init__(str(detail.get("message") or error))
        self.cancelled = detail.get("code") == _REQUEST_CANCELLED


@dataclass
class _Turn:
    """The attached turn, with the prompts it must see through."""

    message_ids: set[str] = field(default_factory=set)
    # Set once the turn's own message is on its way, so later ones stay behind it.
    prompted: bool = False


def _text_of(content: object) -> str:
    """Join the text of one content block, or of a list of them."""
    blocks = content if isinstance(content, list) else [content]
    return "".join(
        block["text"]
        for block in blocks
        if isinstance(block, dict) and isinstance(block.get("text"), str)
    )


def _patch(record: _AcpJsonObject, update: _AcpJsonObject) -> None:
    """Apply a v2 upsert: an omitted field stays, ``null`` clears, a value replaces."""
    for key, value in update.items():
        if value is None:
            record.pop(key, None)
        elif key != "sessionUpdate":
            record[key] = value


def _decode_bytes(data: object) -> bytes:
    try:
        return base64.b64decode(data, validate=True) if isinstance(data, str) else b""
    except (binascii.Error, ValueError):
        return b""


class AcpV2Executor(AcpExecutor):
    """Executor for agents that speak ACP v2."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:  # type: ignore[explicit-any]
        super().__init__(*args, **kwargs)
        self._resume_id: str | None = None
        self._resume_supported = False
        self._pump_task: asyncio.Task[None] | None = None
        self._request_tasks: dict[object, asyncio.Task[None]] = {}
        # Translated events in agent order, for the attached turn or session_activity.
        self._events: deque[ExecutorEvent] = deque()
        # Replaced on every state change, so each waiter sees the next one.
        self._changed = asyncio.Event()
        self._turn: _Turn | None = None
        self._turn_requested = False
        self._agent_gone = False
        self._closed = False
        self._cancel_sent = False

        self._foreground = False
        # Why the latest foreground work ended, until a turn reports it.
        self._stop: _AcpJsonObject = {}
        self._unanswered_prompts = 0
        # Agent requests in progress that need a turn to reach the user or a tool.
        self._open_requests = 0
        # Order of message insertions and idle reports, to tell which came last.
        self._sequence = 0
        self._inserted_at: dict[str, int] = {}
        self._idle_at = 0

        self._tool_calls: dict[str, _AcpJsonObject] = {}
        self._announced_calls: set[str] = set()
        self._terminals: dict[str, _AcpJsonObject] = {}
        self._terminal_output: dict[str, bytearray] = {}
        self._subagent_titles: dict[str, str] = {}
        self._controls: dict[tuple[str, str], tuple[str, str]] = {}
        self._plans: dict[str, list[dict[str, str]]] = {}
        self._compactions: dict[str, list[str]] = {}
        self._finished_compactions: set[str] = set()
        self._background: list[_AcpJsonObject] = []
        self._message_text: dict[str, str] = {}
        self._last_message_id: str | None = None
        self._context_used: int | None = None

        self._mcp_supported = False
        self._system_prompt_supported = False
        self._system_prompt = ""
        self._tool_bridge_wrapped = False

    # ------------------------------------------------------------------
    # Connection
    # ------------------------------------------------------------------

    def _notify(self) -> None:
        changed, self._changed = self._changed, asyncio.Event()
        changed.set()

    async def _start_process(self) -> None:
        await self._stop_pump()
        self._reset_session_state()
        self._queue = asyncio.Queue()
        self._agent_gone = False
        await super()._start_process()
        self._pump_task = asyncio.create_task(self._pump())

    async def _read_stdout(self) -> None:
        incoming = self._queue
        try:
            await super()._read_stdout()
        finally:
            incoming.put_nowait(_AGENT_GONE)

    def _reset_session_state(self) -> None:
        super()._reset_session_state()
        had_background = bool(self._background)
        self._foreground = False
        self._stop = {}
        self._cancel_sent = False
        self._inserted_at.clear()
        self._tool_calls.clear()
        self._announced_calls.clear()
        self._terminals.clear()
        self._terminal_output.clear()
        self._subagent_titles.clear()
        if self._controls:
            self._controls.clear()
            self._events.append(TaskControls([]))
        self._plans.clear()
        self._compactions.clear()
        self._finished_compactions.clear()
        self._background = []
        self._message_text.clear()
        self._last_message_id = None
        self._context_used = None
        if had_background:
            self._events.append(self._activity())
        self._notify()

    async def _ensure_initialized(self) -> None:
        if self._initialized:
            return
        try:
            response = await self._rpc(
                _AGENT_METHOD_INITIALIZE,
                {
                    "protocolVersion": _PROTOCOL_VERSION,
                    "info": {"name": "omnigent", "title": "Omnigent", "version": "1.0"},
                    "capabilities": {},
                },
            )
        except Exception as exc:
            self._warn_initialize_failed(str(exc))
            raise
        if "error" in response:
            message = response["error"].get("message", response["error"])
            self._warn_initialize_failed(str(message))
            raise RuntimeError(f"ACP initialize failed: {message}")
        result = response.get("result") or {}
        version = result.get("protocolVersion")
        if version != _PROTOCOL_VERSION:
            raise RuntimeError(
                f"{self._config.name} speaks ACP v{version}, but it is configured with "
                f"protocol_version: {_PROTOCOL_VERSION}. Remove protocol_version from its "
                "ACP agent config to use v1."
            )
        session = (result.get("capabilities") or {}).get("session") or {}
        self._resume_supported = isinstance(
            (result.get("capabilities") or {}).get("session"), dict
        )
        self._image_supported = (session.get("prompt") or {}).get("image") is not None
        self._mcp_supported = (session.get("mcp") or {}).get("stdio") is not None
        self._system_prompt_supported = session.get("systemPrompt") is not None
        # Only "agent" methods are completed by auth/login; the rest need a terminal.
        self._auth_advertisement = {
            "authMethods": [
                {"id": method.get("methodId")}
                for method in result.get("authMethods") or []
                if isinstance(method, dict) and method.get("type") == "agent"
            ]
        }
        self._initialized = True

    async def _authenticate(self, method_id: str) -> None:
        response = await self._rpc("auth/login", {"methodId": method_id})
        if "error" in response:
            raise RuntimeError(f"ACP auth/login failed: {response['error'].get('message')}")
        self._authenticated = True

    def _session_path(self, config: ExecutorConfig | None) -> Path | None:
        """Keep agent IDs local to one conversation, workspace and agent configuration."""
        conversation = config.extra.get(CONVERSATION_ID_EXTRA_KEY) if config else None
        if not isinstance(conversation, str) or not conversation:
            return None
        scope = json.dumps([conversation, str(self._cwd), self._config.name, self._config.command])
        key = hashlib.sha256(scope.encode()).hexdigest()
        return data_dir() / "acp-sessions" / f"{key}.json"

    async def _open_session(self, config: ExecutorConfig | None) -> str:
        if self._session_id is not None:
            return self._session_id
        if not self._resume_supported:
            return await self._ensure_session()
        path = self._session_path(config)
        if path and not self._resume_id:
            try:
                record = json.loads(await asyncio.to_thread(path.read_text))
            except FileNotFoundError:
                pass
            else:
                if not isinstance(record, dict) or not isinstance(record.get("sessionId"), str):
                    raise RuntimeError("Invalid saved ACP session")
                self._resume_id = record["sessionId"]
        if self._resume_id:
            session_id = self._resume_id
            params = self._session_new_params()
            params.pop("systemPrompt", None)
            params["sessionId"] = session_id
            # Omnigent already has the transcript. Request only current state,
            # filtering child notifications even before the response arrives.
            self._session_id = session_id
            try:
                resp = await self._rpc("session/resume", params)
                if (
                    "error" in resp
                    and not self._authenticated
                    and _is_auth_required_error(resp["error"])
                ):
                    resp = await self._authenticate_and_retry_session_setup(
                        resp, params, method="session/resume"
                    )
                if "error" not in resp:
                    self._note_config_options((resp.get("result") or {}).get("configOptions"))
                    self._initial_model = self._active_model
                    self._system_prompt_sent = True
                    return session_id
                error = resp["error"]
                if error.get("code") != _ACP_RESOURCE_NOT_FOUND_CODE:
                    raise RuntimeError(f"ACP session/resume failed: {error.get('message', error)}")
            except BaseException:
                self._session_id = None
                raise
            # Only a definitively expired session justifies starting over.
            self._session_id = self._resume_id = None
        self._resume_id = await self._ensure_session()
        if path:
            try:
                await asyncio.to_thread(atomic_write_json, path, {"sessionId": self._resume_id})
            except OSError:
                logger.warning("Could not persist ACP session ID", exc_info=True)
        return self._resume_id

    async def list_models(self) -> list[dict[str, object]]:
        models = await super().list_models()
        # Lets the agent discard a session that was opened only to ask.
        with contextlib.suppress(Exception):
            await self._rpc("session/close", {"sessionId": self._session_id}, timeout=5)
        return models

    async def _drain_stale_queue(self) -> None:
        """Nothing goes stale: the pump applies each message as it arrives."""

    def _session_new_params(self) -> _AcpJsonObject:
        params: _AcpJsonObject = {"cwd": self._cwd}
        if self._mcp_supported:
            self._wrap_tool_bridge()
            params["mcpServers"] = [
                {"type": "stdio", **server} for server in self._session_mcp_servers()
            ]
        if self._sends_system_prompt_natively():
            params["systemPrompt"] = {
                "mode": "append",
                "content": [{"type": "text", "text": self._system_prompt}],
            }
        return params

    def _sends_system_prompt_natively(self) -> bool:
        return (
            self._system_prompt_supported
            and self._config.inject_system_prompt
            and bool(self._system_prompt)
        )

    def _wrap_tool_bridge(self) -> None:
        """Hold the agent's Omnigent tool calls until a turn can carry them."""
        bridge = self._tool_executor
        if bridge is None or self._tool_bridge_wrapped:
            return

        async def call_in_turn(name: str, args: _AcpJsonObject) -> _AcpJsonObject:
            async with self._turn_for_request():
                return await bridge(name, args)

        self._tool_executor = call_in_turn
        self._tool_bridge_wrapped = True

    def _note_config_options(self, options: object) -> str | None:
        if not isinstance(options, list):
            return None
        return super()._note_config_options(
            [
                {**option, "id": option.get("configId")}
                for option in options
                if isinstance(option, dict)
            ]
        )

    def _config_option_value(self, value: str) -> _AcpJsonObject:
        return {"type": "id", "value": value}

    # ------------------------------------------------------------------
    # Agent → client
    # ------------------------------------------------------------------

    async def _pump(self) -> None:
        """Apply everything the agent sends, in order, until its output ends."""
        while True:
            message = await self._queue.get()
            if message is _AGENT_GONE or message.get("type") == "error":
                self._agent_gone = True
                for task in self._request_tasks.values():
                    task.cancel()
                self._reset_session_state()
                return
            method = message.get("method")
            params = message.get("params") or {}
            try:
                if method == _CLIENT_NOTIFICATION_SESSION_UPDATE:
                    self._apply_update(params)
                elif method == "$/cancel_request":
                    task = self._request_tasks.get(params.get("requestId"))
                    if task is not None:
                        task.cancel()
                elif method and message.get("id") is not None:
                    self._start_request(message)
            except Exception:
                logger.exception("acp[%s] could not apply %s", self._config.name, method)
            self._notify()

    def _start_request(self, request: _AcpJsonObject) -> None:
        """Answer an agent request on its own task, so updates keep flowing meanwhile."""
        request_id = request["id"]
        task = asyncio.create_task(self._answer_request(request))
        self._request_tasks[request_id] = task
        task.add_done_callback(lambda _: self._request_tasks.pop(request_id, None))

    async def _answer_request(self, request: _AcpJsonObject) -> None:
        reply: _AcpJsonObject = {"jsonrpc": "2.0", "id": request["id"]}
        params = request.get("params") or {}
        if request["method"] != _AGENT_REQUEST_REQUEST_PERMISSION:
            reply["error"] = {
                "code": _METHOD_NOT_FOUND,
                "message": f"omnigent: unsupported ACP request method {request['method']!r}",
            }
        else:
            try:
                async with self._turn_for_request():
                    reply["result"] = await self._answer_permission(params)
            except asyncio.CancelledError:
                reply["result"] = {"outcome": {"outcome": "cancelled"}}
            except Exception as exc:  # noqa: BLE001
                reply["error"] = {"code": _INTERNAL_ERROR, "message": str(exc)}
        if not self._agent_gone:
            with contextlib.suppress(OSError):
                await self._send(reply)

    @contextlib.asynccontextmanager
    async def _turn_for_request(self) -> AsyncIterator[None]:
        """Keep a turn open for work that reaches the user or a tool through it."""
        self._open_requests += 1
        self._notify()
        try:
            while self._turn is None:
                await self._changed.wait()
            yield
        finally:
            self._open_requests -= 1
            self._notify()

    async def _answer_permission(self, params: _AcpJsonObject) -> _AcpJsonObject:
        subject = params.get("subject") or {}
        title = str(params.get("title") or "")
        if subject.get("type") == "tool_call":
            update = subject.get("toolCall") or {}
            call_id = update.get("toolCallId")
            if params.get("sessionId") == self._session_id:
                self._apply_tool_call(update, announce=True)
                self._notify()
            tool_call = {**self._tool_calls.get(str(call_id), {}), **update, "title": title}
        elif subject.get("type") == "command":
            tool_call = {
                "kind": "execute",
                "title": title,
                "rawInput": {key: subject[key] for key in ("command", "cwd") if key in subject},
            }
        else:
            # Nothing here for a policy to match, so only the user can allow it.
            allowed, option_id = await self._ask_user(title, {}, params)
            return self._permission_outcome(params, allow=allowed, option_id=option_id)
        request = {"toolCall": tool_call, "options": params.get("options")}
        allowed, option_id = await self._decide_permission(request)
        return self._permission_outcome(request, allow=allowed, option_id=option_id)

    def _apply_update(self, params: _AcpJsonObject) -> None:
        update = params.get("update") or {}
        # A subagent's own session is listed as background work, not merged in here.
        if self._session_id is not None and params.get("sessionId") != self._session_id:
            return
        kind = update.get("sessionUpdate")
        if kind == "state_update":
            self._apply_state(update)
        elif kind in ("user_message", "user_message_chunk"):
            message_id = update.get("messageId")
            if isinstance(message_id, str) and message_id not in self._inserted_at:
                self._sequence += 1
                self._inserted_at[message_id] = self._sequence
            self._last_message_id = None
        elif kind in ("agent_message_chunk", "agent_message"):
            delta = self._message_delta(update)
            if delta:
                self._events.append(TextChunk(text=delta))
        elif kind in ("agent_thought_chunk", "agent_thought"):
            delta = self._message_delta(update)
            if delta:
                self._events.append(ReasoningChunk(delta=delta, event_type="reasoning_text"))
        elif kind == "tool_call_update":
            self._apply_tool_call(update)
        elif kind == "tool_call_content_chunk":
            record = self._tool_calls.setdefault(str(update.get("toolCallId")), {})
            record["content"] = [*(record.get("content") or []), update.get("content")]
        elif kind in ("terminal_update", "terminal_output_chunk"):
            self._apply_terminal(update, append=kind == "terminal_output_chunk")
        elif kind == "subagent_update":
            if update.get("title"):
                self._subagent_titles[str(update.get("sessionId"))] = str(update["title"])
        elif kind in ("plan_update", "plan_removed"):
            self._apply_plan(update)
        elif kind in ("compaction_update", "compaction_summary_chunk"):
            self._apply_compaction(update)
        elif kind == "notice":
            title, description = update.get("title"), update.get("description")
            if isinstance(title, str) and title:
                self._events.append(
                    AgentNotice(
                        severity=str(update.get("severity") or "info"),
                        title=title,
                        description=description if isinstance(description, str) else None,
                    )
                )
        elif kind == "usage_update":
            size, used = update.get("size"), update.get("used")
            if isinstance(size, int) and size > 0:
                self._context_window = size
            if isinstance(used, int):
                self._context_used = used
        elif kind == "config_option_update":
            current = self._note_config_options(update.get("configOptions"))
            # An agent that had no model yet reports its starting one late.
            self._initial_model = self._initial_model or current

    def _apply_plan(self, update: _AcpJsonObject) -> None:
        removing = update["sessionUpdate"] == "plan_removed"
        plan = update if removing else update.get("plan")
        if not isinstance(plan, dict) or not isinstance(plan.get("planId"), str):
            return
        key = plan["planId"]
        if removing:
            if self._plans.pop(key, None) is None:
                return
        else:
            entries = plan.get("entries")
            if plan.get("type") == "markdown":
                entries = [{"content": plan.get("content"), "status": "pending"}]
            if not isinstance(entries, list):
                return
            todos: list[dict[str, str]] = []
            for entry in entries:
                if not isinstance(entry, dict) or not isinstance(entry.get("content"), str):
                    continue
                content, status = entry["content"], entry.get("status")
                if status == "cancelled":
                    continue
                if status not in ("in_progress", "completed"):
                    status = "pending"
                todos.append({"content": content, "activeForm": content, "status": status})
            self._plans[key] = todos
        self._events.append(AgentPlan([row for rows in self._plans.values() for row in rows]))

    def _apply_compaction(self, update: _AcpJsonObject) -> None:
        key = update.get("compactionId")
        if not isinstance(key, str) or key in self._finished_compactions:
            return
        first = key not in self._compactions
        chunks = self._compactions.setdefault(key, [])
        if update["sessionUpdate"] == "compaction_summary_chunk":
            chunks.append(_text_of(update.get("content")))
        elif "summary" in update:
            chunks[:] = [_text_of(update["summary"])]
        status = update.get("status") or "in_progress"
        if status in ("completed", "failed", "cancelled"):
            self._finished_compactions.add(key)
            del self._compactions[key]
            self._events.append(CompactionEnded(status == "completed", "".join(chunks)))
        elif first and status == "in_progress":
            self._events.append(CompactionStarted())

    def _apply_state(self, update: _AcpJsonObject) -> None:
        state = update.get("state")
        if state in ("running", "requires_action"):
            if not self._foreground:
                self._foreground = True
                self._stop = {}
                self._cancel_sent = False
        elif state == "idle":
            self._sequence += 1
            self._idle_at = self._sequence
            self._last_message_id = None
            # Repeated idle reports carry the old stop reason, which ended nothing new.
            if self._foreground:
                self._foreground = False
                self._stop = update
        background = update.get("background")
        if isinstance(background, list):
            background = [item for item in background if isinstance(item, dict)]
            if background != self._background:
                self._background = background
                self._events.append(self._activity())

    def _message_delta(self, update: _AcpJsonObject) -> str:
        """Return the text a message update adds, set apart from the message before it."""
        message_id = str(update.get("messageId"))
        shown = self._message_text.get(message_id, "")
        text = _text_of(update.get("content"))
        if not str(update["sessionUpdate"]).endswith("_chunk"):
            # A full message repeats what was streamed; a rewrite cannot be unshown.
            text = text[len(shown) :] if text.startswith(shown) else ""
        if not text:
            return ""
        self._message_text[message_id] = shown + text
        previous, self._last_message_id = self._last_message_id, message_id
        return f"\n\n{text}" if previous not in (None, message_id) else text

    def _apply_tool_call(self, update: _AcpJsonObject, *, announce: bool = False) -> None:
        call_id = update.get("toolCallId")
        if not isinstance(call_id, str) or not call_id:
            return
        record = self._tool_calls.setdefault(call_id, {})
        if record.get("status") in _FINAL_TOOL_STATUSES:
            return
        _patch(record, update)
        self._update_control(
            "tool_call", call_id, record, record.get("status") in _FINAL_TOOL_STATUSES
        )
        self._cache_tool_announcement(record, "")
        status = record.get("status", "pending")
        if (announce or status != "pending") and call_id not in self._announced_calls:
            self._announce_tool_call(call_id, record)
        if status in _FINAL_TOOL_STATUSES:
            self._forget_tool_call(call_id)
            self._events.append(
                ToolCallComplete(
                    name=self._tool_name(record),
                    status=_FINAL_TOOL_STATUSES[status],
                    result=self._tool_result(record),
                    metadata={"call_id": call_id},
                )
            )
            record.pop("content", None)
            record.pop("rawOutput", None)

    def _announce_tool_call(self, call_id: str, record: _AcpJsonObject) -> None:
        self._announced_calls.add(call_id)
        self._last_message_id = None
        name = self._tool_name(record)
        raw_input = record.get("rawInput")
        metadata: _AcpJsonObject = {"call_id": call_id}
        if not self._is_bridge_tool_call(name, record):
            # Store the call now: its output may come long after this turn.
            metadata.update(internally_executed=True, observed_call_completed=True)
        self._events.append(
            ToolCallRequest(
                name=name,
                args=raw_input if isinstance(raw_input, dict) else {},
                metadata=metadata,
            )
        )

    @staticmethod
    def _tool_name(record: _AcpJsonObject) -> str:
        return str(record.get("name") or record.get("title") or record.get("kind") or "tool")

    def _tool_result(self, record: _AcpJsonObject) -> object:
        """The call's output, with each referenced terminal replaced by its text."""
        content = record.get("content")
        if not content:
            return record.get("rawOutput")
        return [
            {"type": "content", "content": {"type": "text", "text": self._terminal_text(block)}}
            if isinstance(block, dict) and block.get("type") == "terminal"
            else block
            for block in content
        ]

    def _terminal_text(self, block: _AcpJsonObject) -> str:
        output = self._terminal_output.get(str(block.get("terminalId")), b"")
        return bytes(output).decode("utf-8", errors="replace")

    def _apply_terminal(self, update: _AcpJsonObject, *, append: bool) -> None:
        terminal_id = str(update.get("terminalId"))
        output = self._terminal_output.setdefault(terminal_id, bytearray())
        if append:
            output += _decode_bytes(update.get("data"))
        else:
            _patch(self._terminals.setdefault(terminal_id, {}), update)
            terminal = self._terminals[terminal_id]
            self._update_control("terminal", terminal_id, terminal, "exitStatus" in terminal)
            if "output" in update:
                output[:] = _decode_bytes((update["output"] or {}).get("data"))
        del output[:-_MAX_TERMINAL_BYTES]

    def _update_control(self, kind: str, item_id: str, record: _AcpJsonObject, done: bool) -> None:
        # A revoked and re-advertised capability gets a fresh handle. A stale
        # button must never cancel a different job after a process restart.
        key = (kind, item_id)
        previous = self._controls.get(key)
        capabilities = record.get("capabilities")
        if (
            not done
            and isinstance(capabilities, dict)
            and isinstance(capabilities.get("cancel"), dict)
        ):
            title = str(record.get("title") or record.get("command") or item_id)
            if previous and previous[1] == title:
                return
            self._controls[key] = (previous[0] if previous else secrets.token_urlsafe(18), title)
        elif self._controls.pop(key, None) is None:
            return
        self._events.append(self._task_controls())

    def _task_controls(self) -> TaskControls:
        # A shell call can expose its terminal as a second handle for the same job.
        linked = {
            block.get("terminalId")
            for kind, key in self._controls
            if kind == "tool_call"
            for block in self._tool_calls[key].get("content") or ()
            if isinstance(block, dict) and block.get("type") == "terminal"
        }
        return TaskControls(
            [
                {"handle": handle, "label": title, "kind": kind, "id": item_id}
                for (kind, item_id), (handle, title) in self._controls.items()
                if kind != "terminal" or item_id not in linked
            ]
        )

    async def cancel_task(self, handle: str) -> bool:
        if self._session_id is None:
            return False
        for (kind, item_id), (token, _) in self._controls.items():
            if token == handle:
                field = "terminalId" if kind == "terminal" else "toolCallId"
                response = await self._rpc(
                    f"{kind}/cancel", {"sessionId": self._session_id, field: item_id}, timeout=10
                )
                return "result" in response
        return False

    def _activity(self) -> SessionActivity:
        return SessionActivity(
            background_tasks=[self._task_row(item) for item in self._background]
        )

    def _task_row(self, item: _AcpJsonObject) -> dict[str, str]:
        """Describe one background item in the shape the background tally shows."""
        kind = str(item.get("type"))
        row = {"type": kind, "status": "running"}
        if kind == "tool_call":
            row["id"] = str(item.get("toolCallId"))
            record = self._tool_calls.get(row["id"], {})
            command = (record.get("rawInput") or {}).get("command")
            row["description"] = str(record.get("title") or self._tool_name(record))
            if record.get("kind") == "execute":
                row["type"] = "shell"
        elif kind == "terminal":
            row["id"], row["type"] = str(item.get("terminalId")), "shell"
            command = self._terminals.get(row["id"], {}).get("command")
        else:
            row["id"] = str(item.get("sessionId"))
            command = None
            if row["id"] in self._subagent_titles:
                row["description"] = self._subagent_titles[row["id"]]
        if isinstance(command, str):
            row["command"] = command
        return row

    # ------------------------------------------------------------------
    # Client → agent
    # ------------------------------------------------------------------

    def supports_live_message_queue(self) -> bool:
        return True

    def runs_between_turns(self) -> bool:
        return True

    def resumes_after_interrupt(self) -> bool:
        return True

    async def _prompt(self, blocks: Sequence[_AcpJsonObject], item_id: object = None) -> str:
        """Send a prompt and return its message id once the agent has inserted it.

        :raises _PromptRejected: The agent dropped the prompt without inserting it.
        """
        params: _AcpJsonObject = {"sessionId": self._session_id, "prompt": list(blocks)}
        # The stored input's id, so a redelivered message is not inserted twice.
        key = item_id or current_input_attributes().get("persisted_item_id")
        if isinstance(key, str) and 0 < len(key) <= _MAX_IDEMPOTENCY_KEY_LENGTH:
            params["idempotencyKey"] = key
        self._unanswered_prompts += 1
        try:
            response = await self._rpc(_AGENT_METHOD_SESSION_PROMPT, params, timeout=None)
            if "error" in response:
                raise _PromptRejected(response["error"])
            message_id = str((response.get("result") or {}).get("messageId"))
            if self._turn is not None:
                self._turn.message_ids.add(message_id)
            return message_id
        finally:
            self._unanswered_prompts -= 1
            self._notify()

    async def enqueue_session_message(self, session_key: str, content: EnqueuedContent) -> bool:  # noqa: ARG002 — one ACP session per process
        while self._turn is None or not self._turn.prompted:
            await self._changed.wait()
        if self._agent_gone:
            return False
        message: Message = {"role": "user", "content": content}
        try:
            await self._prompt(self._build_prompt_blocks([message], ""))
        except (_PromptRejected, OSError, EOFError) as exc:
            logger.info("acp[%s] did not take a message: %s", self._config.name, exc)
            return False
        return True

    async def interrupt_session(self, session_key: str) -> bool:
        if not self._foreground and not self._unanswered_prompts:
            return False
        # The turn loop and the interrupt handler both ask; the second cancel could
        # otherwise hit work the agent starts next.
        if self._cancel_sent:
            return True
        self._cancel_sent = await super().interrupt_session(session_key)
        return self._cancel_sent

    async def run_turn(
        self,
        messages: list[Message],
        tools: list[ToolSpec],
        system_prompt: str,
        config: ExecutorConfig | None = None,
    ) -> AsyncIterator[ExecutorEvent]:
        """Prompt the agent and follow it until it is idle with every prompt settled.

        With no *messages*, join work that the agent started by itself.
        """
        self._omnigent_tools = (tools or []) if self._config.omnigent_mcp else []
        self._system_prompt = system_prompt
        gone = self._proc is None or self._proc.returncode is not None or self._agent_gone
        if gone and not messages:
            yield TurnComplete(response="")
            return
        try:
            if gone:
                await self._start_process()
            await self._ensure_initialized()
            session_id = await self._open_session(config)
        except (HarnessSandboxPreparationError, HarnessSandboxValidationError):
            raise
        except Exception as exc:  # noqa: BLE001
            yield ExecutorError(message=self._startup_error_message(exc), retryable=False)
            return
        model_error = await self._select_turn_model(
            session_id, config.model if config is not None else None
        )
        if model_error is not None:
            yield model_error
            return
        await self._select_turn_effort(session_id, config)

        turn = self._turn = _Turn()
        self._turn_requested = False
        self._notify()
        prompt: asyncio.Task[str] | None = None
        try:
            # Every turn restates the tally, so a restarted server or runner has it.
            yield self._activity()
            if self._controls:
                yield self._task_controls()
            # Offered from the start, so a failed or long first turn can still be repicked.
            if self._advertised_models is not None:
                yield ModelOptionsReported(models=self._model_options())
            if messages:
                blocks = self._build_prompt_blocks(
                    messages, "" if self._sends_system_prompt_natively() else system_prompt
                )
                prompt = asyncio.create_task(
                    self._prompt(blocks, messages[-1].get("input_item_id"))
                )
            turn.prompted = True
            self._notify()
            text: list[str] = []
            async for event in self._turn_events(turn, prompt):
                if isinstance(event, TextChunk):
                    text.append(event.text)
                yield event
            outcome = self._turn_outcome(prompt, "".join(text))
            # Detached first: the caller stops reading at the outcome.
            self._detach(turn)
            if self._advertised_models is not None:
                yield ModelOptionsReported(models=self._model_options())
            yield outcome
        finally:
            self._detach(turn)
            if prompt is not None and not prompt.done():
                prompt.cancel()

    def _detach(self, turn: _Turn) -> None:
        if self._turn is turn:
            self._turn = None
            self._notify()

    async def _turn_events(
        self, turn: _Turn, prompt: asyncio.Task[str] | None
    ) -> AsyncIterator[ExecutorEvent]:
        """Yield queued events until the agent is idle and the turn's prompts are settled."""
        while True:
            changed = self._changed
            if self._events:
                yield self._events.popleft()
                continue
            if self._agent_gone:
                return
            if (
                self._foreground
                or self._unanswered_prompts
                or self._open_requests
                or (prompt is not None and not prompt.done())
            ):
                await changed.wait()
                continue
            if all(
                self._inserted_at.get(message_id, self._sequence + 1) < self._idle_at
                for message_id in turn.message_ids
            ):
                return
            # Inserted while idle: the agent should be about to start.
            try:
                await asyncio.wait_for(changed.wait(), _START_GRACE_SECONDS)
            except TimeoutError:
                return

    def _turn_outcome(self, prompt: asyncio.Task[str] | None, text: str) -> ExecutorEvent:
        stop, self._stop = self._stop, {}
        usage: dict[str, Any] | None = None  # type: ignore[explicit-any]
        if self._context_used is not None:
            usage = {"context_tokens": self._context_used}
            if self._active_model:
                usage["model"] = self._active_model
        rejected = prompt.exception() if prompt is not None and prompt.done() else None
        if self._agent_gone or isinstance(rejected, (EOFError, OSError)):
            return ExecutorError(
                message=f"{self._config.name} exited during the turn", retryable=True, usage=usage
            )
        if isinstance(rejected, _PromptRejected) and rejected.cancelled:
            return TurnCancelled(usage=usage)
        if rejected is not None:
            return ExecutorError(
                message=f"{self._config.name} did not accept the message: {rejected}",
                retryable=False,
                preserve_session=True,
                undelivered=True,
                usage=usage,
            )
        if stop.get("stopReason") == "cancelled":
            return TurnCancelled(usage=usage)
        if stop.get("stopReason") == "error":
            error = stop.get("error") or {}
            return ExecutorError(
                message=error.get("message") or f"{self._config.name} stopped with an error",
                retryable=False,
                preserve_session=True,
                usage=usage,
            )
        return TurnComplete(response=text, usage=usage)

    async def session_activity(self) -> AsyncIterator[BetweenTurnEvent]:
        while True:
            changed = self._changed
            if self._turn is None:
                if self._events and isinstance(self._events[0], BetweenTurnEvent):
                    yield self._events.popleft()  # type: ignore[misc]
                    continue
                if self._agent_gone or self._closed:
                    return
                if not self._turn_requested and (
                    self._events or self._foreground or self._open_requests
                ):
                    self._turn_requested = True
                    yield SessionActivity(needs_turn=True)
                    continue
            await changed.wait()

    async def _stop_pump(self) -> None:
        for task in [*self._request_tasks.values(), self._pump_task]:
            if task is not None:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
        self._pump_task = None

    async def close(self) -> None:
        self._closed = True
        await self._stop_pump()
        await super().close()
        self._notify()
