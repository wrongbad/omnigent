"""Serve a :class:`HarnessApp` as an ACP v2 agent.

One bridge for every harness: it translates the events a harness emits into
``session/update`` and the requests that ACP v2 or the extension defines for them,
and knows nothing about which harness it serves. A harness that speaks ACP v2 itself
needs none of this.
"""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import json
import logging
import uuid
from collections.abc import Coroutine, Mapping
from typing import TYPE_CHECKING, Any

from pydantic import ValidationError

from omnigent.acp import extension as ext
from omnigent.acp import protocol as acp
from omnigent.acp.connection import (
    ConnectionClosed,
    JsonObject,
    JsonRpcConnection,
    JsonRpcError,
    method_not_found,
)
from omnigent.errors import ErrorCode, OmnigentError
from omnigent.policies.types import FAIL_CLOSED_PHASES, fails_closed
from omnigent.server.schemas import (
    CancelledEvent,
    CompactionCompletedEvent,
    CompactionInProgressEvent,
    CompletedEvent,
    CreateResponseRequest,
    ElicitationRequestEvent,
    ElicitationRequestParams,
    ElicitationResolvedEvent,
    ElicitationResult,
    FailedEvent,
    HarnessModelOptionsEvent,
    HarnessStreamEvent,
    HeartbeatEvent,
    InjectionConsumedEvent,
    OutputItemDoneEvent,
    OutputTextDeltaEvent,
    PolicyEvaluationRequestEvent,
    ReasoningStartedEvent,
    ReasoningSummaryTextDeltaEvent,
    ReasoningTextDeltaEvent,
    RetryEvent,
    SubagentCompletedEvent,
    SubagentStartedEvent,
    SubagentToolCallEvent,
)
from omnigent.version import VERSION

if TYPE_CHECKING:
    from omnigent.runtime.harnesses._scaffold import HarnessApp, TurnContext

_logger = logging.getLogger(__name__)

# How long a new prompt waits for a cancelled turn to unwind. Harnesses bound their own
# interrupts below this, so it only stops a wedged one from holding the next message.
_CANCELLED_TURN_GRACE_S = 5.0

_ALLOW_OPTION = "allow"
_REJECT_OPTION = "reject"


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:16]}"


def token_accepted(params: JsonObject, required: str | None) -> bool:
    """Whether an ``initialize`` presents the token the transport needs, if any."""
    presented = str(acp.meta_value(params, ext.META_AUTH_TOKEN) or "")
    return not required or hmac.compare_digest(presented.encode(), required.encode())


class HarnessAgent:
    """An ACP v2 agent with one session: the conversation its process was started for.

    :param harness: The harness whose turns it runs.
    :param conversation_id: The session's id.
    :param name: The harness's name, reported as the agent's.
    :param auth_token: Required in ``initialize`` when the transport is not private.
    """

    def __init__(
        self,
        harness: HarnessApp,
        conversation_id: str,
        *,
        name: str = "harness",
        auth_token: str | None = None,
    ) -> None:
        self.harness = harness
        self.conversation_id = conversation_id
        self.name = name
        self.auth_token = auth_token
        self.cwd: str | None = None  # set once the session exists

    async def serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        """Serve one client until it disconnects, which also ends the turn it started."""
        await _AgentConnection(self, reader, writer).run()


class _Turn:
    """What the connection tracks about the turn it is running."""

    def __init__(self, ctx: TurnContext) -> None:
        self.ctx = ctx
        self.done = asyncio.Event()  # its idle update has been sent
        self.message_id: str | None = None
        self.thought_id: str | None = None
        self.compaction_id: str | None = None
        self.open_calls: set[str] = set()  # tool calls reported as in progress
        self.ended_calls: dict[str, JsonObject] = {}  # over, but not yet reported
        self.human_waits = 0
        self.requests: set[asyncio.Task[None]] = set()
        self.elicitations: dict[str, asyncio.Task[None]] = {}


class _AgentConnection:
    def __init__(
        self, agent: HarnessAgent, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        self._agent = agent
        self._harness = agent.harness
        self._session_id = agent.conversation_id
        self._conn = JsonRpcConnection(
            reader,
            writer,
            on_request=self._on_request,
            on_notification=self._on_notification,
            name="acp client",
        )
        self._initialized = False
        self._extended = False
        self._used = False  # a request other than initialize has arrived
        self._active = False  # the session was created or resumed on this connection
        self._turn: _Turn | None = None
        self._turn_task: asyncio.Task[None] | None = None
        self._prompt_lock = asyncio.Lock()
        # Messages given to the running turn: the prompt, and its id once taken.
        self._steers: dict[str, tuple[list[object], asyncio.Future[str]]] = {}
        self._background: set[asyncio.Task[Any]] = set()

    async def run(self) -> None:
        self._conn.start()
        try:
            await self._conn.wait_closed()
        finally:
            await self._conn.close()
            if self._turn_task is not None:
                self._turn_task.cancel()
                await asyncio.gather(self._turn_task, return_exceptions=True)

    def _spawn(self, coro: Coroutine[Any, Any, None]) -> asyncio.Task[None]:
        """Run *coro* now up to its first ``await``, so what it sends keeps its place."""
        task: asyncio.Task[None] = asyncio.Task(
            coro, loop=asyncio.get_running_loop(), eager_start=True
        )
        if not task.done():
            self._background.add(task)
            task.add_done_callback(self._background.discard)
        return task

    # ── Client to agent ────────────────────────────────────────────

    async def _on_request(self, method: str, params: JsonObject) -> object:
        if method == acp.INITIALIZE:
            return self._initialize(params)
        if not self._initialized:
            raise JsonRpcError(acp.INVALID_REQUEST, "initialize first")
        self._used = True
        match method:
            case acp.SESSION_NEW:
                return self._new_session(params)
            case acp.SESSION_LIST:
                cwd = self._agent.cwd
                session = {"sessionId": self._session_id, "cwd": cwd}
                return {"sessions": [session] if cwd is not None else []}
            case acp.SESSION_RESUME:
                return self._resume_session(params)
            case acp.SESSION_CLOSE:
                if self._active and params.get("sessionId") == self._session_id:
                    await self._interrupt()
                    self._active = False
                return {}
            case acp.SESSION_PROMPT:
                self._check_session(params)
                return await self._prompt(params)
        if self._extended:
            match method:
                case ext.INTERRUPT:
                    self._check_session(params)
                    return {"outcome": await self._interrupt()}
                case ext.MCP_STATUS:
                    self._check_session(params)
                    return await self._harness.live_mcp_status_result()
                case ext.MCP_RECONNECT:
                    self._check_session(params)
                    return await self._harness.live_mcp_reconnect_result(params.get("name"))
        raise method_not_found(method)

    def _on_notification(self, method: str, params: JsonObject) -> None:
        if (
            method == acp.SESSION_CANCEL
            and self._active
            and params.get("sessionId") == self._session_id
        ):
            self._spawn(self._cancel())

    async def _cancel(self) -> None:
        await self._interrupt()

    def _initialize(self, params: JsonObject) -> JsonObject:
        if self._used:
            raise JsonRpcError(acp.INVALID_REQUEST, "initialize after another request")
        version = params.get("protocolVersion")
        if not isinstance(version, int) or isinstance(version, bool) or not 0 <= version <= 65535:
            raise JsonRpcError(acp.INVALID_PARAMS, "protocolVersion must be an integer")
        if version < acp.PROTOCOL_VERSION:
            raise JsonRpcError(
                acp.UNSUPPORTED_PROTOCOL_VERSION,
                "Unsupported protocol version",
                {"requested": version, "supported": [acp.PROTOCOL_VERSION]},
            )
        info = params.get("info")
        if version == acp.PROTOCOL_VERSION and not isinstance(info, dict):
            raise JsonRpcError(acp.INVALID_PARAMS, "info is required")
        if not token_accepted(params, self._agent.auth_token):
            raise JsonRpcError(acp.AUTHENTICATION_REQUIRED, "Authentication required")
        self._initialized = True
        self._extended = ext.advertised(params.get("capabilities"))
        return {
            "protocolVersion": acp.PROTOCOL_VERSION,
            "capabilities": {
                "session": {"prompt": {"image": {}, "embeddedContext": {}}},
                "_meta": ext.capability_meta(),
            },
            "info": {"name": self._agent.name, "version": VERSION},
            "authMethods": [],
        }

    def _new_session(self, params: JsonObject) -> JsonObject:
        cwd = params.get("cwd")
        if not isinstance(cwd, str) or not cwd:
            raise JsonRpcError(acp.INVALID_PARAMS, "cwd is required")
        wanted = acp.meta_value(params, ext.META_CONVERSATION_ID)
        if wanted is not None and wanted != self._session_id:
            raise JsonRpcError(
                acp.RESOURCE_NOT_FOUND,
                f"conversation {wanted!r} not served by this harness "
                f"(bound to {self._session_id!r})",
                {"sessionId": str(wanted)},
            )
        if self._agent.cwd is not None:
            raise JsonRpcError(acp.INVALID_PARAMS, "this agent has its one session; resume it")
        self._agent.cwd = cwd
        self._active = True
        return {"sessionId": self._session_id}

    def _resume_session(self, params: JsonObject) -> JsonObject:
        if self._agent.cwd is None or params.get("sessionId") != self._session_id:
            raise self._unknown_session(params)
        replay = params.get("replayFrom")
        if replay is not None:
            if not isinstance(replay, dict) or replay.get("type") != "start":
                raise JsonRpcError(acp.INVALID_PARAMS, "unsupported replayFrom")
            # The runner keeps the history; a harness retains none to replay.
            self._update({"sessionUpdate": "replay_complete"})
        self._active = True
        turn = self._turn
        waiting = turn is not None and turn.human_waits > 0
        self._state(
            acp.STATE_IDLE
            if turn is None
            else acp.STATE_REQUIRES_ACTION
            if waiting
            else acp.STATE_RUNNING
        )
        return {}

    def _check_session(self, params: JsonObject) -> None:
        if not self._active or params.get("sessionId") != self._session_id:
            raise self._unknown_session(params)

    @staticmethod
    def _unknown_session(params: JsonObject) -> JsonRpcError:
        return JsonRpcError(
            acp.RESOURCE_NOT_FOUND,
            "Resource not found",
            {"sessionId": str(params.get("sessionId"))},
        )

    async def _interrupt(self) -> str:
        """Stop the running turn; how that went, in the extension's words."""
        try:
            outcome = await self._harness.interrupt_turn()
        finally:
            self._drop_steers()  # the stopped turn takes nothing more
        return outcome.value if outcome is not None else "not_running"

    async def _prompt(self, params: JsonObject) -> JsonObject:
        prompt = params.get("prompt")
        if not isinstance(prompt, list) or not prompt:
            raise JsonRpcError(acp.INVALID_PARAMS, "prompt must not be empty")
        carried = acp.meta_value(params, ext.META_REQUEST) if self._extended else None
        request = _request_from(carried) if carried is not None else _request_of_blocks(prompt)
        options = carried if isinstance(carried, dict) else {}
        # One at a time, so that a held prompt keeps its place.
        async with self._prompt_lock:
            while True:
                if self._harness.accepts_injection():
                    message_id = await self._steer(prompt, request)
                    if message_id is not None:
                        return {"messageId": message_id}
                    if carried is not None:
                        # The runner still has the message and sends it as a new turn.
                        raise JsonRpcError(acp.REQUEST_CANCELLED, "the turn ended first")
                await self._settle_cancelled_turn()
                if self._harness.accepts_injection():
                    continue
                return await self._start_turn(prompt, request, options, params)

    async def _steer(self, prompt: list[object], request: CreateResponseRequest) -> str | None:
        """Give *request* to the running turn.

        :returns: Its message id once the harness has taken it, or ``None`` if the turn
            ended without doing so.
        """
        injection_id = request.injection_id or _new_id("inj")
        taken: asyncio.Future[str] = asyncio.get_running_loop().create_future()
        self._steers[injection_id] = (prompt, taken)
        try:
            try:
                await self._harness.begin_turn(
                    request.model_copy(update={"injection_id": injection_id}),
                    session_id=self._session_id,
                )
            except OmnigentError:
                return None
            try:
                return await taken
            except asyncio.CancelledError:
                if taken.cancelled() and not asyncio.current_task().cancelling():  # type: ignore[union-attr]
                    return None
                raise
        finally:
            self._steers.pop(injection_id, None)

    async def _settle_cancelled_turn(self) -> None:
        """Report the previous turn's end before another starts, waiting only so long."""
        turn = self._turn
        if turn is None:
            return
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(turn.done.wait(), timeout=_CANCELLED_TURN_GRACE_S)
        if not turn.done.is_set():
            _logger.warning("a cancelled turn is still unwinding; starting the next one")
            self._end_turn(turn, {"stopReason": acp.STOP_CANCELLED})

    async def _start_turn(
        self,
        prompt: list[object],
        request: CreateResponseRequest,
        options: Mapping[str, object],
        params: JsonObject,
    ) -> JsonObject:
        response_id = options.get("responseId")
        try:
            ctx = await self._harness.begin_turn(
                request,
                session_id=self._session_id,
                factory_role_automation=options.get("factoryRoleAutomation") is True,
                response_id=response_id if isinstance(response_id, str) else None,
            )
        except OmnigentError as exc:
            code = acp.REQUEST_CANCELLED if exc.code == ErrorCode.CONFLICT else acp.INVALID_PARAMS
            raise JsonRpcError(code, exc.message, {"code": str(exc.code)}) from exc
        if ctx is None:
            raise JsonRpcError(acp.INTERNAL_ERROR, "the turn was taken as an injection")
        turn = _Turn(ctx)
        self._turn = turn
        message_id = self._report_prompt(prompt)
        self._state(acp.STATE_RUNNING)
        self._turn_task = asyncio.create_task(
            self._run_turn(turn, request, params), name=f"acp-turn:{ctx.response_id}"
        )
        return {"messageId": message_id}

    async def _run_turn(
        self, turn: _Turn, request: CreateResponseRequest, params: JsonObject
    ) -> None:
        from omnigent.runtime import telemetry

        events = self._harness.turn_events(request, turn.ctx, request.model or "")
        try:
            with telemetry.remote_trace_context(params.get("_meta")):
                async with contextlib.aclosing(events):
                    async for event in events:
                        if turn.done.is_set():
                            continue  # reported as cancelled already; let it unwind
                        self._report(turn, event)
                        await self._conn.drain()
        except ConnectionClosed:
            _logger.debug("the client left during turn %s", turn.ctx.response_id)
        except Exception as exc:
            _logger.exception("turn %s failed", turn.ctx.response_id)
            if not turn.done.is_set():
                with contextlib.suppress(ConnectionClosed):
                    self._end_turn(
                        turn,
                        {
                            "stopReason": acp.STOP_ERROR,
                            "error": {"code": acp.INTERNAL_ERROR, "message": str(exc)},
                        },
                    )
        finally:
            for task in list(turn.requests):
                task.cancel()
            if self._turn is turn:
                self._turn = None
            turn.done.set()
            self._drop_steers()

    def _drop_steers(self) -> None:
        for _, taken in self._steers.values():
            taken.cancel()

    # ── Agent to client ────────────────────────────────────────────

    def _update(self, update: JsonObject, session_id: str | None = None) -> None:
        self._conn.notify(
            acp.SESSION_UPDATE,
            {"sessionId": session_id or self._session_id, "update": update},
        )

    def _state(self, state: str, extra: Mapping[str, object] | None = None) -> None:
        self._update({"sessionUpdate": "state_update", "state": state, **(extra or {})})

    def _report_prompt(self, prompt: list[object], meta: JsonObject | None = None) -> str:
        message_id = _new_id("msg")
        update = {"sessionUpdate": "user_message", "messageId": message_id, "content": prompt}
        self._update({**update, "_meta": meta} if meta else update)
        return message_id

    def _end_turn(self, turn: _Turn, outcome: JsonObject) -> None:
        """Report *turn* idle. Nothing about it is sent after this."""
        turn.done.set()
        if self._turn is turn:
            self._turn = None
        self._state(acp.STATE_IDLE, outcome)

    def _report(self, turn: _Turn, event: HarnessStreamEvent) -> None:
        match event:
            case OutputTextDeltaEvent():
                turn.thought_id = None
                turn.message_id = turn.message_id or _new_id("msg")
                self._update(
                    {
                        "sessionUpdate": "agent_message_chunk",
                        "messageId": turn.message_id,
                        "content": acp.text_block(event.delta),
                    }
                )
            case ReasoningStartedEvent():
                turn.message_id = None
                turn.thought_id = _new_id("thought")
                self._update({"sessionUpdate": "agent_thought", "messageId": turn.thought_id})
            case ReasoningTextDeltaEvent() | ReasoningSummaryTextDeltaEvent():
                turn.message_id = None
                turn.thought_id = turn.thought_id or _new_id("thought")
                summary = isinstance(event, ReasoningSummaryTextDeltaEvent)
                self._update(
                    {
                        "sessionUpdate": "agent_thought_chunk",
                        "messageId": turn.thought_id,
                        "content": acp.text_block(event.delta),
                        **({"_meta": {ext.META_REASONING: "summary"}} if summary else {}),
                    }
                )
            case OutputItemDoneEvent():
                turn.message_id = turn.thought_id = None
                self._report_item(turn, event.item)
            case ElicitationRequestEvent():
                task = self._spawn(self._elicit(turn, event))
                if not task.done():
                    turn.elicitations[event.elicitation_id] = task
            case ElicitationResolvedEvent():
                # Resolved without an answer: withdraw the question.
                pending = turn.elicitations.pop(event.elicitation_id, None)
                if pending is not None:
                    pending.cancel()
            case PolicyEvaluationRequestEvent():
                self._track(turn, self._spawn(self._evaluate_policy(turn, event)))
            case InjectionConsumedEvent():
                prompt, taken = self._steers.get(event.injection_id, ([], None))
                if taken is not None and not taken.done():
                    # Reported here, so that it precedes what the harness says next.
                    injection = _dump(event, "type", "sequence_number")
                    taken.set_result(self._report_prompt(prompt, {ext.META_STEER: injection}))
            case HeartbeatEvent():
                if self._extended:
                    held = {"inputHeld": True} if event.input_held else {}
                    self._conn.notify(ext.HEARTBEAT, {"sessionId": self._session_id, **held})
            case RetryEvent():
                self._update(
                    {
                        "sessionUpdate": "notice",
                        "severity": "warning",
                        "title": f"Retrying ({event.attempt} of {event.max_attempts})",
                        "description": event.error.message,
                        "_meta": {ext.META_RETRY: _dump(event, "type", "sequence_number")},
                    }
                )
            case CompactionInProgressEvent():
                turn.compaction_id = _new_id("compaction")
                self._update(
                    {
                        "sessionUpdate": "compaction_update",
                        "compactionId": turn.compaction_id,
                        "status": "in_progress",
                    }
                )
            case CompactionCompletedEvent():
                self._update(
                    {
                        "sessionUpdate": "compaction_update",
                        "compactionId": turn.compaction_id or _new_id("compaction"),
                        "status": "completed",
                        **({"summary": [acp.text_block(event.summary)]} if event.summary else {}),
                        "_meta": {
                            ext.META_COMPACTION: _dump(event, "type", "sequence_number", "summary")
                        },
                    }
                )
                turn.compaction_id = None
            case HarnessModelOptionsEvent():
                if self._extended:
                    self._conn.notify(
                        ext.MODEL_OPTIONS,
                        {"sessionId": self._session_id, "models": _dump(event)["models"]},
                    )
            case SubagentStartedEvent():
                self._update(
                    {
                        "sessionUpdate": "subagent_update",
                        "sessionId": event.child_key,
                        "title": event.title,
                        "state": {"state": acp.STATE_RUNNING},
                        **({"_meta": {ext.META_TASK: event.task}} if event.task else {}),
                    }
                )
                if event.task:
                    self._update(
                        {
                            "sessionUpdate": "session_message",
                            "messageId": _new_id("msg"),
                            "senderSessionId": self._session_id,
                            "recipientSessionId": event.child_key,
                            "content": [acp.text_block(event.task)],
                        },
                        event.child_key,
                    )
            case SubagentToolCallEvent():
                self._update(
                    _tool_update(event.call_id, event.name, event.arguments, "in_progress"),
                    event.child_key,
                )
            case SubagentCompletedEvent():
                if event.summary:
                    self._update(
                        {
                            "sessionUpdate": "agent_message",
                            "messageId": _new_id("msg"),
                            "content": [acp.text_block(event.summary)],
                        },
                        event.child_key,
                    )
                stop = acp.STOP_END_TURN if event.ok else acp.STOP_ERROR
                state = {"state": acp.STATE_IDLE, "stopReason": stop}
                self._update({"sessionUpdate": "state_update", **state}, event.child_key)
                self._update(
                    {
                        "sessionUpdate": "subagent_update",
                        "sessionId": event.child_key,
                        "state": state,
                    }
                )
            case CompletedEvent() | FailedEvent() | CancelledEvent():
                self._report_outcome(turn, event)

    def _report_outcome(
        self, turn: _Turn, event: CompletedEvent | FailedEvent | CancelledEvent
    ) -> None:
        for update in turn.ended_calls.values():
            update.setdefault("_meta", {}).setdefault(ext.META_TOOL, {})["hasOutput"] = False
            self._update({**update, "status": "completed"})
        usage = event.response.usage
        if usage is not None and usage.context_tokens is not None:
            self._update({"sessionUpdate": "usage_update", "used": usage.context_tokens})
        details = _dump(event, "type", "sequence_number", "source", "error", "response")
        if usage is not None:
            details["usage"] = usage.model_dump(mode="json", exclude_none=True)
        outcome: JsonObject = {"stopReason": acp.STOP_END_TURN}
        if isinstance(event, CancelledEvent):
            outcome["stopReason"] = acp.STOP_CANCELLED
        elif isinstance(event, FailedEvent):
            detail = event.response.error
            outcome = {
                "stopReason": acp.STOP_ERROR,
                "error": {
                    "code": acp.INTERNAL_ERROR,
                    "message": detail.message if detail is not None else "The turn failed",
                    **(
                        {"data": detail.model_dump(mode="json", exclude_none=True)}
                        if detail is not None
                        else {}
                    ),
                },
            }
        if details:
            outcome["_meta"] = {ext.META_TURN: details}
        self._drop_steers()
        self._end_turn(turn, outcome)

    def _report_item(self, turn: _Turn, item: Mapping[str, Any]) -> None:
        call_id = str(item.get("call_id") or "")
        if item.get("type") == "function_call":
            if item.get("status") == "action_required":
                self._track(turn, self._spawn(self._call_tool(turn, call_id, item)))
                return
            update = _tool_update(
                call_id, str(item.get("name") or ""), item.get("arguments"), "in_progress"
            )
            if agent := item.get("agent"):
                update.setdefault("_meta", {}).setdefault(ext.META_TOOL, {})["agent"] = agent
            if item.get("status") == "completed" and call_id not in turn.open_calls:
                # First heard of as over: reported once, with its output.
                turn.ended_calls[call_id] = update
                return
            # A call that was reported already ends with its output, so it stays open here.
            turn.open_calls.add(call_id)
            self._update(update)
        elif item.get("type") == "function_call_output":
            output = item.get("output")
            text = output if isinstance(output, str) else json.dumps(output)
            update = turn.ended_calls.pop(
                call_id, {"sessionUpdate": "tool_call_update", "toolCallId": call_id}
            )
            if "arguments" in item:
                details = update.setdefault("_meta", {}).setdefault(ext.META_TOOL, {})
                details["outputArguments"] = item["arguments"]
            content = [{"type": "content", "content": acp.text_block(text)}]
            self._update({**update, "status": "completed", "content": content})
        else:
            _logger.warning("no ACP update for a %r item", item.get("type"))

    @staticmethod
    def _track(turn: _Turn, task: asyncio.Task[None]) -> None:
        if not task.done():
            turn.requests.add(task)
            task.add_done_callback(turn.requests.discard)

    async def _call_tool(self, turn: _Turn, call_id: str, item: Mapping[str, Any]) -> None:
        """Have the client run one of Omnigent's tools, and give the harness its output."""
        if not self._extended:
            turn.ctx._complete_tool(
                call_id, json.dumps({"error": "This client does not run Omnigent's tools."})
            )
            return
        try:
            result = await self._conn.request(
                ext.TOOL_CALL,
                {
                    "sessionId": self._session_id,
                    "toolCallId": call_id,
                    "name": item.get("name"),
                    "arguments": item.get("arguments"),
                    "agent": item.get("agent"),
                },
            )
        except ConnectionClosed:
            return
        except JsonRpcError as exc:
            turn.ctx._complete_tool(call_id, json.dumps({"error": exc.message}))
            return
        output = result.get("output") if isinstance(result, dict) else None
        if not isinstance(output, str):
            output = json.dumps({"error": "The client sent no tool output."})
        turn.ctx._complete_tool(call_id, output)

    async def _evaluate_policy(self, turn: _Turn, event: PolicyEvaluationRequestEvent) -> None:
        """Ask the client for a verdict. Anything short of one fails as its phase must."""
        from omnigent.runtime.harnesses._scaffold import PolicyVerdictPayload

        problem = "This client does not evaluate policies"
        if self._extended:
            try:
                verdict = await self._conn.request(
                    ext.POLICY_EVALUATE,
                    {
                        "sessionId": self._session_id,
                        "evaluationId": event.evaluation_id,
                        "phase": event.phase,
                        "data": event.data,
                    },
                )
            except ConnectionClosed:
                return
            except JsonRpcError as exc:
                problem = f"The policy evaluation failed: {exc.message}"
            else:
                action = verdict.get("action") if isinstance(verdict, dict) else None
                if isinstance(action, str) and action in ext.POLICY_ACTIONS:
                    reason, data = verdict.get("reason"), verdict.get("data")
                    turn.ctx._complete_policy_evaluation(
                        event.evaluation_id,
                        PolicyVerdictPayload(
                            action=action,
                            reason=reason if isinstance(reason, str) else None,
                            data=data if isinstance(data, dict) else None,
                        ),
                    )
                    return
                problem = "The client sent no policy verdict"
        denied = fails_closed(event.phase, event.data, FAIL_CLOSED_PHASES)
        _logger.warning("%s; %s %s", problem, "denying" if denied else "allowing", event.phase)
        turn.ctx._complete_policy_evaluation(
            event.evaluation_id,
            PolicyVerdictPayload(
                action="POLICY_ACTION_DENY" if denied else "POLICY_ACTION_ALLOW",
                reason=f"{problem}; failing closed for {event.phase}." if denied else None,
            ),
        )

    async def _elicit(self, turn: _Turn, event: ElicitationRequestEvent) -> None:
        """Ask the user, and give the harness the answer. No answer is a ``cancel``."""
        turn.human_waits += 1
        if turn.human_waits == 1:
            self._state(acp.STATE_REQUIRES_ACTION)
        try:
            if _is_permission(event.params):
                result = await self._ask_permission(event)
            else:
                result = await self._ask_form(event)
        except JsonRpcError as exc:
            _logger.warning("asking the user failed: %s", exc.message)
            result = ElicitationResult(action="cancel")
        except ConnectionClosed:
            return
        finally:
            turn.human_waits -= 1
            turn.elicitations.pop(event.elicitation_id, None)
            if turn.human_waits == 0 and not turn.done.is_set():
                with contextlib.suppress(ConnectionClosed):
                    self._state(acp.STATE_RUNNING)
        turn.ctx._complete_elicitation(event.elicitation_id, result)

    def _elicitation_meta(self, event: ElicitationRequestEvent) -> JsonObject:
        return {
            ext.META_ELICITATION: {
                "elicitationId": event.elicitation_id,
                "params": event.params.model_dump(mode="json", exclude_none=True),
            }
        }

    async def _ask_permission(self, event: ElicitationRequestEvent) -> ElicitationResult:
        """A plain approve-or-reject card is ACP's permission request."""
        params = event.params
        response = await self._conn.request(
            acp.REQUEST_PERMISSION,
            {
                "sessionId": self._session_id,
                "title": params.message,
                **({"description": params.content_preview} if params.content_preview else {}),
                "options": [
                    {"optionId": _ALLOW_OPTION, "name": "Approve", "kind": "allow_once"},
                    {"optionId": _REJECT_OPTION, "name": "Reject", "kind": "reject_once"},
                ],
                "_meta": self._elicitation_meta(event),
            },
        )
        outcome = response.get("outcome") if isinstance(response, dict) else None
        if isinstance(outcome, dict) and outcome.get("outcome") == "selected":
            if outcome.get("optionId") == _ALLOW_OPTION:
                return ElicitationResult(action="accept")
            return ElicitationResult(action="decline")
        return ElicitationResult(action="cancel")

    async def _ask_form(self, event: ElicitationRequestEvent) -> ElicitationResult:
        params = event.params
        request: JsonObject = {
            "sessionId": self._session_id,
            "mode": params.mode,
            "message": params.message,
            "_meta": self._elicitation_meta(event),
        }
        if params.mode == "url":
            request |= {"elicitationId": event.elicitation_id, "url": params.url or ""}
        else:
            request["requestedSchema"] = {
                "type": "object",
                "properties": {},
                **(params.requestedSchema or {}),
            }
        response = await self._conn.request(acp.CREATE_ELICITATION, request)
        try:
            return ElicitationResult.model_validate(response)
        except ValidationError:
            return ElicitationResult(action="cancel")


def _is_permission(params: ElicitationRequestParams) -> bool:
    return (
        params.mode == "form"
        and params.requestedSchema is None
        and not (params.model_extra or {}).get("ask_user_question")
    )


def _dump(event: HarnessStreamEvent, *exclude: str) -> JsonObject:
    return event.model_dump(mode="json", exclude=set(exclude), exclude_none=True)


def _tool_update(call_id: str, name: str, arguments: object, status: str) -> JsonObject:
    """A tool call as ACP reports it. *arguments* is the JSON text the model wrote."""
    update: JsonObject = {
        "sessionUpdate": "tool_call_update",
        "toolCallId": call_id,
        "name": name,
        "title": name,
        "status": status,
    }
    text = arguments if isinstance(arguments, str) else json.dumps(arguments)
    try:
        parsed = json.loads(text)
    except ValueError:
        parsed = None
    if parsed is not None:
        update["rawInput"] = parsed
    if json.dumps(parsed) != text:
        # Written some other way than Python writes it: keep the original too.
        update["_meta"] = {ext.META_TOOL: {"arguments": text}}
    return update


def _request_from(carried: object) -> CreateResponseRequest:
    body = carried.get("body") if isinstance(carried, dict) else None
    try:
        return CreateResponseRequest.model_validate(body)
    except ValidationError as exc:
        raise JsonRpcError(acp.INVALID_PARAMS, f"invalid request: {exc}") from exc


def _request_of_blocks(prompt: list[object]) -> CreateResponseRequest:
    """The request a client without the extension means by *prompt*."""
    content: list[JsonObject] = []
    for block in prompt:
        if not isinstance(block, dict):
            raise JsonRpcError(acp.INVALID_PARAMS, "prompt holds content blocks")
        match block.get("type"):
            case "text":
                content.append({"type": "input_text", "text": str(block.get("text") or "")})
            case "image" if block.get("data"):
                url = f"data:{block.get('mimeType')};base64,{block['data']}"
                content.append({"type": "input_image", "image_url": url})
            case "resource_link":
                content.append({"type": "input_text", "text": str(block.get("uri") or "")})
            case "resource":
                resource = block.get("resource")
                text = resource.get("text") if isinstance(resource, dict) else None
                if not isinstance(text, str):
                    raise JsonRpcError(acp.INVALID_PARAMS, "only text resources are supported")
                content.append({"type": "input_text", "text": text})
            case other:
                raise JsonRpcError(acp.INVALID_PARAMS, f"unsupported content type {other!r}")
    return CreateResponseRequest(
        model="agent", input=[{"type": "message", "role": "user", "content": content}]
    )
