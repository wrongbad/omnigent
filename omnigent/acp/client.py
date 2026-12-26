"""Drive one ACP v2 agent for one conversation.

Knows ACP v2 and Omnigent's extension, and nothing about any harness. An agent that did
not advertise the extension is driven with the standard protocol alone.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any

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
from omnigent.acp.content import tool_result_object
from omnigent.acp.plain import PlainAgent
from omnigent.acp.turns import Transcript, Turn, error_detail
from omnigent.server.schemas import (
    ElicitationRequestEvent,
    ElicitationRequestParams,
    ElicitationResolvedEvent,
    ElicitationResult,
    HarnessModelOptionsEvent,
    HarnessStreamEvent,
    HeartbeatEvent,
    InjectionConsumedEvent,
    NativeModelOption,
    PolicyEvaluationRequestEvent,
    Usage,
)
from omnigent.version import VERSION

_logger = logging.getLogger(__name__)

Streams = tuple[asyncio.StreamReader, asyncio.StreamWriter]

# An agent that never answers these is broken, not busy.
_HANDSHAKE_TIMEOUT_S = 30.0
# Work reported between turns, kept for the next turn to show.
_MAX_EVENTS_BETWEEN_TURNS = 500


class NoActiveTurn(Exception):
    """A steer or an interrupt found no turn to act on."""


class AcpClient:
    """The client side of one agent process and its one session.

    :param connect: Opens the transport to the agent.
    :param conversation_id: The Omnigent conversation the session belongs to.
    :param auth_token: Sent in ``initialize`` when the transport is not private.
    :param plain: How to drive an agent without the extension.
    :param on_agent_turn: Called when the agent starts work nobody prompted. The runner
        then claims that turn with :meth:`claim_turn`.
    """

    def __init__(
        self,
        connect: Callable[[], Awaitable[Streams]],
        conversation_id: str,
        *,
        auth_token: str | None = None,
        plain: PlainAgent | None = None,
        on_agent_turn: Callable[[], None] | None = None,
    ) -> None:
        self._connect = connect
        self.conversation_id = conversation_id
        self._auth_token = auth_token
        self.plain = plain or PlainAgent()
        self.on_agent_turn = on_agent_turn
        self._lock = asyncio.Lock()
        self._conn: JsonRpcConnection | None = None
        self._active: JsonRpcConnection | None = None  # the one the session is active on
        self._extended = False
        self._session_id: str | None = None
        self._transcript = Transcript("")
        self._usage: JsonObject = {}
        self._cost_reported = 0.0
        self.background: list[JsonObject] = []
        # The turn whose updates are arriving, and one prompted while it still winds down.
        self._foreground: Turn | None = None
        self._waiting: Turn | None = None
        self._unclaimed: Turn | None = None  # started by the agent, not yet read
        self._held_prompts = 0
        self._idle: JsonObject | None = None  # an idle seen while prompts are held
        self._between: list[HarnessStreamEvent] = []
        self._pending_tools: dict[str, asyncio.Future[str]] = {}
        self._pending_verdicts: dict[str, asyncio.Future[JsonObject]] = {}
        self._pending_answers: dict[str, asyncio.Future[ElicitationResult]] = {}
        self._lent_calls: set[str] = set()
        self._questions: dict[str, Turn] = {}  # shown to the user, and not yet settled
        self._tasks: set[asyncio.Task[Any]] = set()

    # ── Connection ─────────────────────────────────────────────────

    async def connect(self) -> JsonRpcConnection:
        """The connection, initialized; opened on first use."""
        async with self._lock:
            return await self._connected()

    async def ready(self, tools: Sequence[JsonObject] = ()) -> JsonRpcConnection:
        """The connection, with its session active.

        :param tools: Schemas of the runner's tools, for an agent that can only learn of
            them when its session starts.
        """
        async with self._lock:
            conn = await self._connected()
            if self._active is not conn:
                async with asyncio.timeout(_HANDSHAKE_TIMEOUT_S):
                    await self._open_session(conn, tools)
                self._active = conn
            return conn

    async def _connected(self) -> JsonRpcConnection:
        if self._conn is not None and not self._conn.closed:
            return self._conn
        reader, writer = await self._connect()
        conn = JsonRpcConnection(
            reader,
            writer,
            on_request=self._on_request,
            on_notification=self._on_notification,
            name=f"harness {self.conversation_id}",
        )
        conn.start()
        try:
            async with asyncio.timeout(_HANDSHAKE_TIMEOUT_S):
                await self._initialize(conn)
        except BaseException:
            await conn.close()
            raise
        self._conn = conn
        self._watch(conn)
        return conn

    async def _initialize(self, conn: JsonRpcConnection) -> None:
        token = {"_meta": {ext.META_AUTH_TOKEN: self._auth_token}} if self._auth_token else {}
        answer = await conn.request(
            acp.INITIALIZE,
            {
                "protocolVersion": acp.PROTOCOL_VERSION,
                "capabilities": {
                    "elicitation": {"form": {}, "url": {}},
                    "_meta": ext.capability_meta(),
                },
                "info": {"name": "omnigent", "version": VERSION},
                **token,
            },
        )
        version = answer.get("protocolVersion") if isinstance(answer, dict) else None
        capabilities = answer.get("capabilities") if isinstance(answer, dict) else None
        if version != acp.PROTOCOL_VERSION or not isinstance(capabilities, dict):
            raise JsonRpcError(
                acp.UNSUPPORTED_PROTOCOL_VERSION, f"the agent does not speak ACP v2 ({version})"
            )
        if not isinstance(capabilities.get("session"), dict):
            raise JsonRpcError(acp.METHOD_NOT_FOUND, "the agent has no sessions")
        self._extended = ext.advertised(capabilities)
        self.plain.capabilities = capabilities
        self.plain.configure(acp.meta_value(capabilities, ext.META_LAUNCHER))

    async def _open_session(self, conn: JsonRpcConnection, tools: Sequence[JsonObject]) -> None:
        servers = [] if self._extended else self.plain.mcp_servers(tools, self._run_lent_tool)
        setup: JsonObject = {"cwd": self.plain.cwd or os.getcwd(), "mcpServers": servers}
        if self._session_id is not None:
            resume = {"sessionId": self._session_id, **setup}
            try:
                await conn.request(acp.SESSION_RESUME, resume)
                return
            except JsonRpcError:
                if self._extended:
                    raise
                _logger.warning("the agent lost its session; starting another")
                self.plain.forget()
        setup["_meta"] = {ext.META_CONVERSATION_ID: self.conversation_id}
        answer = await conn.request(acp.SESSION_NEW, setup)
        session_id = answer.get("sessionId") if isinstance(answer, dict) else None
        if not isinstance(session_id, str) or not session_id:
            raise JsonRpcError(acp.INTERNAL_ERROR, "the agent returned no sessionId")
        self._session_id = session_id
        self._transcript = Transcript(session_id)
        self._note_config_options(answer.get("configOptions"))

    def _watch(self, conn: JsonRpcConnection) -> None:
        async def lose_turns() -> None:
            await conn.wait_closed()
            for turn in (self._foreground, self._waiting, self._unclaimed):
                if turn is not None:
                    turn.lose()
            self._foreground = self._waiting = self._unclaimed = None
            for futures in (self._pending_tools, self._pending_verdicts, self._pending_answers):
                for future in futures.values():
                    future.cancel()

        self._spawn(lose_turns())

    def _spawn(self, coro: Any) -> asyncio.Task[Any]:
        task: asyncio.Task[Any] = asyncio.Task(
            coro, loop=asyncio.get_running_loop(), eager_start=True
        )
        if not task.done():
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)
        return task

    async def close(self) -> None:
        conn = self._conn
        if conn is not None:
            await conn.close()
        self.plain.close()
        tasks = list(self._tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    # ── What the runner asks for ───────────────────────────────────

    @property
    def active_turn(self) -> Turn | None:
        """The turn that a message sent now would steer."""
        for turn in (self._waiting, self._foreground):
            if turn is not None and not turn.finished and not turn.cancelled:
                return turn
        return None

    async def start_turn(self, body: JsonObject, *, factory_role: bool = False) -> Turn:
        """Send a message that starts a turn.

        :param body: A ``CreateResponseRequest``, as JSON.
        :raises JsonRpcError: The agent refused the message.
        :raises ConnectionClosed: The agent is gone.
        """
        conn = await self.ready(body.get("tools") or ())
        claimed = self.claim_turn()
        if claimed is not None:
            # The agent is at work already: the message joins that work.
            self._spawn(self._prompt_into(conn, claimed, body))
            return claimed
        turn = Turn(f"resp_{uuid.uuid4().hex[:24]}", str(body.get("model") or ""))
        for event in self._between:
            turn.emit(event)
        self._between.clear()
        self._waiting = turn
        try:
            if self._extended:
                await conn.request(
                    acp.SESSION_PROMPT, self._carried_prompt(turn, body, factory_role)
                )
                self._accept(turn)
            else:
                # It may hold the prompt, so the turn is shown while it does.
                self._spawn(self._prompt_plain(conn, turn, body))
        except BaseException:
            if self._waiting is turn:
                self._waiting = None
            turn.lose()
            raise
        return turn

    @property
    def unclaimed_turn(self) -> bool:
        """Whether the agent started a turn that nobody has claimed."""
        return self._unclaimed is not None

    def claim_turn(self) -> Turn | None:
        """Take over the turn the agent started on its own, if there is one."""
        turn, self._unclaimed = self._unclaimed, None
        return turn

    async def steer(self, body: JsonObject) -> None:
        """Send a message into the running turn. How it went arrives as an event."""
        turn = self.active_turn
        if turn is None:
            raise NoActiveTurn
        conn = await self.ready()
        if self._extended:
            self._spawn(self._steer(conn, self._carried_prompt(turn, body, False)))
        else:
            self._spawn(self._prompt_into(conn, turn, body))

    async def _steer(self, conn: JsonRpcConnection, prompt: JsonObject) -> None:
        # When the harness takes the message, its ``user_message`` says so.
        try:
            await conn.request(acp.SESSION_PROMPT, prompt)
        except (JsonRpcError, ConnectionClosed) as exc:
            # The runner still holds the message and sends it as the next turn.
            _logger.debug("a steer was not taken: %s", exc)

    @staticmethod
    def _confirm(turn: Turn, injection_id: object, unconfirmed: bool = False) -> None:
        """Tell the runner that a steer is in the conversation."""
        if isinstance(injection_id, str):
            turn.emit(
                InjectionConsumedEvent(
                    type="injection.consumed",
                    injection_id=injection_id,
                    delivery_unconfirmed=unconfirmed,
                )
            )

    def _carried_prompt(self, turn: Turn, body: JsonObject, factory_role: bool) -> JsonObject:
        """The prompt for an agent with the extension: the whole request goes along."""
        from omnigent.runtime import telemetry

        text = self.plain.last_user_text(body.get("input"))
        carried: JsonObject = {"body": body, "responseId": turn.response_id}
        if factory_role:
            carried["factoryRoleAutomation"] = True
        return {
            "sessionId": self._session_id,
            "prompt": [acp.text_block(text)],
            "_meta": {ext.META_REQUEST: carried, **telemetry.trace_context_headers()},
        }

    async def _prompt_plain(self, conn: JsonRpcConnection, turn: Turn, body: JsonObject) -> None:
        heartbeat = self._spawn(self._keep_alive(turn))
        try:
            change = self.plain.model_change(body.get("model_override"))
            if change is not None:
                await self._select_model(conn, *change)
            await self._send_plain(conn, self.plain.prompt(body))
            self._accept(turn)
        except JsonRpcError as exc:
            self._refuse(turn, exc)
        except ConnectionClosed:
            turn.lose()
        finally:
            if turn.finished:
                heartbeat.cancel()

    async def _select_model(self, conn: JsonRpcConnection, config_id: str, model: str) -> None:
        """Switch the agent to *model*. Only a curated list makes a failure the turn's."""
        change = {"configId": config_id, "type": "id", "value": model}
        try:
            answer = await conn.request(
                acp.SET_CONFIG_OPTION, {"sessionId": self._session_id, **change}
            )
        except JsonRpcError as exc:
            if self.plain.available_models:
                raise
            _logger.warning("the agent refused model %s: %s", model, exc)
            return
        self._note_config_options(answer.get("configOptions"))
        if self.plain.available_models and self.plain.current_model != model:
            raise JsonRpcError(acp.INVALID_PARAMS, f"the agent did not select model {model!r}")

    async def _prompt_into(self, conn: JsonRpcConnection, turn: Turn, body: JsonObject) -> None:
        """Prompt a plain agent that is at work. It takes the message now or holds it."""
        self._held_prompts += 1
        try:
            await self._send_plain(conn, self.plain.prompt(body))
        except (JsonRpcError, ConnectionClosed) as exc:
            _logger.warning("the agent did not take a message: %s", exc)
        else:
            self._confirm(turn, body.get("injection_id"))
        finally:
            self._held_prompts -= 1
            idle = self._idle
            if idle is not None and self._held_prompts == 0:
                self._finish_foreground(idle)

    async def _send_plain(self, conn: JsonRpcConnection, prompt: list[JsonObject]) -> None:
        await conn.request(acp.SESSION_PROMPT, {"sessionId": self._session_id, "prompt": prompt})

    async def _keep_alive(self, turn: Turn) -> None:
        """Heartbeats, and the idle limit, for an agent that has neither."""
        while not turn.finished:
            await asyncio.sleep(self.plain.heartbeat_interval_s)
            turn.emit(HeartbeatEvent(type="response.heartbeat"))
            if not self._pending_answers and self.plain.is_stalled(turn.last_activity):
                _logger.warning("turn %s went silent; cancelling it", turn.response_id)
                await self.interrupt()
                self._end_turn(turn, self.plain.stalled())

    def _accept(self, turn: Turn) -> None:
        """The agent has inserted *turn*'s message: its work is what comes next."""
        if self._waiting is turn and self._foreground is None:
            self._waiting = None
            if not turn.finished:
                self._foreground = turn

    def _refuse(self, turn: Turn, exc: JsonRpcError) -> None:
        detail = error_detail(exc.to_object())
        self._end_turn(
            turn,
            {
                "stopReason": acp.STOP_ERROR,
                "error": {
                    "code": exc.code,
                    "message": exc.message,
                    "data": {**detail.model_dump(exclude_none=True), "undelivered": True},
                },
            },
        )

    def _end_turn(self, turn: Turn, idle: Mapping[str, Any]) -> None:
        self._finish(turn, idle, None)
        if self._waiting is turn:
            self._waiting = None
        if self._foreground is turn:
            self._foreground = None

    async def interrupt(self) -> str:
        """Stop the running turn; the outcome, in the extension's words.

        :raises NoActiveTurn: Nothing is running.
        """
        turn = self.active_turn
        if turn is None:
            raise NoActiveTurn
        conn = await self.ready()
        turn.cancelled = True
        if self._extended:
            answer = await conn.request(ext.INTERRUPT, {"sessionId": self._session_id})
            outcome = str(answer.get("outcome")) if isinstance(answer, dict) else "failed"
            if outcome == "failed":
                turn.cancelled = turn.finished
            return outcome
        conn.notify(acp.SESSION_CANCEL, {"sessionId": self._session_id})
        for futures in (self._pending_verdicts, self._pending_answers, self._pending_tools):
            for future in futures.values():
                future.cancel()
        return "interrupted"

    async def abandon(self, turn: Turn) -> None:
        """The runner stopped reading *turn*: stop it if it still runs."""
        if turn.finished:
            return
        running = self.active_turn is turn
        turn.cancelled = turn.finished = True
        if running and self._conn is not None and not self._conn.closed:
            self._conn.notify(acp.SESSION_CANCEL, {"sessionId": self._session_id})

    def give_tool_output(self, call_id: str, output: str) -> None:
        """Answer a tool the agent asked Omnigent to run. A stale id is ignored."""
        _settle(self._pending_tools.get(call_id), output)

    def give_verdict(self, evaluation_id: str, verdict: JsonObject) -> bool:
        """Answer a policy evaluation; whether anything was waiting for it."""
        return _settle(self._pending_verdicts.get(evaluation_id), verdict)

    def give_answer(self, elicitation_id: str, result: ElicitationResult) -> bool:
        """Answer an elicitation; whether anything was waiting for it."""
        return _settle(self._pending_answers.get(elicitation_id), result)

    async def mcp(self, method: str, name: str | None = None) -> JsonObject | None:
        """The harness's own MCP connections, or ``None`` if it cannot report them."""
        await self.connect()
        if not self._extended:
            return None
        conn = await self.ready()
        params: JsonObject = {"sessionId": self._session_id}
        if name is not None:
            params["name"] = name
        result = await conn.request(method, params)
        return result if isinstance(result, dict) else None

    # ── What the agent sends ───────────────────────────────────────

    def _on_notification(self, method: str, params: JsonObject) -> None:
        if method == acp.SESSION_UPDATE:
            update = params.get("update")
            if isinstance(update, dict):
                self._on_update(str(params.get("sessionId")), update)
        elif method == ext.HEARTBEAT and self._extended:
            turn = self._foreground
            if turn is not None:
                turn.emit(
                    HeartbeatEvent(
                        type="response.heartbeat",
                        input_held=True if params.get("inputHeld") is True else None,
                    )
                )
        elif method == ext.MODEL_OPTIONS and self._extended:
            self._emit_model_options(params.get("models"))

    def _on_update(self, session_id: str, update: JsonObject) -> None:
        kind = update.get("sessionUpdate")
        own = session_id == self._session_id
        if own and kind == "state_update":
            self._on_state(update)
            return
        if own and kind == "usage_update":
            self._usage.update({k: v for k, v in update.items() if k in ("used", "size", "cost")})
            return
        if own and kind == "config_option_update":
            self._note_config_options(update.get("configOptions"))
            return
        if own and kind == "user_message":
            steer = acp.meta_value(update, ext.META_STEER) if self._extended else None
            if isinstance(steer, dict) and self._foreground is not None:
                unconfirmed = steer.get("delivery_unconfirmed") is True
                self._confirm(self._foreground, steer.get("injection_id"), unconfirmed)
            elif self._waiting is not None:
                self._accept(self._waiting)
            return
        if own and kind == "tool_call_update" and not self._extended:
            self.plain.note_tool(update)
            if self.plain.is_lent_tool(update):
                self._lent_calls.add(str(update.get("toolCallId")))
        if own and update.get("toolCallId") in self._lent_calls:
            return  # shown as the runner runs it
        turn = self._foreground
        response_id = turn.response_id if turn is not None else "between-turns"
        for event in self._transcript.read(session_id, update, response_id):
            if turn is not None:
                turn.emit(event)
            elif len(self._between) < _MAX_EVENTS_BETWEEN_TURNS:
                self._between.append(event)

    def _on_state(self, update: JsonObject) -> None:
        background = update.get("background")
        self.background = background if isinstance(background, list) else []
        state = update.get("state")
        if state in (acp.STATE_RUNNING, acp.STATE_REQUIRES_ACTION):
            self._idle = None
            if self._foreground is None:
                if self._waiting is not None:
                    self._accept(self._waiting)
                else:
                    self._begin_agent_turn()
        elif state == acp.STATE_IDLE and self._foreground is not None:
            stopped = update.get("stopReason") in (acp.STOP_CANCELLED, acp.STOP_ERROR)
            if self._held_prompts and not stopped:
                self._idle = update  # the held prompt continues this turn
            else:
                self._finish_foreground(update)

    def _begin_agent_turn(self) -> None:
        turn = Turn(f"resp_{uuid.uuid4().hex[:24]}", self.plain.model_name)
        for event in self._between:
            turn.emit(event)
        self._between.clear()
        self._foreground = turn
        self._unclaimed = turn
        if not self._extended:
            self._spawn(self._keep_alive(turn))
        if self.on_agent_turn is not None:
            self.on_agent_turn()

    def _finish_foreground(self, idle: JsonObject) -> None:
        turn, self._foreground, self._idle = self._foreground, None, None
        if turn is None:
            return
        used, cost = self._usage.get("used"), self._usage.get("cost")
        spent = None
        if isinstance(cost, dict) and cost.get("currency") == "USD":
            total = float(cost.get("amount") or 0.0)
            spent, self._cost_reported = max(total - self._cost_reported, 0.0), total
        usage = None
        if isinstance(used, int) or spent is not None:
            usage = Usage(
                context_tokens=used if isinstance(used, int) else None,
                cost_usd=spent,
                model=self.plain.current_model,
            )
        self._finish(turn, idle, usage)

    def _finish(self, turn: Turn, idle: Mapping[str, Any], usage: Usage | None) -> None:
        for elicitation_id, asker in list(self._questions.items()):
            if asker is turn:
                self._settle_question(elicitation_id, None)
        turn.finish(idle, usage)
        self._transcript.end_turn()

    def _note_config_options(self, options: object) -> None:
        models = self.plain.note_config_options(options)
        if models:
            self._emit_model_options(models)

    def _emit_model_options(self, models: object) -> None:
        if not isinstance(models, list):
            return
        try:
            rows = [NativeModelOption.model_validate(row) for row in models]
        except ValidationError:
            _logger.warning("the agent sent model options that do not read", exc_info=True)
            return
        event = HarnessModelOptionsEvent(type="harness.model_options", models=rows)
        turn = self._foreground or self._waiting
        if turn is not None:
            turn.emit(event)
        else:
            self._between.append(event)

    # ── What the agent asks for ────────────────────────────────────

    async def _on_request(self, method: str, params: JsonObject) -> object:
        match method:
            case acp.REQUEST_PERMISSION:
                return await self._permission(params)
            case acp.CREATE_ELICITATION:
                return await self._elicitation(params)
            case ext.TOOL_CALL if self._extended:
                return await self._run_tool(params)
            case ext.POLICY_EVALUATE if self._extended:
                verdict = await self.evaluate_policy(
                    str(params.get("phase")),
                    params.get("data") or {},
                    str(params.get("evaluationId") or f"poleval_{uuid.uuid4().hex}"),
                )
                if verdict is None:
                    raise JsonRpcError(acp.INTERNAL_ERROR, "no turn to evaluate a policy for")
                return verdict
        raise method_not_found(method)

    async def _run_tool(self, params: JsonObject) -> JsonObject:
        turn = self._foreground
        if turn is None:
            raise JsonRpcError(acp.INTERNAL_ERROR, "no turn to run a tool for")
        call_id = str(params.get("toolCallId") or "")
        output = await self._await_reply(
            self._pending_tools,
            call_id,
            lambda: turn.emit(self._transcript.dispatched(params, turn.response_id)),
        )
        return {"output": output}

    async def _run_lent_tool(self, name: str, arguments: JsonObject) -> JsonObject:
        """Run a tool that a plain agent called through the MCP server it was lent."""
        turn = self._foreground
        call = {
            "toolCallId": f"call_{uuid.uuid4().hex[:12]}",
            "name": name,
            "arguments": json.dumps(arguments),
            "agent": turn.model if turn is not None else None,
        }
        try:
            return tool_result_object((await self._run_tool(call))["output"])
        except JsonRpcError as exc:
            return {"error": exc.message}
        except asyncio.CancelledError:
            return {"error": "the turn was interrupted"}

    async def evaluate_policy(
        self, phase: str, data: JsonObject, evaluation_id: str
    ) -> JsonObject | None:
        """The runner's verdict, or ``None`` when no turn is there to carry the question."""
        turn = self._foreground
        if turn is None or turn.finished:
            return None
        event = PolicyEvaluationRequestEvent(
            type="policy_evaluation.requested",
            evaluation_id=evaluation_id,
            phase=phase,
            data=data,
        )
        return await self._await_reply(
            self._pending_verdicts, evaluation_id, lambda: turn.emit(event)
        )

    async def ask(self, elicitation_id: str, params: ElicitationRequestParams) -> Any:
        """Show the user an approval card or a form; an unanswered one is a ``cancel``."""
        turn = self._foreground
        if turn is None or turn.finished:
            return ElicitationResult(action="cancel")
        result: ElicitationResult | None = None
        self._questions[elicitation_id] = turn
        try:
            result = await self._await_reply(
                self._pending_answers,
                elicitation_id,
                lambda: turn.emit(
                    ElicitationRequestEvent(
                        type="response.elicitation_request",
                        elicitation_id=elicitation_id,
                        params=params,
                    )
                ),
            )
        except asyncio.CancelledError:
            result = None
        finally:
            self._settle_question(elicitation_id, result)
        return result or ElicitationResult(action="cancel")

    def _settle_question(self, elicitation_id: str, result: ElicitationResult | None) -> None:
        turn = self._questions.pop(elicitation_id, None)
        if turn is not None:
            turn.emit(
                ElicitationResolvedEvent(
                    type="response.elicitation_resolved",
                    elicitation_id=elicitation_id,
                    action=result.action if result is not None else None,
                    reason="unanswered" if result is None else None,
                )
            )

    async def _await_reply(
        self, pending: dict[str, asyncio.Future[Any]], key: str, ask: Callable[[], None]
    ) -> Any:
        future: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
        pending[key] = future
        try:
            ask()
            return await future
        finally:
            if pending.get(key) is future:
                del pending[key]

    def _card(self, params: JsonObject) -> tuple[str, ElicitationRequestParams] | None:
        """The approval card a harness attached to its request."""
        details = acp.meta_value(params, ext.META_ELICITATION) if self._extended else None
        if not isinstance(details, dict):
            return None
        card = ElicitationRequestParams.model_validate(details.get("params"))
        return str(details.get("elicitationId")), card

    async def _permission(self, params: JsonObject) -> JsonObject:
        card = self._card(params)
        if card is None:
            subject = params.get("subject")
            call = subject.get("toolCall") if isinstance(subject, dict) else None
            if isinstance(call, dict) and params.get("sessionId") == self._session_id:
                self._on_update(
                    str(self._session_id), {**call, "sessionUpdate": "tool_call_update"}
                )
            outcome = await self.plain.decide_permission(self, params)
            if self._foreground is None or self._foreground.cancelled:
                outcome = {"outcome": "cancelled"}
            return {"outcome": outcome}
        result = await self.ask(*card)
        wanted = {"accept": "allow_once", "decline": "reject_once"}.get(result.action)
        for option in params.get("options") or []:
            if isinstance(option, dict) and option.get("kind") == wanted:
                return {"outcome": {"outcome": "selected", "optionId": option["optionId"]}}
        return {"outcome": {"outcome": "cancelled"}}

    async def _elicitation(self, params: JsonObject) -> JsonObject:
        card = self._card(params)
        if card is None:
            try:
                shown = ElicitationRequestParams(
                    mode=params.get("mode"),  # type: ignore[arg-type]
                    message=str(params.get("message") or ""),
                    requestedSchema=params.get("requestedSchema"),
                    url=params.get("url"),
                    phase="elicitation",
                    policy_name="acp_elicitation",
                )
            except ValidationError as exc:
                raise JsonRpcError(acp.INVALID_PARAMS, "unsupported elicitation") from exc
            card = (f"elicit_{uuid.uuid4().hex}", shown)
        result = await self.ask(*card)
        answer: JsonObject = {"action": result.action}
        if result.content is not None:
            answer["content"] = result.content
        return answer

    def tool_call(self, call_id: str, session_id: str | None = None) -> JsonObject:
        """What the agent has reported about a tool call."""
        return self._transcript.tool_call(call_id, session_id)


def _settle(future: asyncio.Future[Any] | None, value: object) -> bool:
    if future is None or future.done():
        return False
    with contextlib.suppress(asyncio.InvalidStateError):
        future.set_result(value)
    return True
