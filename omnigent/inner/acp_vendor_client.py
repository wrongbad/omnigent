"""What the Goose and Qwen executors share as ACP v1 clients.

Both predate :class:`~omnigent.inner.acp_executor.AcpExecutor`, the general v1 shim. They
differ from it in how they gate the agent's file access and record it on the turn, and in
how they name the tool a permission request is about.
"""

from __future__ import annotations

import asyncio
import json
import logging
import secrets
from abc import abstractmethod
from collections.abc import Awaitable, Callable
from typing import Any, ClassVar, Protocol, TypeAlias

from omnigent.acp.connection import JsonObject
from omnigent.acp.content import history_prefix, image_blocks, text_from_blocks
from omnigent.acp.permissions import PermissionGate
from omnigent.inner.datamodel import OSEnvSpec
from omnigent.inner.executor import (
    Executor,
    ExecutorEvent,
    ToolCallComplete,
    ToolCallRequest,
    ToolCallStatus,
    describe_exception,
)
from omnigent.inner.os_env import OSEnvironment, create_os_environment
from omnigent.native.native_policy_hook import decode_json_object_arguments

logger = logging.getLogger(__name__)

# The error code that agents take for a missing file (ENOENT) when a delegated
# ``fs/read_text_file`` fails.
_ACP_RESOURCE_NOT_FOUND_CODE = -32002
_AGENT_REQUEST_REQUEST_PERMISSION = "session/request_permission"
_INIT_TIMEOUT_SECONDS = 30.0


class _PolicyVerdict(Protocol):
    action: str


PolicyEvaluator: TypeAlias = Callable[[str, JsonObject], Awaitable[_PolicyVerdict]]
ElicitationHandler: TypeAlias = Callable[[str, JsonObject], Awaitable[bool]]


class AcpRequestError(Exception):
    """A handler failure to return as a JSON-RPC error on a server request.

    Carries the JSON-RPC ``code`` / ``message`` so the dispatch in
    the executor can build the error reply
    without each handler assembling the wire envelope itself.
    """

    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def looks_like_missing_file(message: str) -> bool:
    """Heuristic: does an os_env error message indicate a missing path?

    The os_env helper returns failures as ``{"error": "<str>"}`` rather than
    typed exceptions, so the message text is the only signal that a read missed
    because the file is absent (vs. a permission / decode failure). Used to map
    onto the ENOENT code so the model sees "file not found".
    """
    lowered = message.lower()
    return (
        "no such file" in lowered
        or "errno 2" in lowered
        or "not found" in lowered
        or "does not exist" in lowered
    )


class AcpVendorClient(Executor):
    """The v1 connection, permission decisions and file access of one agent process."""

    _label: ClassVar[str]

    _proc: asyncio.subprocess.Process | None
    _queue: asyncio.Queue[JsonObject]
    _pending: dict[int, asyncio.Future[JsonObject]]
    _rpc_id: int
    _write_lock: asyncio.Lock
    _cwd: str
    _os_env: OSEnvSpec | None
    _os_environment: OSEnvironment | None
    _fs_delegation: bool
    _fs_events: list[ExecutorEvent]

    @staticmethod
    @abstractmethod
    def _extract_tool_call(params: JsonObject) -> tuple[str, JsonObject]:
        """The name and input of the tool that a permission request is about."""

    async def _read_stderr(self) -> None:
        """Continuously drain the agent's stderr, logging each line at debug.

        Prevents a chatty CLI from filling the OS pipe buffer (~64 KiB) and
        stalling the turn.
        """
        assert self._proc and self._proc.stderr
        try:
            while True:
                raw_line = await self._proc.stderr.readline()
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="replace").rstrip()
                if line:
                    logger.debug("%s stderr: %s", self._label, line)
        except asyncio.CancelledError:
            pass
        except Exception as exc:  # noqa: BLE001
            logger.debug("%s stderr reader stopped: %s", self._label, exc)

    async def _read_stdout(self) -> None:
        """Continuously read NDJSON lines from the agent's stdout.

        Responses (``id`` + no ``method``) resolve the matching ``_pending``
        future; notifications and server-initiated requests go on ``_queue`` for
        ``run_turn`` to consume.
        """
        assert self._proc and self._proc.stdout
        try:
            while True:
                raw_line = await self._proc.stdout.readline()
                if not raw_line:
                    # EOF — the subprocess exited. Wake in-flight futures so
                    # run_turn fails fast instead of blocking until idle timeout.
                    for fut in self._pending.values():
                        if not fut.done():
                            fut.set_exception(EOFError(f"{self._label} subprocess closed stdout"))
                    break
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    msg: JsonObject = json.loads(line)
                except json.JSONDecodeError:
                    logger.debug("%s: non-JSON stdout line: %r", self._label, line[:200])
                    continue

                msg_id = msg.get("id")
                # Match a response by "id + no method": the agent's own requests
                # (session/request_permission) also carry an id, so the method
                # check prevents a colliding request from mis-resolving our future.
                if msg_id is not None and "method" not in msg and msg_id in self._pending:
                    fut = self._pending.pop(msg_id)
                    if not fut.done():
                        fut.set_result(msg)
                else:
                    await self._queue.put(msg)
        except (asyncio.CancelledError, EOFError):
            pass
        except Exception as exc:
            logger.exception("%s stdout reader error: %s", self._label, exc)
            for fut in self._pending.values():
                if not fut.done():
                    fut.set_exception(exc)
            await self._queue.put({"type": "error", "message": describe_exception(exc)})

    async def _send(self, msg: JsonObject) -> None:
        """Write one newline-terminated JSON message to the agent."""
        assert self._proc and self._proc.stdin
        encoded = (json.dumps(msg) + "\n").encode("utf-8")
        async with self._write_lock:
            self._proc.stdin.write(encoded)
            await self._proc.stdin.drain()

    async def _rpc(
        self,
        method: str,
        params: JsonObject,
        timeout: float = _INIT_TIMEOUT_SECONDS,
    ) -> JsonObject:
        """Send a JSON-RPC 2.0 request and await its response."""
        self._rpc_id += 1
        req_id = self._rpc_id
        loop = asyncio.get_event_loop()
        fut: asyncio.Future[JsonObject] = loop.create_future()
        self._pending[req_id] = fut

        await self._send({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params})
        try:
            return await asyncio.wait_for(fut, timeout=timeout)
        except TimeoutError:
            self._pending.pop(req_id, None)
            raise

    async def _respond_to_agent_request(self, request: JsonObject) -> None:
        """Answer a server-initiated ACP request from the agent.

        - ``session/request_permission`` — decide via Omnigent's TOOL_CALL policy
          + human-consent elicitation (:meth:`_decide_permission`), then select
          the matching allow/reject option. NOT a blind approve.
        - ``fs/read_text_file`` / ``fs/write_text_file`` — when fs delegation is
          advertised (an os_env is configured; see :attr:`_fs_delegation`), the agent
          routes its file I/O here, executed through the Omnigent OSEnvironment so
          the spec's sandbox read/write roots are enforced. Off → never arrive.
        - anything else — reply with JSON-RPC ``method not found`` so the agent
          fails loudly rather than acting on empty data.
        """
        req_id = request.get("id")
        method = request.get("method", "")
        params = request.get("params", {}) or {}
        logger.debug("%s agent request: method=%s id=%s", self._label, method, req_id)

        result: JsonObject | None = None
        error: JsonObject | None = None
        try:
            if method == _AGENT_REQUEST_REQUEST_PERMISSION:
                allow = await self._decide_permission(params)
                result = {"outcome": self._permission_outcome(params, allow=allow)}
            elif method == "fs/read_text_file" and self._fs_delegation:
                result = await self._handle_fs_read(params)
            elif method == "fs/write_text_file" and self._fs_delegation:
                result = await self._handle_fs_write(params)
            else:
                error = {
                    "code": -32601,
                    "message": f"omnigent: unsupported ACP request method {method!r}",
                }
        except AcpRequestError as exc:
            error = {"code": exc.code, "message": exc.message}
        except Exception as exc:  # noqa: BLE001
            logger.debug("%s agent request %s failed: %s", self._label, method, exc)
            error = {"code": -32603, "message": f"{method} failed: {exc}"}

        reply: JsonObject = {"jsonrpc": "2.0", "id": req_id}
        if error is not None:
            reply["error"] = error
        else:
            reply["result"] = result
        await self._send(reply)

    async def _ensure_os_environment(self) -> OSEnvironment:
        """Lazily create the OSEnvironment backing fs delegation.

        :returns: The live OSEnvironment for this executor's os_env spec.
        :raises AcpRequestError: When no usable os_env can be created.
        """
        if self._os_environment is None:
            env = create_os_environment(self._os_env)
            if env is None:
                raise AcpRequestError(-32603, "omnigent: no os_env for fs delegation")
            self._os_environment = env
        return self._os_environment

    async def _fs_call_policy_denies(self, tool_name: str, args: JsonObject) -> bool:
        """Call-phase gate for a delegated fs side effect, evaluated before it runs."""
        policy_eval = getattr(self, "_policy_evaluator", None)
        if policy_eval is None:
            return False
        try:
            # A write carries the session cwd, so worktree_guard can place absolute paths.
            data: dict[str, object] = {"name": tool_name, "arguments": args}
            if tool_name == "write_text_file":
                data["cwd"] = self._cwd
            verdict = await policy_eval("PHASE_TOOL_CALL", data)
        except Exception as exc:  # noqa: BLE001 — call phase fails closed for side effects
            logger.warning(
                "%s TOOL_CALL policy eval failed for %s: %s", self._label, tool_name, exc
            )
            return True
        return getattr(verdict, "action", None) in ("POLICY_ACTION_DENY", "POLICY_ACTION_ASK")

    async def _fs_result_policy_denies(self, tool_name: str, result: Any) -> bool:
        """Result-phase check on delegated fs results before they reach the model."""
        policy_eval = getattr(self, "_policy_evaluator", None)
        if policy_eval is None:
            return False
        try:
            verdict = await policy_eval("PHASE_TOOL_RESULT", {"result": result})
        except Exception as exc:  # noqa: BLE001 — result phase fails open
            logger.warning(
                "%s TOOL_RESULT policy eval failed for %s: %s", self._label, tool_name, exc
            )
            return False
        return getattr(verdict, "action", None) == "POLICY_ACTION_DENY"

    def _record_fs_op(
        self,
        tool_name: str,
        args: JsonObject,
        *,
        status: ToolCallStatus,
        result: Any = None,
        error: str | None = None,
    ) -> None:
        """Buffer a paired ToolCallRequest + ToolCallComplete for a delegated fs op."""
        call_id = f"fsacp_{secrets.token_hex(8)}"
        self._fs_events.append(
            ToolCallRequest(name=tool_name, args=args, metadata={"call_id": call_id})
        )
        self._fs_events.append(
            ToolCallComplete(
                name=tool_name,
                status=status,
                result=result,
                error=error,
                metadata={"call_id": call_id},
            )
        )

    async def _handle_fs_read(self, params: JsonObject) -> JsonObject:
        """Serve an ACP ``fs/read_text_file`` by reading through the OSEnvironment.

        ACP params: ``{path, line?, limit?}`` where ``line`` is a 1-based start
        line and ``limit`` a max line count (both optional → whole file). Maps
        onto :meth:`OSEnvironment.read`'s ``offset`` / ``limit``. The op is
        recorded onto the turn stream. Call-phase policy gates the read by path
        before it runs, and the returned content runs through result-phase policy
        before it reaches the agent.
        """
        path = params.get("path")
        if not isinstance(path, str) or not path:
            raise AcpRequestError(-32602, "fs/read_text_file requires a string 'path'")
        line = params.get("line")
        limit = params.get("limit")
        offset = line if isinstance(line, int) and line >= 1 else 1
        read_limit = limit if isinstance(limit, int) and limit >= 1 else None
        args: JsonObject = {"path": path}
        if line is not None:
            args["line"] = line
        if limit is not None:
            args["limit"] = limit

        if await self._fs_call_policy_denies("read_text_file", args):
            self._record_fs_op(
                "read_text_file", args, status=ToolCallStatus.BLOCKED, error="blocked by policy"
            )
            raise AcpRequestError(-32603, f"{path}: blocked by policy")

        try:
            env = await self._ensure_os_environment()
            read_result = await env.read(path, offset=offset, limit=read_limit)
            if "error" in read_result:
                message = str(read_result["error"])
                code = _ACP_RESOURCE_NOT_FOUND_CODE if looks_like_missing_file(message) else -32603
                raise AcpRequestError(code, message)
            if read_result.get("encoding") != "utf-8":
                raise AcpRequestError(-32603, f"{path}: not a UTF-8 text file")
        except AcpRequestError as exc:
            self._record_fs_op(
                "read_text_file", args, status=ToolCallStatus.ERROR, error=exc.message
            )
            raise

        content = read_result.get("content", "")
        if await self._fs_result_policy_denies("read_text_file", content):
            self._record_fs_op(
                "read_text_file",
                args,
                status=ToolCallStatus.BLOCKED,
                error="blocked by content policy",
            )
            raise AcpRequestError(-32603, f"{path}: blocked by content policy")
        self._record_fs_op(
            "read_text_file", args, status=ToolCallStatus.SUCCESS, result={"content": content}
        )
        return {"content": content}

    async def _handle_fs_write(self, params: JsonObject) -> JsonObject:
        """Serve an ACP ``fs/write_text_file`` by writing through the OSEnvironment.

        ACP params: ``{path, content}``. The write goes through the helper, so
        the spec's sandbox write roots are enforced at the Python layer. The op
        is recorded onto the turn stream, and call-phase policy gates the write
        before it runs. Result-phase policy evaluates the write result after the
        side effect; a denial refuses the response without undoing the write.
        """
        path = params.get("path")
        content = params.get("content")
        if not isinstance(path, str) or not path:
            raise AcpRequestError(-32602, "fs/write_text_file requires a string 'path'")
        if not isinstance(content, str):
            raise AcpRequestError(-32602, "fs/write_text_file requires string 'content'")
        args: JsonObject = {"path": path, "content": content}

        if await self._fs_call_policy_denies("write_text_file", args):
            self._record_fs_op(
                "write_text_file",
                args,
                status=ToolCallStatus.BLOCKED,
                error="blocked by policy",
            )
            raise AcpRequestError(-32603, f"{path}: blocked by policy")
        try:
            env = await self._ensure_os_environment()
            write_result = await env.write(path, content)
            if "error" in write_result:
                raise AcpRequestError(-32603, str(write_result["error"]))
        except AcpRequestError as exc:
            self._record_fs_op(
                "write_text_file", args, status=ToolCallStatus.ERROR, error=exc.message
            )
            raise
        if await self._fs_result_policy_denies("write_text_file", write_result):
            self._record_fs_op(
                "write_text_file",
                args,
                status=ToolCallStatus.BLOCKED,
                error="blocked by result policy",
            )
            raise AcpRequestError(-32603, f"{path}: blocked by result policy")
        self._record_fs_op(
            "write_text_file", args, status=ToolCallStatus.SUCCESS, result=write_result
        )
        return {}

    async def _decide_permission(self, params: JsonObject) -> bool:
        """Decide allow/deny for a permission request — policy then elicitation.

        1. **TOOL_CALL policy** (:attr:`_policy_evaluator`): a hard
           ``POLICY_ACTION_DENY`` denies; ``POLICY_ACTION_ASK`` defers to
           elicitation (and **fails closed** when no handler is wired);
           ``ALLOW`` / unspecified falls through.
        2. **Human-consent elicitation** (:attr:`_elicitation_handler`): routes
           to the user via ``ctx.elicit`` (a web approval card) and returns their
           accept/deny.

        When neither bridge is wired (standalone / unit tests), falls back to
        allow so direct use of the executor isn't blocked. In normal runner
        operation the adapter installs both, so destructive actions are gated.
        """
        tool_name, tool_input = self._extract_tool_call(params)
        handler = getattr(self, "_elicitation_handler", None)
        policy_eval = getattr(self, "_policy_evaluator", None)

        if policy_eval is not None:
            action: str | None
            try:
                verdict = await policy_eval(
                    "PHASE_TOOL_CALL",
                    {"name": tool_name, "arguments": decode_json_object_arguments(tool_input)},
                )
                action = getattr(verdict, "action", None)
            except Exception as exc:  # noqa: BLE001 — fail open to elicitation
                logger.warning(
                    "%s TOOL_CALL policy eval failed for %s: %s", self._label, tool_name, exc
                )
                action = None
            if action == "POLICY_ACTION_DENY":
                logger.info("%s permission denied by policy: tool=%s", self._label, tool_name)
                return False
            if action == "POLICY_ACTION_ASK":
                if handler is None:
                    logger.warning(
                        "%s TOOL_CALL policy ASK with no elicitation handler; denying tool=%s",
                        self._label,
                        tool_name,
                    )
                    return False
                allowed = bool(await handler(tool_name, tool_input))
                logger.info(
                    "%s permission %s by user (policy ASK): tool=%s",
                    self._label,
                    "allowed" if allowed else "denied",
                    tool_name,
                )
                return allowed
            # ALLOW / UNSPECIFIED / unknown → fall through to elicitation.

        if handler is not None:
            allowed = bool(await handler(tool_name, tool_input))
            logger.info(
                "%s permission %s by user: tool=%s",
                self._label,
                "allowed" if allowed else "denied",
                tool_name,
            )
            return allowed

        logger.debug(
            "%s permission allowed (no policy/elicitation wired): tool=%s", self._label, tool_name
        )
        return True

    @staticmethod
    def _permission_outcome(params: JsonObject, *, allow: bool) -> JsonObject:
        """Map an allow/deny decision to an ACP permission ``outcome``."""
        return dict(PermissionGate._permission_outcome(params, allow=allow)["outcome"])

    _image_blocks_from_content = staticmethod(image_blocks)
    _text_from_blocks = staticmethod(text_from_blocks)
    _history_prefix = staticmethod(history_prefix)

    def preserves_empty_initiating_message(self) -> bool:
        """Keep the initiating item identity even when its ACP prompt is empty."""
        return True

    async def close_session(self, session_key: str) -> None:
        """Close a named session (no-op; the ACP session is per-process)."""
