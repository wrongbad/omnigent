"""GooseExecutor: run agents through Block's Goose in ACP mode.

Spawns Goose (``goose acp``) as a subprocess and communicates via the Agent
Client Protocol (ACP) — a JSON-RPC 2.0 protocol over newline-delimited JSON on
stdin/stdout. This is the *headless* Goose harness (``harness: goose``), the
chat-first counterpart to the terminal-first ``goose-native`` TUI harness:
output streams into the Omnigent conversation as chat, and Goose's mid-turn tool
approvals surface as web elicitation cards rather than in-terminal prompts.

Protocol flow (verified against Goose 1.38):
  1. ``initialize``   — handshake; learn ``agentCapabilities`` (prompt image
     support, ``mcpCapabilities``).
  2. ``session/new``  — create a session; Goose returns the ``sessionId`` and the
     available approval ``modes`` (auto/approve/smart_approve/chat).
  3. ``session/prompt`` — send a user turn; consume streaming ``session/update``
     notifications (``agent_message_chunk``, ``tool_call``, ``usage_update``) and
     answer any server-initiated ``session/request_permission`` requests, then
     read the final response (``stopReason`` + ``usage``).
  4. Re-use the same ``sessionId`` for subsequent turns (Goose retains context).

Goose runs its own agent loop, tool execution, context window, and compaction
internally. This executor translates the ACP event stream into Omnigent
ExecutorEvents and routes Goose's permission requests through Omnigent's
TOOL_CALL policy + human-consent elicitation (mirroring ``QwenExecutor`` /
``ClaudeSDKExecutor``).

Requirements:
    The ``goose`` CLI (v1.38+) must be installed and on PATH, configured with a
    provider (``goose configure`` → keyring / ``~/.config/goose/config.yaml``).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from pathlib import Path
from typing import Any, TypeAlias

from omnigent.inner import _proc
from omnigent.inner._acp_metadata import _META_INPUT_ITEM_ID
from omnigent.inner._acp_omnigent_mcp import OmnigentAcpMcp
from omnigent.inner.acp_vendor_client import (
    AcpVendorClient,
    ElicitationHandler,
    PolicyEvaluator,
)
from omnigent.inner.agent_env import clean_agent_env, declared_passthrough
from omnigent.inner.datamodel import OSEnvSandboxSpec, OSEnvSpec
from omnigent.inner.executor import (
    ExecutorConfig,
    ExecutorError,
    ExecutorEvent,
    Message,
    TextChunk,
    ToolSpec,
    TurnComplete,
    describe_exception,
)
from omnigent.inner.os_env import OSEnvironment

from .sandbox import (
    HarnessSandboxPreparationError,
    HarnessSandboxValidationError,
    harness_sandbox_preparation,
    validate_harness_sandbox,
)

logger = logging.getLogger(__name__)

# Goose speaks the extensible ACP JSON-RPC schema; consumers narrow fields
# before use.
_AcpJsonObject: TypeAlias = dict[str, Any]  # type: ignore[explicit-any]


_ToolExecutor: TypeAlias = Callable[[str, _AcpJsonObject], Awaitable[_AcpJsonObject]]

# The goose config entries a private GOOSE_PATH_ROOT is seeded with: provider config,
# file-stored secrets, the custom providers ACP loads, tool permissions and hints.
_GOOSE_PRIVATE_STATE = (
    "config.yaml",
    "secrets.yaml",
    "custom_providers",
    "permission.yaml",
    ".goosehints",
)
# The entries above that are directories, so a symlinked one may be followed.
_GOOSE_PRIVATE_STATE_DIRS = ("custom_providers",)
# The entries above that carry credentials: a copy that fails stops the start.
_GOOSE_REQUIRED_STATE = ("secrets.yaml", "custom_providers")


def _goose_source_config_dir() -> Path:
    """The config dir goose reads: ``<GOOSE_PATH_ROOT>/config`` when that is absolute, else
    XDG/HOME."""
    from omnigent.onboarding.goose_auth import goose_config_path  # noqa: FlagLocalImports

    root = os.environ.get("GOOSE_PATH_ROOT", "").strip()
    if os.path.isabs(root):
        return Path(root) / "config"
    return goose_config_path().parent


# ACP protocol constants (JSON-RPC 2.0 method names).
_AGENT_METHOD_INITIALIZE = "initialize"
_AGENT_METHOD_SESSION_NEW = "session/new"
_AGENT_METHOD_SESSION_PROMPT = "session/prompt"
_AGENT_METHOD_SESSION_CANCEL = "session/cancel"

# Notifications sent *from* the agent to the client.
_CLIENT_NOTIFICATION_SESSION_UPDATE = "session/update"

# session/update.update.sessionUpdate values we map.
_UPDATE_AGENT_MESSAGE_CHUNK = "agent_message_chunk"
_UPDATE_TOOL_CALL = "tool_call"
_UPDATE_TOOL_CALL_UPDATE = "tool_call_update"
_UPDATE_USAGE = "usage_update"

# Idle (time-without-progress) timeouts in seconds.
_PROMPT_TIMEOUT_SECONDS = 300.0
_INIT_TIMEOUT_SECONDS = 30.0

# ACP protocol version this executor targets (Goose 1.38 → 1).
_PROTOCOL_VERSION = 1

# Default Goose builtin extensions to load over ACP. ``developer`` provides the
# core coding toolset (shell + text editor); without an extension Goose has no
# tools to act with. Overridable via ``HARNESS_GOOSE_BUILTINS`` (comma-sep).
_DEFAULT_BUILTINS = ("developer",)


class GooseExecutor(AcpVendorClient):
    """Executor that drives Block's Goose via its ACP (``goose acp``) mode.

    Spawns a ``goose acp`` subprocess and manages a session through the ACP
    JSON-RPC 2.0 protocol over newline-delimited stdin/stdout.
    """

    _label = "goose"

    def __init__(
        self,
        cwd: str | None = None,
        os_env: OSEnvSpec | None = None,
        model: str | None = None,
        provider: str | None = None,
        goose_path: str | None = None,
        builtins: Sequence[str] | None = None,
    ) -> None:
        """Initialize the Goose executor.

        :param cwd: Working directory for the goose subprocess. ``None`` inherits
            the caller's cwd.
        :param os_env: Environment / sandbox spec. When its ``sandbox`` is not
            ``"none"``, the whole ``goose`` process tree is wrapped in the
            platform sandbox (bwrap/seatbelt) at spawn — see
            :meth:`_sandbox_launch_path`.
        :param model: Optional ``GOOSE_MODEL`` override (else Goose's configured
            default). Goose has no ``session/new`` model field, so this is set in
            the subprocess env.
        :param provider: Optional ``GOOSE_PROVIDER`` override (else Goose's
            configured default).
        :param goose_path: Absolute path to the goose CLI binary. Defaults to
            ``"goose"`` (PATH lookup).
        :param builtins: Goose builtin extensions to load (``--with-builtin``).
            Defaults to :data:`_DEFAULT_BUILTINS` (``developer``).
        """
        self._cwd = cwd or os.getcwd()
        self._os_env = os_env
        # Whether to advertise ``clientCapabilities.fs`` so Goose delegates file
        # reads/writes back to us (executed through the Omnigent OSEnvironment,
        # which enforces the spec's sandbox read/write roots) instead of using
        # its own raw file tools. Enabled only when an os_env is configured and
        # it isn't a ``fork`` env — a forked env operates on a *copied* tree
        # whose path would diverge from the cwd the goose subprocess runs in.
        self._fs_delegation: bool = os_env is not None and not bool(getattr(os_env, "fork", False))
        # Live OSEnvironment backing fs delegation, created lazily on the first
        # delegated op and torn down in :meth:`close`. ``None`` until then.
        self._os_environment: OSEnvironment | None = None
        # Private XDG dirs used instead of the owner's goose dirs when enabled.
        self._private_home: Path | None = None
        self._private_home_env: dict[str, str] = {}
        self._model = model
        self._provider = provider
        self._goose_path = goose_path or "goose"
        self._builtins = tuple(builtins) if builtins is not None else _DEFAULT_BUILTINS

        self._proc: asyncio.subprocess.Process | None = None
        self._queue: asyncio.Queue[_AcpJsonObject] = asyncio.Queue()
        self._reader_task: asyncio.Task[None] | None = None
        self._stderr_task: asyncio.Task[None] | None = None

        self._write_lock = asyncio.Lock()
        self._rpc_id: int = 0
        self._pending: dict[int, asyncio.Future[_AcpJsonObject]] = {}

        self._session_id: str | None = None
        self._initialized: bool = False
        self._image_supported: bool = False
        self._system_prompt_sent: bool = False

        # Context-window size (tokens) reported by Goose's ``usage_update``;
        # surfaced via :meth:`max_context_tokens` so the UI context meter fills.
        self._context_window: int | None = None

        # Bridges the ExecutorAdapter installs so Goose's mid-turn
        # ``session/request_permission`` routes through Omnigent's TOOL_CALL
        # policy + human-consent elicitation rather than blind auto-approve.
        # ``None`` means "no bridge wired" (standalone use / unit tests), in
        # which case permission falls back to allow. See :meth:`_decide_permission`.
        self._policy_evaluator: PolicyEvaluator | None = None
        self._elicitation_handler: ElicitationHandler | None = None
        # Adapter-injected tool bridge + the Omnigent-tool MCP relay it backs.
        # Exposes Omnigent builtin tools to goose via session/new.mcpServers
        # (the shared serve-mcp relay); goose keeps its own developer tools.
        self._tool_executor: _ToolExecutor | None = None
        self._mcp = OmnigentAcpMcp(label="goose")
        self._omnigent_tools: list[ToolSpec] = []

        # ToolCall records for delegated fs ops; run_turn drains them onto the
        # turn stream so the I/O shows in history.
        self._fs_events: list[ExecutorEvent] = []

    # ------------------------------------------------------------------
    # Low-level ACP transport
    # ------------------------------------------------------------------

    def _reset_process_state(self) -> None:
        """Clear state owned by a goose ACP subprocess."""
        self._session_id = None
        self._system_prompt_sent = False
        self._initialized = False
        self._image_supported = False

    async def _start_process(self) -> None:
        """Start ``goose acp`` as an asyncio subprocess.

        The StreamReader limit is raised to 16 MiB so a large ``session/new``
        response or tool output line can't hit the default 64 KiB per-line cap.
        """
        # This may be a restart after the previous subprocess died.
        self._reset_process_state()
        env = self._build_spawn_env()
        argv: list[str] = ["acp"]
        for builtin in self._builtins:
            argv.extend(["--with-builtin", builtin])
        launch_path = self._sandbox_launch_path(tuple(env.keys()))
        # Goose alone reads GOOSE_PATH_ROOT for its dirs. XDG_* overrides would also move the
        # dirs of the XDG-aware MCP servers and tools goose launches.
        env.update(self._private_home_env)
        _STREAM_LIMIT = 16 * 1024 * 1024
        self._proc = await asyncio.create_subprocess_exec(
            launch_path,
            *argv,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
            cwd=self._cwd,
            limit=_STREAM_LIMIT,
            # Own session/group: the sandbox launcher forks the real agent,
            # and without a group boundary teardown reaches only the wrapper.
            **_proc.spawn_kwargs(),
        )
        self._reader_task = asyncio.create_task(self._read_stdout())
        self._stderr_task = asyncio.create_task(self._read_stderr())

    def _build_spawn_env(self) -> dict[str, str]:
        """The env handed to the goose subprocess.

        Deny-by-default: base + goose's own ``GOOSE_`` family + the spec's
        ``env_passthrough``, then goose's provider/gateway overrides on top so
        the intentionally-set values still win. Previously ``os.environ.copy()``
        handed the goose CLI every host secret (#3445).

        Kept as a named builder so the spawn-env canary can drive the real thing
        rather than a hand-copied prefix list.
        """
        env = clean_agent_env(
            allow_prefixes=("GOOSE_",),
            extra_allowed=declared_passthrough(self._os_env),
        )
        env.update(self._provider_env())
        return env

    def _provider_env(self) -> dict[str, str]:
        """Build ``GOOSE_PROVIDER`` / ``GOOSE_MODEL`` overrides for the subprocess.

        Goose resolves its provider + credential from its own config
        (``goose configure`` → keyring / ``~/.config/goose/config.yaml``); these
        env vars only *override* the provider/model when the spec named one. An
        empty dict leaves Goose's ambient configuration untouched.
        """
        env: dict[str, str] = {}
        if self._provider:
            env["GOOSE_PROVIDER"] = self._provider
        if self._model:
            env["GOOSE_MODEL"] = self._model
        return env

    def _sandbox_launch_path(self, spawn_env_names: Sequence[str]) -> str:
        """Return the path to spawn — sandbox launcher or the bare goose binary.

        Mirrors :meth:`QwenExecutor._sandbox_launch_path`. When
        ``os_env.sandbox`` requests confinement, wraps the goose binary in the
        platform sandbox so the *entire* goose process tree (its builtin shell /
        editor tools) runs confined to the spec's read/write roots. Requested
        sandbox failures prevent startup.
        """
        os_env = self._os_env
        if os_env is None:
            return self._goose_path
        with harness_sandbox_preparation():
            cwd = Path(self._cwd or os.getcwd()).resolve(strict=False)
            validate_harness_sandbox(os_env, "Goose", cwd=cwd)
            sandbox_spec = os_env.sandbox or OSEnvSandboxSpec()
            if sandbox_spec.type == "none":
                return self._goose_path
            from .sandbox import (
                PrivateHarnessSeedError,
                cleanup_private_tmpdir,
                create_exec_launcher,
                create_private_harness_home,
                private_harness_home_enabled,
                resolve_sandbox,
                seed_private_harness_state,
                with_additional_read_roots,
                with_additional_write_roots,
                with_spawn_env_allowlist,
            )

            sandbox = resolve_sandbox(os_env, cwd)
            if not sandbox.active:
                raise OSError("Goose requires an active sandbox for the requested policy")
            # goose must read its own install tree and write its config/state
            # dirs (~/.config/goose, ~/.local/share/goose), or it can't
            # start inside the jail.
            goose_bin = Path(self._goose_path)
            if goose_bin.parent != Path("."):
                sandbox = with_additional_read_roots(sandbox, [goose_bin.resolve().parent])
            if private_harness_home_enabled():
                # A private GOOSE_PATH_ROOT: goose keeps its config, data and state
                # there, the config seeded with copies of the provider and auth files,
                # so the jail cannot rewrite the owner's goose config.
                if self._private_home is None:
                    self._private_home = create_private_harness_home(self)
                    try:
                        seed_private_harness_state(
                            _goose_source_config_dir(),
                            self._private_home / "config",
                            _GOOSE_PRIVATE_STATE,
                            _GOOSE_PRIVATE_STATE_DIRS,
                            required=_GOOSE_REQUIRED_STATE,
                        )
                    except PrivateHarnessSeedError:
                        # Seed again on the next start rather than run on a partial copy.
                        cleanup_private_tmpdir(self._private_home)
                        self._private_home = None
                        raise
                self._private_home_env = {"GOOSE_PATH_ROOT": str(self._private_home)}
                sandbox = with_additional_write_roots(sandbox, [self._private_home])
                spawn_env_names = (*spawn_env_names, *self._private_home_env)
            else:
                sandbox = with_additional_write_roots(
                    sandbox,
                    [
                        Path.home() / ".config" / "goose",
                        Path.home() / ".local" / "share" / "goose",
                    ],
                )
                sandbox = with_additional_read_roots(sandbox, [Path.home() / ".config" / "goose"])
            sandbox = with_spawn_env_allowlist(sandbox, spawn_env_names)
            return create_exec_launcher(self._goose_path, sandbox, cwd=str(cwd))

    # ------------------------------------------------------------------
    # ACP handshake
    # ------------------------------------------------------------------

    async def _ensure_initialized(self) -> None:
        """Perform the ``initialize`` handshake if not already done."""
        if self._initialized:
            return
        resp = await self._rpc(
            _AGENT_METHOD_INITIALIZE,
            {
                "protocolVersion": _PROTOCOL_VERSION,
                "clientInfo": {"name": "omnigent", "version": "1.0"},
                # Advertise fs delegation so Goose routes file reads/writes back
                # to us (executed via the OSEnvironment) when an os_env is
                # configured; both false (no os_env / fork env) leaves Goose on
                # its own builtin tools. Terminal stays unadvertised.
                "clientCapabilities": {
                    "fs": {
                        "readTextFile": self._fs_delegation,
                        "writeTextFile": self._fs_delegation,
                    },
                    "terminal": False,
                },
            },
            timeout=_INIT_TIMEOUT_SECONDS,
        )
        if "error" in resp:
            raise RuntimeError(
                f"goose ACP initialize failed: {resp['error'].get('message', resp['error'])}"
            )
        prompt_caps = (
            (resp.get("result") or {}).get("agentCapabilities", {}).get("promptCapabilities", {})
        )
        self._image_supported = bool(prompt_caps.get("image"))
        self._initialized = True

    async def _ensure_session(self) -> str:
        """Create (or reuse) an ACP session, returning Goose's assigned id.

        Goose assigns its own ``sessionId`` (a date-stamped id like
        ``20260623_1``); we send only ``cwd`` + ``mcpServers`` and use whatever
        the server returns.
        """
        if self._session_id is not None:
            return self._session_id

        mcp_servers = self._mcp.session_new_servers(
            tools=self._omnigent_tools,
            tool_executor=getattr(self, "_tool_executor", None),
            loop=asyncio.get_event_loop(),
        )
        resp = await self._rpc(
            _AGENT_METHOD_SESSION_NEW,
            {"cwd": self._cwd, "mcpServers": mcp_servers},
            timeout=_INIT_TIMEOUT_SECONDS,
        )
        if "error" in resp:
            raise RuntimeError(
                f"goose ACP session/new failed: {resp['error'].get('message', resp['error'])}"
            )
        result = resp.get("result", {})
        server_session_id = result.get("sessionId")
        if not server_session_id:
            raise RuntimeError(
                "goose ACP session/new response missing sessionId: " + json.dumps(resp)[:200]
            )
        self._session_id = server_session_id
        return self._session_id

    # ------------------------------------------------------------------
    # Server-initiated requests (agent → client)
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Filesystem delegation (goose → client, when fs capability advertised)
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_tool_call(params: _AcpJsonObject) -> tuple[str, _AcpJsonObject]:
        """Pull ``(tool_name, tool_input)`` from a ``session/request_permission``.

        Goose's payload carries a ``toolCall`` with a human ``title`` (e.g.
        ``"shell"``), a ``kind`` (e.g. ``"other"``), a ``rawInput`` dict (e.g.
        ``{"command": "rm …"}``), and — on the streamed ``tool_call`` update —
        ``_meta.goose.toolCall.toolName``. We prefer the precise tool name when
        present, else the title, else the kind.
        """
        tool_call = params.get("toolCall") or {}
        meta_goose = (tool_call.get("_meta") or {}).get("goose") or {}
        inner = meta_goose.get("toolCall") or {}
        name = inner.get("toolName") or tool_call.get("title") or tool_call.get("kind") or "tool"
        args = tool_call.get("rawInput")
        if not isinstance(args, dict):
            args = {}
        return str(name), args

    # ------------------------------------------------------------------
    # Prompt building
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Executor interface
    # ------------------------------------------------------------------

    def max_context_tokens(self) -> int | None:
        """Return Goose's reported context-window size, if observed yet.

        Goose streams ``usage_update {used, size}`` where ``size`` is the model's
        context window; surfacing it fills the UI's context meter. ``None`` until
        the first ``usage_update`` of the session arrives.
        """
        return self._context_window

    @staticmethod
    def _usage_from_result(result: _AcpJsonObject) -> dict[str, int] | None:
        """Map Goose's final ``result.usage`` to Omnigent's usage keys.

        Goose reports ``{totalTokens, inputTokens, outputTokens}``; Omnigent's
        ``TurnComplete.usage`` uses ``{input_tokens, output_tokens, total_tokens}``.
        """
        usage = result.get("usage")
        if not isinstance(usage, dict):
            return None
        out: dict[str, int] = {}
        if isinstance(usage.get("inputTokens"), int):
            out["input_tokens"] = usage["inputTokens"]
        if isinstance(usage.get("outputTokens"), int):
            out["output_tokens"] = usage["outputTokens"]
        if isinstance(usage.get("totalTokens"), int):
            out["total_tokens"] = usage["totalTokens"]
        return out or None

    async def interrupt_session(self, session_key: str) -> bool:  # noqa: ARG002
        """Interrupt a running Goose turn, making the web Stop button functional.

        Sends the ACP ``session/cancel`` notification to request a clean stop —
        Goose ends the in-flight ``session/prompt`` with a ``cancelled`` stop
        reason, which the ``run_turn`` loop then surfaces as a partial result.
        ``session/cancel`` is a notification (no ``id``, no reply), so it's sent
        via ``_send`` rather than ``_rpc``. If no session has been established
        yet (still in the initialize/session-new handshake) or the send fails,
        falls back to SIGTERM on the subprocess so the turn always terminates.

        Returns True when any interrupt action was taken (cancel sent or process
        signalled), False when there is no live process to interrupt.
        """
        proc = self._proc
        if proc is None or proc.returncode is not None:
            return False

        session_id = self._session_id
        if session_id is not None:
            # Preferred path: ask Goose to cancel cleanly over ACP. The agent
            # doesn't reply to the notification; it ends the running prompt with
            # a cancelled stop reason, which run_turn observes.
            try:
                await self._send(
                    {
                        "jsonrpc": "2.0",
                        "method": _AGENT_METHOD_SESSION_CANCEL,
                        "params": {"sessionId": session_id},
                    }
                )
                logger.info("goose interrupt: sent session/cancel for session=%s", session_id)
                return True
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "goose interrupt: session/cancel failed for session=%s (%s); "
                    "falling back to SIGTERM",
                    session_id,
                    exc,
                )

        # Fallback: SIGTERM the subprocess (mirrors KimiExecutor).
        return self._interrupt_proc()

    def _interrupt_proc(self) -> bool:
        """Send SIGTERM to the goose subprocess, returning True if signalled.

        Safe to call at any time — no-ops when the process has already exited.
        """
        proc = self._proc
        if proc is None or proc.returncode is not None:
            return False
        try:
            proc.terminate()
        except ProcessLookupError:
            self._reset_process_state()
            return False
        self._reset_process_state()
        return True

    async def run_turn(
        self,
        messages: list[Message],
        tools: list[ToolSpec],
        system_prompt: str,
        config: ExecutorConfig | None = None,  # noqa: ARG002 — unused; required by the interface
    ) -> AsyncIterator[ExecutorEvent]:
        """Run one turn of the Goose agent loop via ACP.

        Sends ``session/prompt`` and yields ``TextChunk`` events as the agent
        streams, answering any ``session/request_permission`` mid-turn, until the
        final response (``stopReason``) arrives — then yields ``TurnComplete``
        with token usage.
        """
        # Captured for the Omnigent MCP relay set up lazily at session/new.
        self._omnigent_tools = tools or []
        try:
            if self._proc is None or self._proc.returncode is not None:
                await self._start_process()
            await self._ensure_initialized()
            session_id = await self._ensure_session()
        except (HarnessSandboxPreparationError, HarnessSandboxValidationError):
            raise
        except Exception as exc:  # noqa: BLE001
            yield ExecutorError(message=describe_exception(exc), retryable=False)
            return

        # A fresh ACP session (first turn of a new/respawned process, or after
        # a reset) holds no prior context. Captured before we flip the latch
        # below so we know whether to replay history into this turn.
        fresh_session = not self._system_prompt_sent

        candidate_id = messages[-1].get("input_item_id") if messages else None
        input_item_id = candidate_id if isinstance(candidate_id, str) else None

        # Build the prompt payload from the most recent user message.
        user_text = ""
        image_blocks: list[_AcpJsonObject] = []
        latest_user_idx: int | None = None
        for idx in range(len(messages) - 1, -1, -1):
            msg = messages[idx]
            role = msg.get("role", "") if isinstance(msg, dict) else ""
            if role == "user":
                latest_user_idx = idx
                content = msg.get("content", "") if isinstance(msg, dict) else ""
                if isinstance(content, str):
                    user_text = content
                elif isinstance(content, list):
                    if self._image_supported:
                        image_blocks = self._image_blocks_from_content(content)
                    user_text = self._text_from_blocks(
                        content, emit_image_marker=not self._image_supported
                    )
                break

        # On a fresh session, replay the prior conversation so a model switch
        # (which respawns the subprocess) or a session reset doesn't drop the
        # thread — Goose otherwise only ever sees this turn's latest message.
        # Skipped when there's nothing before the latest user turn (the genuine
        # first turn of a brand-new conversation). See :meth:`_history_prefix`.
        if fresh_session and latest_user_idx is not None and latest_user_idx > 0:
            history_prefix = self._history_prefix(messages[:latest_user_idx])
            user_text = f"{history_prefix}\n\nuser: {user_text}" if user_text else history_prefix

        # ACP has no system-prompt field, so fold it into the first turn. The
        # latch flips on any fresh session — even with an empty system prompt —
        # so a continuing session never re-replays history or re-folds.
        if fresh_session:
            if system_prompt:
                user_text = f"{system_prompt}\n\n{user_text}" if user_text else system_prompt
            self._system_prompt_sent = True

        prompt_blocks: list[_AcpJsonObject] = []
        if user_text or not image_blocks:
            prompt_blocks.append({"type": "text", "text": user_text})
        prompt_blocks.extend(image_blocks)

        # Drain stale items from a prior turn; answer any leftover server request.
        while not self._queue.empty():
            try:
                stale = self._queue.get_nowait()
            except asyncio.QueueEmpty:
                break
            if isinstance(stale, dict) and stale.get("id") is not None and stale.get("method"):
                await self._respond_to_agent_request(stale)

        # Answering a stale request above can run real fs I/O, so emit its ToolCall
        # audit events into history rather than dropping them.
        while self._fs_events:
            yield self._fs_events.pop(0)

        self._rpc_id += 1
        req_id = self._rpc_id
        loop = asyncio.get_event_loop()
        fut: asyncio.Future[_AcpJsonObject] = loop.create_future()
        self._pending[req_id] = fut

        await self._send(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "method": _AGENT_METHOD_SESSION_PROMPT,
                "params": {
                    "sessionId": session_id,
                    "prompt": prompt_blocks,
                    "_meta": {_META_INPUT_ITEM_ID: input_item_id},
                },
            }
        )

        deadline = loop.time() + _PROMPT_TIMEOUT_SECONDS
        accumulated_text: list[str] = []

        while True:
            remaining = deadline - loop.time()
            if remaining <= 0:
                yield ExecutorError(message="Timeout waiting for goose response", retryable=True)
                return

            # Complete only once the future is resolved AND the queue is drained,
            # so trailing chunks aren't truncated.
            if fut.done() and self._queue.empty():
                try:
                    response = fut.result()
                except Exception as exc:
                    logger.exception("goose process response retrieval failed")
                    self._session_id = None
                    self._system_prompt_sent = False
                    yield ExecutorError(message=f"goose process error: {exc}", retryable=True)
                    return
                if "error" in response:
                    error_msg = response["error"].get("message", "Unknown ACP error")
                    if "Session not found" in error_msg:
                        self._session_id = None
                        self._system_prompt_sent = False
                    yield ExecutorError(message=error_msg, retryable=True)
                    return
                result = response.get("result", {}) if isinstance(response, dict) else {}
                usage = self._usage_from_result(result) if isinstance(result, dict) else None
                yield TurnComplete(response="".join(accumulated_text), usage=usage)
                return

            try:
                notification = await asyncio.wait_for(
                    self._queue.get(), timeout=min(remaining, 2.0)
                )
            except TimeoutError:
                continue

            method = notification.get("method", "")
            params = notification.get("params", {})

            if method == _CLIENT_NOTIFICATION_SESSION_UPDATE:
                update = params.get("update", {})
                update_type = update.get("sessionUpdate", "")

                if update_type == _UPDATE_AGENT_MESSAGE_CHUNK:
                    content = update.get("content", {})
                    text = content.get("text", "") if isinstance(content, dict) else ""
                    if text:
                        accumulated_text.append(text)
                        yield TextChunk(text=text)
                elif update_type == _UPDATE_USAGE:
                    size = update.get("size")
                    if isinstance(size, int) and size > 0:
                        self._context_window = size
                elif update_type == _UPDATE_TOOL_CALL:
                    logger.debug("goose tool_call: %s", update.get("title", "tool_call"))
                elif update_type == _UPDATE_TOOL_CALL_UPDATE:
                    pass

            elif notification.get("id") is not None and notification.get("method"):
                # Server-initiated request (session/request_permission): routes
                # through policy + elicitation. Blocks while the human decides.
                await self._respond_to_agent_request(notification)
                # Surface any fs ToolCall events the handler buffered so the
                # I/O shows in history.
                while self._fs_events:
                    yield self._fs_events.pop(0)

            # Inbound message = progress; reset the idle deadline (after the
            # approval block so a slow approval doesn't time out).
            deadline = loop.time() + _PROMPT_TIMEOUT_SECONDS

    async def close(self) -> None:
        """Terminate the goose subprocess and clean up."""
        with contextlib.suppress(Exception):
            self._mcp.close()
        if self._reader_task:
            self._reader_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._reader_task
            self._reader_task = None
        if self._stderr_task:
            self._stderr_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._stderr_task
            self._stderr_task = None
        # Release the fs-delegation OSEnvironment's helper subprocess, if one
        # was spawned for a delegated file op this session.
        if self._os_environment is not None:
            with contextlib.suppress(Exception):
                self._os_environment.close()
            self._os_environment = None
        if self._proc:
            with contextlib.suppress(Exception):
                self._proc.stdin.close()  # type: ignore[union-attr]
            try:
                # Tree-aware: the handle is the sandbox launcher, not the
                # agent it forked. A bare terminate() orphans the agent.
                _proc.terminate_tree(self._proc)
                await asyncio.wait_for(self._proc.wait(), timeout=5)
            except Exception:  # noqa: BLE001
                with contextlib.suppress(Exception):
                    _proc.kill_tree(self._proc)
            finally:
                self._proc = None
