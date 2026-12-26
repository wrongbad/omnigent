"""
Generic ``python -m`` entrypoint for harness subprocesses.

Invoked by :class:`omnigent.runtime.harnesses.process_manager.HarnessProcessManager`
with four required arguments (plus one optional):

- ``--harness <name>``: human-readable harness name, e.g.
  ``"claude-sdk"``. Reported to the client as the agent's name;
  not used for module resolution.
- ``--module <python_path>``: importable module that exports
  ``create_app() -> HarnessApp``. The parent looks this up from
  :data:`omnigent.runtime.harnesses._HARNESS_MODULES` before
  spawning, so the registry stays the single source of truth in
  the parent process (necessary because subprocesses don't
  inherit registry mutations from their parent's runtime).
- ``--socket <path>``: absolute Unix socket path the process binds.
  The runner's per-conversation ACP client connects to the same path.
- ``--conversation-id <id>``: the conversation this process serves.
  It is the id of the process's one ACP session. Omnigent
  allocates the id; the runner does NOT parse it from the socket path
  (the socket layout is a process-manager implementation detail, not a
  stable contract).
- ``--parent-pid <pid>`` (optional): PID of the spawning process.
  When supplied, a daemon thread checks that this process is still
  parented by that PID and polls ``os.kill(pid, 0)`` every second.
  It sends ``SIGTERM`` to this process when the parent disappears
  or the OS reparents the runner.

The process speaks ACP v2 on every connection it accepts (one JSON-RPC
message per line), see ``designs/ACP_V2.md``.

The runner is intentionally minimal — configure logging, import,
factory call, serve. All harness-specific
behavior lives in the per-harness ``create_app()`` factory.

Logging is configured here rather than per harness so every harness
child's logs land in a file an operator can read (see
:func:`_configure_logging`); a child with no handler falls back to
``logging.lastResort``, which drops everything below WARNING.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import gc
import importlib
import os
import signal
import sys
import threading
import time
from collections.abc import Coroutine
from typing import TYPE_CHECKING, Any

from omnigent._platform import IS_WINDOWS
from omnigent.inner import _proc
from omnigent.process_logging import env_truthy
from omnigent.runner._zygote import ZYGOTE_HARNESS_FORKED_ENV_VAR

if TYPE_CHECKING:
    from omnigent.runtime.harnesses._scaffold import HarnessApp

# How long the harness may take to close its connections once it has shut down.
_GRACEFUL_SHUTDOWN_TIMEOUT_S = float(os.environ.get("OMNIGENT_HARNESS_SHUTDOWN_TIMEOUT_S", "5"))

# Interval between parent-PID liveness probes in the watchdog
# thread. 1 s is responsive enough (parent crash → runner exit
# within ~1 s) without measurably loading the kernel's
# ``kill(pid, 0)`` path.
_PARENT_POLL_INTERVAL_S = 1.0

# Safety net for shutdown paths that hang (for example, a wedged
# shutdown hook). Once
# the runner receives SIGTERM/SIGINT or decides it should exit because
# its parent disappeared, it hard-exits if the process is still alive
# after this deadline.
_HARD_EXIT_TIMEOUT_S = float(
    os.environ.get(
        "OMNIGENT_HARNESS_HARD_EXIT_TIMEOUT_S",
        str(_GRACEFUL_SHUTDOWN_TIMEOUT_S + 2.0),
    )
)

_HARD_EXIT_LOCK = threading.Lock()
_HARD_EXIT_ARMED = False


def _set_pdeathsig() -> None:
    """Ask the kernel to auto-kill this process when the parent dies.

    Linux-only. Uses ``prctl(PR_SET_PDEATHSIG, SIGKILL)`` so the
    signal is delivered even if the process is stuck in a blocking
    syscall or has a wedged SIGTERM handler. Complements the
    polling watchdog thread: ``prctl`` is instant and zero-cost
    but Linux-only; the watchdog covers macOS and other platforms.
    No-op on non-Linux or if ``prctl`` is unavailable.

    :returns: None.
    """
    if sys.platform != "linux":
        return
    try:
        import ctypes

        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        PR_SET_PDEATHSIG = 1
        libc.prctl(PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0)
    except (OSError, AttributeError):
        pass


def _load_harness_app(module_path: str) -> HarnessApp:
    """
    Import the harness module and instantiate its harness.

    :param module_path: Fully-qualified Python module to import,
        e.g. ``"omnigent.inner.claude_sdk_harness"``. Must
        export ``create_app() -> HarnessApp``.
    :returns: The harness, ready to serve.
    :raises SystemExit: If the module fails to import or doesn't
        export such a ``create_app``. These are operator-fixable
        misconfigurations; fail loud with a non-zero exit so the
        parent process surfaces the error immediately rather than
        waiting for a connection failure.
    """
    try:
        module = importlib.import_module(module_path)
    except ImportError as exc:
        # Fail loud at boot rather than as a connection refused
        # on the first request.
        print(
            f"runner: cannot import harness module {module_path!r}: {exc}",
            file=sys.stderr,
        )
        raise SystemExit(2) from None

    create_app = getattr(module, "create_app", None)
    if create_app is None:
        print(
            f"runner: harness module {module_path!r} does not export create_app() -> HarnessApp",
            file=sys.stderr,
        )
        raise SystemExit(2)

    app = create_app()
    if not hasattr(app, "acp_agent"):
        print(
            f"runner: create_app() of harness module {module_path!r} must return a "
            f"HarnessApp, not {type(app).__name__}",
            file=sys.stderr,
        )
        raise SystemExit(2)
    harness: HarnessApp = app
    return harness


def _arm_hard_exit(reason: str, sig: int = signal.SIGTERM) -> None:
    """
    Start an idempotent hard-exit timer for wedged shutdown.

    A wedged harness ``on_shutdown`` hook or inner executor close could
    keep a SIGTERM'ed runner alive forever. This timer is the final
    backstop for the orphaned-runner failure mode: after the normal graceful path has had a
    short chance to finish, force the process down.

    :param reason: Human-readable reason for diagnostics.
    :param sig: Signal that initiated shutdown; used for conventional
        shell-style exit status.
    """
    global _HARD_EXIT_ARMED
    with _HARD_EXIT_LOCK:
        if _HARD_EXIT_ARMED:
            return
        _HARD_EXIT_ARMED = True

    def _hard_exit() -> None:
        time.sleep(_HARD_EXIT_TIMEOUT_S)
        print(
            f"harness runner did not exit after {reason}; forcing exit",
            file=sys.stderr,
            flush=True,
        )
        os._exit(128 + int(sig))

    threading.Thread(target=_hard_exit, name="harness-hard-exit", daemon=True).start()


def _request_shutdown_with_hard_exit(reason: str) -> None:
    """
    Ask this process to shut down, then force-exit if cleanup wedges.

    ``SIGTERM`` runs the normal graceful shutdown path.
    The timer is deliberately process-local and uses ``os._exit`` as
    a last resort because the failure mode is exactly a
    runner that remains alive after graceful shutdown stalls.

    :param reason: Human-readable reason for diagnostics.
    """
    _arm_hard_exit(reason, signal.SIGTERM)
    os.kill(os.getpid(), signal.SIGTERM)


def _start_parent_watchdog(parent_pid: int) -> threading.Thread:
    """
    Spawn a daemon thread that requests shutdown when *parent_pid* exits.

    Every :data:`_PARENT_POLL_INTERVAL_S` seconds, the thread first
    checks ``os.getppid()`` so OS reparenting is detected even if the
    original PID is still present as a zombie or has been reused. It
    also probes ``os.kill(parent_pid, 0)`` for platforms/situations
    where reparenting is not yet visible. On parent loss, it sends
    this process ``SIGTERM`` to trigger the graceful-shutdown
    path and arms a hard-exit timer in case cleanup wedges.

    :param parent_pid: OS process id of the spawning parent,
        e.g. ``12345``.
    :returns: The started daemon thread (returned so tests can
        join it).
    """

    # A zygote-forked harness has the zygote — not its runner (``parent_pid``)
    # — as OS parent, so ``os.getppid()`` never equals ``parent_pid`` and the
    # reparent check would fire instantly. Rely solely on the explicit pid probe
    # in that case, exactly as Windows already does.
    trust_getppid = not IS_WINDOWS and not env_truthy(
        os.environ.get(ZYGOTE_HARNESS_FORKED_ENV_VAR)
    )

    def _watch() -> None:
        while True:
            time.sleep(_PARENT_POLL_INTERVAL_S)
            # On POSIX a changed getppid (reparented to init) is a PID-reuse-
            # proof death signal. On Windows there is no reparenting and
            # os.getppid() is unreliable (the venv launcher breaks the parent
            # link), so it would falsely report the parent gone the instant
            # the watchdog starts; rely solely on the explicit liveness probe.
            if trust_getppid and os.getppid() != parent_pid:
                _request_shutdown_with_hard_exit("parent process exit")
                return
            # Secondary probe for the window before POSIX reparenting is
            # visible. POSIX uses ``os.kill(parent_pid, 0)``: race-free and a
            # not-yet-reaped parent still counts as alive (matches
            # ``_pid_alive``). The psutil probe can transiently raise
            # ``NoSuchProcess`` for a live process and spuriously trip this
            # shutdown — a hard exit that skips graceful terminal teardown and
            # leaks the runner's detached tmux servers. Windows can't use
            # signal 0 (maps to TerminateProcess and would kill the parent), so
            # it keeps ``process_alive`` there.
            if IS_WINDOWS:
                parent_gone = not _proc.process_alive(parent_pid)
            else:
                try:
                    os.kill(parent_pid, 0)
                    parent_gone = False
                except ProcessLookupError:
                    parent_gone = True
                except PermissionError:
                    parent_gone = False
            if parent_gone:
                _request_shutdown_with_hard_exit("parent process exit")
                return

    t = threading.Thread(target=_watch, name="harness-parent-watchdog", daemon=True)
    t.start()
    return t


def _bind_address(bind: str) -> tuple[str, int]:
    """The host and port of a ``--bind`` value; an IPv6 host may be in brackets."""
    host, _, port = bind.rpartition(":")
    return host.strip("[]"), int(port)


async def _serve(
    app: HarnessApp,
    *,
    name: str,
    conversation_id: str,
    socket_path: str | None,
    bind: str | None,
) -> int:
    """Serve *app* over ACP v2 until a signal asks this process to stop.

    :returns: The signal that did.
    """
    agent = app.acp_agent(
        conversation_id,
        name=name,
        # S1 (security): the per-spawn token the parent (process_manager) presents in
        # ``initialize``, delivered via the private spawn env. Set only on Windows, where
        # the IPC is a loopback-TCP listener; POSIX has a uid-isolated UDS.
        auth_token=os.environ.get("OMNIGENT_HARNESS_AUTH_TOKEN"),
    )
    stopped: asyncio.Future[int] = asyncio.get_running_loop().create_future()

    def stop(sig: int) -> None:
        _arm_hard_exit(f"signal {sig}", sig)
        if not stopped.done():
            stopped.set_result(sig)

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, stop, sig)
        except NotImplementedError:  # Windows
            signal.signal(sig, lambda received, _: loop.call_soon_threadsafe(stop, received))

    connections: set[asyncio.Task[None]] = set()

    async def accept(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        task = asyncio.current_task()
        assert task is not None
        connections.add(task)
        try:
            await agent.serve(reader, writer)
        finally:
            connections.discard(task)

    if socket_path:
        server = await asyncio.start_unix_server(accept, path=socket_path)
    elif bind:
        server = await asyncio.start_server(accept, *_bind_address(bind))
    else:
        sys.exit("runner: exactly one of --socket or --bind is required")
    received = await stopped
    server.close()
    await app.shutdown()
    for connection in list(connections):
        connection.cancel()
    with contextlib.suppress(TimeoutError):
        async with asyncio.timeout(_GRACEFUL_SHUTDOWN_TIMEOUT_S):
            await asyncio.gather(*connections, return_exceptions=True)
    return received


def _run(main: Coroutine[Any, Any, int]) -> int:
    """Run *main* on uvloop where it is installed."""
    loop_factory = None
    with contextlib.suppress(ImportError):
        import uvloop

        loop_factory = uvloop.new_event_loop
    with asyncio.Runner(loop_factory=loop_factory) as runner:
        return runner.run(main)


def _parse_args(argv: list[str]) -> argparse.Namespace:
    """
    Parse the runner's required CLI arguments.

    :param argv: Argument list (without the program name),
        e.g. ``["--harness", "claude-sdk", "--module",
        "omnigent.inner.claude_sdk_harness", "--socket",
        "/tmp/omnigent/<id>/conv-abc.sock", "--conversation-id",
        "conv_abc123", "--parent-pid", "12345"]``.
    :returns: Parsed namespace with ``harness``, ``module``,
        ``socket``, ``conversation_id``, and ``parent_pid``
        attributes.
    """
    parser = argparse.ArgumentParser(
        prog="python -m omnigent.runtime.harnesses._runner",
        description=(
            "Per-conversation harness subprocess entrypoint. "
            "Imports the given module, calls create_app(), "
            "and serves it over a Unix socket."
        ),
    )
    parser.add_argument(
        "--harness",
        required=True,
        help="Human-readable harness name (e.g. 'claude-sdk').",
    )
    parser.add_argument(
        "--module",
        required=True,
        help="Fully-qualified Python module exporting create_app().",
    )
    parser.add_argument(
        "--socket",
        default=None,
        help="Absolute Unix socket path to bind (POSIX). Mutually exclusive with --bind.",
    )
    parser.add_argument(
        "--bind",
        default=None,
        help=(
            "TCP loopback endpoint 'host:port' to bind (Windows, which has no "
            "usable filesystem UDS). Mutually exclusive with --socket."
        ),
    )
    parser.add_argument(
        "--conversation-id",
        required=True,
        help="AP-allocated conversation id (e.g. 'conv_abc123').",
    )
    parser.add_argument(
        "--parent-pid",
        type=int,
        default=None,
        help=(
            "PID of the spawning parent process. When set, a "
            "daemon thread monitors liveness and self-SIGTERMs "
            "on parent exit."
        ),
    )
    return parser.parse_args(argv)


def _configure_logging(harness: str, conversation_id: str) -> None:
    """Point this harness child's logs at a file an operator can read.

    Writes to ``OMNIGENT_PROCESS_LOG_FILE`` when the parent published one (the
    runner's own log, so harness lines interleave with the spawn that caused
    them), else a per-conversation file under ``logs/harness/``.

    Best-effort: logging is diagnostics, so a read-only log dir must not stop a
    harness from serving turns.
    """
    try:
        from omnigent.process_logging import (
            PROCESS_LOG_FILE_ENV_VAR,
            configure_process_logging,
            create_process_log_path,
        )

        # configure_process_logging picks up PROCESS_LOG_FILE itself; only when
        # the parent published none do we allocate a per-conversation file.
        log_path = None
        if not os.environ.get(PROCESS_LOG_FILE_ENV_VAR):
            log_path = create_process_log_path("harness", prefix=f"{harness}-{conversation_id}-")
        configure_process_logging(
            "harness",
            log_path=log_path,
            logger_names=("omnigent",),
        )
    except Exception as exc:
        # Never fatal, but never silent either: without this line a failure here
        # looks exactly like the bug it fixes (no harness logs anywhere).
        print(f"runner: could not configure harness logging: {exc!r}", file=sys.stderr)


def main(argv: list[str] | None = None) -> None:
    """
    Runner entrypoint.

    :param argv: Override for ``sys.argv[1:]``; defaults to
        the live process arguments. Tests pass an explicit list.
    """
    args = _parse_args(argv if argv is not None else sys.argv[1:])
    from omnigent.telemetry.request_headers import set_client_component

    set_client_component("harness", args.harness)

    # Attach a log handler before anything harness-specific runs. Without this
    # the child has no handler at all, so logging falls back to lastResort:
    # WARNING+ goes to the inherited stderr and every logger.debug/info/
    # exception below WARNING is dropped. An agent CLI's own stderr (drained at
    # debug) and an executor traceback then reach no file an operator can read.
    _configure_logging(args.harness, args.conversation_id)

    # Initialize OTel tracing in the harness subprocess so ExecutorAdapter
    # can emit spans for agent turns, tool calls, and LLM interactions.
    # No-op when OTEL_EXPORTER_OTLP_ENDPOINT is unset.
    try:
        from omnigent.runtime import telemetry

        telemetry.init("omni-harness")
    except Exception:
        pass  # tracing init failed; continue without tracing

    app = _load_harness_app(args.module)
    if args.parent_pid is not None:
        # Skip PR_SET_PDEATHSIG for a zygote-forked harness: it binds death to
        # the OS parent (the zygote), not the runner, so it would fire only when
        # the zygote dies. The watchdog's explicit runner-pid probe is the
        # correct death signal there.
        if not env_truthy(os.environ.get(ZYGOTE_HARNESS_FORKED_ENV_VAR)):
            _set_pdeathsig()
        _start_parent_watchdog(args.parent_pid)
    # Move the now-static import graph out of GC's tracked set, so a full
    # collection mid-session no longer walks it (a ~50 ms pause on a warm turn).
    # The executor's lazily imported SDK is frozen after the first turn.
    gc.freeze()
    from omnigent.runtime.harnesses._scaffold import arm_gc_freeze_after_first_turn

    arm_gc_freeze_after_first_turn()
    _run(
        _serve(
            app,
            name=args.harness,
            conversation_id=args.conversation_id,
            socket_path=args.socket,
            bind=args.bind,
        )
    )


if __name__ == "__main__":
    main()
