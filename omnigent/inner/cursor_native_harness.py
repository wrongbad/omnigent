"""``harness: cursor-native`` wrap (the native Cursor TUI).

Thin module exposing :func:`create_app` — the entry point the shared
:mod:`omnigent.runtime.harnesses._runner` invokes after the parent process
resolves ``"cursor-native"`` to this module via
:data:`omnigent.runtime.harnesses._HARNESS_MODULES`.

Wraps a :class:`omnigent.inner.cursor_native_executor.CursorNativeExecutor`,
which injects web-UI messages into the running ``cursor-agent`` TUI (launched by
``omnigent cursor`` in the session terminal) via tmux. The bridge dir is read
from :data:`~omnigent.harnesses.cursor_native.bridge.BRIDGE_DIR_ENV_VAR` in the spawn env.

Tool policies: Omnigent's PreToolUse/PostToolUse policy gates (which claude- and
codex-native enforce via hooks) do NOT apply to cursor-native — ``cursor-agent``
runs its tools inside its own TUI and gates them with its own in-terminal
approval prompts (and ``--force``/``--yolo``/sandbox config), which omnigent does
not intercept. Treat the cursor TUI's own approval as the sole tool gate; do not
assume Omnigent connector/tool deny-policies constrain a cursor-native session.
"""

from __future__ import annotations

from omnigent.inner.cursor_native_executor import CursorNativeExecutor
from omnigent.inner.executor import Executor
from omnigent.runtime.harnesses._executor_adapter import ExecutorAdapter
from omnigent.runtime.harnesses._scaffold import HarnessApp


def _build_cursor_native_executor() -> Executor:
    """Construct a :class:`CursorNativeExecutor` (reads the bridge dir from env)."""
    return CursorNativeExecutor()


def create_app() -> HarnessApp:
    """Build the cursor-native harness (required entry point)."""
    return ExecutorAdapter(executor_factory=_build_cursor_native_executor)
