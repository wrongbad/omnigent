"""``harness: codex-native`` wrap for the native Codex TUI."""

from __future__ import annotations

from omnigent.inner.codex_native_executor import CodexNativeExecutor
from omnigent.inner.executor import Executor
from omnigent.runtime.harnesses._executor_adapter import ExecutorAdapter
from omnigent.runtime.harnesses._scaffold import HarnessApp


def _build_codex_native_executor() -> Executor:
    """
    Construct the native Codex bridge executor.

    :returns: A :class:`CodexNativeExecutor` configured from the
        harness spawn environment.
    """
    return CodexNativeExecutor()


def create_app() -> HarnessApp:
    """
    Build the ``codex-native`` harness.

    :returns: The :class:`ExecutorAdapter` that drives the executor.
    """
    return ExecutorAdapter(executor_factory=_build_codex_native_executor)
