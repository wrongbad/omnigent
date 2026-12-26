"""``harness: claude-native`` wrap for the native Claude Code UI."""

from __future__ import annotations

from omnigent.inner.claude_native_executor import ClaudeNativeExecutor
from omnigent.inner.executor import Executor
from omnigent.runtime.harnesses._executor_adapter import ExecutorAdapter
from omnigent.runtime.harnesses._scaffold import HarnessApp


def _build_claude_native_executor() -> Executor:
    """
    Construct the native Claude Code bridge executor.

    :returns: A :class:`ClaudeNativeExecutor` configured from the
        harness spawn environment.
    """
    return ClaudeNativeExecutor()


def create_app() -> HarnessApp:
    """
    Build the ``claude-native`` harness.

    :returns: The :class:`ExecutorAdapter` that drives the executor.
    """
    return ExecutorAdapter(executor_factory=_build_claude_native_executor)
