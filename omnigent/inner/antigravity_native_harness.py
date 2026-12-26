"""``harness: antigravity-native`` wrap for the native Antigravity TUI."""

from __future__ import annotations

from omnigent.inner.antigravity_native_executor import AntigravityNativeExecutor
from omnigent.inner.executor import Executor
from omnigent.runtime.harnesses._executor_adapter import ExecutorAdapter
from omnigent.runtime.harnesses._scaffold import HarnessApp


def _build_antigravity_native_executor() -> Executor:
    """
    Construct the native Antigravity bridge executor.

    :returns: An :class:`AntigravityNativeExecutor` configured from the
        harness spawn environment.
    """
    return AntigravityNativeExecutor()


def create_app() -> HarnessApp:
    """
    Build the ``antigravity-native`` harness.

    :returns: The :class:`ExecutorAdapter` that drives the executor.
    """
    return ExecutorAdapter(executor_factory=_build_antigravity_native_executor)
