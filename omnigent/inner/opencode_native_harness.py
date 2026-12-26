"""``harness: opencode-native`` wrap for the native OpenCode server."""

from __future__ import annotations

from omnigent.inner.executor import Executor
from omnigent.inner.opencode_native_executor import OpenCodeNativeExecutor
from omnigent.runtime.harnesses._executor_adapter import ExecutorAdapter
from omnigent.runtime.harnesses._scaffold import HarnessApp


def _build_opencode_native_executor() -> Executor:
    """
    Construct the native OpenCode bridge executor.

    :returns: An :class:`OpenCodeNativeExecutor` configured from the
        harness spawn environment.
    """
    return OpenCodeNativeExecutor()


def create_app() -> HarnessApp:
    """
    Build the ``opencode-native`` harness.

    :returns: The :class:`ExecutorAdapter` that drives the executor.
    """
    return ExecutorAdapter(executor_factory=_build_opencode_native_executor)
