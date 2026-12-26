"""``harness: pi-native`` wrap for the native Pi TUI."""

from __future__ import annotations

from omnigent.inner.executor import Executor
from omnigent.inner.pi_native_executor import PiNativeExecutor
from omnigent.runtime.harnesses._executor_adapter import ExecutorAdapter
from omnigent.runtime.harnesses._scaffold import HarnessApp


def _build_pi_native_executor() -> Executor:
    """
    Construct the native Pi bridge executor.

    :returns: A :class:`PiNativeExecutor` configured from the harness
        spawn environment.
    """
    return PiNativeExecutor()


def create_app() -> HarnessApp:
    """
    Build the ``pi-native`` harness.

    :returns: The :class:`ExecutorAdapter` that drives the executor.
    """
    return ExecutorAdapter(executor_factory=_build_pi_native_executor)
