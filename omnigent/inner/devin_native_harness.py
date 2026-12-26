"""``harness: devin-native`` wrap (the native Devin TUI)."""

from __future__ import annotations

from omnigent.inner.devin_native_executor import DevinNativeExecutor
from omnigent.inner.executor import Executor
from omnigent.runtime.harnesses._executor_adapter import ExecutorAdapter
from omnigent.runtime.harnesses._scaffold import HarnessApp


def _build_devin_native_executor() -> Executor:
    """Construct a :class:`DevinNativeExecutor`."""
    return DevinNativeExecutor()


def create_app() -> HarnessApp:
    """Build the devin-native harness (required entry point)."""
    return ExecutorAdapter(executor_factory=_build_devin_native_executor)
