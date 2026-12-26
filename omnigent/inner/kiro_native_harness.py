"""``harness: kiro-native`` wrap (the native Kiro TUI)."""

from __future__ import annotations

from omnigent.inner.executor import Executor
from omnigent.inner.kiro_native_executor import KiroNativeExecutor
from omnigent.runtime.harnesses._executor_adapter import ExecutorAdapter
from omnigent.runtime.harnesses._scaffold import HarnessApp


def _build_kiro_native_executor() -> Executor:
    """Construct a :class:`KiroNativeExecutor`."""
    return KiroNativeExecutor()


def create_app() -> HarnessApp:
    """Build the kiro-native harness (required entry point)."""
    return ExecutorAdapter(executor_factory=_build_kiro_native_executor)
