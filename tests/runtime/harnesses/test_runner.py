"""
Tests for the harness runner CLI argument parsing, module
resolution, and parent-death watchdog.

Spawn-and-serve is exercised by ``test_process_manager.py`` since
that requires actually waiting on a process — covering the same
ground here would just duplicate.
"""

from __future__ import annotations

import logging
from collections.abc import Coroutine
from typing import Any

import pytest
from fastapi import FastAPI

from omnigent.runtime.harnesses import _runner
from omnigent.runtime.harnesses._scaffold import HarnessApp
from tests.runtime.harnesses import _test_harness


def test_parse_args_requires_all_args() -> None:
    """Missing any of the four required args is a CLI error.

    Catches a regression where one of the arguments gets a default
    or becomes optional — the runner's contract is that all four
    (harness, module, socket, conversation-id) are AP-allocated
    and must arrive on the command line.
    """
    with pytest.raises(SystemExit):
        # Empty argv → argparse rejects, raising SystemExit(2).
        _runner._parse_args([])


def test_parse_args_returns_all_fields() -> None:
    """All required args round-trip into the namespace."""
    ns = _runner._parse_args(
        [
            "--harness",
            "test",
            "--module",
            "tests.runtime.harnesses._test_harness",
            "--socket",
            "/tmp/example.sock",
            "--conversation-id",
            "conv_abc",
        ]
    )
    assert ns.harness == "test"
    assert ns.module == "tests.runtime.harnesses._test_harness"
    assert ns.socket == "/tmp/example.sock"
    assert ns.conversation_id == "conv_abc"


def test_parse_args_parent_pid_defaults_to_none() -> None:
    """``--parent-pid`` is optional and defaults to ``None``.

    When the parent doesn't pass it (e.g. during manual testing or
    standalone use), the watchdog thread should not start.
    """
    ns = _runner._parse_args(
        [
            "--harness",
            "test",
            "--module",
            "tests.runtime.harnesses._test_harness",
            "--socket",
            "/tmp/example.sock",
            "--conversation-id",
            "conv_abc",
        ]
    )
    assert ns.parent_pid is None


def test_parse_args_parent_pid_parses_integer() -> None:
    """``--parent-pid`` parses as an integer when supplied.

    The watchdog thread needs an integer for ``os.kill(pid, 0)``.
    If argparse stored it as a string, the ``os.kill`` call would
    raise ``TypeError`` silently in the daemon thread.
    """
    ns = _runner._parse_args(
        [
            "--harness",
            "test",
            "--module",
            "tests.runtime.harnesses._test_harness",
            "--socket",
            "/tmp/example.sock",
            "--conversation-id",
            "conv_abc",
            "--parent-pid",
            "12345",
        ]
    )
    assert ns.parent_pid == 12345
    assert isinstance(ns.parent_pid, int)


def test_load_harness_app_import_error_exits(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A non-importable module path is fatal at boot.

    Per §Process management: misconfigurations should surface at
    spawn time as a non-zero exit, not as a connection refused
    on the first request. Verifies SystemExit(2) + a stderr
    message naming the bad module path.
    """
    with pytest.raises(SystemExit) as excinfo:
        _runner._load_harness_app("omnigent.does_not_exist")
    assert excinfo.value.code == 2
    err = capsys.readouterr().err
    # Catch a future regression where the loud-fail message gets
    # silenced or the module path gets dropped from it.
    assert "cannot import harness module" in err
    assert "'omnigent.does_not_exist'" in err


def test_load_harness_app_module_without_create_app_exits(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A module that doesn't export create_app is fatal.

    Verifies the runner's structural check (``getattr(module,
    "create_app", None)``) catches the misnaming case loudly.
    Pointing the runner at a real module without ``create_app``
    (``omnigent.errors``) reproduces the failure mode.
    """
    with pytest.raises(SystemExit) as excinfo:
        _runner._load_harness_app("omnigent.errors")
    assert excinfo.value.code == 2
    err = capsys.readouterr().err
    assert "does not export create_app" in err


def test_load_harness_app_loads_test_fixture() -> None:
    """A real module with create_app loads its harness."""
    app = _runner._load_harness_app("tests.runtime.harnesses._test_harness")
    assert isinstance(app, HarnessApp)


def test_load_harness_app_takes_a_built_adapter(monkeypatch: pytest.MonkeyPatch) -> None:
    """A community harness that still ends in ``.build()`` loads unchanged."""
    adapter = _test_harness.create_app()
    monkeypatch.setattr(_test_harness, "create_app", lambda: adapter.build())
    assert _runner._load_harness_app(_test_harness.__name__) is adapter


def test_load_harness_app_refuses_another_kind_of_app(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A module written for the former HTTP contract fails at boot, by name."""
    monkeypatch.setattr(_test_harness, "create_app", FastAPI)
    with pytest.raises(SystemExit) as excinfo:
        _runner._load_harness_app(_test_harness.__name__)
    assert excinfo.value.code == 2
    assert "must return a HarnessApp, not FastAPI" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("bind", "host"),
    [("127.0.0.1:8765", "127.0.0.1"), ("[::1]:8765", "::1"), ("::1:8765", "::1")],
)
def test_bind_address(bind: str, host: str) -> None:
    assert _runner._bind_address(bind) == (host, 8765)


async def test_serve_requires_endpoint() -> None:
    with pytest.raises(SystemExit, match="exactly one of --socket or --bind"):
        await _runner._serve(
            _test_harness.create_app(),
            name="test",
            conversation_id="conv_x",
            socket_path=None,
            bind=None,
        )


# ---------------------------------------------------------------------------
# Log destination: a harness child's logs must land in a readable file
# ---------------------------------------------------------------------------


def test_configure_logging_writes_to_the_parents_log_file(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When the runner published a log path, harness lines join that file.

    Keeps a harness line next to the spawn that caused it, instead of in a
    separate file an operator has to know to look for.
    """

    from omnigent.process_logging import PROCESS_LOG_FILE_ENV_VAR

    parent_log = tmp_path / "runner.log"
    monkeypatch.setenv(PROCESS_LOG_FILE_ENV_VAR, str(parent_log))
    _reset_omnigent_log_handlers()

    _runner._configure_logging("acp", "conv_abc")
    logging.getLogger("omnigent.inner.acp_executor").warning("acp[Grok] boom")

    assert "acp[Grok] boom" in parent_log.read_text()


def test_configure_logging_falls_back_to_a_per_conversation_file(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With no parent log path, the child still gets its own file."""

    from omnigent.process_logging import PROCESS_LOG_FILE_ENV_VAR

    monkeypatch.delenv(PROCESS_LOG_FILE_ENV_VAR, raising=False)
    monkeypatch.setenv("OMNIGENT_DATA_DIR", str(tmp_path))
    _reset_omnigent_log_handlers()

    _runner._configure_logging("acp", "conv_xyz")
    logging.getLogger("omnigent.inner.acp_executor").warning("acp[Grok] boom")

    written = list((tmp_path / "logs" / "harness").glob("acp-conv_xyz-*.log"))
    assert written, "expected a per-conversation harness log"
    assert "acp[Grok] boom" in written[0].read_text()


def test_configure_logging_survives_an_unwritable_log_dir(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Logging is diagnostics: a bad log dir must not stop a harness serving."""
    from omnigent.process_logging import PROCESS_LOG_FILE_ENV_VAR

    monkeypatch.delenv(PROCESS_LOG_FILE_ENV_VAR, raising=False)
    # A file where the logs/ directory needs to be: mkdir raises underneath.
    blocked = tmp_path / "data"
    blocked.write_text("not a directory")
    monkeypatch.setenv("OMNIGENT_DATA_DIR", str(blocked))
    _reset_omnigent_log_handlers()

    _runner._configure_logging("acp", "conv_bad")  # must not raise


def _reset_omnigent_log_handlers() -> None:
    """Drop handlers a previous test attached, so each case asserts its own file."""

    for name in ("", "omnigent", "uvicorn"):
        logger = logging.getLogger(name)
        for handler in list(logger.handlers):
            logger.removeHandler(handler)
            handler.close()


def test_main_freezes_gc_and_arms_first_turn_freeze_before_serving(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The harness freezes its import graph and arms the first-turn freeze before serving."""
    from omnigent.runtime.harnesses import _scaffold

    calls: list[str] = []
    monkeypatch.setattr(_runner, "_configure_logging", lambda *_a: None)
    monkeypatch.setattr(_runner, "_load_harness_app", lambda *_a: _test_harness.create_app())
    monkeypatch.setattr(_runner.gc, "freeze", lambda: calls.append("freeze"))
    monkeypatch.setattr(_scaffold, "_freeze_gc_after_first_turn", False)

    def run(main: Coroutine[Any, Any, int]) -> int:
        main.close()
        calls.append(f"serve armed={_scaffold._freeze_gc_after_first_turn}")
        return 0

    monkeypatch.setattr(_runner, "_run", run)
    _runner.main(
        [
            "--harness",
            "test",
            "--module",
            "tests.runtime.harnesses._test_harness",
            "--socket",
            "/tmp/example.sock",
            "--conversation-id",
            "conv_abc",
        ]
    )

    assert calls == ["freeze", "serve armed=True"]
