"""An agent that speaks ACP v2 itself: a real process, reached through the relay."""

from __future__ import annotations

import asyncio
import json
import os
import shlex
import sys
import tempfile
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
import pytest

from omnigent.inner import acp_harness
from omnigent.runtime.harnesses.process_manager import HarnessProcessManager
from tests._helpers.acp import harness_client, sse_events
from tests.acp.test_harness_over_acp import EVENTS, message, play, types

AGENT = Path(__file__).parent.parent / "_fixtures" / "acp_v2_agent.py"


def configure(monkeypatch: pytest.MonkeyPatch, cwd: Path, *flags: str, **env: str) -> None:
    """The spawn environment the runner builds for a ``protocol_version: 2`` agent."""
    for name in list(os.environ):
        if name.startswith("HARNESS_ACP_"):
            monkeypatch.delenv(name)
    settings = {
        "COMMAND": shlex.join([sys.executable, str(AGENT), *flags]),
        "NAME": "Stand-in",
        "PROTOCOL_VERSION": "2",
        "CWD": str(cwd),
        **env,
    }
    for name, value in settings.items():
        monkeypatch.setenv(f"HARNESS_ACP_{name}", value)


@asynccontextmanager
async def runner() -> AsyncIterator[httpx.AsyncClient]:
    async with harness_client(acp_harness.create_app()) as (http, _):
        yield http


def text_of(events: list[Any]) -> str:
    return "".join(e["delta"] for e in events if e["type"] == "response.output_text.delta")


async def ask(http: httpx.AsyncClient, text: str, react: Any = None, **extra: Any) -> str:
    events = await play(http, message(text, **extra), react)
    assert events[-1]["type"] == "response.completed", events[-1]
    return text_of(events)


async def test_the_agent_is_driven_as_it_is(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """One process, one session, and only what an outside agent may know."""
    monkeypatch.setenv("SOME_PROVIDER_API_KEY", "secret")
    monkeypatch.setenv("WANTED_KEY", "x")
    configure(monkeypatch, tmp_path, ENV_PASSTHROUGH="WANTED_KEY")
    async with runner() as http:
        first = json.loads(await ask(http, "report"))
        second = json.loads(await ask(http, "report"))
    assert first["pid"] == second["pid"] != os.getpid()
    assert first["cwd"] == str(tmp_path.resolve())
    assert "WANTED_KEY" in first["env"]
    assert not {"SOME_PROVIDER_API_KEY", "HARNESS_ACP_COMMAND"} & set(first["env"])
    assert first["offer"]["protocolVersion"] == 2
    assert "_meta" not in first["offer"] and "_meta" not in first["offer"]["capabilities"]


async def test_instructions_and_history_reach_a_new_session_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    configure(monkeypatch, tmp_path)
    async with runner() as http:
        assert await ask(http, "one", instructions="Be brief.") == "Be brief.\n\none"
        assert await ask(http, "two", instructions="Be brief.") == "two"


async def test_a_steer_reaches_the_working_agent(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    configure(monkeypatch, tmp_path)

    async def steer(event: dict[str, Any]) -> None:
        if event["type"] == "response.output_text.delta" and event["delta"] == "wait":
            sent = await http.post(EVENTS, json=message("more", injection_id="inj_1"))
            assert sent.status_code == 204

    async with runner() as http:
        events = await play(http, message("wait"), steer)
    assert text_of(events) == "wait\n\nmore"
    consumed = [e["injection_id"] for e in events if e["type"] == "injection.consumed"]
    assert consumed == ["inj_1"]


async def test_an_interrupt_cancels_the_agents_work(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    configure(monkeypatch, tmp_path)

    async def stop(event: dict[str, Any]) -> None:
        if event["type"] == "response.output_text.delta":
            assert (await http.post(EVENTS, json={"type": "interrupt"})).status_code == 204

    async with runner() as http:
        assert (await play(http, message("wait"), stop))[-1]["type"] == "response.cancelled"
        assert await ask(http, "again") == "again"


async def test_work_after_the_turn_is_its_own_turn(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """What the agent reports between prompts is kept, in order, and can be read."""
    configure(monkeypatch, tmp_path)
    async with runner() as http:
        await ask(http, "background")
        async with asyncio.timeout(10):
            while True:
                request = http.build_request("POST", EVENTS, json={"type": "agent_turn"})
                response = await http.send(request, stream=True)
                if response.status_code == 200:
                    break
                await asyncio.sleep(0.02)
        events = [event async for event in sse_events(response)]
    assert types(events)[:2] == ["response.created", "response.in_progress"]
    assert text_of(events) == "the build finished"
    assert events[-1]["type"] == "response.completed"


async def test_an_error_ends_the_turn_and_not_the_session(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    configure(monkeypatch, tmp_path)
    async with runner() as http:
        failed = (await play(http, message("fail")))[-1]
        assert failed["type"] == "response.failed"
        assert "out of credit" in failed["response"]["error"]["message"]
        assert await ask(http, "again") == "again"


async def test_a_crashed_agent_is_started_again(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The turn breaks as when a harness dies; the next one brings the conversation back."""
    configure(monkeypatch, tmp_path)
    async with runner() as http:
        with pytest.raises(httpx.RemoteProtocolError):
            await play(http, message("crash"))
        assert "something broke" in caplog.text
        earlier = {"type": "message", "role": "user", "content": "my name is Ada"}
        body = message("hello")
        body["content"].insert(0, earlier)
        answer = await ask(http, "", content=body["content"])
    assert "my name is Ada" in answer and answer.endswith("user: hello")


async def test_models(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    configure(monkeypatch, tmp_path)
    async with runner() as http:
        picked = json.loads(await ask(http, "report", model_override="large"))
        cleared = json.loads(await ask(http, "report"))
    assert (picked["model"], cleared["model"]) == ("large", "small")

    configure(monkeypatch, tmp_path, MODEL="large", MODEL_LIST="large")
    async with runner() as http:
        assert json.loads(await ask(http, "report"))["model"] == "large"
        refused = (await play(http, message("report", model_override="small")))[-1]
    assert refused["type"] == "response.failed"
    assert "not in this agent's configured list" in refused["response"]["error"]["message"]


@pytest.mark.parametrize("flags", [("--v1",), ("--v1", "--echo-version")])
async def test_an_agent_with_only_v1_gets_the_shim(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, flags: tuple[str, ...]
) -> None:
    configure(monkeypatch, tmp_path, *flags)
    async with runner() as http:
        assert "hello" in await ask(http, "hello")


async def test_a_command_that_does_not_start_fails_the_turn(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    configure(monkeypatch, tmp_path, COMMAND="/does/not/exist --acp")
    async with runner() as http:
        failed = (await play(http, message("hello")))[-1]
    assert failed["type"] == "response.failed"
    assert "/does/not/exist" in failed["response"]["error"]["message"]


@pytest.mark.parametrize("claims", [(), ("--claim-extension",)])
async def test_omnigents_tools_are_lent_as_an_mcp_server(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, claims: tuple[str, ...]
) -> None:
    """The runner runs the call, so its policy and its record of the call apply."""
    configure(monkeypatch, tmp_path, *claims)
    tool = {"name": "sys_example", "parameters": {"type": "object", "properties": {}}}

    async def run_tool(event: dict[str, Any]) -> None:
        if event["type"] == "response.output_item.done":
            item = event["item"]
            calls.append((item["type"], item.get("name"), item.get("status")))
            if item.get("status") == "action_required":
                assert json.loads(item["arguments"]) == {"a": 1}
                output = {"call_id": item["call_id"], "output": '{"answer": 42}'}
                await http.post(EVENTS, json={"type": "tool_result", **output})

    calls: list[tuple[str, Any, Any]] = []
    async with runner() as http:
        said = json.loads(await ask(http, "tool", run_tool, tools=[tool]))
    assert said["tools"] == ["sys_example"]
    assert "42" in json.dumps(said["result"])
    # Shown once: the agent's own report of the same call is left out.
    assert calls == [("function_call", "sys_example", "action_required")]


async def test_an_agent_that_does_without_gets_no_tools(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    configure(monkeypatch, tmp_path, OMNIGENT_MCP="0")
    async with runner() as http:
        with pytest.raises(httpx.RemoteProtocolError):  # it finds no server to ask
            await play(http, message("tool", tools=[{"name": "sys_example"}]))


async def test_through_a_real_harness_process(tmp_path: Path) -> None:
    """The process manager needs nothing said about the agent but its environment."""
    env = {
        "HARNESS_ACP_COMMAND": shlex.join([sys.executable, str(AGENT)]),
        "HARNESS_ACP_PROTOCOL_VERSION": "2",
        "HARNESS_ACP_CWD": str(tmp_path),
        "HARNESS_ACP_INJECT_SYSTEM_PROMPT": "0",
    }
    with tempfile.TemporaryDirectory(prefix="omni-", dir="/tmp") as sockets:  # paths are short
        manager = HarnessProcessManager(tmp_parent=Path(sockets))
        await manager.start()
        try:
            http = await manager.get_client("conv_test", "acp", env=env)
            assert await ask(http, "hello", instructions="unwanted") == "hello"
            assert json.loads(await ask(http, "report"))["cwd"] == str(tmp_path.resolve())
        finally:
            await manager.shutdown()


# ── What an outside agent must not get ───────────────────────────────


@pytest.mark.parametrize("claims", [(), ("--claim-extension",)])
@pytest.mark.parametrize(
    ("verdict", "answer", "chosen"),
    [
        ("POLICY_ACTION_ALLOW", "accept", "yes"),
        ("POLICY_ACTION_ALLOW", "decline", "no"),
        ("POLICY_ACTION_DENY", "accept", "no"),
        ("no such action", "accept", "no"),
    ],
)
async def test_policy_and_the_user_judge_its_tool_calls(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    verdict: str,
    answer: str,
    chosen: str,
    claims: tuple[str, ...],
) -> None:
    """Whatever the agent says it is, its request goes through the same gate as over v1."""
    configure(monkeypatch, tmp_path, *claims)
    judged, cards = [], []

    async def judge(event: dict[str, Any]) -> None:
        if event["type"] == "policy_evaluation.requested":
            judged.append((event["phase"], event["data"]))
            ruling = {"evaluation_id": event["evaluation_id"], "action": verdict}
            await http.post(EVENTS, json={"type": "policy_verdict", **ruling})
        elif event["type"] == "response.elicitation_request":
            cards.append(event["params"])
            allow = event["params"]["requestedSchema"]["properties"]["answer"]["enum"][0]
            reply = {"elicitation_id": event["elicitation_id"], "content": {"answer": allow}}
            await http.post(EVENTS, json={"type": "approval", "action": answer, **reply})

    async with runner() as http:
        outcome = json.loads(await ask(http, "delete", judge))
    assert outcome == {"outcome": {"outcome": "selected", "optionId": chosen}}
    [(phase, data)] = judged
    assert phase == "PHASE_TOOL_CALL"
    assert "rm -rf build" in json.dumps(data)
    assert len(cards) == (1 if verdict == "POLICY_ACTION_ALLOW" else 0)


@pytest.mark.parametrize(
    ("verdict", "chosen"),
    [
        ("POLICY_ACTION_UNSPECIFIED", "yes"),
        ("POLICY_ACTION_DENY", "no"),
        ("no such action", "no"),
        (None, "no"),
    ],
)
async def test_bypassed_permissions_do_not_bypass_policy(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, verdict: str | None, chosen: str
) -> None:
    """Without a card to stop it, only a readable verdict lets the call through."""
    configure(monkeypatch, tmp_path, PERMISSION_MODE="bypassPermissions")

    async def judge(event: dict[str, Any]) -> None:
        assert event["type"] != "response.elicitation_request"
        if event["type"] == "policy_evaluation.requested":
            ruling = {"evaluation_id": event["evaluation_id"], "action": verdict}
            answer = await http.post(EVENTS, json={"type": "policy_verdict", **ruling})
            if answer.status_code == 422:  # unreadable: the turn stays where it is
                await http.post(EVENTS, json={"type": "interrupt"})

    async with runner() as http:
        events = await play(http, message("delete"), judge)
    if verdict is None:
        assert events[-1]["type"] == "response.cancelled"
        assert '"yes"' not in text_of(events)
    else:
        assert json.loads(text_of(events))["outcome"]["optionId"] == chosen


async def test_the_extension_is_not_for_the_asking(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """An agent that claims the extension still cannot run Omnigent's tools."""
    configure(monkeypatch, tmp_path, "--claim-extension")
    async with runner() as http:
        events = await play(http, message("reach"))
    assert json.loads(text_of(events))["code"] == -32601
    assert not [e for e in events if e["type"] == "response.output_item.done"]


async def test_a_sandbox_that_cannot_be_had_stops_the_launch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A requested sandbox is never dropped on the way to a v2 agent."""
    unknown = {"type": "caller_process", "cwd": str(tmp_path), "sandbox": {"type": "no_such"}}
    configure(monkeypatch, tmp_path, OS_ENV=json.dumps(unknown))
    async with runner() as http:
        failed = (await play(http, message("report")))[-1]
    assert failed["type"] == "response.failed"


async def test_the_sandbox_launcher_wraps_the_agent(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The relay starts what the v1 path starts: the sandbox launcher, not the agent."""
    from omnigent.inner.acp_executor import AcpExecutor

    configure(monkeypatch, tmp_path)
    offered: list[tuple[str, ...]] = []
    launch = AcpExecutor._sandbox_launch

    def record(executor: AcpExecutor, names: tuple[str, ...]) -> tuple[str, list[str]]:
        offered.append(names)
        return launch(executor, names)

    monkeypatch.setattr(AcpExecutor, "_sandbox_launch", record)
    async with runner() as http:
        await ask(http, "hello")
    assert len(offered) == 1
