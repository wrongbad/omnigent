"""The runner and an agent that speaks ACP v2 itself, with nothing faked between them."""

from __future__ import annotations

import asyncio
import json
import shlex
import sys
import tempfile
import uuid
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI

from omnigent.runner import create_runner_app
from omnigent.runtime.harnesses.process_manager import HarnessProcessManager
from omnigent.spec.types import AgentSpec, ExecutorSpec
from tests.runner.conftest import _runner_client
from tests.runner.helpers import NullServerClient

AGENT = Path(__file__).parent.parent / "_fixtures" / "acp_v2_agent.py"


class PolicyServer(NullServerClient):
    """An Omnigent server whose policy engine always says the same."""

    def __init__(self, verdict: dict[str, Any] | None = None) -> None:
        self.verdict = verdict
        self.asked: list[dict[str, Any]] = []

    async def post(self, url: str, **kwargs: Any) -> Any:
        if url.endswith("/policies/evaluate"):
            self.asked.append(kwargs["json"])
            if self.verdict is None:
                raise httpx.ConnectError("the server is down")
            return httpx.Response(200, json=self.verdict, request=httpx.Request("POST", url))
        return await super().post(url, **kwargs)


@pytest.fixture
async def manager() -> AsyncIterator[HarnessProcessManager]:
    with tempfile.TemporaryDirectory(prefix="omni-", dir="/tmp") as sockets:  # paths are short
        manager = HarnessProcessManager(tmp_parent=Path(sockets))
        await manager.start()
        try:
            yield manager
        finally:
            await manager.shutdown()


class Session:
    """One conversation with the stand-in agent, configured in its agent spec."""

    def __init__(self, manager: HarnessProcessManager, server: Any, **config: Any) -> None:
        self.id = uuid.uuid4().hex
        command = shlex.join([sys.executable, str(AGENT)])
        acp_agent = {"name": "Stand-in", "command": command, "protocol_version": 2}
        acp_agent["inject_system_prompt"] = False
        config = {"harness": "acp:stand-in", "acp_agent": acp_agent, **config}
        spec = AgentSpec(spec_version=1, executor=ExecutorSpec(type="omnigent", config=config))

        async def resolve(_agent_id: str, _session_id: str | None = None) -> AgentSpec:
            return spec

        self.app: FastAPI = create_runner_app(
            process_manager=manager, server_client=server, spec_resolver=resolve
        )

    async def send(self, http: httpx.AsyncClient, text: str) -> None:
        body = {"type": "message", "role": "user", "agent_id": "ag_1", "model": "agent"}
        content = [{"type": "input_text", "text": text}]
        sent = await http.post(f"/v1/sessions/{self.id}/events", json={**body, "content": content})
        assert sent.status_code == 202, sent.text

    async def events(self, *, turns: int = 1) -> AsyncIterator[dict[str, Any]]:
        """What the runner publishes, until that many turns have ended."""
        async with asyncio.timeout(20):
            while self.id not in self.app.state.session_event_queues:
                await asyncio.sleep(0.01)
            queue = self.app.state.session_event_queues[self.id]
            while turns:
                event = await queue.get()
                if isinstance(event, dict):
                    yield event
                    ended = event.get("type") == "session.status" and event["status"] in (
                        "idle",
                        "failed",
                    )
                    turns -= ended


def text_of(events: list[dict[str, Any]]) -> str:
    return "".join(e["delta"] for e in events if e["type"] == "response.output_text.delta")


async def test_the_agent_reports_later_without_being_asked(
    manager: HarnessProcessManager,
) -> None:
    """Work that finishes between messages shows as a turn of its own, once."""
    session = Session(manager, PolicyServer())
    async with _runner_client(session.app) as http:
        await session.send(http, "background")
        events = [event async for event in session.events(turns=2)]
        await session.send(http, "hello")
        after = [event async for event in session.events()]
    statuses = [e["status"] for e in events if e["type"] == "session.status"]
    assert statuses == ["running", "idle", "running", "idle"]
    responses = [e["response"]["id"] for e in events if e["type"] == "response.in_progress"]
    assert len(set(responses)) == 2
    second = events[[e["type"] for e in events].index("response.completed") :]
    assert text_of(second) == "the build finished"
    assert text_of(after) == "hello"


async def test_a_message_joins_work_in_progress(manager: HarnessProcessManager) -> None:
    session = Session(manager, PolicyServer())
    seen = []
    async with _runner_client(session.app) as http:
        await session.send(http, "wait")
        async for event in session.events():
            seen.append(event)
            if event["type"] == "response.output_text.delta" and event["delta"] == "wait":
                await session.send(http, "more")
    assert text_of(seen) == "wait\n\nmore"
    assert len([e for e in seen if e["type"] == "response.in_progress"]) == 1


@pytest.mark.parametrize("mode", ["auto", "bypassPermissions"])
@pytest.mark.parametrize("verdict", [None, {}, {"result": "POLICY_ACTION_DENY"}])
async def test_no_allowance_no_tool_call(
    manager: HarnessProcessManager, verdict: dict[str, Any] | None, mode: str
) -> None:
    """A denial, an answer that says nothing, and no answer at all: the agent is refused."""
    server = PolicyServer(verdict)
    session = Session(manager, server, permission_mode=mode)
    async with _runner_client(session.app) as http:
        await session.send(http, "delete")
        events = [event async for event in session.events()]
    assert json.loads(text_of(events)) == {"outcome": {"outcome": "selected", "optionId": "no"}}
    assert "rm -rf build" in json.dumps(server.asked)
    assert not [e for e in events if e["type"] == "response.elicitation_request"]
