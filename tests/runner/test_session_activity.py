"""Runner handling of agents that take messages at any time and work between turns."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator, Callable
from typing import Any

import httpx
import pytest

from omnigent.runner import create_runner_app
from omnigent.spec.types import AgentSpec
from tests._helpers.polling import poll_until_async
from tests.budgets import budget
from tests.runner.conftest import (
    _FakeProcessManager,
    _interrupt_markers,
    _ordered_user_texts,
    _runner_client,
    _ScriptedHarnessClient,
    _sse,
)
from tests.runner.helpers import NullServerClient

_SESSION = "conv_activity"
_JOB = {"id": "call_job", "type": "shell", "status": "running"}


def _activity(tasks: list[dict[str, str]] | None = None, **fields: bool) -> dict[str, Any]:
    return {"type": "harness.session_activity", "background_tasks": tasks, **fields}


class _LiveHarness(_ScriptedHarnessClient):
    """Streams whatever the test puts on the open turn's queue or the activity queue."""

    def __init__(self) -> None:
        super().__init__([])
        self.turns: list[asyncio.Queue[dict[str, Any] | None]] = []
        self.activity: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        self.forwarded: list[dict[str, Any]] = []

    @contextlib.asynccontextmanager
    async def stream(  # type: ignore[override]
        self, method: str, url: str, *, json: dict[str, Any] | None = None, **_: Any
    ) -> AsyncIterator[httpx.Response]:
        events = self.activity
        if method == "POST":
            events = asyncio.Queue()
            response = {"id": f"resp_{len(self.turns)}"}
            events.put_nowait({"type": "response.created", "response": response})
            self.posted_bodies.append({**(json or {})})
            self.turns.append(events)

        async def frames() -> AsyncIterator[bytes]:
            while (event := await events.get()) is not None:
                yield _sse(event).encode()

        yield httpx.Response(
            200, content=frames(), request=httpx.Request(method, "http://h" + url)
        )

    async def post(self, url: str, *, json: dict[str, Any], timeout: Any = None) -> Any:
        self.forwarded.append(json)
        if json.get("type") == "cancel_task":
            return httpx.Response(204, request=httpx.Request("POST", "http://h" + url))
        return httpx.Response(202, request=httpx.Request("POST", "http://h" + url))

    def emit(self, *events: dict[str, Any]) -> None:
        for event in events:
            self.turns[-1].put_nowait(event)

    def finish_turn(self) -> None:
        response = {"id": f"resp_{len(self.turns) - 1}"}
        self.emit({"type": "response.completed", "response": response})
        self.turns[-1].put_nowait(None)


class _ProcessManager(_FakeProcessManager):
    def __init__(self, client: _LiveHarness) -> None:
        super().__init__(client)
        self.background_work: list[bool] = []

    def set_background_work(self, conversation_id: str, running: bool) -> None:
        del conversation_id
        self.background_work.append(running)


class _Server(NullServerClient):
    def __init__(self) -> None:
        self.background: list[dict[str, Any]] = []

    async def post(self, url: str, **kwargs: Any) -> httpx.Response:
        body = kwargs.get("json") or {}
        if body.get("type") == "external_background_work":
            self.background.append(body["data"])
            return httpx.Response(202, request=httpx.Request("POST", "http://s" + url))
        return await super().post(url, **kwargs)


class _Session:
    def __init__(self, client: httpx.AsyncClient, app: Any) -> None:
        self.client = client
        self.app = app
        self.harness: _LiveHarness
        self.processes: _ProcessManager
        self.server: _Server

    async def send(self, text: str) -> None:
        response = await self.client.post(
            f"/v1/sessions/{_SESSION}/events",
            json={
                "type": "message",
                "role": "user",
                "agent_id": "agent",
                "model": "test-agent",
                "content": [{"type": "input_text", "text": text}],
            },
        )
        assert response.status_code == 202, response.text

    async def until(self, condition: Callable[[], bool]) -> None:
        await poll_until_async(condition, timeout_s=budget(5))

    async def until_idle(self) -> None:
        await self.until(lambda: not self.app.state.active_turns)


@pytest.fixture
async def session() -> AsyncIterator[_Session]:
    async def resolve(agent_id: str, session_id: str | None = None) -> AgentSpec:
        del agent_id, session_id
        return AgentSpec(spec_version=1, name="t")

    harness, server = _LiveHarness(), _Server()
    processes = _ProcessManager(harness)
    app = create_runner_app(
        process_manager=processes,  # type: ignore[arg-type]
        spec_resolver=resolve,
        server_client=server,  # type: ignore[arg-type]
    )
    async with _runner_client(app) as client:
        live = _Session(client, app)
        live.harness, live.processes, live.server = harness, processes, server
        yield live
        harness.activity.put_nowait(None)
        await client.delete(f"/v1/sessions/{_SESSION}")


async def test_agent_started_work_gets_a_turn_with_nothing_to_deliver(session: _Session) -> None:
    """A job outlives its turn, and the agent's follow-up opens the next one itself."""
    await session.send("build it")
    await session.until(lambda: len(session.harness.turns) == 1)
    session.harness.emit(_activity([_JOB]))
    session.harness.finish_turn()
    await session.until_idle()
    await session.until(lambda: bool(session.server.background))
    report = session.server.background[-1]
    assert report["background_tasks"] == [_JOB]
    assert report["background_task_count"] == 1
    assert report["concurrent_prompts"] is True
    assert session.processes.background_work == [True]

    session.harness.activity.put_nowait(_activity([], needs_turn=True))
    await session.until(lambda: len(session.harness.turns) == 2)
    body = session.harness.posted_bodies[1]
    assert body["content"] == []
    assert body["model"] == "test-agent"
    assert session.processes.background_work == [True, False]
    session.harness.finish_turn()
    await session.until_idle()
    assert len(session.harness.turns) == 2


async def test_message_sent_before_the_agent_is_ready_is_forwarded_once_it_is(
    session: _Session,
) -> None:
    """Nothing says the first turn takes concurrent messages until the agent reports."""
    await session.send("first")
    await session.send("second")
    await session.until(lambda: len(session.harness.turns) == 1)
    assert session.harness.forwarded == []
    session.harness.emit(_activity([]), _activity([_JOB]))
    await session.until(lambda: bool(session.harness.forwarded))
    [forwarded] = session.harness.forwarded
    assert _ordered_user_texts(forwarded) == ["second"]
    session.harness.emit({"type": "injection.consumed", "injection_id": forwarded["injection_id"]})
    session.harness.finish_turn()
    await session.until_idle()
    assert len(session.harness.turns) == 1


async def test_stop_leaves_a_running_background_call_unanswered(session: _Session) -> None:
    """Only calls that the stop ended are recorded as cancelled."""
    await session.send("build it")
    await session.until(lambda: len(session.harness.turns) == 1)
    for call_id in (_JOB["id"], "call_stopped"):
        item = {"type": "function_call", "call_id": call_id, "name": "shell", "arguments": "{}"}
        session.harness.emit(
            {"type": "response.output_item.done", "item": {**item, "status": "completed"}}
        )
    session.harness.emit(_activity([_JOB]))
    await session.until(lambda: bool(session.server.background))
    await session.client.post(f"/v1/sessions/{_SESSION}/events", json={"type": "interrupt"})
    session.harness.finish_turn()
    await session.until_idle()

    await session.send("next")
    await session.until(lambda: len(session.harness.turns) == 2)
    history = session.harness.posted_bodies[1]["content"]
    assert _interrupt_markers(history)
    answered = [item["call_id"] for item in history if item["type"] == "function_call_output"]
    assert answered == ["call_stopped"]
    session.harness.finish_turn()
    await session.until_idle()


async def test_cancel_task_forwards_without_starting_or_interrupting_turn(
    session: _Session,
) -> None:
    event = {"type": "cancel_task", "handle": "job"}
    response = await session.client.post(f"/v1/sessions/{_SESSION}/events", json=event)
    assert response.status_code == 204
    assert session.harness.forwarded == [event]
    assert not session.harness.turns
