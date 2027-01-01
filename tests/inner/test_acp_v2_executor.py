"""The ACP v2 executor: turns follow the agent's own running and idle reports."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from omnigent.inner import acp_v2_executor
from omnigent.inner.acp_executor import AcpAgentConfig
from omnigent.inner.acp_v2_executor import AcpV2Executor
from omnigent.inner.executor import (
    CONVERSATION_ID_EXTRA_KEY,
    ExecutorConfig,
    ExecutorError,
    ModelOptionsReported,
    SessionActivity,
    TextChunk,
    ToolCallComplete,
    ToolCallRequest,
    ToolCallStatus,
    TurnCancelled,
    TurnComplete,
)

SESSION = "sess_1"


class ScriptedAgent:
    """Stands in for the agent process: records what it is sent, speaks when told to."""

    def __init__(self, **capabilities: object) -> None:
        self.initialize_result: dict[str, Any] = {
            "protocolVersion": 2,
            "capabilities": {"session": capabilities},
        }
        self.session_result: dict[str, Any] = {}
        self.sent: list[dict[str, Any]] = []
        self.executor = AcpV2Executor(AcpAgentConfig(command="agent", protocol_version=2))
        self.executor._start_process = self._start  # type: ignore[method-assign]
        self.executor._send = self._receive  # type: ignore[method-assign]

    async def _start(self) -> None:
        self.executor._proc = SimpleNamespace(returncode=None)  # type: ignore[assignment]
        self.executor._pump_task = asyncio.create_task(self.executor._pump())

    async def _receive(self, message: dict[str, Any]) -> None:
        self.sent.append(message)
        if message.get("method") == "initialize":
            self.reply(message, self.initialize_result)
        elif message.get("method") == "session/new":
            self.reply(message, {"sessionId": SESSION, **self.session_result})

    def reply(self, request: dict[str, Any], result: dict[str, Any]) -> None:
        self.executor._pending.pop(request["id"]).set_result({"result": result})

    def reject(self, request: dict[str, Any], code: int) -> None:
        error = {"code": code, "message": "no"}
        self.executor._pending.pop(request["id"]).set_result({"error": error})

    def update(self, variant: str, /, *, session: str = SESSION, **fields: object) -> None:
        params = {"sessionId": session, "update": {"sessionUpdate": variant, **fields}}
        self.executor._queue.put_nowait({"method": "session/update", "params": params})

    def state(self, state: str, **fields: object) -> None:
        self.update("state_update", state=state, **fields)

    def say(self, text: str, message_id: str = "a1") -> None:
        content = {"type": "text", "text": text}
        self.update("agent_message_chunk", messageId=message_id, content=content)

    def insert(self, request: dict[str, Any], message_id: str) -> None:
        self.update("user_message", messageId=message_id)
        self.reply(request, {"messageId": message_id})

    async def prompt(self, number: int = 1) -> dict[str, Any]:
        """Wait for the *number*-th prompt."""
        return await self.request("session/prompt", number)

    async def request(self, method: str, number: int = 1) -> dict[str, Any]:
        def found() -> list[dict[str, Any]]:
            return [message for message in self.sent if message.get("method") == method]

        await until(lambda: len(found()) >= number)
        return found()[number - 1]


async def until(condition: Callable[[], bool]) -> None:
    async with asyncio.timeout(2):
        while not condition():
            await asyncio.sleep(0)


class Turn:
    """A running turn and the events it has yielded."""

    def __init__(self, agent: ScriptedAgent, text: str | None = "hi") -> None:
        self.events: list[Any] = []
        content = {"role": "user", "content": text, "input_item_id": f"item_{text}"}
        messages: list[Any] = [] if text is None else [content]
        self.task = asyncio.create_task(self._run(agent, messages))

    async def _run(self, agent: ScriptedAgent, messages: list[Any]) -> None:
        async for event in agent.executor.run_turn(messages, [], ""):
            self.events.append(event)

    async def finish(self) -> list[Any]:
        async with asyncio.timeout(2):
            await self.task
        return self.events

    @property
    def text(self) -> str:
        return "".join(event.text for event in self.events if isinstance(event, TextChunk))


@pytest.fixture
async def agent() -> AsyncIterator[ScriptedAgent]:
    scripted = ScriptedAgent()
    yield scripted
    await scripted.executor._stop_pump()


async def completed_turn(agent: ScriptedAgent, **idle: object) -> None:
    """Run one plain turn, so the session exists and the agent is idle."""
    turn = Turn(agent)
    agent.insert(await agent.prompt(), "m1")
    agent.state("running")
    agent.state("idle", stopReason="end_turn", **idle)
    await turn.finish()


async def test_turn_lasts_until_idle_not_until_the_prompt_is_answered(
    agent: ScriptedAgent,
) -> None:
    turn = Turn(agent)
    prompt = await agent.prompt()
    assert prompt["params"]["idempotencyKey"] == "item_hi"
    agent.insert(prompt, "m1")
    agent.state("running")
    agent.say("one")
    await until(lambda: turn.text == "one")
    assert not turn.task.done()
    agent.update("agent_message", messageId="a1", content=[{"type": "text", "text": "one more"}])
    agent.say("two", "a2")
    agent.update(
        "agent_message_chunk",
        session="child",
        messageId="c1",
        content={"type": "text", "text": "child"},
    )
    agent.state("idle", stopReason="end_turn")
    events = await turn.finish()
    assert turn.text == "one more\n\ntwo"
    assert isinstance(events[-1], TurnComplete)


async def test_answer_may_arrive_after_the_work_it_started_is_over(agent: ScriptedAgent) -> None:
    turn = Turn(agent)
    prompt = await agent.prompt()
    agent.state("running")
    agent.update("user_message", messageId="m1")
    agent.say("done")
    agent.state("idle", stopReason="end_turn")
    await until(lambda: turn.text == "done")
    assert not turn.task.done()
    agent.reply(prompt, {"messageId": "m1"})
    assert isinstance((await turn.finish())[-1], TurnComplete)


async def test_inserted_prompt_waits_briefly_for_work_to_start(
    agent: ScriptedAgent, monkeypatch: pytest.MonkeyPatch
) -> None:
    turn = Turn(agent)
    agent.insert(await agent.prompt(), "m1")
    await asyncio.sleep(0.01)
    assert not turn.task.done()
    agent.state("running")
    agent.say("late")
    agent.state("idle")
    await turn.finish()
    assert turn.text == "late"

    monkeypatch.setattr(acp_v2_executor, "_START_GRACE_SECONDS", 0.01)
    silent = Turn(agent, "again")
    agent.insert(await agent.prompt(2), "m2")
    assert isinstance((await silent.finish())[-1], TurnComplete)


async def test_messages_sent_mid_turn_reach_the_agent_at_once(agent: ScriptedAgent) -> None:
    turn = Turn(agent)
    agent.insert(await agent.prompt(), "m1")
    agent.state("running")
    await until(lambda: agent.executor._foreground)
    second = asyncio.create_task(agent.executor.enqueue_session_message("s", "second"))
    third = asyncio.create_task(agent.executor.enqueue_session_message("s", "third"))
    held = [await agent.prompt(2), await agent.prompt(3)]
    assert [prompt["params"]["prompt"][0]["text"] for prompt in held] == ["second", "third"]

    # The first run ends while both are held: the turn goes on into the next one.
    agent.state("idle", stopReason="end_turn")
    agent.insert(held[0], "m2")
    agent.reject(held[1], -32800)
    agent.state("running")
    agent.say("reply to second")
    agent.state("idle", stopReason="end_turn")
    await turn.finish()
    assert await second is True
    assert await third is False
    assert turn.text == "reply to second"


@pytest.mark.parametrize(
    ("idle", "outcome"),
    [
        ({"stopReason": "cancelled"}, TurnCancelled),
        ({"stopReason": "error", "error": {"code": 1, "message": "quota"}}, ExecutorError),
        ({"stopReason": "max_tokens"}, TurnComplete),
        ({}, TurnComplete),
    ],
)
async def test_stop_reason_decides_the_outcome(
    agent: ScriptedAgent, idle: dict[str, object], outcome: type
) -> None:
    turn = Turn(agent)
    agent.insert(await agent.prompt(), "m1")
    agent.state("running")
    agent.state("idle", **idle)
    ending = (await turn.finish())[-1]
    assert isinstance(ending, outcome)
    if isinstance(ending, ExecutorError):
        assert ending.message == "quota"
        assert ending.preserve_session


async def test_stop_sends_one_cancel_and_keeps_background_work(agent: ScriptedAgent) -> None:
    turn = Turn(agent)
    agent.insert(await agent.prompt(), "m1")
    background = [{"type": "tool_call", "toolCallId": "t1"}]
    agent.state("running", background=background)
    await until(lambda: agent.executor._foreground)
    assert await agent.executor.interrupt_session("s")
    assert await agent.executor.interrupt_session("s")
    agent.state("idle", stopReason="cancelled", background=background)
    assert isinstance((await turn.finish())[-1], TurnCancelled)
    assert [m["method"] for m in agent.sent].count("session/cancel") == 1
    assert agent.executor._background == background


async def test_background_tool_finishes_and_agent_resumes_between_turns(
    agent: ScriptedAgent,
) -> None:
    turn = Turn(agent)
    agent.insert(await agent.prompt(), "m1")
    agent.state("running")
    agent.update("tool_call_update", toolCallId="t1", name="shell", status="pending")
    agent.update(
        "tool_call_update",
        toolCallId="t1",
        status="in_progress",
        kind="execute",
        title="Run tests",
        rawInput={"command": "make test"},
    )
    agent.state("running", background=[{"type": "tool_call", "toolCallId": "t1"}])
    agent.state(
        "idle", stopReason="end_turn", background=[{"type": "tool_call", "toolCallId": "t1"}]
    )
    events = await turn.finish()
    (request,) = [event for event in events if isinstance(event, ToolCallRequest)]
    assert (request.name, request.args) == ("shell", {"command": "make test"})
    assert request.metadata["observed_call_completed"] is True
    reports = [event.background_tasks for event in events if isinstance(event, SessionActivity)]
    assert reports == [
        [],
        [
            {
                "id": "t1",
                "type": "shell",
                "status": "running",
                "description": "Run tests",
                "command": "make test",
            }
        ],
    ]

    activity = agent.executor.session_activity()
    output = {"type": "content", "content": {"type": "text", "text": "ok"}}
    agent.update("tool_call_update", toolCallId="t1", status="completed", content=[output])
    agent.state("idle", background=[])
    agent.state("running", background=[])
    agent.say("tests passed")
    agent.state("idle", stopReason="end_turn", background=[])
    async with asyncio.timeout(2):
        finished = await anext(activity)
        assert isinstance(finished, ToolCallComplete)
        assert (finished.status, finished.result) == (ToolCallStatus.SUCCESS, [output])
        assert await anext(activity) == SessionActivity(background_tasks=[])
        assert await anext(activity) == SessionActivity(needs_turn=True)

    # The turn joins the work without a prompt, and the activity stream then waits.
    follow_up = Turn(agent, None)
    events = await follow_up.finish()
    assert follow_up.text == "tests passed"
    assert isinstance(events[-1], TurnComplete)
    assert len([m for m in agent.sent if m.get("method") == "session/prompt"]) == 1
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(anext(activity), 0.01)


async def test_terminal_output_becomes_the_tool_result(agent: ScriptedAgent) -> None:
    turn = Turn(agent)
    agent.insert(await agent.prompt(), "m1")
    agent.state("running")
    agent.update("terminal_update", terminalId="x", output={"data": "b2xk"})
    agent.update("terminal_output_chunk", terminalId="x", data="IG5ldw==")
    agent.update(
        "tool_call_update",
        toolCallId="t1",
        title="ls",
        status="cancelled",
        content=[{"type": "terminal", "terminalId": "x"}],
    )
    agent.state("idle")
    events = await turn.finish()
    (finished,) = [event for event in events if isinstance(event, ToolCallComplete)]
    assert finished.status is ToolCallStatus.CANCELLED
    assert finished.result == [{"type": "content", "content": {"type": "text", "text": "old new"}}]


PERMISSION_OPTIONS = [
    {"optionId": "yes", "name": "Allow", "kind": "allow_once"},
    {"optionId": "no", "name": "Reject", "kind": "reject_once"},
]


@pytest.mark.parametrize(
    "subject",
    [
        {
            "type": "tool_call",
            "toolCall": {
                "toolCallId": "t1",
                "kind": "execute",
                "title": "ls",
                "rawInput": {"command": "ls"},
            },
        },
        {"type": "command", "command": "ls", "cwd": "/w"},
        None,
    ],
)
async def test_permission_request_between_turns_waits_for_a_turn(
    agent: ScriptedAgent, subject: dict[str, object] | None
) -> None:
    await completed_turn(agent)
    asked: list[tuple[str, dict[str, object]]] = []
    policy: list[dict[str, object]] = []

    async def ask(tool: str, tool_input: dict[str, object]) -> bool:
        asked.append((tool, tool_input))
        return True

    async def evaluate(_phase: str, call: dict[str, object]) -> SimpleNamespace:
        policy.append(call)
        return SimpleNamespace(action="POLICY_ACTION_ALLOW")

    agent.executor._elicitation_handler = ask
    agent.executor._policy_evaluator = evaluate  # type: ignore[assignment]
    params = {
        "sessionId": SESSION,
        "title": "Run ls?",
        "subject": subject,
        "options": PERMISSION_OPTIONS,
    }
    request = {"id": "r1", "method": "session/request_permission", "params": params}
    agent.executor._queue.put_nowait(request)
    async with asyncio.timeout(2):
        assert await anext(agent.executor.session_activity()) == SessionActivity(needs_turn=True)
    assert asked == []

    await Turn(agent, None).finish()
    await until(lambda: agent.sent[-1].get("id") == "r1")
    assert agent.sent[-1]["result"]["outcome"] == {"outcome": "selected", "optionId": "yes"}
    assert asked[0][0] == "Run ls?"
    # Without a subject there is nothing for a policy to match.
    assert [call["name"] for call in policy] == ([] if subject is None else ["sys_os_shell"])


async def test_agent_withdraws_a_permission_request(agent: ScriptedAgent) -> None:
    await completed_turn(agent)
    params = {"sessionId": SESSION, "title": "?", "options": PERMISSION_OPTIONS}
    request = {"id": "r1", "method": "session/request_permission", "params": params}
    agent.executor._queue.put_nowait(request)
    await until(lambda: agent.executor._open_requests == 1)
    agent.executor._queue.put_nowait({"method": "$/cancel_request", "params": {"requestId": "r1"}})
    await until(lambda: agent.sent[-1].get("id") == "r1")
    assert agent.sent[-1]["result"] == {"outcome": {"outcome": "cancelled"}}
    assert agent.executor._open_requests == 0


async def test_lost_agent_fails_the_turn_and_clears_background_work(
    agent: ScriptedAgent,
) -> None:
    turn = Turn(agent)
    agent.insert(await agent.prompt(), "m1")
    agent.state("running", background=[{"type": "terminal", "terminalId": "x"}])
    agent.executor._queue.put_nowait(acp_v2_executor._AGENT_GONE)
    events = await turn.finish()
    assert isinstance(events[-1], ExecutorError)
    assert [e.background_tasks for e in events if isinstance(e, SessionActivity)][-1] == []
    assert [event async for event in agent.executor.session_activity()] == []


async def test_v1_agent_is_refused_with_the_setting_to_change(agent: ScriptedAgent) -> None:
    agent.initialize_result = {"protocolVersion": 1}
    (error,) = await Turn(agent).finish()
    assert isinstance(error, ExecutorError)
    assert "Remove protocol_version" in error.message


async def test_session_new_sends_only_what_the_agent_advertises() -> None:
    plain, capable = ScriptedAgent(), ScriptedAgent(systemPrompt={}, mcp={"stdio": {}})
    for scripted in (plain, capable):
        scripted.executor._session_mcp_servers = lambda: [  # type: ignore[method-assign]
            {"name": "omnigent", "command": "/bin/mcp"}
        ]

        async def run(scripted: ScriptedAgent = scripted) -> None:
            messages: list[Any] = [{"role": "user", "content": "hi"}]
            async for _ in scripted.executor.run_turn(messages, [], "be brief"):
                pass

        task = asyncio.create_task(run())
        await scripted.prompt()
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        await scripted.executor._stop_pump()

    def sent(scripted: ScriptedAgent, method: str) -> dict[str, Any]:
        return next(m["params"] for m in scripted.sent if m.get("method") == method)

    assert set(sent(plain, "session/new")) == {"cwd"}
    assert sent(plain, "session/prompt")["prompt"][0]["text"] == "be brief\n\nhi"
    assert sent(capable, "session/new")["mcpServers"][0]["type"] == "stdio"
    assert sent(capable, "session/new")["systemPrompt"]["mode"] == "append"
    assert sent(capable, "session/prompt")["prompt"][0]["text"] == "hi"


def test_config_options_use_v2_field_names() -> None:
    executor = ScriptedAgent().executor
    options = [
        {
            "configId": "m",
            "category": "model",
            "type": "select",
            "currentValue": "small",
            "options": [{"value": "small", "name": "Small"}],
        }
    ]
    assert executor._note_config_options(options) == "small"
    assert executor._model_config_option_id == "m"
    assert executor._config_option_value("big") == {"type": "id", "value": "big"}


@pytest.mark.parametrize("error", [None, -32002, -32603])
async def test_restart_resumes_only_the_original_conversation(
    agent: ScriptedAgent, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: int | None
) -> None:
    monkeypatch.setenv("OMNIGENT_DATA_DIR", str(tmp_path))
    config = ExecutorConfig(extra={CONVERSATION_ID_EXTRA_KEY: "original"})
    await agent.executor._ensure_initialized()
    assert await agent.executor._open_session(config) == SESSION
    other = ExecutorConfig(extra={CONVERSATION_ID_EXTRA_KEY: "other"})
    assert agent.executor._session_path(other) != agent.executor._session_path(config)

    restarted = ScriptedAgent()
    messages: list[Any] = [
        {"role": "assistant", "content": "previous"},
        {"role": "user", "content": "next"},
    ]

    async def run() -> list[Any]:
        return [
            event async for event in restarted.executor.run_turn(messages, [], "system", config)
        ]

    task = asyncio.create_task(run())
    try:
        resume = await restarted.request("session/resume")
        assert resume["params"] == {"sessionId": SESSION, "cwd": restarted.executor._cwd}
        if error is None:
            restarted.state("idle", background=[{"type": "tool_call", "toolCallId": "job"}])
            restarted.reply(resume, {})
        else:
            restarted.reject(resume, error)
        if error == -32603:
            assert isinstance((await task)[-1], ExecutorError)
            assert [m["method"] for m in restarted.sent] == ["initialize", "session/resume"]
            return
        prompt = await restarted.prompt()
        text = prompt["params"]["prompt"][0]["text"]
        if error is None:
            assert text == "next"
            assert not any(m["method"] == "session/new" for m in restarted.sent)
        else:
            assert "previous" in text and "next" in text
            await restarted.request("session/new")
        restarted.insert(prompt, "m2")
        restarted.state("running")
        restarted.state("idle", stopReason="end_turn")
        events = await task
        assert isinstance(events[-1], TurnComplete)
        if error is None:
            assert any(
                isinstance(event, SessionActivity) and event.background_tasks for event in events
            )
    finally:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        await restarted.executor._stop_pump()


async def test_display_updates_between_turns_do_not_request_a_turn(agent: ScriptedAgent) -> None:
    from omnigent.inner.executor import AgentNotice, AgentPlan, CompactionEnded, CompactionStarted

    await completed_turn(agent)
    agent.update("notice", title="Offline", severity="error", description="Retry later")
    agent.update(
        "plan_update",
        plan={
            "type": "items",
            "planId": "a",
            "entries": [
                {"content": "Read", "status": "completed"},
                {"content": "Discard", "status": "cancelled"},
            ],
        },
    )
    agent.update("plan_update", plan={"type": "markdown", "planId": "b", "content": "# Write"})
    agent.update("plan_removed", planId="unknown")
    agent.update("plan_removed", planId="a")
    agent.update("plan_removed", planId="b")
    for text in ["hello", " world"]:
        agent.update(
            "compaction_summary_chunk", compactionId="one", content={"type": "text", "text": text}
        )
    agent.update("compaction_update", compactionId="one", status="completed")
    agent.update("compaction_update", compactionId="one", status="completed")
    agent.update("compaction_update", compactionId="two", status="cancelled")
    agent.update("compaction_update", compactionId="three", status="in_progress")
    agent.update(
        "compaction_update",
        compactionId="three",
        status="completed",
        summary=[{"type": "text", "text": "replacement"}],
    )
    read = {"content": "Read", "activeForm": "Read", "status": "completed"}
    write = {"content": "# Write", "activeForm": "# Write", "status": "pending"}
    expected = [
        AgentNotice("error", "Offline", "Retry later"),
        AgentPlan([read]),
        AgentPlan([read, write]),
        AgentPlan([write]),
        AgentPlan([]),
        CompactionStarted(),
        CompactionEnded(True, "hello world"),
        CompactionEnded(False),
        CompactionStarted(),
        CompactionEnded(True, "replacement"),
    ]
    async with (
        asyncio.timeout(2),
        contextlib.aclosing(agent.executor.session_activity()) as activity,
    ):
        assert [await anext(activity) for _ in expected] == expected


@pytest.mark.parametrize(
    ("kind", "field"), [("tool_call", "toolCallId"), ("terminal", "terminalId")]
)
async def test_individual_cancel_tracks_current_capabilities(
    agent: ScriptedAgent, kind: str, field: str
) -> None:
    from omnigent.inner.executor import TaskControls

    await completed_turn(agent)
    update = {"sessionUpdate": kind + "_update", field: "job", "capabilities": {"cancel": {}}}

    def apply(**patch: object) -> None:
        agent.executor._apply_update({"sessionId": SESSION, "update": {**update, **patch}})

    apply()
    control = agent.executor._events.popleft()
    assert isinstance(control, TaskControls)
    handle = control.tasks[0]["handle"]
    task = asyncio.create_task(agent.executor.cancel_task(handle))
    request = await agent.request(kind + "/cancel")
    assert request["params"] == {"sessionId": SESSION, field: "job"}
    agent.reply(request, {})
    assert await task
    assert agent.executor._task_controls() == control
    apply(capabilities=None)
    assert not await agent.executor.cancel_task(handle)
    apply()
    new_handle = agent.executor._task_controls().tasks[0]["handle"]
    assert new_handle != handle
    apply(**({"status": "completed"} if kind == "tool_call" else {"exitStatus": {"exitCode": 0}}))
    assert not await agent.executor.cancel_task(new_handle)
    assert not any(message.get("method") == "session/cancel" for message in agent.sent)


async def test_models_are_offered_before_the_first_prompt_is_answered(
    agent: ScriptedAgent,
) -> None:
    """A first turn that fails for its model still leaves one to pick."""
    models = [{"value": "a/one", "name": "One"}, {"value": "b/two", "name": "Two"}]
    option = {"configId": "model", "category": "model", "type": "select", "options": models}
    agent.session_result = {"configOptions": [{**option, "currentValue": "a/one"}]}
    turn = Turn(agent)
    prompt = await agent.prompt()
    [reported] = [event for event in turn.events if isinstance(event, ModelOptionsReported)]
    assert [(row["id"], row["isDefault"]) for row in reported.models] == [
        ("a/one", True),
        ("b/two", False),
    ]
    agent.reject(prompt, -32000)
    assert isinstance((await turn.finish())[-1], ExecutorError)


async def test_model_reported_after_the_session_started_is_the_default(
    agent: ScriptedAgent,
) -> None:
    """Signing in late must not leave the picker without a default to return to."""
    turn = Turn(agent)
    prompt = await agent.prompt()
    models = [{"value": "a/one", "name": "One"}]
    option = {"configId": "model", "type": "select", "currentValue": "a/one", "options": models}
    agent.update("config_option_update", configOptions=[option])
    agent.reject(prompt, -32000)
    [reported] = [e for e in await turn.finish() if isinstance(e, ModelOptionsReported)]
    assert reported.models == [{"id": "a/one", "displayName": "One", "isDefault": True}]
