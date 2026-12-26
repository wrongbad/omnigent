"""A bundled harness behind ACP v2, seen as the runner sees it."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
import pytest

from omnigent.policies.types import FAIL_CLOSED_PHASES
from omnigent.runtime.harnesses._scaffold import HarnessApp, TurnContext
from omnigent.server.schemas import (
    CompactionCompletedEvent,
    CompactionInProgressEvent,
    CreateResponseRequest,
    ElicitationRequestParams,
    HarnessModelOptionsEvent,
    InjectionConsumedEvent,
    NativeModelOption,
    OutputItemDoneEvent,
    OutputTextDeltaEvent,
    ReasoningStartedEvent,
    ReasoningSummaryTextDeltaEvent,
    ReasoningTextDeltaEvent,
    RetryErrorDetail,
    RetryEvent,
    SubagentCompletedEvent,
    SubagentStartedEvent,
    SubagentToolCallEvent,
)
from tests._helpers.acp import harness_client, sse_events

EVENTS = "/v1/sessions/conv_test/events"


def message(text: str = "hi", **extra: Any) -> dict[str, Any]:
    content = [{"type": "input_text", "text": text}]
    item = {"type": "message", "role": "user", "content": content}
    return {"type": "message", "role": "user", "model": "agent-x", "content": [item], **extra}


def delta(text: str) -> OutputTextDeltaEvent:
    return OutputTextDeltaEvent(type="response.output_text.delta", delta=text)


class Scripted(HarnessApp):
    """Runs one coroutine per turn."""

    def __init__(self, turn: Any) -> None:
        super().__init__()
        self._run = turn

    async def run_turn(self, request: CreateResponseRequest, ctx: TurnContext) -> None:
        await self._run(request, ctx)


async def play(http: httpx.AsyncClient, body: dict[str, Any], react: Any = None) -> list[Any]:
    """Send *body* and collect the turn, letting *react* answer events as they come."""
    events = []
    async with http.stream("POST", EVENTS, content=json.dumps(body)) as response:
        assert response.status_code == 200, await response.aread()
        async for event in sse_events(response):
            events.append(event)
            if react is not None:
                await react(event)
    return events


def types(events: list[Any]) -> list[str]:
    return [event["type"] for event in events]


async def test_a_turn_carries_the_whole_request_and_every_kind_of_output() -> None:
    seen: list[CreateResponseRequest] = []

    async def turn(request: CreateResponseRequest, ctx: TurnContext) -> None:
        seen.append(request)
        ctx.emit(ReasoningStartedEvent(type="response.reasoning.started"))
        ctx.emit(
            ReasoningSummaryTextDeltaEvent(type="response.reasoning_summary_text.delta", delta="s")
        )
        ctx.emit(ReasoningTextDeltaEvent(type="response.reasoning_text.delta", delta="t"))
        ctx.emit(delta("Hello "))
        ctx.emit(delta("there"))
        ctx.emit(
            RetryEvent(
                type="response.retry",
                source="tool",
                tool_name="x",
                attempt=2,
                max_attempts=3,
                delay_seconds=0.5,
                error=RetryErrorDetail(code="timeout", message="slow"),
            )
        )
        ctx.emit(CompactionInProgressEvent(type="response.compaction.in_progress"))
        ctx.emit(
            CompactionCompletedEvent(
                type="response.compaction.completed",
                total_tokens=12,
                summary="short",
                summary_model="m",
                compacted_messages=[{"role": "user", "content": "x"}],
            )
        )
        ctx.emit(
            HarnessModelOptionsEvent(
                type="harness.model_options",
                models=[NativeModelOption(id="m1", displayName="M 1", isDefault=True)],
            )
        )
        ctx.emit(
            SubagentStartedEvent(type="subagent.started", child_key="c1", title="T", task="do")
        )
        ctx.emit(
            SubagentToolCallEvent(
                type="subagent.tool_call",
                child_key="c1",
                call_id="k",
                name="ls",
                arguments='{"a": 1}',
            )
        )
        ctx.emit(
            SubagentCompletedEvent(
                type="subagent.completed", child_key="c1", ok=False, summary="no"
            )
        )
        ctx.provider_usage = {
            "input_tokens": 5,
            "output_tokens": 2,
            "total_tokens": 7,
            "context_tokens": 100,
            "cache_read_input_tokens": 3,
            "model": "m",
            "cost_usd": 0.25,
        }
        ctx.framework_context_injected = True
        ctx.framework_context_ids = ["f1"]

    async with harness_client(Scripted(turn)) as (http, traffic):
        # Half a surrogate pair cannot be sent as UTF-8, and arrives all the same.
        body = message(
            "hi \ud83d", instructions="be kind", tools=[{"name": "t"}], reasoning={"effort": "low"}
        )
        events = await play(http, body)

    assert seen[0].instructions == "be kind"
    assert seen[0].input == body["content"]
    assert seen[0].tools == [{"name": "t"}]
    assert seen[0].reasoning == {"effort": "low"}
    assert types(events) == [
        "response.created",
        "response.in_progress",
        "response.reasoning.started",
        "response.reasoning_summary_text.delta",
        "response.reasoning_text.delta",
        "response.output_text.delta",
        "response.output_text.delta",
        "response.retry",
        "response.compaction.in_progress",
        "response.compaction.completed",
        "harness.model_options",
        "subagent.started",
        "subagent.tool_call",
        "subagent.completed",
        "response.completed",
    ]
    assert [event["sequence_number"] for event in events] == list(range(len(events)))
    by_type = {event["type"]: event for event in events}
    assert by_type["response.retry"]["tool_name"] == "x"
    compaction = by_type["response.compaction.completed"]
    assert compaction["summary"] == "short"
    assert compaction["total_tokens"] == 12
    assert compaction["compacted_messages"] == [{"role": "user", "content": "x"}]
    assert by_type["harness.model_options"]["models"][0]["displayName"] == "M 1"
    started = by_type["subagent.started"]
    assert (started["child_key"], started["title"], started["task"]) == ("c1", "T", "do")
    assert by_type["subagent.tool_call"]["arguments"] == '{"a": 1}'
    assert by_type["subagent.completed"]["ok"] is False
    assert by_type["subagent.completed"]["summary"] == "no"
    done = events[-1]
    assert done["response"]["id"] == events[0]["response"]["id"]
    assert done["response"]["model"] == "agent-x"
    assert done["framework_context_ids"] == ["f1"]
    usage = done["response"]["usage"]
    assert (usage["input_tokens"], usage["context_tokens"], usage["cost_usd"]) == (5, 100, 0.25)
    # The standard protocol alone says what happened, too.
    assert [u["state"] for u in traffic.updates("state_update")][:1] == ["running"]
    assert traffic.updates("usage_update") == [{"sessionUpdate": "usage_update", "used": 100}]


async def test_tools_run_by_the_runner_and_by_the_harness() -> None:
    async def turn(_request: CreateResponseRequest, ctx: TurnContext) -> None:
        def item(**fields: Any) -> None:
            ctx.emit(OutputItemDoneEvent(type="response.output_item.done", item=fields))

        call = {"type": "function_call", "name": "bash", "call_id": "own", "agent": "a"}
        item(id="fc_1", status="in_progress", arguments='{"cmd":"ls"}', **call)
        item(id="fc_2", status="completed", arguments='{"cmd":"ls"}', **call)
        item(id="fco_1", type="function_call_output", call_id="own", output="files")
        ctx.emit(delta(await ctx.dispatch_tool("omni", "sys_echo", '{"q": 1}', "agent-x")))

    async with harness_client(Scripted(turn)) as (http, traffic):

        async def react(event: dict[str, Any]) -> None:
            if event.get("item", {}).get("status") == "action_required":
                result = {"type": "tool_result", "call_id": "omni", "output": "echoed"}
                assert (await http.post(EVENTS, json=result)).status_code == 204

        events = await play(http, message(), react)

    items = [event["item"] for event in events if event["type"] == "response.output_item.done"]
    assert [(i["call_id"], i["type"], i.get("status")) for i in items] == [
        ("own", "function_call", "in_progress"),
        ("own", "function_call", "completed"),
        ("own", "function_call_output", None),
        ("omni", "function_call", "action_required"),
        ("omni", "function_call", "completed"),
        ("omni", "function_call_output", None),
    ]
    assert items[0]["arguments"] == '{"cmd":"ls"}'
    assert items[3]["name"] == "sys_echo"
    assert items[3]["agent"] == "agent-x"
    assert items[5]["output"] == "echoed"
    assert [e["delta"] for e in events if e["type"] == "response.output_text.delta"] == ["echoed"]
    own = [u for u in traffic.updates("tool_call_update") if u["toolCallId"] == "own"]
    assert own[-1]["status"] == "completed"


@pytest.mark.parametrize(
    ("schema", "action", "content"),
    [
        (None, "accept", None),
        (None, "decline", None),
        (None, "cancel", None),
        ({"type": "object", "properties": {"a": {"type": "string"}}}, "accept", {"a": "x"}),
        ({"type": "object", "properties": {"a": {"type": "string"}}}, "decline", None),
    ],
)
async def test_the_user_answers_a_card(
    schema: dict[str, Any] | None, action: str, content: dict[str, str] | None
) -> None:
    answers = []

    async def turn(_request: CreateResponseRequest, ctx: TurnContext) -> None:
        params = ElicitationRequestParams(
            message="May I?", requestedSchema=schema, phase="tool_call", policy_name="p", tool="x"
        )
        answers.append(await ctx.elicit("elicit_1", params))

    async with harness_client(Scripted(turn)) as (http, traffic):

        async def react(event: dict[str, Any]) -> None:
            if event["type"] == "response.elicitation_request":
                assert event["elicitation_id"] == "elicit_1"
                assert event["params"]["policy_name"] == "p"
                assert event["params"]["tool"] == "x"
                reply = {"type": "approval", "elicitation_id": "elicit_1", "action": action}
                if content is not None:
                    reply["content"] = content
                assert (await http.post(EVENTS, json=reply)).status_code == 204
                assert (await http.post(EVENTS, json=reply)).status_code == 404

        events = await play(http, message(), react)

    assert (answers[0].action, answers[0].content) == (action, content)
    resolved = [e for e in events if e["type"] == "response.elicitation_resolved"]
    assert [(e["elicitation_id"], e["action"]) for e in resolved] == [("elicit_1", action)]
    method = "elicitation/create" if schema else "session/request_permission"
    assert len(traffic.sent(method)) == 1
    states = [update["state"] for update in traffic.updates("state_update")]
    assert states == ["running", "requires_action", "running", "idle"]


async def test_a_policy_verdict_reaches_the_harness() -> None:
    verdicts = []

    async def turn(_request: CreateResponseRequest, ctx: TurnContext) -> None:
        verdicts.append(await ctx.evaluate_policy("e1", "PHASE_TOOL_CALL", {"name": "rm"}))

    async with harness_client(Scripted(turn)) as (http, _):

        async def react(event: dict[str, Any]) -> None:
            if event["type"] == "policy_evaluation.requested":
                assert (event["phase"], event["data"]) == ("PHASE_TOOL_CALL", {"name": "rm"})
                verdict = {"action": "POLICY_ACTION_ALLOW", "reason": "ok", "data": {"k": 1}}
                body = {"type": "policy_verdict", "evaluation_id": "e1", **verdict}
                assert (await http.post(EVENTS, json=body)).status_code == 204

        await play(http, message(), react)
    assert (verdicts[0].action, verdicts[0].reason, verdicts[0].data) == (
        "POLICY_ACTION_ALLOW",
        "ok",
        {"k": 1},
    )


async def test_a_steer_joins_the_turn_once_the_harness_takes_it() -> None:
    async def turn(_request: CreateResponseRequest, ctx: TurnContext) -> None:
        ctx.emit(delta("ready"))
        steer = await ctx.next_injection()
        assert steer is not None
        ctx.emit(
            InjectionConsumedEvent(
                type="injection.consumed",
                injection_id=steer.injection_id or "",
                delivery_unconfirmed=True,
            )
        )
        ctx.emit(delta(steer.input[0]["content"][0]["text"]))

    async with harness_client(Scripted(turn)) as (http, traffic):

        async def react(event: dict[str, Any]) -> None:
            if event.get("delta") == "ready":
                steer = message("also this", injection_id="inj_1")
                assert (await http.post(EVENTS, json=steer)).status_code == 204

        events = await play(http, message(), react)
        # With no turn to join, the runner keeps the message.
        late = await http.post(EVENTS, json=message("late", injection_id="inj_2"))
        assert late.status_code == 409

    consumed = next(event for event in events if event["type"] == "injection.consumed")
    assert consumed["injection_id"] == "inj_1"
    assert consumed["delivery_unconfirmed"] is True
    assert "also this" in [event.get("delta") for event in events]
    assert len(traffic.updates("user_message")) == 2


async def test_a_steer_the_turn_did_not_take_starts_nothing() -> None:
    turns = []

    async def turn(request: CreateResponseRequest, ctx: TurnContext) -> None:
        turns.append(request)
        ctx.emit(delta("ready"))
        await asyncio.sleep(0.2)

    async with harness_client(Scripted(turn)) as (http, _):

        async def react(event: dict[str, Any]) -> None:
            if event.get("delta") == "ready":
                await http.post(EVENTS, json=message("x", injection_id="inj_1"))

        events = await play(http, message(), react)
        assert "injection.consumed" not in types(events)
        assert types(await play(http, message("again")))[-1] == "response.completed"
        assert len(turns) == 2


async def test_an_interrupt_ends_the_turn_and_the_next_message_starts_another() -> None:
    async def turn(request: CreateResponseRequest, ctx: TurnContext) -> None:
        ctx.emit(delta("on"))
        if "stop" in str(request.input):
            await ctx.elicit("elicit_1", ElicitationRequestParams(message="?"))

    async with harness_client(Scripted(turn)) as (http, traffic):
        assert (await http.post(EVENTS, json={"type": "interrupt"})).status_code == 404

        async def react(event: dict[str, Any]) -> None:
            if event["type"] == "response.elicitation_request":
                assert (await http.post(EVENTS, json={"type": "interrupt"})).status_code == 204

        events = await play(http, message("stop"), react)
        assert types(events)[-2:] == ["response.elicitation_resolved", "response.cancelled"]
        assert events[-2]["reason"] == "unanswered"
        assert types(await play(http, message("go")))[-1] == "response.completed"
    assert traffic.sent("$/cancel_request")


async def test_a_failure_keeps_its_details() -> None:
    async def turn(_request: CreateResponseRequest, _ctx: TurnContext) -> None:
        raise ValueError("broken")

    async with harness_client(Scripted(turn)) as (http, traffic):
        events = await play(http, message())
    assert events[-1]["type"] == "response.failed"
    assert events[-1]["source"] == "harness"
    assert events[-1]["response"]["error"] == {"code": "ValueError", "message": "broken"}
    idle = traffic.updates("state_update")[-1]
    assert (idle["stopReason"], idle["error"]["message"]) == ("error", "broken")


async def test_closing_the_stream_early_stops_the_turn() -> None:
    stopped = asyncio.Event()

    async def turn(_request: CreateResponseRequest, ctx: TurnContext) -> None:
        ctx.emit(delta("on"))
        await ctx.cancelled.wait()
        stopped.set()

    async with harness_client(Scripted(turn)) as (http, _):
        async with http.stream("POST", EVENTS, json=message()) as response:
            async for event in sse_events(response):
                if event.get("delta") == "on":
                    break
        await asyncio.wait_for(stopped.wait(), 5)


async def test_the_harness_going_away_breaks_the_stream() -> None:
    async def turn(_request: CreateResponseRequest, ctx: TurnContext) -> None:
        ctx.emit(delta("on"))
        await asyncio.sleep(60)

    async with harness_client(Scripted(turn)) as (http, _):
        transport = http._transport
        with pytest.raises(httpx.RemoteProtocolError):
            async with http.stream("POST", EVENTS, json=message()) as response:
                async for event in sse_events(response):
                    if event.get("delta") == "on":
                        await transport.acp._conn.close()


async def test_a_private_token_is_required() -> None:
    async def turn(_request: CreateResponseRequest, _ctx: TurnContext) -> None: ...

    async with harness_client(Scripted(turn), auth_token="s3cret") as (http, _):
        assert types(await play(http, message()))[-1] == "response.completed"
    async with harness_client(Scripted(turn), auth_token="s3cret", client_token="wrong") as (
        http,
        _,
    ):
        assert (await http.post(EVENTS, json=message())).status_code == 401


async def test_another_conversation_is_refused() -> None:
    async def turn(_request: CreateResponseRequest, _ctx: TurnContext) -> None: ...

    async with harness_client(Scripted(turn)) as (http, _):
        response = await http.post("/v1/sessions/conv_other/events", json=message())
        assert response.status_code == 404
        assert (await http.post(EVENTS, json={"type": "nonsense"})).status_code == 422
        assert (await http.get("/v1/sessions/conv_test/mcp-status")).status_code == 404


def test_tool_calls_are_a_fail_closed_phase() -> None:
    """The boundary tests below lean on this."""
    assert "PHASE_TOOL_CALL" in FAIL_CLOSED_PHASES
