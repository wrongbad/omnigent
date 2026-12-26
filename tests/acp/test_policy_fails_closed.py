"""At the ACP boundary, only an explicit verdict lets a gated call through."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import Any

import pytest

from omnigent.acp import extension as ext
from omnigent.acp import protocol as acp
from omnigent.acp.agent import HarnessAgent
from omnigent.acp.connection import JsonRpcConnection, JsonRpcError
from omnigent.acp.plain import PlainAgent
from omnigent.runtime.harnesses._scaffold import HarnessApp, PolicyVerdictPayload, TurnContext
from omnigent.server.schemas import CreateResponseRequest, ElicitationRequestParams
from tests._helpers.acp import stream_pair

GATED = [
    ("PHASE_TOOL_CALL", {"name": "rm"}),
    ("PHASE_REQUEST", {}),
    ("PHASE_TOOL_RESULT", {"request_data": {"name": "rm"}}),
]


class Asking(HarnessApp):
    """Asks for one verdict, one tool and one approval, and keeps what came back."""

    def __init__(self, phase: str, data: dict[str, Any]) -> None:
        super().__init__()
        self._question = (phase, data)
        self.verdict: PolicyVerdictPayload | None = None
        self.approved: str | None = None
        self.output: str | None = None

    async def run_turn(self, request: CreateResponseRequest, ctx: TurnContext) -> None:
        self.verdict = await ctx.evaluate_policy("e1", *self._question)
        self.output = await ctx.dispatch_tool("c1", "sys_x", "{}", "a")
        self.approved = (await ctx.elicit("i1", ElicitationRequestParams(message="?"))).action


async def run_turn(harness: HarnessApp, answer: Any, *, extended: bool = True) -> None:
    """One turn of *harness*, for a client that answers every request with *answer*."""
    idle = asyncio.Event()

    async def on_request(method: str, params: dict[str, Any]) -> object:
        if isinstance(answer, Exception):
            raise answer
        return answer

    def on_notification(method: str, params: dict[str, Any]) -> None:
        if params.get("update", {}).get("state") == "idle":
            idle.set()

    client, agent = await stream_pair()
    serving = asyncio.create_task(HarnessAgent(harness, "conv").serve(*agent))
    conn = JsonRpcConnection(*client, on_request=on_request, on_notification=on_notification)
    conn.start()
    capabilities = {"_meta": ext.capability_meta()} if extended else {}
    info = {"name": "t", "version": "0"}
    await conn.request(
        acp.INITIALIZE, {"protocolVersion": 2, "info": info, "capabilities": capabilities}
    )
    await conn.request(acp.SESSION_NEW, {"cwd": "/"})
    prompt = [{"type": "text", "text": "hi"}]
    await conn.request(acp.SESSION_PROMPT, {"sessionId": "conv", "prompt": prompt})
    await asyncio.wait_for(idle.wait(), 10)
    await conn.close()
    await serving


@pytest.mark.parametrize(("phase", "data"), GATED)
@pytest.mark.parametrize(
    "answer",
    [
        JsonRpcError(acp.INTERNAL_ERROR, "boom"),
        JsonRpcError(acp.METHOD_NOT_FOUND, "Method not found"),
        None,
        {},
        "POLICY_ACTION_ALLOW",
        {"action": None},
        {"action": "allow"},
        {"action": ["POLICY_ACTION_ALLOW"]},
        {"verdict": "POLICY_ACTION_ALLOW"},
    ],
    ids=str,
)
async def test_no_readable_verdict_denies(phase: str, data: dict[str, Any], answer: Any) -> None:
    harness = Asking(phase, data)
    await run_turn(harness, answer)
    assert harness.verdict is not None
    assert harness.verdict.action == "POLICY_ACTION_DENY"
    assert "failing closed" in (harness.verdict.reason or "")
    assert harness.approved == "cancel"


@pytest.mark.parametrize(("phase", "data"), GATED)
async def test_a_client_without_the_extension_denies(phase: str, data: dict[str, Any]) -> None:
    harness = Asking(phase, data)
    selected = {"outcome": {"outcome": "selected", "optionId": "allow"}}
    await run_turn(harness, selected, extended=False)
    assert harness.verdict is not None
    assert harness.verdict.action == "POLICY_ACTION_DENY"
    assert "error" in json.loads(harness.output or "")
    # Asking the user needs no extension.
    assert harness.approved == "accept"


async def test_advisory_phases_still_fail_open() -> None:
    harness = Asking("PHASE_LLM_REQUEST", {})
    await run_turn(harness, None)
    assert harness.verdict == PolicyVerdictPayload(action="POLICY_ACTION_ALLOW")


@pytest.mark.parametrize(
    ("outcome", "action"),
    [
        ({"outcome": "selected", "optionId": "allow"}, "accept"),
        ({"outcome": "selected", "optionId": "reject"}, "decline"),
        ({"outcome": "selected", "optionId": "Approve"}, "decline"),
        ({"outcome": "selected"}, "decline"),
        ({"outcome": "cancelled", "optionId": "allow"}, "cancel"),
        ({"outcome": "approved"}, "cancel"),
        (None, "cancel"),
    ],
)
async def test_only_the_allow_option_approves(outcome: object, action: str) -> None:
    harness = Asking("PHASE_LLM_REQUEST", {})
    await run_turn(harness, {"outcome": outcome})
    assert harness.approved == action


async def test_a_lost_client_leaves_nothing_allowed() -> None:
    harness = Asking(*GATED[0])
    client, agent = await stream_pair()
    serving = asyncio.create_task(HarnessAgent(harness, "conv").serve(*agent))
    asked = asyncio.Event()

    async def hang(method: str, params: dict[str, Any]) -> object:
        asked.set()
        return await asyncio.Event().wait()

    conn = JsonRpcConnection(*client, on_request=hang, on_notification=lambda *_: None)
    conn.start()
    capabilities = {"_meta": ext.capability_meta()}
    info = {"name": "t", "version": "0"}
    await conn.request(
        acp.INITIALIZE, {"protocolVersion": 2, "info": info, "capabilities": capabilities}
    )
    await conn.request(acp.SESSION_NEW, {"cwd": "/"})
    prompt = [{"type": "text", "text": "hi"}]
    await conn.request(acp.SESSION_PROMPT, {"sessionId": "conv", "prompt": prompt})
    await asyncio.wait_for(asked.wait(), 10)
    await conn.close()
    await asyncio.wait_for(serving, 10)
    assert harness.verdict is None


@pytest.mark.parametrize(
    ("verdict", "option"),
    [
        ({"action": "POLICY_ACTION_ALLOW"}, "yes"),
        ({"action": "POLICY_ACTION_UNSPECIFIED"}, "yes"),
        ({"action": "POLICY_ACTION_DENY"}, "no"),
        ({"action": "ALLOW"}, "no"),
        ({"action": ["POLICY_ACTION_ALLOW"]}, "no"),
        ({}, "no"),
        (None, "no"),
        (RuntimeError("the policy server is down"), "no"),
        (asyncio.CancelledError(), "no"),
    ],
)
async def test_a_plain_agent_needs_a_readable_verdict(verdict: Any, option: str) -> None:
    """With no approval card to fall back on, no verdict is a refusal."""

    async def evaluate_policy(*_question: object) -> Any:
        if isinstance(verdict, BaseException):
            raise verdict
        return verdict

    plain = PlainAgent(permission_mode="bypassPermissions")
    call = {"toolCallId": "t", "kind": "execute", "rawInput": {"command": "rm -rf /"}}
    outcome = await plain.decide_permission(
        SimpleNamespace(evaluate_policy=evaluate_policy),  # type: ignore[arg-type]
        {
            "subject": {"type": "tool_call", "toolCall": call},
            "options": [
                {"optionId": "yes", "name": "Allow", "kind": "allow_once"},
                {"optionId": "no", "name": "Reject", "kind": "reject_once"},
            ],
        },
    )
    assert outcome == {"outcome": "selected", "optionId": option}
