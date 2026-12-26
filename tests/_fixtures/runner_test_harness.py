"""Minimal harness module for runner tests.

A registerable harness (per the harness contract: exposes
``create_app() -> HarnessApp``) that drives a streaming LLM call. The
runner-tests inject this into ``_HARNESS_MODULES`` under a test-only
key so :class:`HarnessProcessManager` can spawn it as a real
subprocess that speaks ACP v2 — exercising the full runner→harness
dispatch architecture without a vendor SDK.

Why a test-only harness rather than reusing claude-sdk /
openai-agents: keeps the test self-contained (no extra package
deps, no Databricks profile, no model selection issue). The loop
body is intentionally minimal — call the LLM with streaming and forward
its text and tool calls.
"""

from __future__ import annotations

import os
from typing import Any

from omnigent.llms.client import Client
from omnigent.runtime.harnesses._scaffold import HarnessApp, TurnContext
from omnigent.server.schemas import (
    CreateResponseRequest,
    InjectionConsumedEvent,
    OutputItemDoneEvent,
    OutputTextDeltaEvent,
)


def _last_input_text(value: object) -> str:
    """Find the last input text in the runner's flattened or nested history."""
    if isinstance(value, dict):
        if value.get("type") == "input_text":
            return str(value.get("text", ""))
        return _last_input_text(value.get("content"))
    if isinstance(value, list):
        return next((text for item in reversed(value) if (text := _last_input_text(item))), "")
    return ""


class _RunnerTestHarness(HarnessApp):
    def __init__(self) -> None:
        super().__init__()
        self._llm = Client()

    async def run_turn(self, request: CreateResponseRequest, ctx: TurnContext) -> None:
        if request.model == "test/turn-opener":
            await self._open_turn(request, ctx)
        else:
            await self._call_llm(request, ctx)

    async def _open_turn(self, request: CreateResponseRequest, ctx: TurnContext) -> None:
        """Wait for a steer after ``opening``, and take it if it says ``merged``."""
        if _last_input_text(request.input) != "opening":
            return
        injection = await ctx.next_injection(timeout=15)
        assert injection is not None
        if _last_input_text(injection.input) == "merged":
            ctx.emit(
                InjectionConsumedEvent(
                    type="injection.consumed", injection_id=injection.injection_id or ""
                )
            )

    async def _call_llm(self, request: CreateResponseRequest, ctx: TurnContext) -> None:
        kwargs: dict[str, Any] = {
            "input": request.input,
            "instructions": request.instructions,
            "model": request.model,
            "tools": request.tools or None,
            "stream": True,
        }
        connection = (request.model_extra or {}).get("connection_params")
        if connection is None and (api_key := os.environ.get("OPENAI_API_KEY")):
            connection = {"api_key": api_key}
        if connection is not None:
            kwargs["connection_params"] = connection
        async for event in await self._llm.responses.create(**kwargs):
            match getattr(event, "type", None):
                case "response.output_text.delta":
                    ctx.emit(
                        OutputTextDeltaEvent(type="response.output_text.delta", delta=event.delta)
                    )
                case "response.output_item.done":
                    item = event.item if isinstance(event.item, dict) else vars(event.item)
                    ctx.emit(OutputItemDoneEvent(type="response.output_item.done", item=item))
                case "response.completed":
                    return


def create_app() -> HarnessApp:
    """The harness :class:`HarnessProcessManager` spawns."""
    return _RunnerTestHarness()
