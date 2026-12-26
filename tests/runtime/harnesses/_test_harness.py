"""
Minimal harness fixture for the process-manager / runner tests.

Exports ``create_app() -> HarnessApp``, so the runner can import + serve it the same way
it would serve a real harness wrap. A turn answers one question about the process, as
JSON text; :func:`ask` sends the question and returns the answer:

- ``pid``: the subprocess's own pid — tells whether two calls reached the same process.
- ``env NAME``: its value of an environment variable, or ``null``. Shows that
  ``HarnessProcessManager.get_client(env=...)`` threads through to the process.
- ``echo TEXT``: the text as it arrived.
- ``conversation-id``: the id the runner gave it.
- ``stuck-shutdown``: from now on, shutdown never finishes. Used to verify a plain
  SIGTERM has a hard-exit backstop.

Lives under ``tests/`` so it doesn't ship as production code; the test process registers
the module path in :data:`omnigent.runtime.harnesses._HARNESS_MODULES` per test.
"""

from __future__ import annotations

import asyncio
import json
import os
from typing import Any

import httpx

from omnigent.acp.http_facade import AcpHarnessTransport
from omnigent.runtime.harnesses._scaffold import HarnessApp, TurnContext
from omnigent.server.schemas import CreateResponseRequest, OutputTextDeltaEvent


class _InspectableHarness(HarnessApp):
    """Answers questions about its own process."""

    def __init__(self) -> None:
        super().__init__()
        self._stuck = False

    async def run_turn(self, request: CreateResponseRequest, ctx: TurnContext) -> None:
        question, _, argument = str(request.input).partition(" ")
        answer: object = None
        match question:
            case "pid":
                answer = os.getpid()
            case "env":
                answer = os.environ.get(argument)
            case "echo":
                answer = argument
            case "conversation-id":
                answer = ctx.session_id
            case "stuck-shutdown":
                self._stuck = True
        ctx.emit(OutputTextDeltaEvent(type="response.output_text.delta", delta=json.dumps(answer)))

    async def on_shutdown(self) -> None:
        while self._stuck:
            await asyncio.sleep(60)


async def ask(client: httpx.AsyncClient, question: str) -> Any:
    """Run one turn of the fixture harness behind the manager's *client*; its answer."""
    transport = client._transport
    assert isinstance(transport, AcpHarnessTransport)
    conversation_id = transport.acp.conversation_id
    body = {"type": "message", "role": "user", "model": "test", "content": question}
    async with client.stream(
        "POST", f"/v1/sessions/{conversation_id}/events", json=body, timeout=30
    ) as response:
        assert response.status_code == 200, await response.aread()
        async for line in response.aiter_lines():
            if line.startswith("data: ") and '"response.output_text.delta"' in line:
                return json.loads(json.loads(line.removeprefix("data: "))["delta"])
    raise AssertionError(f"no answer to {question!r}")


def create_app() -> HarnessApp:
    """Build the fixture harness."""
    return _InspectableHarness()
