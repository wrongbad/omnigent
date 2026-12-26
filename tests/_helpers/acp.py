"""An ACP v2 connection inside the test process, every message held against the schema."""

from __future__ import annotations

import asyncio
import contextlib
import functools
import json
import socket
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
from jsonschema import Draft202012Validator

from omnigent.acp.agent import HarnessAgent
from omnigent.acp.client import AcpClient
from omnigent.acp.http_facade import AcpHarnessTransport
from omnigent.acp.plain import PlainAgent
from omnigent.runtime.harnesses._scaffold import HarnessApp

SCHEMA_PATH = Path(__file__).parents[1] / "acp" / "schema" / "v2.schema.json"
Message = dict[str, Any]
Streams = tuple[asyncio.StreamReader, asyncio.StreamWriter]
Serve = Callable[[asyncio.StreamReader, asyncio.StreamWriter], Awaitable[None]]


@functools.cache
def _schema() -> Message:
    return json.loads(SCHEMA_PATH.read_text())


@functools.cache
def _validator(ref: str) -> Draft202012Validator:
    return Draft202012Validator({"$ref": ref, "$defs": _schema()["$defs"]})


@dataclass
class Traffic:
    """What both sides sent, oldest first, as ``(sender, message)``."""

    messages: list[tuple[str, Message]] = field(default_factory=list)
    _methods: dict[tuple[str, object], str] = field(default_factory=dict)

    def record(self, sender: str, message: Message) -> None:
        """Keep *message*, and fail if the pinned schema does not allow it."""
        self.messages.append((sender, message))
        receiver = "client" if sender == "agent" else "agent"
        methods = _schema()["x-methods"]
        method = message.get("method")
        if method is not None:
            if "id" in message:
                self._methods[sender, message["id"]] = method
            if method.startswith("_"):
                return
            entry = methods[receiver].get(method) or methods["protocol"][method]
            ref = entry.get("request" if "id" in message else "notification")
            assert ref, f"{method} sent as the wrong kind of message"
            _check(ref, message["params"], method)
        elif "result" in message:
            answered = self._methods[receiver, message["id"]]
            if not answered.startswith("_"):
                _check(methods[sender][answered]["result"], message["result"], answered)
        else:
            _check("#/$defs/Error", message["error"], "error")

    def updates(self, kind: str | None = None) -> list[Message]:
        """The agent's ``session/update`` payloads, optionally of one kind."""
        found = [m["params"]["update"] for _, m in self.messages if _is_update(m)]
        return [u for u in found if kind is None or u["sessionUpdate"] == kind]

    def sent(self, method: str) -> list[Message]:
        """The params of every message with *method*."""
        return [m["params"] for _, m in self.messages if m.get("method") == method]


def _is_update(message: Message) -> bool:
    return message.get("method") == "session/update"


def _check(ref: str, value: object, what: str) -> None:
    errors = [error.message for error in _validator(ref).iter_errors(value)]
    assert not errors, f"{what} breaks the ACP schema: {errors[:3]}\n{json.dumps(value)[:600]}"


async def stream_pair() -> tuple[Streams, Streams]:
    """Two connected ends of a byte stream."""
    left, right = socket.socketpair()
    return await asyncio.open_connection(sock=left), await asyncio.open_connection(sock=right)


class Loopback:
    """Connects a client to an agent served in this process, checking the traffic."""

    def __init__(self, serve: Serve) -> None:
        self._serve = serve
        self.traffic = Traffic()
        self.problems: list[BaseException] = []
        self._tasks: list[asyncio.Task[None]] = []

    async def connect(self) -> Streams:
        client, client_far = await stream_pair()
        agent, agent_far = await stream_pair()
        self._tasks += [
            asyncio.create_task(self._pump("client", client_far[0], agent_far[1])),
            asyncio.create_task(self._pump("agent", agent_far[0], client_far[1])),
            asyncio.create_task(self._serve(*agent)),
        ]
        return client

    async def _pump(
        self, sender: str, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        pending = b""
        with contextlib.suppress(ConnectionError):
            while chunk := await reader.read(65536):
                *lines, pending = (pending + chunk).split(b"\n")
                for line in lines:
                    try:
                        self.traffic.record(sender, json.loads(line))
                    except BaseException as exc:
                        self.problems.append(exc)
                writer.write(chunk)
                await writer.drain()
        writer.close()

    async def close(self) -> None:
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        if self.problems:
            raise self.problems[0]


@contextlib.asynccontextmanager
async def harness_client(
    harness: HarnessApp,
    conversation_id: str = "conv_test",
    *,
    auth_token: str | None = None,
    client_token: str | None = None,
) -> AsyncIterator[tuple[httpx.AsyncClient, Traffic]]:
    """The runner's client of *harness*, served over ACP v2 as its process would."""
    agent = HarnessAgent(harness, conversation_id, auth_token=auth_token)
    async with agent_client(
        agent.serve,
        conversation_id,
        auth_token=auth_token if client_token is None else client_token,
    ) as opened:
        yield opened


@contextlib.asynccontextmanager
async def agent_client(
    serve: Serve,
    conversation_id: str = "conv_test",
    *,
    plain: PlainAgent | None = None,
    auth_token: str | None = None,
    on_agent_turn: Callable[[], None] | None = None,
) -> AsyncIterator[tuple[httpx.AsyncClient, Traffic]]:
    """The runner's client of any ACP v2 agent."""
    loopback = Loopback(serve)
    client = AcpClient(
        loopback.connect,
        conversation_id,
        auth_token=auth_token,
        plain=plain,
        on_agent_turn=on_agent_turn,
    )
    try:
        async with httpx.AsyncClient(
            transport=AcpHarnessTransport(client), base_url="http://harness.local", timeout=30
        ) as http:
            yield http, loopback.traffic
    finally:
        await loopback.close()


async def sse_events(response: httpx.Response) -> AsyncIterator[Message]:
    """The events of a streamed turn."""
    buffer = ""
    async for chunk in response.aiter_text():
        buffer += chunk
        while "\n\n" in buffer:
            frame, _, buffer = buffer.partition("\n\n")
            yield json.loads(frame.split("data: ", 1)[1])
