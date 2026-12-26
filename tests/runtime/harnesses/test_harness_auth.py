"""S1: a harness takes a client only with its per-spawn token, where one is set.

On Windows the harness IPC is a loopback-TCP listener reachable by any local
process (POSIX uses a uid-isolated Unix socket), so ``process_manager`` mints a
per-spawn token, ships it to the harness via its private env, and presents it in
``initialize``. A harness with a token answers nothing until a client has presented it.
"""

from __future__ import annotations

import asyncio
import json

import pytest

from tests._helpers.acp import harness_client, stream_pair
from tests.runtime.harnesses._test_scaffold_harnesses import _EchoHarness

_URL = "/v1/sessions/conv_x/events"
_BODY = {"type": "message", "role": "user", "model": "m", "content": "hi"}


@pytest.mark.parametrize(
    ("required", "presented", "status"),
    [
        (None, None, 200),
        (None, "anything", 200),
        ("s3cret-token", "s3cret-token", 200),
        ("s3cret-token", "nope", 401),
        ("s3cret-token", "", 401),
        ("s3cret-token", "s3cret-token ", 401),
    ],
)
async def test_a_turn_needs_the_token(
    required: str | None, presented: str | None, status: int
) -> None:
    async with harness_client(
        _EchoHarness(), "conv_x", auth_token=required, client_token=presented
    ) as (client, _):
        assert (await client.post(_URL, json=_BODY)).status_code == status
        assert (await client.get("/health")).status_code == status


async def test_without_initialize_nothing_is_answered() -> None:
    """Skipping the handshake does not skip the token."""
    (reader, writer), agent = await stream_pair()
    served = _EchoHarness().acp_agent("conv_x", name="echo", auth_token="s3cret-token")
    serving = asyncio.create_task(served.serve(*agent))
    for number, method in enumerate(("session/new", "session/prompt", "_ai.omnigent/mcp/status")):
        request = {"jsonrpc": "2.0", "id": number, "method": method, "params": {"cwd": "/"}}
        writer.write(json.dumps(request).encode() + b"\n")
        answer = json.loads(await asyncio.wait_for(reader.readline(), 5))
        assert answer["error"]["code"] == -32600
    writer.close()
    await asyncio.wait_for(serving, 5)
