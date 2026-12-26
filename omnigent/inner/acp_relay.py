"""Hosts an agent that speaks ACP v2 itself.

The harness process launches the agent, in its sandbox and with its own environment, and
passes messages between it and the runner as they are. An agent that turns out to speak
v1 only is served by :class:`AcpExecutor`, the v1 shim, instead.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from collections.abc import AsyncIterator, Callable
from typing import Any

from omnigent.acp import extension as ext
from omnigent.acp import protocol as acp
from omnigent.acp.agent import HarnessAgent, token_accepted
from omnigent.acp.connection import JsonObject, MessageTooLong, read_lines
from omnigent.inner.acp_executor import AcpExecutor
from omnigent.runtime.harnesses._executor_adapter import ExecutorAdapter

_logger = logging.getLogger(__name__)

_INITIALIZE_TIMEOUT_S = 30.0


class RelayHarness(ExecutorAdapter):
    """The harness of an agent that is expected to speak ACP v2.

    :param build: Makes the agent's launcher, which is also its v1 shim.
    """

    def __init__(self, build: Callable[[], AcpExecutor], *, label: str) -> None:
        super().__init__(executor_factory=build, harness_label=label)
        self._build = build

    def acp_agent(
        self, conversation_id: str, *, name: str, auth_token: str | None = None
    ) -> HarnessAgent:
        return _RelayAgent(self, self._build, conversation_id, name=name, auth_token=auth_token)


class _RelayAgent(HarnessAgent):
    """Serves the agent's own ACP v2, or the harness around its v1."""

    def __init__(
        self, harness: RelayHarness, build: Callable[[], AcpExecutor], *args: Any, **kwargs: Any
    ) -> None:
        super().__init__(harness, *args, **kwargs)
        self._build = build
        self._shimmed = False

    async def serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        lines = read_lines(reader)
        first = await anext(lines, None)
        if first is None:
            writer.close()
            return
        offer = _parse(first)
        # Whatever is wrong with the first message, the shim's side refuses it.
        if not self._shimmed and self._may_offer(offer):
            executor = self._launcher()
            if executor is not None:
                try:
                    if await self._relay(executor, offer, lines, writer):
                        return
                finally:
                    await executor.close()
        self._shimmed = True
        await self._serve_shim(first, lines, writer)

    def _may_offer(self, message: JsonObject) -> bool:
        params = message.get("params")
        return (
            message.get("method") == acp.INITIALIZE
            and "id" in message
            and isinstance(params, dict)
            and params.get("protocolVersion") == acp.PROTOCOL_VERSION
            and token_accepted(params, self.auth_token)
        )

    def _launcher(self) -> AcpExecutor | None:
        try:
            return self._build()
        except Exception:  # the shim meets it again, where a turn can report it
            _logger.warning("the agent cannot be launched", exc_info=True)
            return None

    async def _relay(
        self,
        executor: AcpExecutor,
        offer: JsonObject,
        lines: AsyncIterator[bytes],
        writer: asyncio.StreamWriter,
    ) -> bool:
        """Serve the agent's own v2 until either side ends; ``False`` if it has none."""
        try:
            async with asyncio.timeout(_INITIALIZE_TIMEOUT_S):
                process = await executor.launch()
                assert process.stdin is not None and process.stdout is not None
                said = read_lines(process.stdout)
                process.stdin.write(_encode(_without_extension(offer)))
                await process.stdin.drain()
                answer = await _answer(said, offer["id"])
        except Exception as exc:  # noqa: BLE001 - the shim tries again and reports it
            _logger.info("no ACP v2 agent: %s", executor.startup_error_message(exc))
            return False
        result = answer.get("result")
        if not isinstance(result, dict) or not _speaks_v2(result):
            _logger.info("the agent does not speak ACP v2; using the v1 shim")
            return False
        answer["result"] = _introduce(result, executor.launcher_details())
        writer.write(_encode(answer))
        inward = asyncio.create_task(_copy(lines, process.stdin))
        outward = asyncio.create_task(_copy(said, writer))
        try:
            await asyncio.wait((inward, outward), return_when=asyncio.FIRST_COMPLETED)
            if outward.done():
                with contextlib.suppress(TimeoutError):
                    async with asyncio.timeout(1):
                        await process.wait()
                exited = EOFError(f"the agent exited with status {process.returncode}")
                _logger.error("%s", executor.startup_error_message(exited))
        finally:
            for task in (inward, outward):
                task.cancel()
            await asyncio.gather(inward, outward, return_exceptions=True)
            writer.close()
        return True

    async def _serve_shim(
        self, first: bytes, lines: AsyncIterator[bytes], writer: asyncio.StreamWriter
    ) -> None:
        """Serve the harness, with the message already read put back in front."""
        replayed = asyncio.StreamReader()
        replayed.feed_data(first)

        async def feed() -> None:
            async for line in lines:
                replayed.feed_data(line)
            replayed.feed_eof()

        feeding = asyncio.create_task(feed())
        try:
            await super().serve(replayed, writer)
        finally:
            feeding.cancel()
            await asyncio.gather(feeding, return_exceptions=True)


def _speaks_v2(result: JsonObject) -> bool:
    # Some v1 agents echo whatever version they were offered.
    return (
        result.get("protocolVersion") == acp.PROTOCOL_VERSION and "agentCapabilities" not in result
    )


def _without_extension(message: JsonObject) -> JsonObject:
    """The runner's ``initialize``, less what only Omnigent's own harnesses may see."""
    params = {key: value for key, value in message["params"].items() if key != "_meta"}
    capabilities = params.get("capabilities")
    if isinstance(capabilities, dict):
        params["capabilities"] = {k: v for k, v in capabilities.items() if k != "_meta"}
    return {**message, "params": params}


def _introduce(result: JsonObject, launcher: JsonObject) -> JsonObject:
    """The agent's ``initialize`` result, with its configuration.

    The extension is trust, not only features: a harness that has it judges its own tool
    calls and runs Omnigent's tools. An outside agent does not get it by asking.
    """
    capabilities = result.get("capabilities")
    capabilities = capabilities if isinstance(capabilities, dict) else {}
    meta = capabilities.get("_meta")
    meta = dict(meta) if isinstance(meta, dict) else {}
    meta.pop(ext.EXTENSION, None)
    meta[ext.META_LAUNCHER] = launcher
    return {**result, "capabilities": {**capabilities, "_meta": meta}}


async def _answer(lines: AsyncIterator[bytes], request_id: object) -> JsonObject:
    async for line in lines:
        message = _parse(line)
        if message.get("id") == request_id and "method" not in message:
            return message
    raise EOFError("the agent closed its output")


async def _copy(lines: AsyncIterator[bytes], writer: asyncio.StreamWriter) -> None:
    try:
        async for line in lines:
            # Agents print the odd log line where only messages belong.
            if line.lstrip().startswith(b"{"):
                writer.write(line)
                await writer.drain()
    except MessageTooLong:
        _logger.error("a message over the size limit")
    except (ConnectionError, RuntimeError):
        pass  # the receiver went away


def _parse(line: bytes) -> JsonObject:
    try:
        message = json.loads(line)
    except (ValueError, RecursionError):
        return {}
    return message if isinstance(message, dict) else {}


def _encode(message: JsonObject) -> bytes:
    return json.dumps(message, separators=(",", ":")).encode("ascii") + b"\n"
