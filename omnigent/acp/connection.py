"""JSON-RPC 2.0 over a byte stream, one message per line, as ACP frames it.

Symmetric: a client and an agent each hold one :class:`JsonRpcConnection`.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

from omnigent.acp.protocol import (
    CANCEL_REQUEST,
    INTERNAL_ERROR,
    INVALID_REQUEST,
    METHOD_NOT_FOUND,
    PARSE_ERROR,
    REQUEST_CANCELLED,
)

_logger = logging.getLogger(__name__)

JsonObject = dict[str, Any]

# A turn carries the conversation, images included, so a line can be large. The
# cap only stops an agent that never ends its line from filling memory.
MAX_MESSAGE_BYTES = 256 * 1024 * 1024
_READ_CHUNK_BYTES = 256 * 1024


class JsonRpcError(Exception):
    """An error response, received or to be sent."""

    def __init__(self, code: int, message: str, data: object = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.data = data

    def to_object(self) -> JsonObject:
        error: JsonObject = {"code": self.code, "message": self.message}
        if self.data is not None:
            error["data"] = self.data
        return error


class ConnectionClosed(ConnectionError):
    """The peer is gone, so a request sent to it has no answer."""


class MessageTooLong(ValueError):
    """The peer sent a line over the size limit."""


class JsonRpcConnection:
    """One peer of a JSON-RPC connection.

    Messages are handled in the order they arrive. A notification is handled to
    completion before the next message is read; a request handler runs in that
    order up to its first ``await`` and then concurrently.

    :param on_request: Returns the result of a request from the peer, or raises
        :class:`JsonRpcError`. The peer cancelling its request cancels the handler,
        which may still return a result, as ACP asks of a permission request.
    :param on_notification: Handles a notification from the peer.
    :param name: Names the peer in log lines.
    """

    def __init__(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        *,
        on_request: Callable[[str, JsonObject], Awaitable[object]],
        on_notification: Callable[[str, JsonObject], None],
        name: str = "peer",
        max_message_bytes: int = MAX_MESSAGE_BYTES,
    ) -> None:
        self._reader = reader
        self._writer = writer
        self._on_request = on_request
        self._on_notification = on_notification
        self._name = name
        self._max_message_bytes = max_message_bytes
        self._next_id = 0
        self._pending: dict[int, asyncio.Future[Any]] = {}
        self._handlers: dict[str | int, asyncio.Task[None]] = {}
        self._closed = asyncio.Event()
        self._read_task: asyncio.Task[None] | None = None

    def start(self) -> None:
        """Start reading. Separate from construction so the owner can finish wiring."""
        self._read_task = asyncio.create_task(self._read_loop(), name=f"acp-read:{self._name}")

    @property
    def closed(self) -> bool:
        return self._closed.is_set()

    async def wait_closed(self) -> None:
        await self._closed.wait()

    async def request(self, method: str, params: JsonObject) -> Any:
        """Send a request and return its result.

        Cancelling the caller tells the peer to stop (``$/cancel_request``).

        :raises JsonRpcError: The peer answered with an error.
        :raises ConnectionClosed: The peer went away before it answered.
        """
        self._next_id += 1
        request_id = self._next_id
        future: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
        self._pending[request_id] = future
        try:
            self._write({"jsonrpc": "2.0", "id": request_id, "method": method, "params": params})
            await self.drain()
            return await future
        except asyncio.CancelledError:
            if not self.closed:
                with contextlib.suppress(ConnectionClosed):
                    self.notify(CANCEL_REQUEST, {"requestId": request_id})
            raise
        finally:
            self._pending.pop(request_id, None)

    def notify(self, method: str, params: JsonObject) -> None:
        """Queue a notification. Never blocks, so callers keep their send order.

        :raises ConnectionClosed: The connection has ended.
        """
        self._write({"jsonrpc": "2.0", "method": method, "params": params})

    async def drain(self) -> None:
        """Wait until the peer has caught up with what was sent."""
        try:
            await self._writer.drain()
        except (ConnectionError, RuntimeError) as exc:
            raise ConnectionClosed(f"{self._name} closed the connection") from exc

    async def close(self) -> None:
        """End the connection: fail pending requests and stop running handlers."""
        self._shut()
        read_task = self._read_task
        if read_task is not None and read_task is not asyncio.current_task():
            read_task.cancel()
            await asyncio.gather(read_task, return_exceptions=True)
        with contextlib.suppress(Exception):
            await self._writer.wait_closed()

    def _shut(self) -> None:
        if self._closed.is_set():
            return
        self._closed.set()
        for future in self._pending.values():
            if not future.done():
                future.set_exception(ConnectionClosed(f"{self._name} closed the connection"))
        for task in self._handlers.values():
            task.cancel()
        with contextlib.suppress(Exception):
            self._writer.close()

    def _write(self, message: JsonObject) -> None:
        if self.closed or self._writer.is_closing():
            raise ConnectionClosed(f"{self._name} closed the connection")
        # ASCII output keeps lone surrogates, which UTF-8 cannot carry, intact.
        self._writer.write(json.dumps(message, separators=(",", ":")).encode("ascii") + b"\n")

    async def _read_loop(self) -> None:
        try:
            async for line in read_lines(self._reader, self._max_message_bytes):
                self._handle_line(line)
        except MessageTooLong:
            _logger.error("%s sent a message over the size limit", self._name)
        except (ConnectionError, OSError):
            _logger.debug("reading from %s failed", self._name, exc_info=True)
        finally:
            self._shut()

    def _handle_line(self, line: bytes) -> None:
        if not line.strip():
            return
        try:
            message = json.loads(line)
        except (ValueError, RecursionError):
            _logger.warning("%s sent a line that is not JSON: %r", self._name, line[:200])
            self._respond_error(None, JsonRpcError(PARSE_ERROR, "Parse error"))
            return
        if not isinstance(message, dict):
            self._respond_error(None, JsonRpcError(INVALID_REQUEST, "Invalid request"))
            return
        method = message.get("method")
        if not isinstance(method, str):
            self._handle_response(message)
            return
        params = message.get("params")
        params = params if isinstance(params, dict) else {}
        if "id" not in message:
            self._handle_notification(method, params)
            return
        request_id = message["id"]
        if not isinstance(request_id, (str, int)) or isinstance(request_id, bool):
            self._respond_error(None, JsonRpcError(INVALID_REQUEST, "Invalid request id"))
            return
        task = asyncio.Task(
            self._run_request(request_id, method, params),
            loop=asyncio.get_running_loop(),
            name=f"acp:{method}",
            eager_start=True,
        )
        if not task.done():
            self._handlers[request_id] = task
            task.add_done_callback(lambda _task: self._handlers.pop(request_id, None))

    def _handle_response(self, message: JsonObject) -> None:
        response_id = message.get("id")
        future = self._pending.get(response_id) if isinstance(response_id, int) else None
        if future is None or future.done():
            return
        error = message.get("error")
        if isinstance(error, dict):
            code = error.get("code")
            future.set_exception(
                JsonRpcError(
                    code if isinstance(code, int) else INTERNAL_ERROR,
                    str(error.get("message") or "Unknown error"),
                    error.get("data"),
                )
            )
        elif "result" in message:
            future.set_result(message["result"])
        else:
            future.set_exception(JsonRpcError(INVALID_REQUEST, "Response without a result"))

    def _handle_notification(self, method: str, params: JsonObject) -> None:
        if method == CANCEL_REQUEST:
            request_id = params.get("requestId")
            task = self._handlers.get(request_id) if isinstance(request_id, (str, int)) else None
            if task is not None:
                task.cancel()
            return
        try:
            self._on_notification(method, params)
        except Exception:
            _logger.exception("handling %s from %s failed", method, self._name)

    async def _run_request(self, request_id: str | int, method: str, params: JsonObject) -> None:
        try:
            result = await self._on_request(method, params)
        except asyncio.CancelledError:
            self._respond_error(request_id, JsonRpcError(REQUEST_CANCELLED, "Request cancelled"))
        except JsonRpcError as exc:
            self._respond_error(request_id, exc)
        except Exception as exc:
            _logger.exception("answering %s from %s failed", method, self._name)
            self._respond_error(request_id, JsonRpcError(INTERNAL_ERROR, str(exc) or "Failed"))
        else:
            with contextlib.suppress(ConnectionClosed):
                self._write({"jsonrpc": "2.0", "id": request_id, "result": result})

    def _respond_error(self, request_id: str | int | None, error: JsonRpcError) -> None:
        with contextlib.suppress(ConnectionClosed):
            self._write({"jsonrpc": "2.0", "id": request_id, "error": error.to_object()})


async def read_lines(
    reader: asyncio.StreamReader, max_bytes: int = MAX_MESSAGE_BYTES
) -> AsyncIterator[bytes]:
    """The lines of *reader*, each with its newline.

    :raises MessageTooLong: A line grew past *max_bytes*.
    """
    buffer = bytearray()
    searched = 0
    while chunk := await reader.read(_READ_CHUNK_BYTES):
        buffer += chunk
        start = 0
        while (end := buffer.find(b"\n", max(start, searched))) >= 0:
            yield bytes(buffer[start : end + 1])
            start = end + 1
        del buffer[:start]
        searched = len(buffer)
        if searched > max_bytes:
            raise MessageTooLong


def method_not_found(method: str) -> JsonRpcError:
    """The answer to a method the receiver does not implement."""
    return JsonRpcError(METHOD_NOT_FOUND, "Method not found", {"method": method})
