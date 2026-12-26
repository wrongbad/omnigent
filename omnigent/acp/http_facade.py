"""The runner's harness client: its HTTP calls, answered by an :class:`AcpClient`.

The runner was written against a per-harness HTTP endpoint. That endpoint is gone from
the harness processes, which speak ACP v2; this transport keeps the runner's calls
working, in process, until they are calls to :class:`AcpClient` themselves.

- ``POST /v1/sessions/{id}/events`` with a ``message`` starts a turn and streams it as
  SSE, or steers the running one (204). ``interrupt``, ``tool_result``, ``approval`` and
  ``policy_verdict`` answer 204. ``agent_turn`` streams a turn the agent started.
- ``GET .../mcp-status`` and ``POST .../mcp-reconnect`` read the harness's MCP servers.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from collections.abc import AsyncIterator
from typing import Any

import httpx
from pydantic import ValidationError

from omnigent.acp import extension as ext
from omnigent.acp import protocol as acp
from omnigent.acp.client import AcpClient, NoActiveTurn
from omnigent.acp.connection import ConnectionClosed, JsonObject, JsonRpcError
from omnigent.acp.turns import Turn
from omnigent.automation_permissions import FACTORY_ROLE_AUTOMATION_HEADER
from omnigent.server.schemas import CreateResponseRequest, ElicitationResult, HarnessStreamEvent

_logger = logging.getLogger(__name__)

_SESSION_PATH = re.compile(r"^/v1/sessions/([^/]+)/(events|mcp-status|mcp-reconnect)$")
_INTERRUPT_STATUS = {"interrupted": 204, "already_finished": 200, "not_running": 404}


class AcpHarnessTransport(httpx.AsyncBaseTransport):
    """An httpx transport whose requests an ACP v2 agent answers."""

    def __init__(self, client: AcpClient) -> None:
        self.acp = client

    async def aclose(self) -> None:
        await self.acp.close()

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        try:
            return await self._route(request)
        except ConnectionClosed as exc:
            raise httpx.RemoteProtocolError(str(exc), request=request) from exc
        except (ConnectionError, FileNotFoundError) as exc:
            raise httpx.ConnectError(str(exc), request=request) from exc
        except TimeoutError as exc:
            raise httpx.ReadTimeout("the harness did not answer", request=request) from exc
        except JsonRpcError as exc:
            return _refusal(exc)

    async def _route(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/health":
            return _reply(200, {"status": "ok"})
        match = _SESSION_PATH.match(path)
        if match is None:
            return _reply(404, {"detail": "Not Found"})
        conversation_id, action = match.groups()
        if conversation_id != self.acp.conversation_id:
            return _error(
                404,
                "not_found",
                f"conversation {conversation_id!r} not served by this harness "
                f"(bound to {self.acp.conversation_id!r})",
            )
        if action == "mcp-status":
            return _mcp_reply(await self.acp.mcp(ext.MCP_STATUS))
        try:
            body = json.loads(await request.aread())
        except ValueError:
            body = None
        body = body if isinstance(body, dict) else {}
        if action == "mcp-reconnect":
            name = body.get("name")
            return _mcp_reply(
                await self.acp.mcp(ext.MCP_RECONNECT, name if isinstance(name, str) else None)
            )
        return await self._event(request, body)

    async def _event(self, request: httpx.Request, body: JsonObject) -> httpx.Response:
        match body.get("type"):
            case "message":
                return await self._message(request, body)
            case "agent_turn":
                turn = self.acp.claim_turn()
                if turn is None:
                    return _error(409, "conflict", "the agent started no turn")
                return self._stream(request, turn)
            case "interrupt":
                try:
                    outcome = await self.acp.interrupt()
                except NoActiveTurn:
                    outcome = "not_running"
                if outcome == "not_running":
                    return _error(404, "not_found", "no in-flight turn to interrupt")
                return _reply(_INTERRUPT_STATUS.get(outcome, 503))
            case "tool_result" if _has_strings(body, "call_id", "output"):
                self.acp.give_tool_output(body["call_id"], body["output"])
                return _reply(204)
            case "policy_verdict" if _has_strings(body, "evaluation_id", "action"):
                verdict = {key: body[key] for key in ("action", "reason", "data") if key in body}
                if not self.acp.give_verdict(body["evaluation_id"], verdict):
                    # A dropped verdict leaves its turn parked until the eval timeout.
                    _logger.warning(
                        "Policy verdict %s matched no pending evaluation", body["evaluation_id"]
                    )
                return _reply(204)
            case "approval" if _has_strings(body, "elicitation_id", "action"):
                try:
                    answer = ElicitationResult(action=body["action"], content=body.get("content"))
                except ValidationError as exc:
                    return _reply(422, {"detail": exc.errors(include_url=False)})
                if self.acp.give_answer(body["elicitation_id"], answer):
                    return _reply(204)
                return _error(
                    404, "not_found", f"no outstanding elicitation {body['elicitation_id']!r}"
                )
        return _reply(422, {"detail": f"invalid {body.get('type')!r} event"})

    async def _message(self, request: httpx.Request, body: JsonObject) -> httpx.Response:
        payload = {key: value for key, value in body.items() if key not in ("type", "role")}
        payload["input"] = payload.pop("content", None)
        try:
            CreateResponseRequest.model_validate(payload)
        except ValidationError as exc:
            return _reply(422, {"detail": exc.errors(include_url=False, include_input=False)})
        if self.acp.active_turn is not None:
            await self.acp.steer(payload)
            return _reply(204)
        if payload.get("injection_id") is not None:
            # The runner keeps the message buffered for its continuation turn, so a turn
            # started here would run unseen.
            return _error(409, "conflict", "no active turn to inject into")
        if payload.get("model") is None:
            return _error(400, "invalid_input", "model is required when starting a new turn")
        factory_role = request.headers.get(FACTORY_ROLE_AUTOMATION_HEADER) == "true"
        turn = await self.acp.start_turn(payload, factory_role=factory_role)
        return self._stream(request, turn)

    def _stream(self, request: httpx.Request, turn: Turn) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream; charset=utf-8"},
            stream=_TurnStream(self.acp, turn, request),
        )


class _TurnStream(httpx.AsyncByteStream):
    """A turn as SSE. Closing it early stops the turn."""

    def __init__(self, client: AcpClient, turn: Turn, request: httpx.Request) -> None:
        self._client = client
        self._turn = turn
        self._request = request
        self._complete = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        try:
            async for event in self._turn.events():
                yield _sse(event)
        except ConnectionClosed as exc:
            raise httpx.RemoteProtocolError(str(exc), request=self._request) from exc
        self._complete = True

    async def aclose(self) -> None:
        if not self._complete:
            await asyncio.shield(self._client.abandon(self._turn))


def _sse(event: HarnessStreamEvent) -> bytes:
    payload = event.model_dump_json(exclude_none=True)
    return f"event: {event.type}\ndata: {payload}\n\n".encode()


def _reply(status: int, content: object = None) -> httpx.Response:
    return httpx.Response(status) if content is None else httpx.Response(status, json=content)


def _error(status: int, code: str, message: str) -> httpx.Response:
    return _reply(status, {"error": {"code": code, "message": message}})


def _refusal(exc: JsonRpcError) -> httpx.Response:
    status = {
        acp.INVALID_PARAMS: 400,
        acp.REQUEST_CANCELLED: 409,
        acp.RESOURCE_NOT_FOUND: 404,
        acp.AUTHENTICATION_REQUIRED: 401,
    }.get(exc.code, 502)
    code = exc.data.get("code") if isinstance(exc.data, dict) else None
    return _error(status, str(code or "harness_error"), exc.message)


def _mcp_reply(result: JsonObject | None) -> httpx.Response:
    if result is None:
        return _reply(
            404, {"error": "unsupported", "detail": "This harness does not report MCP status."}
        )
    return _reply(int(result.get("status") or 502), result.get("body"))


def _has_strings(body: dict[str, Any], *names: str) -> bool:
    return all(isinstance(body.get(name), str) for name in names)
