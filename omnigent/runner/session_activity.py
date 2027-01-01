"""Follow agents that take messages at any time and work between turns.

Such a harness reports its background work in each turn's stream. From the first
report on, one activity stream per session stays open to the harness, and carries
what happens with no turn open: late tool outputs, changes in background work, and
the agent starting work that needs a turn. Other harnesses never report activity,
so nothing is opened for them.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator, Callable, Mapping
from typing import Any
from urllib.parse import quote

import httpx

from omnigent.server.schemas import HarnessSessionActivityEvent

_logger = logging.getLogger(__name__)

_JsonObject = dict[str, Any]  # type: ignore[explicit-any]

EVENT_TYPE = "harness.session_activity"

# What a turn the agent starts shares with the last one a message started: its
# agent, model and settings, never its content or delivery ids.
_TURN_SETTINGS = (
    "agent_id",
    "agent_revision",
    "caller_user_id",
    "conversation_id",
    "has_mcp_servers",
    "harness_override",
    "instructions",
    "model",
    "model_override",
    "reasoning",
    "tools",
    "type",
)


class SessionActivityFollower:
    """Track each such session, and hand its between-turn events to the runner."""

    def __init__(
        self,
        *,
        report_background: Callable[[str, list[_JsonObject], bool], None],
        publish: Callable[[str, _JsonObject], None],
        check_next_turn: Callable[[str], None],
    ) -> None:
        """
        :param report_background: Receives a session's running background work, and
            whether its agent still takes messages at any time.
        :param publish: Receives an event that belongs to no open turn.
        :param check_next_turn: Called when a session may be able to start a turn.
        """
        self._report_background = report_background
        self._publish = publish
        self._check_next_turn = check_next_turn
        # Each session's open stream, with the harness client it reads from.
        self._streams: dict[str, tuple[httpx.AsyncClient, asyncio.Task[None]]] = {}
        self._background: dict[str, list[_JsonObject]] = {}
        self._turn_settings: dict[str, _JsonObject] = {}
        self._wanting_turn: set[str] = set()

    def follows(self, session_id: str) -> bool:
        """Whether the session's agent takes messages at any time."""
        return session_id in self._streams

    def background_ids(self, session_id: str) -> set[str]:
        """The ids of the session's running background work; a tool call's is its call id."""
        return {task["id"] for task in self._background.get(session_id, ()) if "id" in task}

    def wants_turn(self, session_id: str) -> bool:
        """Whether the agent has started work that no turn carries yet."""
        return session_id in self._wanting_turn

    def take_turn(self, session_id: str) -> _JsonObject | None:
        """Claim the turn the agent needs; its message has no content to deliver."""
        if session_id not in self._wanting_turn:
            return None
        self._wanting_turn.discard(session_id)
        return {**self._turn_settings.get(session_id, {}), "content": []}

    def observe_turn(
        self,
        session_id: str,
        event: Mapping[str, Any],  # type: ignore[explicit-any]
        *,
        client: httpx.AsyncClient,
        turn: Mapping[str, Any],  # type: ignore[explicit-any]
    ) -> None:
        """Take a report from an open turn, which also carries any work the agent began."""
        self._wanting_turn.discard(session_id)
        self._turn_settings[session_id] = {key: turn[key] for key in _TURN_SETTINGS if key in turn}
        previous = self._streams.get(session_id)
        if previous is None or previous[0] is not client:
            if previous is not None:
                previous[1].cancel()
            stream = asyncio.create_task(
                self._follow(session_id, client), name=f"session-activity-{session_id}"
            )
            self._streams[session_id] = (client, stream)
        self._observe(session_id, event)

    def _observe(self, session_id: str, event: Mapping[str, Any]) -> None:  # type: ignore[explicit-any]
        report = HarnessSessionActivityEvent.model_validate(event)
        if report.background_tasks is not None:
            tasks = [task.model_dump(exclude_none=True) for task in report.background_tasks]
            self._background[session_id] = tasks
            self._report_background(session_id, tasks, True)
        if report.needs_turn:
            self._wanting_turn.add(session_id)
            self._check_next_turn(session_id)

    async def _follow(self, session_id: str, client: httpx.AsyncClient) -> None:
        try:
            async for event in _activity_events(session_id, client):
                if event.get("type") == EVENT_TYPE:
                    self._observe(session_id, event)
                else:
                    self._publish(session_id, event)
        except (httpx.HTTPError, RuntimeError) as exc:
            # The harness went away, or its client was closed with it.
            _logger.info(
                "Activity stream ended: %s",
                type(exc).__name__,
                extra={"session_id": session_id},
            )
        except Exception:
            _logger.exception("Activity stream failed", extra={"session_id": session_id})
        # Not reached when cancelled: the session was deleted or has a new harness.
        self._streams.pop(session_id, None)
        self._wanting_turn.discard(session_id)
        self._background.pop(session_id, None)
        self._report_background(session_id, [], False)

    def resync(self) -> None:
        """Report every session again, for a server that may have restarted."""
        for session_id, tasks in self._background.items():
            self._report_background(session_id, tasks, True)

    def forget(self, session_id: str) -> None:
        """Drop a deleted session."""
        stream = self._streams.pop(session_id, None)
        if stream is not None:
            stream[1].cancel()
        self._background.pop(session_id, None)
        self._turn_settings.pop(session_id, None)
        self._wanting_turn.discard(session_id)


async def _activity_events(
    session_id: str, client: httpx.AsyncClient
) -> AsyncIterator[_JsonObject]:
    url = f"/v1/sessions/{quote(session_id, safe='')}/activity"
    async with client.stream("GET", url, timeout=None) as response:
        response.raise_for_status()
        async for line in response.aiter_lines():
            if line.startswith("data:"):
                event = json.loads(line[len("data:") :])
                if isinstance(event, dict):
                    yield event
