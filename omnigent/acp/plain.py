"""How Omnigent drives an ACP v2 agent that does not know its extension.

The runner's side of what a bundled harness does for itself: say what the message is in
standard content blocks, judge permission requests, and notice an agent that has gone
silent.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from omnigent.acp import extension as ext
from omnigent.acp import protocol as acp
from omnigent.acp.connection import JsonObject, JsonRpcError
from omnigent.acp.content import (
    flat_tool_schemas,
    history_prefix,
    image_blocks,
    select_option_values,
    text_from_blocks,
)
from omnigent.acp.permissions import PermissionGate, permission_card
from omnigent.inner._acp_omnigent_mcp import OmnigentAcpMcp, bridge_tool_names

if TYPE_CHECKING:
    from omnigent.acp.client import AcpClient

_logger = logging.getLogger(__name__)

_HEARTBEAT_INTERVAL_S = 15.0
_DEFAULT_IDLE_TIMEOUT_S = 3600.0
_MODEL = "model"


@dataclass
class _Verdict:
    action: str


class PlainAgent(PermissionGate):
    """What the client needs to know about an agent, and has to do for it.

    :param name: The agent's name on approval cards and as the model of its own turns.
    :param cwd: Its working directory.
    :param permission_mode: ``"bypassPermissions"`` skips the approval card for a call that
        no policy had an opinion on. Policy still runs.
    :param inject_instructions: Put Omnigent's instructions before the first message.
    :param idle_timeout_s: How long a turn may stay silent. Zero or less: forever.
    """

    def __init__(
        self,
        name: str = "agent",
        *,
        cwd: str | None = None,
        permission_mode: str = "auto",
        inject_instructions: bool = True,
        idle_timeout_s: float = _DEFAULT_IDLE_TIMEOUT_S,
    ) -> None:
        self.model_name = name
        self.cwd = cwd
        self.heartbeat_interval_s = _HEARTBEAT_INTERVAL_S
        self.capabilities: JsonObject = {}
        self.current_model: str | None = None
        self.available_models: list[str] = []  # the only ones to use, when not empty
        self._default_model: str | None = None
        self._inject_instructions = inject_instructions
        self._idle_timeout_s = idle_timeout_s
        self._fresh = True
        self._model_config_id: str | None = None
        self._first_model: str | None = None
        self._permission_mode = permission_mode
        self._permission_cwd = cwd or "."
        self._init_permission_state()
        self._lend_tools = False
        self._mcp = OmnigentAcpMcp(label=name)

    def configure(self, launcher: object) -> None:
        """Take over how the user configured the agent, as its launcher reports it.

        A value of the wrong kind leaves the default, which for permissions is to ask.
        """
        if not isinstance(launcher, dict):
            return
        name, cwd = launcher.get("name"), launcher.get("cwd")
        self.model_name = name if isinstance(name, str) and name else self.model_name
        if isinstance(cwd, str) and cwd:
            self.cwd = self._permission_cwd = cwd
        if launcher.get("permissionMode") == "bypassPermissions":
            self._permission_mode = "bypassPermissions"
        self._inject_instructions = launcher.get("injectInstructions") is not False
        self._lend_tools = launcher.get("omnigentMcp") is True
        idle = launcher.get("idleTimeoutS")
        if isinstance(idle, (int, float)) and not isinstance(idle, bool):
            self._idle_timeout_s = idle
        # The default a cleared pick restores: empty means the agent's own first model.
        default = launcher.get("defaultModel")
        default = launcher.get("model") if default is None else default
        self._default_model = default if isinstance(default, str) and default else None
        models = launcher.get("availableModels")
        self.available_models = [str(m) for m in models] if isinstance(models, list) else []

    def forget(self) -> None:
        """A new session replaces the old one: the next prompt brings the history."""
        self._fresh = True

    # ── Omnigent's tools ───────────────────────────────────────────

    def mcp_servers(
        self, schemas: Sequence[JsonObject], run: Callable[[str, JsonObject], Awaitable[object]]
    ) -> list[JsonObject]:
        """An MCP server that lends the agent the runner's tools, if it can have them.

        :param run: Runs a tool, given its name and arguments.
        """
        session = self.capabilities.get("session")
        transports = session.get("mcp") if isinstance(session, dict) else None
        if not self._lend_tools or not isinstance(transports, dict) or "stdio" not in transports:
            return []
        tools = flat_tool_schemas(list(schemas))
        servers = self._mcp.session_new_servers(
            tools=tools, tool_executor=run, loop=asyncio.get_running_loop()
        )
        self._bridge_tool_names = bridge_tool_names(servers, tools)
        return [{"type": "stdio", **server} for server in servers]

    def is_lent_tool(self, update: JsonObject) -> bool:
        """Whether a tool call is one of Omnigent's, which the runner shows by itself."""
        return any(update.get(key) in self._bridge_tool_names for key in ("name", "title"))

    def close(self) -> None:
        self._mcp.close()

    # ── Prompts ────────────────────────────────────────────────────

    @staticmethod
    def last_user_text(request_input: object) -> str:
        """The latest user message, as text."""
        content = _last_user_message(request_input)[0]
        if isinstance(content, str):
            return content
        return text_from_blocks(content, emit_image_marker=True)

    def prompt(self, body: Mapping[str, Any]) -> list[JsonObject]:
        """The latest user message, with what a new session has not heard before it."""
        content, earlier = _last_user_message(body.get("input"))
        session = self.capabilities.get("session")
        accepts = session.get("prompt") if isinstance(session, dict) else None
        images = image_blocks(content) if isinstance(accepts, dict) and "image" in accepts else []
        text = (
            content
            if isinstance(content, str)
            else text_from_blocks(content, emit_image_marker=not images)
        )
        if self._fresh:
            self._fresh = False
            if earlier:
                text = f"{history_prefix(earlier)}\n\nuser: {text}"
            if self._inject_instructions and body.get("instructions"):
                text = f"{body['instructions']}\n\n{text}"
        blocks: list[JsonObject] = [acp.text_block(text)] if text or not images else []
        return blocks + images

    # ── Models ─────────────────────────────────────────────────────

    def note_config_options(self, options: object) -> list[JsonObject]:
        """Learn the agent's model option; its choices as picker rows."""
        for option in options if isinstance(options, list) else []:
            if not isinstance(option, dict) or option.get("category") != _MODEL:
                continue
            self._model_config_id = str(option.get("configId"))
            current = option.get("currentValue")
            self.current_model = current if isinstance(current, str) else None
            self._first_model = self._first_model or self.current_model
            default = self._default_model or self._first_model
            return [
                {"id": value, "displayName": name, "isDefault": value == default}
                for value, name in select_option_values(option.get("options"))
            ]
        return []

    def model_change(self, wanted: object) -> tuple[str, str] | None:
        """The config option and value that put the next turn on *wanted*, if it is not.

        :raises JsonRpcError: The user's own list of models does not have it.
        """
        model = wanted if isinstance(wanted, str) and wanted else None
        model = model or self._default_model or self._first_model
        if model is None or model == self.current_model:
            return None
        if self.available_models and model not in self.available_models:
            raise JsonRpcError(
                acp.INVALID_PARAMS, f"Model {model!r} is not in this agent's configured list"
            )
        if self._model_config_id is None:
            if self.available_models:
                raise JsonRpcError(acp.INVALID_PARAMS, "the agent offers no choice of model")
            return None
        return self._model_config_id, model

    # ── Silence ────────────────────────────────────────────────────

    def is_stalled(self, last_activity: float) -> bool:
        limit = self._idle_timeout_s
        return limit > 0 and time.monotonic() - last_activity > limit

    def stalled(self) -> JsonObject:
        """The idle update that a silent agent did not send."""
        message = f"the agent reported nothing for {self._idle_timeout_s:.0f}s"
        return {
            "stopReason": acp.STOP_ERROR,
            "error": {"code": acp.INTERNAL_ERROR, "message": message},
        }

    # ── Permissions ────────────────────────────────────────────────

    def note_tool(self, update: JsonObject) -> None:
        """Remember how the agent announced a tool call, for a later permission request."""
        if {"name", "title", "kind", "rawInput", "locations"} & update.keys():
            self._cache_tool_announcement(update, "")

    async def decide_permission(self, client: AcpClient, params: JsonObject) -> JsonObject:
        """The outcome of a permission request. Without a policy verdict, a refusal."""

        async def evaluate(phase: str, data: JsonObject) -> _Verdict:
            try:
                verdict = await client.evaluate_policy(phase, data, f"poleval_{uuid.uuid4().hex}")
            except (Exception, asyncio.CancelledError):  # an interrupt cancels it
                _logger.warning("no policy verdict; the tool call is refused", exc_info=True)
                verdict = None
            action = verdict.get("action") if verdict is not None else None
            known = isinstance(action, str) and action in ext.POLICY_ACTIONS
            return _Verdict(action=str(action) if known else "POLICY_ACTION_DENY")

        async def choose(
            tool_name: str, tool_input: JsonObject, options: Sequence[str]
        ) -> str | None:
            schema = {
                "type": "object",
                "properties": {"answer": {"type": "string", "enum": list(options)}},
                "required": ["answer"],
            }
            card = permission_card(self.model_name, tool_name, tool_input, requested_schema=schema)
            result = await client.ask(f"elicit_{uuid.uuid4().hex}", card)
            answer = (result.content or {}).get("answer") if result.action == "accept" else None
            return answer if isinstance(answer, str) else None

        async def approve(tool_name: str, tool_input: JsonObject) -> bool:
            card = permission_card(self.model_name, tool_name, tool_input)
            result = await client.ask(f"elicit_{uuid.uuid4().hex}", card)
            return bool(result.action == "accept")

        self._policy_evaluator = evaluate
        self._elicitation_choice_handler = choose
        self._elicitation_handler = approve
        request = _as_tool_request(params)
        allow, option_id = await self._decide_permission(request)
        outcome = self._permission_outcome(request, allow=allow, option_id=option_id)
        return dict(outcome["outcome"])


def _last_user_message(request_input: object) -> tuple[str | list[object], list[object]]:
    """The latest user message's content, and the items before it."""
    if isinstance(request_input, str):
        return request_input, []
    items = request_input if isinstance(request_input, list) else []
    for index in range(len(items) - 1, -1, -1):
        item = items[index]
        if isinstance(item, dict) and item.get("role") == "user":
            content = item.get("content")
            earlier = [entry for entry in items[:index] if "role" in entry]
            return content if isinstance(content, (str, list)) else "", earlier
    # Bare content blocks: the whole input is the message.
    return items, []


def _as_tool_request(params: JsonObject) -> JsonObject:
    """A v2 permission request as the tool call it asks about.

    A subject this client does not know leaves no tool call, which the gate refuses.
    """
    subject = params.get("subject")
    subject = subject if isinstance(subject, dict) else {}
    call: JsonObject = {}
    if subject.get("type") == "tool_call" and isinstance(subject.get("toolCall"), dict):
        call = subject["toolCall"]
    elif subject.get("type") == "command":
        call = {
            "kind": "execute",
            "title": subject.get("command"),
            "rawInput": {"command": subject.get("command")},
        }
        if isinstance(subject.get("toolCallId"), str):
            call["toolCallId"] = subject["toolCallId"]
    return {"toolCall": call, "options": params.get("options") or []}
