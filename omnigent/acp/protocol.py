"""The parts of ACP v2 that Omnigent uses, by name.

The schema these come from is pinned in ``tests/acp/schema``; the tests hold every
message either side sends against it.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

PROTOCOL_VERSION = 2

# Client to agent.
INITIALIZE = "initialize"
SESSION_NEW = "session/new"
SESSION_LIST = "session/list"
SESSION_RESUME = "session/resume"
SESSION_CLOSE = "session/close"
SESSION_PROMPT = "session/prompt"
SESSION_CANCEL = "session/cancel"
SET_CONFIG_OPTION = "session/set_config_option"

# Agent to client.
SESSION_UPDATE = "session/update"
REQUEST_PERMISSION = "session/request_permission"
CREATE_ELICITATION = "elicitation/create"

# Either way.
CANCEL_REQUEST = "$/cancel_request"

PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603
AUTHENTICATION_REQUIRED = -32000
RESOURCE_NOT_FOUND = -32002
UNSUPPORTED_PROTOCOL_VERSION = -32022
REQUEST_CANCELLED = -32800

# state_update: ``state``, and the stop reasons Omnigent reports.
STATE_RUNNING = "running"
STATE_IDLE = "idle"
STATE_REQUIRES_ACTION = "requires_action"
STATE_UNKNOWN = "unknown"
STOP_END_TURN = "end_turn"
STOP_CANCELLED = "cancelled"
STOP_ERROR = "error"

# A tool call in one of these has ended and does not change again.
FINAL_TOOL_STATUSES = frozenset({"completed", "failed", "cancelled"})


def text_block(text: str) -> dict[str, Any]:
    """A text content block."""
    return {"type": "text", "text": text}


def text_of(content: object) -> str:
    """The text of a content block, or of a list of them, other kinds left out."""
    if isinstance(content, Mapping):
        text = content.get("text") if content.get("type") == "text" else None
        return text if isinstance(text, str) else ""
    if isinstance(content, list):
        return "".join(text_of(block) for block in content)
    return ""


def meta_value(message: object, key: str) -> Any:
    """``message._meta[key]``, or ``None`` when either is missing."""
    meta = message.get("_meta") if isinstance(message, Mapping) else None
    return meta.get(key) if isinstance(meta, Mapping) else None
