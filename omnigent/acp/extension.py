"""Omnigent's ACP extension: what a harness needs from the runner and v2 lacks.

Both sides advertise :data:`EXTENSION` in ``capabilities._meta`` during
``initialize``, and neither uses anything here unless the other did. Without it a
session still runs, with less: no Omnigent tools, and no policy verdicts, which an
agent takes as a refusal wherever a missing verdict must fail closed.

Requests the agent sends the client:

- :data:`TOOL_CALL`: run one of Omnigent's own tools.
  ``{sessionId, toolCallId, name, arguments, agent}`` -> ``{output}``
- :data:`POLICY_EVALUATE`: ask for a policy verdict.
  ``{sessionId, evaluationId, phase, data}`` -> ``{action, reason?, data?}``

Notifications the agent sends the client:

- :data:`HEARTBEAT`: the turn is alive, with nothing to report. ``{sessionId, inputHeld?}``
- :data:`MODEL_OPTIONS`: the models the harness offers. ``{sessionId, models}``

Requests the client sends the agent:

- :data:`INTERRUPT`: ``session/cancel`` with an answer. ``{sessionId}`` -> ``{outcome}``
- :data:`MCP_STATUS`, :data:`MCP_RECONNECT`: the harness's own MCP connections.
  ``{sessionId, name?}`` -> ``{running, servers, ...}``

The ``META_*`` keys carry, in ``_meta`` of standard messages, details that v2 has no
field for. A receiver that ignores them loses detail, never meaning.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

EXTENSION = "ai.omnigent/harness"
EXTENSION_VERSION = 1

TOOL_CALL = "_ai.omnigent/tool/call"
POLICY_EVALUATE = "_ai.omnigent/policy/evaluate"
HEARTBEAT = "_ai.omnigent/heartbeat"
MODEL_OPTIONS = "_ai.omnigent/model_options"
INTERRUPT = "_ai.omnigent/session/interrupt"
MCP_STATUS = "_ai.omnigent/mcp/status"
MCP_RECONNECT = "_ai.omnigent/mcp/reconnect"

# The verdicts of POLICY_EVALUATE. Any other answer is no verdict, and never an allow.
POLICY_ACTIONS = frozenset(
    {
        "POLICY_ACTION_ALLOW",
        "POLICY_ACTION_ASK",
        "POLICY_ACTION_DENY",
        "POLICY_ACTION_UNSPECIFIED",
    }
)

# initialize: the per-spawn token, where the transport itself is not private.
META_AUTH_TOKEN = "ai.omnigent/authToken"
# initialize result: how the user configured an agent that the relay launched. The relay
# writes it, and removes whatever the agent itself put there.
META_LAUNCHER = "ai.omnigent/launcher"
# session/new: the conversation the harness process was started for.
META_CONVERSATION_ID = "ai.omnigent/conversationId"
# session/prompt: the whole CreateResponseRequest. ``prompt`` holds the same message as
# any agent reads it; a harness takes its input from here.
META_REQUEST = "ai.omnigent/request"
# state_update idle: the turn's usage and delivery receipts.
META_TURN = "ai.omnigent/turn"
# tool_call_update: who called the tool, and its arguments when not plain JSON.
META_TOOL = "ai.omnigent/tool"
# request_permission and elicitation/create: the approval card's id and fields.
META_ELICITATION = "ai.omnigent/elicitation"
# notice: a retry, as the structured event behind the text.
META_RETRY = "ai.omnigent/retry"
# subagent_update: what the child was asked to do.
META_TASK = "ai.omnigent/task"
# compaction_update: token count, model and the compacted history.
META_COMPACTION = "ai.omnigent/compaction"
# agent_thought_chunk: ``"summary"`` when the text summarizes the reasoning.
META_REASONING = "ai.omnigent/reasoning"
# user_message: the steer the harness took, and whether it could confirm that.
META_STEER = "ai.omnigent/steer"


def advertised(capabilities: object) -> bool:
    """Whether the peer's ``initialize`` capabilities name this extension."""
    meta = capabilities.get("_meta") if isinstance(capabilities, Mapping) else None
    entry = meta.get(EXTENSION) if isinstance(meta, Mapping) else None
    return isinstance(entry, Mapping) and entry.get("version") == EXTENSION_VERSION


def capability_meta() -> dict[str, Any]:
    """The ``capabilities._meta`` entry that advertises this extension."""
    return {EXTENSION: {"version": EXTENSION_VERSION}}
