"""The bodies of the runner's ``POST /v1/sessions/{id}/events`` calls to a harness.

See :mod:`omnigent.acp.http_facade`, which answers them.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from omnigent.server.schemas import CreateResponseRequest, ElicitationResult


class MessageEvent(BaseModel):
    """
    Downward ``message`` event — start a new turn or steer an in-flight one.

    A ``message`` arriving while no turn is in flight starts a fresh
    turn (the scaffold allocates a ``response_id`` and runs
    ``run_turn``). A ``message`` arriving while a turn is in flight
    is enqueued onto that turn's injection queue (the harness
    delivers it to ``run_turn`` via :meth:`TurnContext.next_injection`).
    The harness has at most one in-flight turn per conversation, so
    no explicit turn id is needed on the wire.

    Extra fields are accepted (``model_config = extra="allow"``) so
    the runner can pass through optional knobs that
    :class:`CreateResponseRequest` understands (``instructions``,
    ``conversation``, ``reasoning``, ``context_management``,
    ``tools``, ignored-but-tolerated controls like ``temperature``)
    without forcing this schema to mirror every field individually.

    :param type: Event discriminator; always ``"message"``.
    :param role: Always ``"user"`` for downward messages — assistant
        messages flow upward via the runner→server persistence
        channel, not through this endpoint. Constrained at the
        type level so a stray ``role: "assistant"`` POST fails 422
        rather than silently starting a turn with bad provenance.
    :param content: The message body. Either a plain string
        shorthand (converted to a single ``input_text`` block on
        the way to ``run_turn``) or a list of content blocks,
        e.g. ``[{"type": "input_text", "text": "Hello"}]``.
    :param model: Agent name to invoke, e.g. ``"research-agent"``.
        Threaded into the synthesized :class:`CreateResponseRequest`
        so the initial / terminal :class:`ResponseObject` carries
        a real model identifier (no empty-string sentinel per the
        project's anti-pattern checklist).
    :param previous_response_id: Optional id of the prior response
        in the conversation thread. The scaffold today uses a
        match against the in-flight ``response_id`` as the
        injection signal; passing it here keeps that path open
        during the migration window. Spec long-term: any
        ``message`` while a turn is in flight is steering, no
        explicit correlation id needed — once all callers stop
        sending it, this field can be dropped.
    """

    type: Literal["message"]
    role: Literal["user"]
    content: str | list[dict[str, Any]]
    model: str
    previous_response_id: str | None = None
    # Allow runner-side passthrough of CreateResponseRequest fields
    # (instructions, conversation, reasoning, context_management,
    # tools, plus the ignored-but-tolerated controls). Forwarded
    # verbatim into the synthesized CreateResponseRequest by
    # :meth:`MessageEvent.to_create_request`.
    model_config = ConfigDict(extra="allow")

    def to_create_request(self) -> CreateResponseRequest:
        """
        Synthesize a :class:`CreateResponseRequest` from this event.

        Maps ``content`` → ``input`` and forwards every extra field
        verbatim. Used by the scaffold's ``/events`` handler to
        adapt the wire shape onto :class:`AcpHarnessTransport`.

        :returns: A populated :class:`CreateResponseRequest` ready
            to hand off to :class:`AcpHarnessTransport`.
        """
        # ``model_dump`` includes extras; rename ``content`` →
        # ``input`` and drop the discriminator + role fields the
        # legacy schema doesn't carry.
        payload = self.model_dump()
        payload.pop("type", None)
        payload.pop("role", None)
        payload["input"] = payload.pop("content")
        return CreateResponseRequest(**payload)


class InterruptEvent(BaseModel):
    """
    Downward ``interrupt`` event — cancel the in-flight turn.

    The harness has at most one in-flight turn per conversation
    so no turn id is needed on the wire — the scaffold cancels
    the running turn. If no turn is
    in flight, the route 404s — fail loud rather than silently
    accept a no-op cancel so a stray interrupt after a turn ended
    surfaces as an obvious operator error.

    :param type: Event discriminator; always ``"interrupt"``.
    """

    type: Literal["interrupt"]


class ToolResultEvent(BaseModel):
    """
    Downward ``tool_result`` event — deliver a server-dispatched
    tool's output back to the parked turn.

    Resolves the parked Future on the in-flight turn whose
    ``call_id`` matches. Stale ids silently no-op — submit
    results, apply what you can — so benign races (turn
    cancelled mid-event, Future already resolved on a different
    path) don't surface as hard failures upstream.

    :param type: Event discriminator; always ``"tool_result"``.
    :param call_id: The tool call id that this result corresponds
        to, e.g. ``"call_abc123"``. Must match an outstanding
        :meth:`TurnContext.dispatch_tool` Future.
    :param output: The tool's stringified output, e.g.
        ``'["paper1.pdf"]'``.
    """

    type: Literal["tool_result"]
    call_id: str
    output: str


class ApprovalEvent(BaseModel):
    """
    Downward ``approval`` event — reply to an outstanding
    elicitation.

    Resolves the parked Future on whichever in-flight turn
    registered the elicitation. Single-shot — an unknown
    ``elicitation_id`` is a hard 404 because the URL path's
    correlation token must match an outstanding elicitation.

    Wire shape mirrors MCP's ``elicitation/create`` response per
    Principle 8 — same ``action`` + ``content`` fields as
    :class:`ElicitationResult`.

    :param type: Event discriminator; always ``"approval"``.
    :param elicitation_id: Correlation id from the prior
        ``approval_required`` upward event,
        e.g. ``"elicit_abc123"``.
    :param action: User action per MCP semantics.
        ``"accept"`` = approved, ``"decline"`` = explicit refusal,
        ``"cancel"`` = dismissed.
    :param content: Optional form data when ``action == "accept"``
        and the prompt requested fields. Values restricted to JSON
        scalars and string lists, mirroring MCP.
    """

    type: Literal["approval"]
    elicitation_id: str
    action: Literal["accept", "decline", "cancel"]
    content: dict[str, str | int | float | bool | list[str] | None] | None = None

    def to_elicitation_result(self) -> ElicitationResult:
        """
        Adapt this event onto the legacy :class:`ElicitationResult`.

        :returns: An :class:`ElicitationResult` with the same
            ``action`` / ``content`` so
            the client can resolve the parked request.
        """
        return ElicitationResult(action=self.action, content=self.content)


class PolicyVerdictEvent(BaseModel):
    """
    Downward ``policy_verdict`` event — deliver a policy evaluation
    result back to the parked turn.

    Resolves the parked Future on whichever in-flight turn has a
    matching ``evaluation_id``. Stale ids silently no-op — same
    semantics as :class:`ToolResultEvent`.

    :param type: Event discriminator; always ``"policy_verdict"``.
    :param evaluation_id: Correlation id from the prior
        ``policy_evaluation.requested`` upward event,
        e.g. ``"poleval_abc123"``.
    :param action: Proto-style verdict string, e.g.
        ``"POLICY_ACTION_ALLOW"`` or ``"POLICY_ACTION_DENY"``.
    :param reason: Human-readable reason from the policy engine,
        e.g. ``"Denied by cost-limit policy"``. ``None`` on ALLOW.
    :param data: Optional data dict from content-rewriting
        policies. ``None`` when the policy does not rewrite.
    """

    type: Literal["policy_verdict"]
    evaluation_id: str
    action: str
    reason: str | None = None
    data: dict[str, Any] | None = None


# Discriminated union of every downward event the harness accepts on
# ``POST /v1/sessions/{conversation_id}/events``. FastAPI / Pydantic
# v2 dispatches by the ``type`` field at request-validation time;
# unknown values raise 422 (fail-loud per
# ``designs/DESIGN_PRINCIPLES.md``).
InboundEventRequest = Annotated[
    MessageEvent | InterruptEvent | ToolResultEvent | ApprovalEvent | PolicyVerdictEvent,
    Field(discriminator="type"),
]
