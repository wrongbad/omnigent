"""An Omnigent message as the content of an ACP prompt.

An ACP agent keeps its own history, so it is sent the latest message, and the earlier
ones as text when its session is new.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from typing import Any, TypeAlias

_logger = logging.getLogger(__name__)

JsonObject: TypeAlias = dict[str, Any]  # type: ignore[explicit-any]


def _inline_text_file_data(file_data: object) -> str:
    """Decode a text ``input_file`` ``file_data`` data URI into inline text.

    ``input_file`` blocks may carry a ``data:<mime>;base64,<payload>`` URI. Text
    files are decoded so the model sees their content; binary files (PDF, images)
    can't be inlined and return ``""``. A bare, non-data-URI string is treated as
    already-inline text.
    """
    if not isinstance(file_data, str) or not file_data:
        return ""
    if not file_data.startswith("data:"):
        return file_data
    try:
        import base64

        meta, b64 = file_data.split(",", 1)
        mime = meta.split(";")[0].replace("data:", "")
        if not mime.startswith("text/"):
            return ""
        return base64.b64decode(b64).decode("utf-8", errors="replace")
    except Exception:  # noqa: BLE001 — best-effort; never break a turn on a bad URI
        return ""


def _parse_image_data_uri(data_uri: object) -> tuple[str, str] | None:
    """Split an ``image/*`` ``data:`` URI into ``(mime_type, base64_payload)``.

    Returns ``None`` for anything that isn't an inline ``image/*`` data URI
    (external URLs are never fetched — SSRF).
    """
    if not isinstance(data_uri, str) or not data_uri.startswith("data:"):
        return None
    try:
        meta, payload = data_uri.split(",", 1)
    except ValueError:
        return None
    mime = meta.split(";")[0].replace("data:", "")
    if not mime.startswith("image/") or not payload:
        return None
    return mime, payload


def image_blocks(content: object) -> list[JsonObject]:
    """Build ACP ``image`` prompt blocks from a message's ``input_image`` blocks."""
    out: list[JsonObject] = []
    if not isinstance(content, list):
        return out
    for block in content:
        if not isinstance(block, dict) or block.get("type") != "input_image":
            continue
        parsed = _parse_image_data_uri(block.get("image_url") or block.get("file_data"))
        if parsed:
            mime, data = parsed
            out.append({"type": "image", "mimeType": mime, "data": data})
    return out


def text_from_blocks(
    blocks: list[object],
    *,
    emit_image_marker: bool = False,
) -> str:
    """Extract prompt text from a Responses-API content-block list.

    ACP's ``session/prompt`` text part is plain text, so each block is folded:
    ``input_text``/``output_text``/``text`` verbatim; ``input_file`` inlined
    (fenced) when the runner resolved it to a text data URI, else a marker;
    ``input_image`` as a marker only when *emit_image_marker* is set.
    """
    parts: list[str] = []
    for block in blocks:
        if not isinstance(block, dict):
            continue
        btype = block.get("type")
        if btype in ("input_text", "output_text", "text"):
            text = block.get("text")
            if isinstance(text, str) and text:
                parts.append(text)
        elif btype == "input_file":
            name = block.get("filename") or block.get("file_id") or "file"
            inlined = _inline_text_file_data(block.get("file_data"))
            if inlined:
                parts.append(f"--- attached file: {name} ---\n{inlined}\n--- end of {name} ---")
            else:
                parts.append(f"[attached file: {name}]")
        elif btype == "input_image" and emit_image_marker:
            name = block.get("filename") or block.get("file_id")
            parts.append(f"[attached image: {name}]" if name else "[attached image]")
    return "\n".join(parts)


def history_prefix(prior: Sequence[object]) -> str:
    """Serialize prior conversation turns into a text prefix.

    On a *fresh* ACP session (the first turn of a newly spawned/respawned
    process, or after a session reset) the agent holds none of the earlier
    conversation. Since :meth:`run_turn` normally sends only the latest user
    turn, we'd lose everything before the switch. Replaying the transcript as
    a labeled ``role: content`` block restores that context.
    """
    lines = ["Conversation so far:"]
    for msg in prior:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role", "user")).replace("_", " ")
        raw = msg.get("content")
        if raw is None:
            content = ""
        elif isinstance(raw, str):
            content = raw
        elif isinstance(raw, list):
            content = text_from_blocks(raw, emit_image_marker=True)
        else:
            content = json.dumps(raw, ensure_ascii=True)
        lines.append(f"{role}: {content}")
    lines.append("")
    lines.append("Respond to the latest user message, using the conversation above as context.")
    return "\n".join(lines)


def select_option_values(options: object) -> list[tuple[str, str]]:
    """``(value, name)`` pairs from a select config option, flattening groups."""
    pairs: list[tuple[str, str]] = []
    for option in options if isinstance(options, list) else []:
        if not isinstance(option, dict):
            continue
        if isinstance(option.get("options"), list):
            pairs.extend(select_option_values(option["options"]))
            continue
        value, name = option.get("value"), option.get("name")
        if isinstance(value, str) and value:
            pairs.append((value, name if isinstance(name, str) and name else value))
    return pairs


def flat_tool_schemas(
    schemas: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Flatten Chat-Completions ``{"type":"function","function":{...}}`` to inner flat shape.

    Idempotent: schemas with ``"name"`` at top level pass through unchanged.
    """
    flat: list[dict[str, Any]] = []
    for schema in schemas:
        # Flat-form: validate ``name`` is non-empty even on the
        # pass-through branch. The inner SDK's
        # ``_build_mcp_tools`` reads ``schema.get("name")``
        # directly; an entry like ``{"name": ""}`` would slip
        # through and produce the "Tool name cannot be empty"
        # warning + render a phantom MCP tool the LLM can't
        # call. Drop those with the same warning the chat-
        # completions branch uses.
        if "name" in schema:
            name = schema.get("name")
            if not isinstance(name, str) or not name:
                _logger.warning(
                    "skipping flat-form tool schema with empty name: %r",
                    schema,
                )
                continue
            flat.append(schema)
            continue
        function = schema.get("function") or {}
        name = function.get("name")
        if not isinstance(name, str) or not name:
            _logger.warning("skipping tool schema with no name: %r", schema)
            continue
        translated: dict[str, Any] = {"name": name}
        description = function.get("description")
        if isinstance(description, str):
            translated["description"] = description
        parameters = function.get("parameters")
        if isinstance(parameters, dict):
            translated["parameters"] = parameters
        flat.append(translated)
    return flat


def tool_result_object(output: str) -> dict[str, Any]:
    """A tool's output as the object MCP wants: its own, or ``{"result": output}``."""
    try:
        parsed = json.loads(output)
    except (json.JSONDecodeError, TypeError):
        return {"result": output}
    return parsed if isinstance(parsed, dict) else {"result": parsed}
