"""Decide an ACP agent's permission requests: Omnigent's policy, then the user.

Shared by both protocol versions. An agent describes a tool call in several messages,
in its own words; :class:`PermissionGate` keeps what each call was announced as, derives
the canonical tool a policy can judge, and refuses a call it cannot identify.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shlex
from collections.abc import Awaitable, Callable, Sequence
from typing import Any, Protocol, TypeAlias

from omnigent.native.native_policy_hook import decode_json_object_arguments
from omnigent.policies.builtins._shell import SHELL_TOOLS
from omnigent.policies.builtins.safety import NATIVE_WRITE_TOOLS, apply_patch_targets
from omnigent.server.schemas import ElicitationRequestParams

logger = logging.getLogger(__name__)

JsonObject: TypeAlias = dict[str, Any]  # type: ignore[explicit-any]


class _PolicyVerdict(Protocol):
    action: str


_PolicyEvaluator: TypeAlias = Callable[[str, JsonObject], Awaitable[_PolicyVerdict]]


_ElicitationHandler: TypeAlias = Callable[[str, JsonObject], Awaitable[bool]]


# Choice-aware elicitation: offers the agent's own permission options and returns
# the chosen label (``None`` = declined). Optional; falls back to the yes/no form.
_ElicitationChoiceHandler: TypeAlias = Callable[
    [str, JsonObject, Sequence[str]], Awaitable[str | None]
]


# Policy identity comes from protocol fields, not the display title.
# Moves and deletes use write policies.
_ACP_KIND_TOOL_NAMES: dict[str, str] = {
    "execute": "sys_os_shell",  # runs a command
    "edit": "sys_os_edit",  # mutates a file
    "read": "sys_os_read",  # reads a file / data source
    "move": "sys_os_edit",  # renames / moves a file
    "delete": "sys_os_edit",  # removes a file
}


# Canonical tools require their command or filesystem target.
_CANONICAL_TOOL_REQUIRED_ARGS: dict[str, str] = {
    "sys_os_shell": "command",
    "sys_os_edit": "path",
    "sys_os_read": "path",
}


# Path-like argument keys a native-harness rawInput may carry the target under.
_PATH_LIKE_ARG_KEYS: tuple[str, ...] = ("path", "file_path", "notebook_path", "absolute_path")


# Only recognized metadata names identify a tool; rawInput is never an identity.
# Keep this mapping aligned with the shell and write policy families.
_NATIVE_TOOL_CANONICAL: dict[str, str] = {
    **dict.fromkeys(SHELL_TOOLS, "sys_os_shell"),
    **dict.fromkeys(NATIVE_WRITE_TOOLS, "sys_os_edit"),
    "write": "sys_os_edit",
    "edit": "sys_os_edit",
    "write_file": "sys_os_edit",
    "developer__write": "sys_os_edit",
    "developer__edit": "sys_os_edit",
    "developer__text_editor": "sys_os_edit",
    "developer__read_image": "sys_os_read",
    "read": "sys_os_read",
    "Read": "sys_os_read",
    "read_file": "sys_os_read",
}


# Search / listing tools keep their own policy-recognized names instead of the
# single-file read contract: their inputs are pattern / query shaped, and an
# OS-tool approval policy gates them by name. Keep in sync with the search /
# listing families in ``policies/builtins/safety.py``.
_NATIVE_SEARCH_TOOL_NAMES: frozenset[str] = frozenset(
    {"Grep", "Glob", "grep", "glob", "search_files", "developer__tree"}
)


# Move endpoints: the keys an ACP move carries its source and destination under
# beside the ordinary path-like keys.
_MOVE_SOURCE_KEYS: tuple[str, ...] = (*_PATH_LIKE_ARG_KEYS, "source")


_MOVE_DESTINATION_KEYS: tuple[str, ...] = ("destination", "new_path")


# File markers of the apply-patch diff dialect some agents send as edit content.
_APPLY_PATCH_FILE_MARKERS: tuple[str, ...] = (
    "*** Update File: ",
    "*** Add File: ",
    "*** Delete File: ",
    "*** Move to: ",
)


def _machine_tool_candidates(tool_call: JsonObject) -> list[str]:
    """Extract machine names supplied in harness metadata, never raw arguments."""
    meta = tool_call.get("_meta")
    goose = meta.get("goose") if isinstance(meta, dict) else None
    candidates: list[str] = []
    if isinstance(goose, dict):
        inner = goose.get("toolCall")
        meta_tool = (inner.get("toolName") if isinstance(inner, dict) else None) or goose.get(
            "toolName"
        )
        if isinstance(meta_tool, str) and meta_tool:
            candidates.append(meta_tool)
    return candidates


def _patch_text_file_targets(text: str) -> list[str] | None:
    """Collect the targets of a diff or apply-patch text, or None when unreadable.

    Two readers run over the text: the unified reader for ``---`` / ``+++`` and git
    headers, and the shared apply-patch reader for ``*** `` file headers, which
    also reads indented headers.
    """
    parsed = _diff_file_targets(text)
    if parsed is None:
        return None
    return [*parsed, *apply_patch_targets(text)]


def _diff_file_targets(diff: str) -> list[str] | None:
    """Collect diff targets outside hunk bodies, or return None when ambiguous."""
    targets: list[str] = []
    old_left = new_left = 0
    in_hunk = False
    unbounded_hunk = False
    apply_patch_dialect = False
    git_headers = False
    # Split on "\n" only, as the applier does: str.splitlines() also breaks on
    # Unicode separators, so a path is read whole.
    for line in diff.split("\n"):
        if in_hunk:
            if unbounded_hunk:
                if line.startswith("*** "):
                    in_hunk = False
                    unbounded_hunk = False
                else:
                    continue
            elif old_left <= 0 and new_left <= 0:
                in_hunk = False
            elif line.startswith("-"):
                old_left -= 1
                if old_left < 0:
                    return None
            elif line.startswith("+"):
                new_left -= 1
                if new_left < 0:
                    return None
            elif line == "" or line.startswith(" "):
                old_left -= 1
                new_left -= 1
                if old_left < 0 or new_left < 0:
                    return None
            elif not line.startswith("\\"):
                return None
            if in_hunk:
                continue
        if line.startswith("@@"):
            counts = re.match(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", line)
            if counts is not None:
                old_left = int(counts.group(2)) if counts.group(2) is not None else 1
                new_left = int(counts.group(4)) if counts.group(4) is not None else 1
                in_hunk, unbounded_hunk = True, False
            elif apply_patch_dialect:
                # The apply-patch dialect: a bare ``@@`` hunk that runs to the
                # next ``***`` marker.
                in_hunk, unbounded_hunk = True, True
            else:
                # Unknown hunk grammar leaves later targets uncheckable.
                return None
            continue
        if line.startswith("*** "):
            # The apply-patch dialect's markers; any of them identifies the
            # dialect, and the file markers carry a target.
            apply_patch_dialect = True
            for marker in _APPLY_PATCH_FILE_MARKERS:
                if line.startswith(marker):
                    path = line[len(marker) :].strip()
                    if not path or '"' in path:
                        return None
                    targets.append(path)
                    break
            continue
        if line.startswith("diff --git "):
            header = line[len("diff --git ") :].split()
            if len(header) != 2 or any('"' in path for path in header):
                return None
            git_headers = True
            for path, prefix in zip(header, ("a/", "b/"), strict=True):
                if path.startswith(prefix):
                    targets.append(path[2:])
                else:
                    targets.append(path)
                    if not path.startswith("/") and "/" in path:
                        targets.append(path.split("/", 1)[1])
            continue
        if line.startswith(("rename to ", "rename from ", "copy to ", "copy from ")):
            prefix = next(
                marker
                for marker in ("rename to ", "rename from ", "copy to ", "copy from ")
                if line.startswith(marker)
            )
            path = line[len(prefix) :].strip()
            if not path or '"' in path:
                return None
            targets.append(path)
            continue
        if line.startswith(("--- ", "+++ ")):
            path = line[4:].split("\t", 1)[0].strip()
            if path == "/dev/null":
                continue
            if not path or '"' in path:
                return None
            prefix = "a/" if line.startswith("--- ") else "b/"
            if path.startswith(prefix):
                if not git_headers:
                    targets.append(path)
                targets.append(path[2:])
            else:
                targets.append(path)
                if git_headers and not path.startswith("/") and "/" in path:
                    targets.append(path.split("/", 1)[1])
    if in_hunk and not unbounded_hunk and (old_left > 0 or new_left > 0):
        # A truncated hunk leaves an unknown remainder of the diff unread.
        return None
    return targets


def _unknown_target_key(key: object) -> bool:
    if not isinstance(key, str):
        return True
    key = key.lower().replace("_", "")
    return key in {
        "target",
        "targets",
        "resource",
        "resources",
        "file",
        "files",
    } or key.endswith(("url", "uri", "path", "paths", "filename", "filenames"))


_CHANGE_TARGET_KEYS: tuple[str, ...] = ("path", "move_path", "movePath", *_MOVE_DESTINATION_KEYS)


_CHANGE_DIFF_KEYS: tuple[str, ...] = ("diff", "patch", "unified_diff", "unifiedDiff")


def _change_record_targets(node: object) -> list[str] | None:
    """Collect the targets a change record carries at any depth, or None if unreadable.

    Path-valued keys contribute their string value. Diff-valued keys contribute the
    targets of the text they carry. A key that names some other target field makes
    the record unreadable.
    """
    targets: list[str] = []
    if isinstance(node, list):
        for item in node:
            if isinstance(item, (dict, list)):
                nested = _change_record_targets(item)
                if nested is None:
                    return None
                targets.extend(nested)
        return targets
    if not isinstance(node, dict):
        return targets
    for key, value in node.items():
        if key in _CHANGE_TARGET_KEYS:
            if not isinstance(value, str) or not value:
                return None
            targets.append(value)
        elif key in _CHANGE_DIFF_KEYS:
            if not isinstance(value, str) or not value:
                return None
            parsed = _patch_text_file_targets(value)
            if not parsed:
                return None
            targets.extend(parsed)
        elif _unknown_target_key(key):
            return None
        elif isinstance(value, (dict, list)):
            nested = _change_record_targets(value)
            if nested is None:
                return None
            targets.extend(nested)
    return targets


def _collect_file_targets(tool_call: JsonObject, args: JsonObject) -> list[str] | None:
    """Collect every filesystem target, or return None when any is uncheckable."""
    targets: list[str] = []
    path_keys = (*_PATH_LIKE_ARG_KEYS, "source", *_MOVE_DESTINATION_KEYS)

    if any(_unknown_target_key(key) for key in tool_call if key not in {"locations"}):
        return None
    for key, value in args.items():
        if key in path_keys:
            if not isinstance(value, str) or not value:
                return None
            targets.append(value)
        elif key != "paths" and _unknown_target_key(key):
            return None
    cached_paths = args.get("paths")
    if cached_paths is not None:
        # Targets a prior announcement of this call already established.
        if not isinstance(cached_paths, list):
            return None
        for path in cached_paths:
            if not isinstance(path, str) or not path:
                return None
            targets.append(path)
    locations = tool_call.get("locations")
    if locations is not None:
        if not isinstance(locations, list):
            return None
        for location in locations:
            if isinstance(location, dict) and any(
                _unknown_target_key(key) for key in location if key != "path"
            ):
                return None
            path = location.get("path") if isinstance(location, dict) else None
            if not isinstance(path, str) or not path:
                return None
            targets.append(path)
    content = tool_call.get("content")
    if content is not None:
        # ACP diff content blocks carry their own ``path``; other block kinds
        # (text / terminal) name no filesystem target.
        if not isinstance(content, list):
            return None
        for block in content:
            if not isinstance(block, dict):
                return None
            if block.get("type") == "diff":
                if any(_unknown_target_key(key) for key in block if key != "path"):
                    return None
                path = block.get("path")
                if not isinstance(path, str) or not path:
                    return None
                targets.append(path)
    changes = args.get("changes")
    if changes is not None:
        if not isinstance(changes, dict):
            return None
        for path, change in changes.items():
            if not isinstance(path, str) or not path:
                return None
            targets.append(path)
            if isinstance(change, (dict, list)):
                nested = _change_record_targets(change)
                if nested is None:
                    return None
                targets.extend(nested)
    for key in ("diff", "patch"):
        diff = args.get(key)
        if diff is None:
            continue
        if not isinstance(diff, str) or not diff:
            return None
        parsed = _patch_text_file_targets(diff)
        if not parsed:
            return None
        targets.extend(parsed)
    deduped: list[str] = []
    for target in targets:
        if (
            not target
            or target.startswith("~")
            or "\x00" in target
            or re.match(r"^[A-Za-z][A-Za-z0-9+.-]*:", target)
        ):
            return None
        if target not in deduped:
            deduped.append(target)
    return deduped


def _canonicalize_tool_args(
    name: str, args: JsonObject, tool_call: JsonObject
) -> tuple[str, JsonObject] | None:
    """Normalize policy arguments and require complete command or file targets."""
    required = _CANONICAL_TOOL_REQUIRED_ARGS.get(name)
    if required is None:
        return name, args
    normalized = dict(args)
    if required == "command":
        command = args.get("command")
        if isinstance(command, str) and command:
            return name, args
        if (
            isinstance(command, (list, tuple))
            and command
            and all(isinstance(token, str) and token for token in command)
        ):
            normalized["command"] = shlex.join(command)
            normalized["command_argv"] = list(command)
            return name, normalized
        return None
    targets = _collect_file_targets(tool_call, args)
    if not targets:
        return None
    if any(isinstance(args.get(key), str) for key in ("source", *_MOVE_DESTINATION_KEYS)) or (
        isinstance(tool_call.get("kind"), str) and tool_call.get("kind") == "move"
    ):
        # A move rewrites two endpoints; a single established one is not enough.
        sources = [
            value
            for value in (args.get(key) for key in _MOVE_SOURCE_KEYS)
            if isinstance(value, str) and value
        ]
        destinations = [
            value
            for value in (args.get(key) for key in _MOVE_DESTINATION_KEYS)
            if isinstance(value, str) and value
        ]
        if not sources or not destinations:
            return None
    normalized["paths"] = targets
    if not isinstance(normalized.get("path"), str) or not normalized.get("path"):
        normalized["path"] = targets[0]
    return name, normalized


def _dedupe_targets(paths: list[Any]) -> list[Any]:
    """Order-preserving union; unhashable entries fail closed in validation.

    Repeated merges for one call union their targets rather than concatenating
    them, so an unchanged set never grows.
    """
    seen: set[Any] = set()
    result: list[Any] = []
    for path in paths:
        try:
            if path in seen:
                continue
            seen.add(path)
        except TypeError:
            pass
        result.append(path)
    return result


def _protocol_identity(
    tool_call: JsonObject,
    bridge_names: dict[str, str] | None = None,
    *,
    machine: str | None = None,
    args: JsonObject | None = None,
) -> tuple[str | None, bool]:
    """Resolve the protocol kind and trusted machine name, never the title."""
    kind = tool_call.get("kind")
    kind_name = _ACP_KIND_TOOL_NAMES.get(kind) if isinstance(kind, str) else None
    candidates = _machine_tool_candidates(tool_call)
    machine = candidates[0] if candidates else machine
    registered = (bridge_names or {}).get(machine or "")
    machine = registered or machine
    if machine == "developer__text_editor":
        operation = (args or {}).get("command")
        if operation is None:
            return None, False
        machine_name = "sys_os_read" if operation == "view" else "sys_os_edit"
    elif machine in _NATIVE_SEARCH_TOOL_NAMES:
        machine_name = machine
    else:
        machine_name = _NATIVE_TOOL_CANONICAL.get(machine or "")
        if registered and machine_name is None:
            machine_name = {
                "sys_os_read": "sys_os_read",
                "sys_os_edit": "sys_os_edit",
                "sys_os_write": "sys_os_edit",
                "sys_os_shell": "sys_os_shell",
            }.get(registered, registered)
    machine_class = "sys_os_read" if machine_name in _NATIVE_SEARCH_TOOL_NAMES else machine_name
    # A registered alias keeps its own identity, even under an execute kind.
    alias = bool(registered) and machine_class not in {
        "sys_os_read",
        "sys_os_edit",
        "sys_os_shell",
    }
    if kind_name is not None and machine_name is not None and kind_name != machine_class:
        if not (alias and kind_name == "sys_os_shell"):
            return None, True
    resolved = machine_name or kind_name
    command = (args or {}).get("command")
    if (
        machine_name is None
        and resolved not in {None, "sys_os_shell"}
        and isinstance(command, (str, list, tuple))
        and command
    ):
        # a non-execute kind with a ``command`` is ambiguous.
        return None, True
    return resolved, False


def _compatible_kinds(first: str, second: str, cached_name: str | None) -> bool:
    if first == second:
        return True
    prior_class = _ACP_KIND_TOOL_NAMES.get(first)
    if prior_class is None:
        prior_class = "sys_os_read" if cached_name in _NATIVE_SEARCH_TOOL_NAMES else cached_name
    return prior_class is not None and prior_class == _ACP_KIND_TOOL_NAMES.get(second)


def _retain_kind(cached: str | None, current: object) -> str | None:
    if (
        isinstance(current, str)
        and current
        and (
            cached is None
            or current == "move"
            or (cached not in _ACP_KIND_TOOL_NAMES and current in _ACP_KIND_TOOL_NAMES)
        )
    ):
        return current
    return cached


class PermissionGate:
    """The permission side of an ACP client, mixed into whatever drives the agent."""

    _permission_mode: str = "auto"
    _permission_cwd: str = "."

    def _init_permission_state(self) -> None:
        # ACP toolCallId → tool name / rawInput from the originating tool_call, so
        # a later tool_call_update can close the right tool card, and a permission
        # request that names only the id can still say what is about to run.
        self._tool_names: dict[str, str] = {}
        self._tool_inputs: dict[str, JsonObject] = {}
        # toolCallId → the canonical
        # protocol-derived identity of the originating tool_call, for
        # a bare permission request that names only the id. Display names above
        # stay title-first; this cache never stores a display ``title``.
        self._tool_identities: dict[str, str] = {}
        # The originating protocol kind (the cached move contract still needs
        # both endpoints), and the ids whose protocol statements conflicted or
        # carried unparseable targets — those fail closed, never cache-resolved.
        self._tool_kinds: dict[str, str] = {}
        self._tool_machines: dict[str, str] = {}
        self._tool_unresolvable: set[str] = set()
        self._pending_targets: dict[str, list[str] | None] = {}
        self._tool_owners: dict[str, str] = {}
        self._tool_owner_collisions: set[str] = set()

        # Bridges the ExecutorAdapter installs (by attribute) so the agent's
        # mid-turn ``session/request_permission`` routes through Omnigent's
        # TOOL_CALL policy + human-consent elicitation. ``None`` → no bridge
        # wired (standalone / unit tests) → permission falls back to allow.
        self._policy_evaluator: _PolicyEvaluator | None = None
        self._elicitation_handler: _ElicitationHandler | None = None
        self._elicitation_choice_handler: _ElicitationChoiceHandler | None = None

        # Names under which the agent reaches Omnigent's MCP bridge -> the tool's own name.
        self._bridge_tool_names: dict[str, str] = {}

    def _cache_tool_announcement(self, update: JsonObject, owner: str) -> None:
        call_id = update.get("toolCallId")
        if not isinstance(call_id, str) or not call_id:
            return
        if call_id in self._tool_owners and self._tool_owners[call_id] != owner:
            self._tool_owner_collisions.add(call_id)
            self._tool_unresolvable.add(call_id)
        else:
            self._tool_owners[call_id] = owner
        self._tool_names[call_id] = str(update.get("title") or update.get("kind") or "tool")
        raw = update.get("rawInput")
        args = raw if isinstance(raw, dict) else {}
        merged = dict(self._tool_inputs.get(call_id) or {})
        previous_paths = merged.get("paths")
        merged.update(args)
        candidates = _machine_tool_candidates(update)
        machine = candidates[0] if candidates else None
        cached_machine = self._tool_machines.get(call_id)
        name, conflicted = _protocol_identity(
            update, self._bridge_tool_names, machine=cached_machine, args=merged
        )
        cached_name = self._tool_identities.get(call_id)
        cached_kind = self._tool_kinds.get(call_id)
        kind = update.get("kind")
        if (
            conflicted
            or kind == ""
            or (
                machine
                and cached_machine
                and self._bridge_tool_names.get(machine, machine)
                != self._bridge_tool_names.get(cached_machine, cached_machine)
            )
            or (
                name is not None
                and cached_name is not None
                and name != cached_name
                and not (
                    cached_name == "sys_os_read"
                    and name in _NATIVE_SEARCH_TOOL_NAMES
                    and cached_machine is None
                )
            )
            or (
                isinstance(kind, str)
                and cached_kind is not None
                and not _compatible_kinds(
                    cached_kind, kind, cached_name or (name if cached_machine else None)
                )
            )
            or (
                isinstance(kind, str)
                and kind
                and name is None
                and cached_name is not None
                and cached_kind is None
            )
        ):
            self._tool_unresolvable.add(call_id)
        else:
            if machine:
                self._tool_machines[call_id] = machine
            if name is not None:
                self._tool_identities[call_id] = name
            retained_kind = _retain_kind(cached_kind, kind)
            if retained_kind is not None:
                self._tool_kinds[call_id] = retained_kind
        effective_name = self._tool_identities.get(call_id)
        if (effective_name is None or effective_name in {"sys_os_edit", "sys_os_read"}) and (
            isinstance(previous_paths, list) and isinstance(merged.get("paths"), list)
        ):
            # An omitted ``paths`` leaves the cache's own list here; concatenating
            # would double it on every repeat.
            merged["paths"] = _dedupe_targets([*previous_paths, *merged["paths"]])

        if effective_name is None or effective_name in {"sys_os_edit", "sys_os_read"}:
            targets = _collect_file_targets(update, args)
            pending = self._pending_targets.get(call_id, [])
            if targets is None or pending is None:
                self._pending_targets[call_id] = None
            else:
                self._pending_targets[call_id] = list(dict.fromkeys([*pending, *targets]))
        if effective_name in {"sys_os_edit", "sys_os_read"}:
            targets = self._pending_targets.get(call_id, [])
            if effective_name == "sys_os_edit":
                self._pending_targets.pop(call_id, None)
            if targets is None and effective_name == "sys_os_edit":
                self._tool_unresolvable.add(call_id)
            elif targets:
                paths = merged.get("paths")
                if paths is not None and not isinstance(paths, list):
                    self._tool_unresolvable.add(call_id)
                else:
                    # dedupe against targets
                    # already stored by earlier announcements of this call.
                    merged["paths"] = _dedupe_targets([*(paths or []), *targets])
        elif effective_name is not None:
            self._pending_targets.pop(call_id, None)
        self._tool_inputs[call_id] = merged

    def _forget_tool_call(self, call_id: str) -> str:
        name = self._tool_names.pop(call_id, "tool")
        self._tool_inputs.pop(call_id, None)
        self._tool_identities.pop(call_id, None)
        self._tool_kinds.pop(call_id, None)
        self._tool_machines.pop(call_id, None)
        self._pending_targets.pop(call_id, None)
        if call_id not in self._tool_owner_collisions:
            self._tool_unresolvable.discard(call_id)
            self._tool_owners.pop(call_id, None)
        return name

    def _request_args(self, params: JsonObject) -> JsonObject:
        """Merge cached and request arguments, retaining all established file targets."""
        tool_call = params.get("toolCall") or {}
        call_id = tool_call.get("toolCallId")
        call_id = call_id if isinstance(call_id, str) else None
        raw = tool_call.get("rawInput")
        cached_input = self._tool_inputs.get(call_id) if call_id else None
        if isinstance(raw, dict) and raw:
            if isinstance(cached_input, dict) and cached_input:
                merged = dict(cached_input)
                merged.update(raw)
                cached_paths = cached_input.get("paths")
                raw_paths = raw.get("paths")
                cached_machine = self._tool_machines.get(call_id) if call_id else None
                cached_name = self._tool_identities.get(call_id) if call_id else None
                name, _ = _protocol_identity(
                    tool_call,
                    self._bridge_tool_names,
                    machine=cached_machine,
                    args=merged,
                )
                if (name or cached_name) in {"sys_os_edit", "sys_os_read"}:
                    if isinstance(cached_paths, list) and isinstance(raw_paths, list):
                        # Union the targets; never concatenate them.
                        merged["paths"] = _dedupe_targets([*cached_paths, *raw_paths])
                return merged
            return raw
        if isinstance(cached_input, dict) and cached_input:
            return cached_input
        return raw if isinstance(raw, dict) else {}

    def _extract_tool_call(self, params: JsonObject) -> tuple[str, JsonObject] | None:
        """Resolve a request against cached identity and targets; fail closed on ambiguity."""
        tool_call = params.get("toolCall") or {}
        call_id = tool_call.get("toolCallId")
        call_id = call_id if isinstance(call_id, str) else None
        args = self._request_args(params)

        if call_id and call_id in self._tool_unresolvable:
            # Conflicting or unparseable protocol statements exist for this
            # call: no single statement may resolve it.
            return None

        machine_candidates = _machine_tool_candidates(tool_call)
        machine = machine_candidates[0] if machine_candidates else None
        cached_machine = self._tool_machines.get(call_id) if call_id else None
        name, conflicted = _protocol_identity(
            tool_call, self._bridge_tool_names, machine=cached_machine, args=args
        )
        if (
            machine
            and cached_machine
            and self._bridge_tool_names.get(machine, machine)
            != self._bridge_tool_names.get(cached_machine, cached_machine)
        ):
            conflicted = True
        if conflicted:
            if call_id:
                self._tool_unresolvable.add(call_id)
            return None
        request_kind = tool_call.get("kind")
        if isinstance(request_kind, str) and not request_kind:
            # An empty kind is malformed protocol, not an omission: it must
            # not weaken the announced contract by displacing the cached kind.
            if call_id:
                self._tool_unresolvable.add(call_id)
            return None
        cached_name = self._tool_identities.get(call_id) if call_id else None
        cached_kind = self._tool_kinds.get(call_id) if call_id else None
        if isinstance(request_kind, str) and request_kind and name is None and cached_kind is None:
            return None
        if isinstance(request_kind, str) and request_kind and cached_kind is not None:
            if not _compatible_kinds(
                cached_kind, request_kind, cached_name or (name if cached_machine else None)
            ):
                # Incompatible or unmapped kinds cannot replace the cache.
                if call_id:
                    self._tool_unresolvable.add(call_id)
                return None
        if name is not None:
            if (
                cached_name is not None
                and cached_name != name
                and not (
                    cached_name == "sys_os_read"
                    and name in _NATIVE_SEARCH_TOOL_NAMES
                    and cached_machine is None
                )
            ):
                # The request names a different tool than its announcement.
                if call_id:
                    self._tool_unresolvable.add(call_id)
                return None
            resolved = name
        else:
            if cached_name is None:
                return None
            resolved = cached_name
        retained_kind = _retain_kind(cached_kind, request_kind)
        if call_id and retained_kind is not None:
            self._tool_kinds[call_id] = retained_kind
        if resolved in {"sys_os_edit", "sys_os_read"} and call_id in self._pending_targets:
            pending = self._pending_targets[call_id]
            paths = args.get("paths", [])
            if pending is None or not isinstance(paths, list):
                return None
            # Union the targets; never concatenate them.
            args = {**args, "paths": _dedupe_targets([*paths, *pending])}
        # Preserve the stricter cached move contract.
        effective = dict(tool_call)
        if cached_kind == "move" or not isinstance(effective.get("kind"), str):
            effective["kind"] = cached_kind
        identity = _canonicalize_tool_args(resolved, args, effective)
        if identity is None or resolved not in {"sys_os_edit", "sys_os_read"}:
            return identity
        name, normalized = identity
        # Resolve every target against the agent cwd before policy checks.
        root = os.path.realpath(self._permission_cwd)

        def relative(path: str) -> str:
            if "\\" in path:
                return path
            target = os.path.realpath(os.path.join(root, path))
            if os.path.commonpath((root, target)) == root:
                return os.path.relpath(target, root)
            return target

        for key in (*_PATH_LIKE_ARG_KEYS, "source", *_MOVE_DESTINATION_KEYS):
            if isinstance(normalized.get(key), str):
                normalized[key] = relative(normalized[key])
        normalized["paths"] = [relative(path) for path in normalized["paths"]]
        return name, normalized

    def _display_tool_name(self, params: JsonObject, canonical: str) -> str:
        """A human-facing name for the approval card: the agent's title if it sent one.

        The title is display-only. Policy evaluation always uses the canonical
        identity. The card shows the title beside the call's real arguments, so
        the user still reads what is about to run.
        """
        tool_call = params.get("toolCall") or {}
        title = tool_call.get("title")
        if isinstance(title, str) and title:
            return title
        call_id = tool_call.get("toolCallId")
        call_id = call_id if isinstance(call_id, str) else None
        cached = self._tool_names.get(call_id) if call_id else None
        return cached if cached else canonical

    @property
    def _bypass_permissions(self) -> bool:
        """Whether the user opted out of approval cards for this agent.

        Mirrors :class:`~omnigent.inner.claude_sdk_executor.ClaudeSDKExecutor`'s
        ``can_use_tool`` stance: ``"bypassPermissions"`` and nothing else, so the ``"auto"``
        default keeps prompting. (Cursor also treats ``"auto"`` as no-prompt;
        ACP agents ask only about actions they consider permission-worthy, so
        silencing the default would drop meaningful prompts.)
        """
        return self._permission_mode == "bypassPermissions"

    @staticmethod
    def _permission_options(params: JsonObject) -> list[JsonObject]:
        """The agent's offered options, each an ``{optionId, name, kind}`` dict."""
        return [o for o in (params.get("options") or []) if isinstance(o, dict)]

    def _scoped_options(self, params: JsonObject) -> list[tuple[str, JsonObject]] | None:
        """Label the agent's options for a choice card, or ``None`` if unusable.

        Unusable means: fewer than two options, a blank or duplicated label (the
        reply names the label, so duplicates are ambiguous), or no ``reject_*``
        option — a choice card replaces the Approve/Reject buttons, so without one
        the user would have no way to say no.
        """
        labeled = [(str(o.get("name") or "").strip(), o) for o in self._permission_options(params)]
        if len(labeled) < 2 or any(not name for name, _ in labeled):
            return None
        labels = [name for name, _ in labeled]
        if len(set(labels)) != len(labels):
            return None
        if not any("reject" in str(o.get("kind", "")) for _, o in labeled):
            return None
        return labeled

    async def _ask_user(
        self, tool_name: str, tool_input: JsonObject, params: JsonObject
    ) -> tuple[bool, str | None]:
        """Route a permission request to the user; return ``(allowed, option_id)``.

        Prefers the choice bridge, which puts the agent's *own* options on the
        card: picking "allow this command for the session" is one click the agent
        then honors itself, so the same command class stops re-prompting. Falls
        back to the yes/no bridge, whose grant stays once-scoped.
        """
        choice_handler = self._elicitation_choice_handler
        labeled = self._scoped_options(params) if choice_handler is not None else None
        if choice_handler is not None and labeled is not None:
            chosen = await choice_handler(tool_name, tool_input, [name for name, _ in labeled])
            if chosen is None:
                return False, None
            picked = next((o for name, o in labeled if name == chosen), None)
            if picked is None:
                logger.warning(
                    "acp permission choice %r was not offered; denying tool=%s", chosen, tool_name
                )
                return False, None
            option_id = picked.get("optionId")
            allowed = "allow" in str(picked.get("kind", ""))
            logger.info(
                "acp permission %s by user (scope=%s): tool=%s",
                "allowed" if allowed else "denied",
                option_id,
                tool_name,
            )
            return allowed, (option_id if isinstance(option_id, str) else None)

        handler = self._elicitation_handler
        if handler is None:
            return False, None
        return bool(await handler(tool_name, tool_input)), None

    async def _decide_permission(self, params: JsonObject) -> tuple[bool, str | None]:
        """Decide a permission request — policy then elicitation.

        1. **TOOL_CALL policy** (:attr:`_policy_evaluator`), evaluated against
           the canonical identity derived from the protocol (never the display
           ``title``): a hard ``POLICY_ACTION_DENY`` denies;
           ``POLICY_ACTION_ASK`` defers to elicitation (and **fails closed**
           when no handler is wired); ``ALLOW`` / unspecified falls through.
        2. **Human-consent elicitation**: the agent's own options via
           :attr:`_elicitation_choice_handler`, else a yes/no card via
           :attr:`_elicitation_handler`. Skipped under
           ``permission_mode="bypassPermissions"`` — but only for a request no
           policy had an opinion on, so a DENY still blocks and a policy that
           says ASK still prompts. A call whose identity cannot be established
           never reaches either: it fails closed before evaluation.

        When neither bridge is wired (standalone / unit tests), falls back to
        allow so direct use of the executor isn't blocked. In normal runner
        operation the adapter installs both, so destructive actions are gated.

        :returns: ``(allowed, option_id)`` — *option_id* is the scope the user
            picked from the agent's options, or ``None`` to let
            :meth:`_permission_outcome` choose the narrowest grant.
        """
        identity = self._extract_tool_call(params)
        if identity is None:
            # Without a protocol identity no policy can match the call, so it is
            # denied before evaluation.
            tool_call = params.get("toolCall") or {}
            logger.warning(
                f"acp permission denied: no protocol tool identity "
                f"(title={tool_call.get('title')!r}, kind={tool_call.get('kind')!r}, "
                f"toolCallId={tool_call.get('toolCallId')!r})"
            )
            return False, None
        tool_name, tool_input = identity
        display_name = self._display_tool_name(params, tool_name)
        policy_eval = getattr(self, "_policy_evaluator", None)
        # Either bridge can carry the question to the user.
        can_ask = (
            self._elicitation_handler is not None or self._elicitation_choice_handler is not None
        )

        if policy_eval is not None:
            action: str | None
            try:
                verdict = await policy_eval(
                    "PHASE_TOOL_CALL",
                    {"name": tool_name, "arguments": decode_json_object_arguments(tool_input)},
                )
                action = getattr(verdict, "action", None)
            except Exception as exc:  # noqa: BLE001 — fail open to elicitation
                logger.warning("acp TOOL_CALL policy eval failed for %s: %s", tool_name, exc)
                action = None
            if action == "POLICY_ACTION_DENY":
                logger.info("acp permission denied by policy: tool=%s", tool_name)
                return False, None
            if action == "POLICY_ACTION_ASK":
                if not can_ask:
                    logger.warning(
                        "acp TOOL_CALL policy ASK with no elicitation handler; denying tool=%s",
                        tool_name,
                    )
                    return False, None
                return await self._ask_user(display_name, tool_input, params)
            # ALLOW / UNSPECIFIED / unknown → fall through to elicitation.

        if can_ask and not self._bypass_permissions:
            return await self._ask_user(display_name, tool_input, params)
        if can_ask:
            # bypassPermissions: no policy had an opinion and the user asked not
            # to be prompted. Logged at info so the audit trail still names what
            # ran unreviewed. Answered per-request (never the agent's own bypass
            # option) so every later call stays visible to policy.
            logger.info("acp permission allowed (bypassPermissions): tool=%s", tool_name)
            return True, None

        logger.debug("acp permission allowed (no policy/elicitation wired): tool=%s", tool_name)
        return True, None

    @staticmethod
    def _permission_outcome(
        params: JsonObject, *, allow: bool, option_id: str | None = None
    ) -> JsonObject:
        """Map a decision to an ACP permission ``outcome``.

        *option_id* is a scope the user picked from the agent's own options; it is
        echoed only after confirming the agent offered it, so we never send an id
        it doesn't know. Without one: on allow prefer a once-scoped grant
        (``allow_once``) over ``allow_always``, so a blanket "always allow" is
        only ever sent because the user chose it; on deny pick a ``reject_*``
        option, or ``cancelled`` when none is offered. The agent's options carry
        both ``optionId`` and ``kind`` (e.g. ``allow_once``).
        """
        options = PermissionGate._permission_options(params)
        if option_id is not None and any(o.get("optionId") == option_id for o in options):
            return {"outcome": {"outcome": "selected", "optionId": option_id}}

        def _pick(*kinds: str) -> JsonObject | None:
            for kind in kinds:
                for opt in options:
                    if opt.get("kind") == kind:
                        return opt
            return None

        if allow:
            chosen = _pick("allow_once", "allow_always") or next(
                (o for o in options if "allow" in str(o.get("kind", ""))), None
            )
        else:
            chosen = _pick("reject_once", "reject_always") or next(
                (o for o in options if "reject" in str(o.get("kind", ""))), None
            )
        if chosen is None:
            return {"outcome": {"outcome": "cancelled"}}
        return {"outcome": {"outcome": "selected", "optionId": chosen.get("optionId")}}


def permission_card(
    label: str,
    tool_name: str,
    tool_input: JsonObject,
    *,
    requested_schema: JsonObject | None = None,
    ask_user_question: JsonObject | None = None,
    phase: str = "tool_call",
) -> ElicitationRequestParams:
    """Build the approval card for a tool permission.

    With *requested_schema* the card renders one button per choice instead of
    Approve/Reject; with *ask_user_question* it renders that question form;
    without either, the usual binary card.

    :param label: Who asks, e.g. ``"Claude"``.
    """
    # Build a concise preview: truncate long args so the UI widget
    # stays readable. 300 chars matches AP's policy-engine preview.
    try:
        preview = json.dumps(tool_input, ensure_ascii=False)
    except (TypeError, ValueError):
        preview = repr(tool_input)
    preview = preview[:300]

    # Extra field, stamped only when present so other cards serialize unchanged.
    extras: dict[str, Any] = (
        {"ask_user_question": ask_user_question, "tool_name": tool_name}
        if ask_user_question
        else {}
    )
    return ElicitationRequestParams(
        mode="form",
        message=f"{label} wants to use **{tool_name}**",
        requestedSchema=requested_schema,
        url=None,
        phase=phase,
        policy_name=f"{label.lower()}_sdk_permission",
        content_preview=f"{tool_name}({preview})",
        **extras,
    )
