"""Reading a configured ACP agent's models before a chat exists, over a real agent process."""

from __future__ import annotations

import shlex
import sys
from pathlib import Path

import pytest
import yaml

from omnigent.inner.acp_model_catalog import list_acp_agent_models
from tests._helpers.providers import isolate_provider_resolution

_AGENT = """
import json, sys

version, log = int(sys.argv[1]), open(sys.argv[2], "a")
option = {
    "id" if version == 1 else "configId": "model",
    "name": "Model", "category": "model", "type": "select", "currentValue": "small",
    "options": [{"value": "big", "name": "Big"}, {"value": "small", "name": "Small"}],
}
late = len(sys.argv) > 3
for line in sys.stdin:
    request = json.loads(line)
    print(request["method"], file=log, flush=True)
    result = {}
    if request["method"] == "initialize":
        result = {"protocolVersion": version, "capabilities": {"session": {}}}
    elif request["method"] == "session/new":
        result = {"sessionId": "s1", "configOptions": [option]}
        if late:
            result["configOptions"] = [{**option, "options": option["options"][1:]}]
    print(json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": result}), flush=True)
    if late and request["method"] == "session/new":
        update = {"sessionUpdate": "config_option_update", "configOptions": [option]}
        params = {"sessionId": "s1", "update": update}
        print(json.dumps({"method": "session/update", "params": params}), flush=True)
"""


@pytest.mark.parametrize("late", [False, True], ids=["at once", "late"])
@pytest.mark.parametrize(
    ("version", "requests"),
    [
        (1, ["initialize", "session/new"]),
        (2, ["initialize", "session/new", "session/close"]),
    ],
)
async def test_agent_lists_its_models_without_being_prompted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, version: int, requests: list[str], late: bool
) -> None:
    isolate_provider_resolution(monkeypatch, tmp_path)
    script, log = tmp_path / "agent.py", tmp_path / "requests.log"
    script.write_text(_AGENT)
    command = shlex.join([sys.executable, str(script), str(version), str(log), *["late"] * late])
    agent = {"name": "Synthetic", "command": command, "protocol_version": version}
    (tmp_path / "config.yaml").write_text(yaml.safe_dump({"acp": {"agents": [agent]}}))

    models = await list_acp_agent_models("acp:synthetic")

    assert models == [
        {"id": "big", "displayName": "Big", "isDefault": False},
        {"id": "small", "displayName": "Small", "isDefault": True},
    ]
    assert log.read_text().split() == requests


async def test_unknown_agent_is_an_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    isolate_provider_resolution(monkeypatch, tmp_path)
    with pytest.raises(ValueError, match="acp:missing is not configured"):
        await list_acp_agent_models("acp:missing")
