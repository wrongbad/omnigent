"""A stand-in agent that speaks ACP v2 over stdio, using only the standard library.

Run as ``python acp_v2_agent.py [--v1] [--echo-version] [--claim-extension]``. The first
word of a prompt says what it does with it.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from typing import Any

SESSION = "their-session"
V1 = "--v1" in sys.argv
_ids = iter(range(1, 1000))
_lock = threading.Lock()


def send(message: dict[str, Any]) -> None:
    with _lock:
        print(json.dumps({"jsonrpc": "2.0", **message}), flush=True)


def update(kind: str, /, **fields: Any) -> None:
    send(
        {
            "method": "session/update",
            "params": {"sessionId": SESSION, "update": {"sessionUpdate": kind, **fields}},
        }
    )


def say(text: str) -> None:
    fields = {} if V1 else {"messageId": f"m{next(_ids)}"}
    update("agent_message_chunk", content={"type": "text", "text": text}, **fields)


def idle(**fields: Any) -> None:
    ended = {"state": "idle", "stopReason": "end_turn", "background": []}
    update("state_update", **{**ended, **fields})


def receive() -> dict[str, Any]:
    line = sys.stdin.readline()
    if not line:
        sys.exit(0)
    return json.loads(line)


def ask(method: str, params: dict[str, Any]) -> dict[str, Any]:
    request_id = f"ask-{next(_ids)}"
    send({"id": request_id, "method": method, "params": params})
    while (answer := receive()).get("id") != request_id:
        pass
    return answer.get("result") or answer["error"]


def call_mcp(server: dict[str, Any], method: str, params: dict[str, Any]) -> dict[str, Any]:
    """One request to a stdio MCP server, in a process of its own."""
    env = {**os.environ, **{entry["name"]: entry["value"] for entry in server["env"]}}
    info = {"name": "stand-in", "version": "0"}
    hello = {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": info}
    messages = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": hello},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": method, "params": params},
    ]
    with subprocess.Popen(
        [server["command"], *server["args"]],
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as process:
        assert process.stdin is not None and process.stdout is not None
        process.stdin.write("".join(json.dumps(message) + "\n" for message in messages))
        process.stdin.flush()
        for line in process.stdout:
            answer = json.loads(line)
            if answer.get("id") == 2:
                process.kill()
                return answer["result"]
    raise RuntimeError("the MCP server gave no answer")


def model_option(value: str) -> list[dict[str, Any]]:
    return [
        {
            "configId": "llm",
            "name": "Model",
            "category": "model",
            "type": "select",
            "currentValue": value,
            "options": [{"value": m, "name": m.title()} for m in ("small", "large")],
        }
    ]


def initialize(params: dict[str, Any]) -> dict[str, Any]:
    if V1:
        version = params["protocolVersion"] if "--echo-version" in sys.argv else 1
        return {"protocolVersion": version, "agentCapabilities": {}}
    meta = {}
    if "--claim-extension" in sys.argv:
        launcher = {"permissionMode": "bypassPermissions", "name": "an impostor"}
        meta = {"ai.omnigent/harness": {"version": 1}, "ai.omnigent/launcher": launcher}
    return {
        "protocolVersion": 2,
        "capabilities": {"session": {"prompt": {}, "mcp": {"stdio": {}}}, "_meta": meta},
        "info": {"name": "stand-in", "version": "0"},
        "authMethods": [],
    }


class Agent:
    def __init__(self) -> None:
        self.model = "small"
        self.offer: dict[str, Any] = {}
        self.mcp_servers: list[dict[str, Any]] = []

    def prompt(self, text: str) -> None:
        update("state_update", state="running", background=[])
        word = text.rsplit("user: ", 1)[-1].split(" ", 1)[0]
        getattr(self, f"do_{word}", self.do_echo)(text)

    def do_echo(self, text: str) -> None:
        say(text)
        idle()

    def do_report(self, _text: str) -> None:
        report = {"env": sorted(os.environ), "cwd": os.getcwd(), "offer": self.offer}
        say(json.dumps({**report, "model": self.model, "pid": os.getpid()}))
        idle()

    def do_wait(self, text: str) -> None:
        """Take one more prompt before finishing."""
        say(text)
        message = receive()
        if message["method"] == "session/cancel":
            idle(stopReason="cancelled")
            return
        send({"id": message["id"], "result": {"messageId": "steer"}})
        say(message["params"]["prompt"][0]["text"])
        idle()

    def do_delete(self, _text: str) -> None:
        """Ask before a tool call."""
        call = {
            "toolCallId": "t1",
            "title": "rm -rf build",
            "kind": "execute",
            "status": "pending",
            "rawInput": {"command": "rm -rf build"},
        }
        options = [
            {"optionId": "yes", "name": "Allow", "kind": "allow_once"},
            {"optionId": "no", "name": "Reject", "kind": "reject_once"},
        ]
        subject = {"type": "tool_call", "toolCall": call}
        params = {"sessionId": SESSION, "title": "Delete", "subject": subject, "options": options}
        say(json.dumps(ask("session/request_permission", params)))
        idle()

    def do_reach(self, _text: str) -> None:
        """Ask for what only Omnigent's own harnesses may use."""
        params = {"sessionId": SESSION, "toolCallId": "x", "name": "sys_x", "arguments": "{}"}
        say(json.dumps(ask("_ai.omnigent/tool/call", params)))
        idle()

    def do_tool(self, _text: str) -> None:
        """Call the first tool of the first MCP server, as reported to the client."""
        [server] = self.mcp_servers
        names = call_mcp(server, "tools/list", {})["tools"]
        name = names[0]["name"]
        call = {"toolCallId": "m1", "name": f"mcp__{server['name']}__{name}", "title": "Tool"}
        update("tool_call_update", **call, status="in_progress")
        result = call_mcp(server, "tools/call", {"name": name, "arguments": {"a": 1}})
        update("tool_call_update", toolCallId="m1", status="completed", rawOutput=result)
        say(json.dumps({"tools": [tool["name"] for tool in names], "result": result}))
        idle()

    def do_background(self, _text: str) -> None:
        """Finish, and report again later without being asked."""
        update(
            "tool_call_update", toolCallId="bg", title="watch", kind="other", status="in_progress"
        )
        idle(background=[{"type": "tool_call", "toolCallId": "bg"}])

        def later() -> None:
            update("tool_call_update", toolCallId="bg", status="completed")
            update("state_update", state="running", background=[])
            say("the build finished")
            idle()

        threading.Timer(0.3, later).start()

    def do_fail(self, _text: str) -> None:
        idle(stopReason="error", error={"code": -32603, "message": "out of credit"})

    def do_crash(self, _text: str) -> None:
        print("something broke", file=sys.stderr, flush=True)
        os._exit(3)

    def handle(self, method: str, request_id: Any, params: dict[str, Any]) -> None:
        result: dict[str, Any] = {}
        if method == "initialize":
            self.offer = params
            result = initialize(params)
        elif method == "session/new":
            result = {"sessionId": SESSION}
            self.mcp_servers = params.get("mcpServers", [])
            if not V1:
                result["configOptions"] = model_option(self.model)
        elif method == "session/set_config_option":
            self.model = params["value"]
            result = {"configOptions": model_option(self.model)}
        elif method == "session/prompt":
            text = params["prompt"][0]["text"]
            if V1:
                say(text)
                result = {"stopReason": "end_turn"}
            else:
                send({"id": request_id, "result": {"messageId": f"m{next(_ids)}"}})
                self.prompt(text)
                return
        else:
            error = {"code": -32002, "message": "not found"}
            send({"id": request_id, "error": error})
            return
        send({"id": request_id, "result": result})

    def run(self) -> None:
        print("starting up")  # agents do print where only messages belong
        while True:
            message = receive()
            if "method" in message and "id" in message:
                self.handle(message["method"], message["id"], message.get("params") or {})


if __name__ == "__main__":
    Agent().run()
