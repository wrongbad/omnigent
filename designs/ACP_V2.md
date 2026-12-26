# ACP v2 between the runner and its harnesses

Omnigent drives about 25 coding agents. Each used to sit behind a private protocol:
HTTP and SSE over a Unix socket, one process per conversation. This design replaces
that protocol with the [Agent Client Protocol](https://agentclientprotocol.com) (ACP)
v2, so that an agent which speaks ACP v2 needs no code here, and the code of one that
does not can be deleted the day it does.

## Shape

```
runner ── AcpClient ──ACP v2──► harness process
                                 ├─ HarnessAgent ─ ExecutorAdapter ─ any Executor
                                 ├─ v1 shim: the same, with AcpExecutor ──ACP v1──► agent
                                 └─ relay ──ACP v2──► agent that speaks v2 itself
```

- **The runner is an ACP v2 client** (`omnigent/acp/client.py`). It knows the protocol and
  one extension, and no harness.
- **Every harness process is an ACP v2 agent.** `omnigent/acp/agent.py` serves any
  `HarnessApp`, and so any `Executor`. The harnesses moved together; none was rewritten.
- **An agent that speaks v2 is a command.** The process that sandboxes and launches it
  passes messages through and translates nothing.
- **ACP v1 stops at the edge.** `AcpExecutor` is the v1-to-v2 shim. The client has no v1.

Dropping a harness's adapter means deleting its executor and registering its command.

## What v2 has, and what the extension adds

`omnigent/acp/extension.py` defines the extension. Both sides advertise it in
`capabilities._meta["ai.omnigent/harness"]`, and neither uses it unless both did. A plain
v2 agent runs without it. Extra detail travels in `_meta` of standard messages, so a
client that ignores it still reads the session correctly.

| Runner event | ACP v2 | Extension |
| --- | --- | --- |
| `message` (new turn) | `session/prompt`, answered on insertion | the whole request in `_meta` |
| `message` (steer) | `session/prompt` while running | none; `user_message` names the steer |
| `interrupt` | `session/cancel` | `session/interrupt`, which reports the outcome |
| `response.created`, `in_progress` | `state_update: running` | the runner's response id |
| `response.output_text.delta` | `agent_message_chunk` | |
| `response.reasoning*` | `agent_thought`, `agent_thought_chunk` | summary or raw |
| `response.output_item.done` (observed tool) | `tool_call_update` | the calling agent |
| `response.output_item.done` (runner's tool), `tool_result` | | `tool/call` request |
| `response.elicitation_request` (approve or reject), `approval` | `session/request_permission` | the card's fields |
| `response.elicitation_request` (form, URL), `approval` | `elicitation/create` | the card's fields |
| `response.elicitation_resolved` unanswered | `$/cancel_request` | |
| `policy_evaluation.requested`, `policy_verdict` | | `policy/evaluate` request |
| `injection.consumed` | the steer's `user_message` | delivery unconfirmed |
| `response.retry` | `notice` | the structured retry |
| `response.compaction.*` | `compaction_update` | token count, compacted history |
| `harness.model_options` | `config_option_update` | `model_options` notification |
| `subagent.*` | `subagent_update` and the child's own updates | the task text |
| `response.heartbeat` | none needed | `heartbeat` notification |
| `response.completed` | `state_update: idle`, `usage_update` | usage by kind, receipts |
| `response.failed` | `state_update: idle` with `stopReason: error` | error detail in `error.data` |
| `response.cancelled` | `state_update: idle` with `stopReason: cancelled` | |
| `mcp-status`, `mcp-reconnect` | | `mcp/status`, `mcp/reconnect` requests |
| trace headers | `_meta.traceparent` | |
| bearer token (Windows loopback) | | `authToken` in `initialize` |

## Rules at the boundary

- **Policy fails closed.** The harness asks with `policy/evaluate`. An error, an answer
  without a known action, or a client without the extension is a denial in every phase
  that failed closed before (`omnigent/policies/types.py`). Agents without the extension
  ask with `session/request_permission`, which runs the same gate the v1 client used
  (`omnigent/acp/permissions.py`): a call it cannot identify is refused.
- **Approval is one option.** Only the offered allow option approves. A dismissed or lost
  request does not.
- **One session per process.** Its id is the conversation's.
- **Order.** Messages are handled in the order they arrive. An update never waits for the
  answer to a request sent before it.

## Status

The spec is a preview (schema 2.0.0-beta.9). `tests/acp/schema/` pins the one this follows,
and the tests validate every message against it.

Done:

- The runner drives every harness process over ACP v2. The private HTTP and SSE protocol,
  its FastAPI app and uvicorn are gone from the harness process.
- All 25 harness modules are served by one bridge, `omnigent/acp/agent.py`. A module's
  `create_app()` returns its `HarnessApp`, unbuilt.
- The policy gate the v1 client had is shared (`omnigent/acp/permissions.py`).

Next, in this order:

1. Agents that speak v2 themselves: a `protocol_version: 2` choice on an `acp.agents`
   row, and the relay that sandboxes the agent and passes its messages through.
2. Turns that the agent starts itself: `AcpClient.on_agent_turn` exists, and the runner
   does not listen to it yet, so such output waits for the next message.
3. Goose, Qwen and Kimi each keep their own v1 client. Fold them into `AcpExecutor`.

Kept on purpose, or not yet removed:

- **`AcpHarnessTransport`** (`omnigent/acp/http_facade.py`). The runner still speaks httpx
  and SSE to it, in process. Nothing goes over HTTP; the shape stays because
  `omnigent/runner/app.py` and its tests are written against it. Replacing it means the
  runner calls `AcpClient` and reads `Turn.events()` directly.
- **`HarnessApp` and `ExecutorAdapter`** hold the turn logic the bridge serves.

Tested here: the bridge, the client, the policy boundary, and real harness subprocesses
over both kinds of socket, with stand-in executors. The harness modules are tested as far
as building, serving and reading their configuration. No vendor CLI or account was
available, so no harness has run a real turn over ACP v2: check claude-sdk, codex,
openai-agents, pi, cursor, copilot, antigravity, goose, qwen, kimi, hermes, genie, acp and
each native harness once before release.
