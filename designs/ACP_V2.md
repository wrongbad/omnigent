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
- **An agent that speaks v2 is a command.** The relay (`omnigent/inner/acp_relay.py`)
  launches it, in its sandbox and with its own environment, and passes messages through.
  It changes `initialize` only: the runner's extension is not offered to the agent, the
  agent's claim to it is removed, and the user's settings for it are added.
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
  A verdict that is missing, unknown or an error refuses the call. Over v1 it goes to the
  user's approval card instead, and with `bypassPermissions` it is allowed. That is how v1
  was before this work, and it is unchanged.
- **The extension is trust.** A harness that has it judges its own tool calls and runs
  Omnigent's tools, so the relay never grants it to an agent it launched.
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
- An agent that speaks v2 itself runs from an `acp.agents` row with `protocol_version: 2`.
  One that answers with v1 gets the v1 shim, on the same connection.
- A turn that the agent starts itself, as when a background job finishes, runs in the
  runner like any other: it shows as it happens, takes messages and can be stopped.
- The v1 clients share their code. Kimi is an `AcpExecutor`; Goose and Qwen, which differ
  from it in how they judge file access and name tools, share `AcpVendorClient`.

Next:

1. Run every harness once with its real CLI or SDK (see the end of this section).
2. Make Goose and Qwen configurations of `AcpExecutor`. What it lacks: call and result
   policy on delegated file access, with the access shown on the turn; each agent's own
   name for the tool in a permission request; Qwen's login copies and per-message usage.
3. Let `omnigent/runner/app.py` use `AcpClient` directly, and delete `http_facade.py` and
   `http_events.py`.
4. Give the built-in ACP command lines (`omnigent/acp_cli_harnesses.py`) a protocol
   version, when the first of them speaks v2.

Omnigent's own tools reach a v2 agent as an MCP server in `session/new`, if it takes stdio
servers and its row leaves `omnigent_mcp` on. The runner hosts the server and runs each
call as it does for any harness, so policy and history see it. The list of tools is fixed
when the session starts, as over v1.

What an agent does between turns:

- Updates without a turn are kept (500 at most) and shown at the start of the next one.
- A `running` state without a prompt starts a turn. The process manager tells the runner,
  which claims it with `{"type": "agent_turn"}` once the session is free. A message that
  comes first claims it instead, and joins that work.
- While `background` lists anything, the idle reaper leaves the process alone. The session
  still shows as idle, so a headless client may leave before the background work reports.

Known gaps of v2 agents behind the relay:

- An agent that needs `auth/login` fails with its own error; log in with its CLI.
- Omnigent's instructions go before the first message, also where the agent advertises
  `session.systemPrompt`.
- If the agent crashes, the turn breaks and the agent's stderr goes to the harness log.
  The next message starts a new session that brings the history along.

Kept on purpose, or not yet removed:

- **`AcpHarnessTransport`** (`omnigent/acp/http_facade.py`). The runner still speaks httpx
  and SSE to it, in process. Nothing goes over HTTP; the shape stays because
  `omnigent/runner/app.py` and its tests are written against it. Replacing it means the
  runner calls `AcpClient` and reads `Turn.events()` directly.
- **`HarnessApp` and `ExecutorAdapter`** hold the turn logic the bridge serves.
- **`HarnessApp.build()`** returns the harness itself, for community harnesses whose
  `create_app()` still calls it. Remove it in 0.30.

Tested here:

- The bridge, the client, the policy boundary, and real harness subprocesses over both
  kinds of socket, with stand-in executors (`tests/acp`, `tests/runtime/harnesses`).
- A stand-in v2 agent as a child process (`tests/_fixtures/acp_v2_agent.py`): behind the
  relay, through the runner (`tests/runner/test_native_acp_agent.py`), and with a real
  server and runner (`tests/e2e/test_acp_session_selection.py`).
- openai-agents, with its real SDK and a mock model, through server, runner and harness
  (`tests/integration`). The generic v1 shim, the same way with a stand-in v1 agent.
- A real ACP v1 agent, badbot, on a row with `protocol_version: 2`, through a real server
  and runner: a reply, a tool call, and a background job's result (by hand, not in CI).

The folders `tests/runner`, `runtime`, `inner`, `harnesses` and `native` fail only where
the commit this branch started from also fails, on the Linux machine used, apart from
`test_terminal_start_dir_format.py`, which fails now and then on both. So do the tests in
`tests/server` and `tests/cli` that name the changed modules. Most of `tests/server`,
`tests/e2e` and the browser tests were not run.

Every other harness module is tested as far as building, serving and reading its
configuration. No vendor account was available, so run one real turn over ACP v2 with each
of them before release: claude-sdk, codex, pi, cursor, copilot, antigravity, goose, qwen,
kimi, hermes, genie, and every native harness.
