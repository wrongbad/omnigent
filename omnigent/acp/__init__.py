"""Agent Client Protocol (ACP) v2: how the runner talks to every harness process.

The runner is the ACP client; a harness process is an ACP agent. The layers:

- :mod:`omnigent.acp.connection` carries JSON-RPC 2.0 messages, one per line.
- :mod:`omnigent.acp.protocol` names the parts of ACP v2 that Omnigent uses.
- :mod:`omnigent.acp.extension` names what Omnigent needs and ACP v2 lacks. Both
  sides must advertise it; an agent without it is still a usable agent.
- :mod:`omnigent.acp.agent` serves any :class:`HarnessApp` as an ACP v2 agent.
- :mod:`omnigent.acp.client` drives one ACP v2 agent.

``designs/ACP_V2.md`` has the message mapping and the migration status.
"""
