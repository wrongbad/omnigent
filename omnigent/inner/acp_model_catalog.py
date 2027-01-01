"""The models a configured ACP agent offers, read before any chat with it exists."""

from __future__ import annotations

import os
import tempfile

from omnigent.inner.acp_executor import AcpAgentConfig, AcpExecutor
from omnigent.inner.acp_v2_executor import AcpV2Executor
from omnigent.models.model_catalog import _acp_launch_model, acp_curated_models
from omnigent.onboarding.acp_auth import resolve_acp_agent
from omnigent.spec.types import AgentSpec, ExecutorSpec


async def list_acp_agent_models(harness: str) -> list[dict[str, object]]:
    """Return picker rows for ``acp:<slug>``, as a new chat with that agent would offer.

    A curated list is the answer when there is one. Otherwise the agent is started in an
    empty directory and asked, which takes one session that is never prompted.

    :param harness: The configured agent's harness id, e.g. ``"acp:goose"``.
    :returns: Rows with ``id``, ``displayName`` and ``isDefault``; empty when the agent
        offers no choice of model.
    :raises ValueError: If no such agent is configured.
    """
    agent = resolve_acp_agent(harness.removeprefix("acp:"))
    if agent is None:
        raise ValueError(f"{harness} is not configured on this host")
    spec = AgentSpec(
        spec_version=1,
        name="acp-model-preview",
        executor=ExecutorSpec(type="omnigent", config={"harness": harness}),
    )
    launch_model = _acp_launch_model(spec)
    if curated := acp_curated_models(spec):
        return [
            {"id": model, "displayName": model, "isDefault": model == launch_model}
            for model in curated
        ]
    unset = os.environ.get("OMNIGENT_ACP_ENV_UNSET", "")
    config = AcpAgentConfig(
        command=agent.command,
        name=agent.name,
        model=launch_model,
        session_id_mode=agent.session_id_mode,
        send_model_in_session_new=agent.send_model,
        omnigent_mcp=False,
        env_passthrough=agent.env_passthrough,
        env_unset=tuple(name.strip() for name in unset.split(",") if name.strip()),
        protocol_version=agent.protocol_version,
    )
    executor_class = AcpV2Executor if agent.protocol_version == 2 else AcpExecutor
    with tempfile.TemporaryDirectory(prefix="omnigent-acp-models-") as directory:
        executor = executor_class(config=config, cwd=directory)
        try:
            return await executor.list_models()
        finally:
            await executor.close()
