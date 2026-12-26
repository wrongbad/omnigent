"""Tests for the kiro-native harness app scaffold."""

from __future__ import annotations

from omnigent.runtime.harnesses import _HARNESS_MODULES
from tests._helpers.acp import harness_client


def test_kiro_native_harness_module_is_registered() -> None:
    """Runtime registry points at the importable Kiro native harness module."""
    assert _HARNESS_MODULES["kiro-native"] == "omnigent.inner.kiro_native_harness"


async def test_create_app_serves_the_harness() -> None:
    """``create_app()`` builds without the vendor CLI, and answers over ACP."""
    from omnigent.inner.kiro_native_harness import create_app

    async with harness_client(create_app()) as (client, _):
        assert (await client.get("/health")).status_code == 200
