"""Agents copied from an outside catalog keep their source and have no local owner."""

from typing import Any

import pytest

from registry.auth.ownership import (
    OwnershipState,
    is_owner,
    ownership_state,
)
from registry.schemas.agent_models import (
    REGISTRANT_ONLY_FIELDS,
    AgentCard,
)

CALLER: dict[str, Any] = {
    "username": "dana",
    "is_admin": False,
    "auth_method": "keycloak",
    "egress_user": "kc-sub-dana",
}


def _catalog_agent(
    source: str,
) -> AgentCard:
    """An agent card built the way catalog sync builds one, from a dict."""
    data = {
        "source": source,
        "name": "catalog-agent",
        "description": "Copied from a catalog",
        "url": "https://agent.example.com/a2a",
        "path": f"/agents/{source}-catalog-agent",
        "version": "1.0.0",
        "registered_by": "dana",
    }
    return AgentCard(**data)


@pytest.mark.unit
class TestCatalogAgentSource:
    """AgentCard keeps ``source``, so the ownership helper sees a catalog copy."""

    @pytest.mark.parametrize("source", ["agentcore", "asor"])
    def test_source_survives_the_model(self, source: str):
        card = _catalog_agent(source)
        assert card.source == source
        assert card.model_dump()["source"] == source

    @pytest.mark.parametrize("source", ["agentcore", "asor"])
    def test_catalog_agent_has_no_local_owner(self, source: str):
        card = _catalog_agent(source)
        assert ownership_state(card) is OwnershipState.FEDERATED
        assert not is_owner(card, CALLER, entity_type="agent", action="modify")

    def test_local_agent_has_no_source(self):
        card = AgentCard(
            name="local",
            description="d",
            url="https://agent.example.com/a2a",
            path="/agents/local",
            version="1.0.0",
        )
        assert card.source is None

    def test_source_is_registrant_only(self):
        assert "source" in REGISTRANT_ONLY_FIELDS
