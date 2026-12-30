"""Owner account ids stay inside this registry.

Peer import sets the owner fields to None (a peer's ids name the peer's users),
peer export drops them, and anonymous record bodies never carry them.
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from registry.schemas.agent_models import AgentCard
from registry.services.peer_federation_service import PeerFederationService

PEER_OWNER_ID: str = "peer-account-id"


@pytest.fixture(autouse=True)
def _reset_singleton():
    """PeerFederationService is a singleton; give each test a fresh one."""
    PeerFederationService._instance = None
    yield
    PeerFederationService._instance = None


@pytest.fixture
def server_service_mock() -> AsyncMock:
    mock = AsyncMock()
    mock.get_server_info = AsyncMock(return_value=None)
    mock.register_server = AsyncMock(return_value={"success": True})
    return mock


@pytest.fixture
def agent_service_mock() -> AsyncMock:
    mock = AsyncMock()
    mock.get_agent_info = AsyncMock(return_value=None)
    mock.register_agent = AsyncMock(return_value=MagicMock(spec=AgentCard))
    return mock


@pytest.fixture
def peer_service(
    server_service_mock,
    agent_service_mock,
):
    """A PeerFederationService whose server and agent services are mocks."""
    with (
        patch(
            "registry.services.peer_federation_service.get_peer_federation_repository",
            return_value=AsyncMock(),
        ),
        patch(
            "registry.services.peer_federation_service.server_service",
            server_service_mock,
        ),
        patch(
            "registry.services.peer_federation_service.agent_service",
            agent_service_mock,
        ),
    ):
        service = PeerFederationService()
        service._index_server_for_search = AsyncMock()
        service._index_agent_for_search = AsyncMock()
        yield service


@pytest.mark.unit
class TestPeerImport:
    """Records synced from a peer never keep the peer's owner ids."""

    @pytest.mark.asyncio
    async def test_synced_server_owner_fields_are_none(
        self,
        peer_service,
        server_service_mock,
    ):
        peer_server = {
            "path": "/peer-tools",
            "server_name": "Peer Tools",
            "registered_by": "alice",
            "owner_id": PEER_OWNER_ID,
            "owner_provider": "keycloak",
        }

        stored = await peer_service._store_synced_servers("peer-1", [peer_server])

        assert stored == 1
        written = server_service_mock.register_server.call_args.args[0]
        assert written["owner_id"] is None
        assert written["owner_provider"] is None
        # The peer's original record is untouched.
        assert peer_server["owner_id"] == PEER_OWNER_ID

    @pytest.mark.asyncio
    async def test_synced_agent_owner_fields_are_none(
        self,
        peer_service,
        agent_service_mock,
    ):
        peer_agent = {
            "path": "/peer-agent",
            "name": "Peer Agent",
            "description": "From a peer",
            "version": "1.0.0",
            "url": "https://agent.example.com/a2a",
            "registered_by": "alice",
            "ownerId": PEER_OWNER_ID,
            "ownerProvider": "keycloak",
        }

        stored = await peer_service._store_synced_agents("peer-1", [peer_agent])

        assert stored == 1
        card = agent_service_mock.register_agent.call_args.args[0]
        assert card.owner_id is None
        assert card.owner_provider is None


@pytest.mark.unit
class TestPeerExport:
    """The federation export never sends owner ids to a peer."""

    def test_export_drops_owner_fields_from_dict(self):
        from registry.api.federation_export_routes import _item_to_dict

        server = {
            "path": "/dana-tools",
            "registered_by": "dana",
            "owner_id": "dana-account-id",
            "owner_provider": "keycloak",
        }
        out = _item_to_dict(server)
        assert "owner_id" not in out
        assert "owner_provider" not in out
        assert out["registered_by"] == "dana"
        # The stored dict is not modified by the export.
        assert server["owner_id"] == "dana-account-id"

    def test_export_drops_owner_fields_from_model(self):
        from registry.api.federation_export_routes import _item_to_dict

        card = AgentCard(
            name="Dana Agent",
            description="Local agent",
            version="1.0.0",
            url="https://agent.example.com/a2a",
            path="/dana-agent",
            registered_by="dana",
            owner_id="dana-account-id",
            owner_provider="keycloak",
        )
        out = _item_to_dict(card)
        assert "owner_id" not in out
        assert "ownerId" not in out
        assert "owner_provider" not in out
        assert "ownerProvider" not in out


@pytest.mark.unit
class TestAnonymousRecords:
    """Anonymous record bodies strip the owner fields at any depth."""

    def test_agent_projection_strips_owner_fields(self):
        from registry.api.public_record_routes import (
            _AGENT_SENSITIVE_FIELDS,
            _strip_fields,
        )

        body = {
            "name": "a",
            "owner_id": "x",
            "ownerId": "x",
            "owner_provider": "keycloak",
            "ownerProvider": "keycloak",
            "metadata": {"nested": {"owner_id": "x"}},
        }
        assert _strip_fields(body, _AGENT_SENSITIVE_FIELDS) == {
            "name": "a",
            "metadata": {"nested": {}},
        }

    def test_skill_projection_strips_owner_fields(self):
        from registry.api.public_record_routes import (
            _SKILL_SENSITIVE_FIELDS,
            _strip_fields,
        )

        body = {"name": "s", "owner": "dana", "owner_id": "x", "owner_provider": "keycloak"}
        assert _strip_fields(body, _SKILL_SENSITIVE_FIELDS) == {"name": "s"}

    def test_server_projection_strips_owner_fields(self):
        from registry.api.public_record_routes import (
            _SERVER_SENSITIVE_FIELDS,
            _strip_fields,
        )

        body = {
            "name": "srv",
            "rating_details": [],
            "_meta": {"io.example": {"owner_id": "x", "owner_provider": "keycloak"}},
        }
        assert _strip_fields(body, _SERVER_SENSITIVE_FIELDS) == {
            "name": "srv",
            "_meta": {"io.example": {}},
        }

    def test_canonical_server_export_leaves_out_owner_fields(self):
        """The canonical server.json _meta block is an allowlist without owner ids."""
        from registry.services.canonical_export import to_canonical

        canonical, _ = to_canonical(
            {
                "path": "/dana-tools",
                "server_name": "dana-tools",
                "description": "d",
                "registered_by": "dana",
                "owner_id": "dana-account-id",
                "owner_provider": "keycloak",
            }
        )
        assert "dana-account-id" not in str(canonical)
