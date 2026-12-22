"""The embeddings-admin surface of the SDK, and its parity with the server.

Six CLI call sites used to reach into the private ``client._make_request`` because
the SDK exposed no embeddings methods at all -- the only commands out of ~148 to
bypass the typed client. These tests cover the four methods that closed that gap.

The valuable half is the parity check at the bottom. The SDK hand-writes its own
response models (it is a standalone client, it does not import the registry), so
the models on the two sides of the wire can drift silently: a server field added or
renamed shows up as a missing attribute in an operator's CLI output, not as a
failure. Here the SERVER's own response models generate the payloads that the
CLIENT's models must parse.
"""

from unittest.mock import MagicMock, patch

import pytest

from api.registry_client import (
    MissingEmbeddingsResponse,
    RegistryClient,
    ReindexResponse,
    StaleCleanupResponse,
    StaleEmbeddingsResponse,
)

pytestmark = pytest.mark.unit


@pytest.fixture
def client() -> RegistryClient:
    return RegistryClient(registry_url="http://localhost", token="dummy-token-1234567890")


def _response(payload: dict) -> MagicMock:
    response = MagicMock()
    response.json.return_value = payload
    return response


class TestScanEndpoints:
    def test_missing_scan_reads_the_missing_endpoint(self, client: RegistryClient) -> None:
        payload = {
            "missing": [
                {
                    "path": "/currenttime",
                    "entity_type": "mcp_server",
                    "name": "Current Time",
                    "is_enabled": True,
                }
            ],
            "total_missing": 1,
            "total_indexed": 9,
            "total_source": 10,
        }

        with patch.object(client, "_make_request", return_value=_response(payload)) as mock_req:
            result = client.get_embeddings_missing()

        mock_req.assert_called_once_with(
            method="GET",
            endpoint="/api/admin/embeddings/missing",
        )
        assert isinstance(result, MissingEmbeddingsResponse)
        assert result.total_missing == 1
        assert result.missing[0].path == "/currenttime"
        assert result.missing[0].entity_type == "mcp_server"

    def test_stale_scan_reads_the_stale_endpoint(self, client: RegistryClient) -> None:
        """Must not read /missing: the two scans mean opposite things, and acting
        on the wrong one would delete embeddings that are perfectly valid."""
        payload = {
            "stale": [{"path": "/gone", "entity_type": "skill", "name": "Gone"}],
            "total_stale": 1,
            "total_indexed": 10,
            "total_source": 9,
        }

        with patch.object(client, "_make_request", return_value=_response(payload)) as mock_req:
            result = client.get_embeddings_stale()

        mock_req.assert_called_once_with(
            method="GET",
            endpoint="/api/admin/embeddings/stale",
        )
        assert isinstance(result, StaleEmbeddingsResponse)
        assert result.stale[0].path == "/gone"


class TestMutatingEndpoints:
    def test_reindex_posts_the_paths_batch(self, client: RegistryClient) -> None:
        payload = {
            "success": 2,
            "failed": 0,
            "total": 2,
            "details": [
                {"path": "/a", "entity_type": "mcp_server", "status": "reindexed"},
                {"path": "/b", "entity_type": "skill", "status": "reindexed"},
            ],
        }

        with patch.object(client, "_make_request", return_value=_response(payload)) as mock_req:
            result = client.reindex_embeddings(["/a", "/b"])

        mock_req.assert_called_once_with(
            method="POST",
            endpoint="/api/admin/embeddings/reindex",
            data={"paths": ["/a", "/b"]},
        )
        assert isinstance(result, ReindexResponse)
        assert result.success == 2
        assert [d.path for d in result.details] == ["/a", "/b"]

    def test_cleanup_posts_to_the_cleanup_endpoint(self, client: RegistryClient) -> None:
        """A POST to /stale (the scan) instead of /stale/cleanup would silently
        do nothing while reporting success, so the path is part of the contract."""
        payload = {
            "removed": 1,
            "not_found": 1,
            "failed": 0,
            "total": 2,
            "details": [
                {"path": "/gone", "status": "removed"},
                {"path": "/typo", "status": "not_found"},
            ],
        }

        with patch.object(client, "_make_request", return_value=_response(payload)) as mock_req:
            result = client.cleanup_stale_embeddings(["/gone", "/typo"])

        mock_req.assert_called_once_with(
            method="POST",
            endpoint="/api/admin/embeddings/stale/cleanup",
            data={"paths": ["/gone", "/typo"]},
        )
        assert isinstance(result, StaleCleanupResponse)
        assert result.removed == 1
        assert result.not_found == 1

    def test_cleanup_distinguishes_removed_from_not_found(self, client: RegistryClient) -> None:
        """Collapsing the two would tell an admin a typo'd path was cleaned."""
        payload = {"removed": 0, "not_found": 3, "failed": 0, "total": 3, "details": []}

        with patch.object(client, "_make_request", return_value=_response(payload)):
            result = client.cleanup_stale_embeddings(["/x", "/y", "/z"])

        assert result.removed == 0
        assert result.not_found == 3


class TestClientServerModelParity:
    """The SDK's hand-written models must parse what the registry actually sends.

    Each case builds the payload from the SERVER's own response model, so a field
    added or renamed on the route surfaces here instead of as a missing attribute
    in CLI output.
    """

    def test_missing_response_parses_server_payload(self) -> None:
        from registry.api.embeddings_admin_routes import (
            MissingEmbeddingEntry,
        )
        from registry.api.embeddings_admin_routes import (
            MissingEmbeddingsResponse as ServerMissing,
        )

        server = ServerMissing(
            missing=[
                MissingEmbeddingEntry(
                    path="/currenttime", entity_type="mcp_server", name="Current Time"
                )
            ],
            total_missing=1,
            total_indexed=9,
            total_source=10,
        )

        parsed = MissingEmbeddingsResponse(**server.model_dump())

        assert parsed.total_missing == server.total_missing
        assert parsed.missing[0].path == "/currenttime"
        assert parsed.missing[0].is_enabled is True

    def test_stale_response_parses_server_payload(self) -> None:
        from registry.api.embeddings_admin_routes import (
            StaleEmbeddingEntry,
        )
        from registry.api.embeddings_admin_routes import (
            StaleEmbeddingsResponse as ServerStale,
        )

        server = ServerStale(
            stale=[StaleEmbeddingEntry(path="/gone", entity_type="skill", name="Gone")],
            total_stale=1,
            total_indexed=10,
            total_source=9,
        )

        parsed = StaleEmbeddingsResponse(**server.model_dump())

        assert parsed.total_stale == 1
        assert parsed.stale[0].entity_type == "skill"

    def test_reindex_response_parses_server_payload(self) -> None:
        from registry.api.embeddings_admin_routes import (
            ReindexDetailEntry,
        )
        from registry.api.embeddings_admin_routes import (
            ReindexResponse as ServerReindex,
        )

        server = ServerReindex(
            success=1,
            failed=1,
            total=2,
            details=[
                ReindexDetailEntry(path="/a", entity_type="mcp_server", status="reindexed"),
                ReindexDetailEntry(
                    path="/b", entity_type="skill", status="failed", error="no source doc"
                ),
            ],
        )

        parsed = ReindexResponse(**server.model_dump())

        assert (parsed.success, parsed.failed, parsed.total) == (1, 1, 2)
        assert parsed.details[1].error == "no source doc"

    def test_cleanup_response_parses_server_payload(self) -> None:
        from registry.api.embeddings_admin_routes import (
            StaleCleanupDetailEntry,
        )
        from registry.api.embeddings_admin_routes import (
            StaleCleanupResponse as ServerCleanup,
        )

        server = ServerCleanup(
            removed=1,
            not_found=1,
            failed=0,
            total=2,
            details=[
                StaleCleanupDetailEntry(path="/gone", status="removed"),
                StaleCleanupDetailEntry(path="/typo", status="not_found"),
            ],
        )

        parsed = StaleCleanupResponse(**server.model_dump())

        assert (parsed.removed, parsed.not_found, parsed.total) == (1, 1, 2)
        assert [d.status for d in parsed.details] == ["removed", "not_found"]

    @pytest.mark.parametrize(
        ("server_model", "client_model"),
        [
            ("MissingEmbeddingsResponse", MissingEmbeddingsResponse),
            ("StaleEmbeddingsResponse", StaleEmbeddingsResponse),
            ("ReindexResponse", ReindexResponse),
            ("StaleCleanupResponse", StaleCleanupResponse),
        ],
    )
    def test_client_model_covers_every_server_field(self, server_model, client_model) -> None:
        """A field the server sends but the SDK does not declare is data an
        operator silently cannot see."""
        import registry.api.embeddings_admin_routes as routes

        server_fields = set(getattr(routes, server_model).model_fields)
        client_fields = set(client_model.model_fields)

        assert server_fields <= client_fields, (
            f"{server_model} sends fields the SDK does not model: "
            f"{sorted(server_fields - client_fields)}"
        )
