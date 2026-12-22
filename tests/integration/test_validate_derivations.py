"""What /validate derives before it authorizes, and what it records afterwards.

Three steps inside validate_request had no coverage, and each one decides something
a later step trusts:

1. URL -> (server name, endpoint). The server name IS the authorization key: scope
   rules name it, and the audit record reports it. A wrong split authorizes the
   request against the wrong entity.

2. Group enrichment, then scope resolution. Some IdPs (PingFederate without the
   custom ATM attribute) hand over a token with no groups; those groups are then
   read from the idp_user_groups collection. Scope resolution has to happen AFTER
   that enrichment, or a legitimate user resolves to no scopes and gets a 403.

3. The MCP access audit record. Its emission is wrapped in a try/except that
   swallows failures on purpose (an audit problem must not fail a request), which
   also means a silent regression here loses the audit trail with nothing to show
   for it.
"""

import asyncio
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

import auth_server.server as server_module
from common.audit.mcp_logger import MCPLogger
from common.audit.service import AuditLogger

pytestmark = [pytest.mark.integration, pytest.mark.auth]

BEARER_CLAIMS: dict[str, Any] = {
    "valid": True,
    "username": "alice",
    "client_id": "mcp-gateway",
    "groups": [],
    "scopes": ["mcp-servers-unrestricted/read"],
    "method": "jwt",
    "data": {"sub": "alice-sub"},
}


@pytest.fixture(autouse=True)
def _disable_real_audit_sink():
    """Keep integration-contract tests off the local DocumentDB."""
    with patch.object(server_module, "get_mcp_logger", return_value=None):
        yield


@pytest.fixture
def authz():
    """Records what the scope check was asked; allows by default."""
    seen: dict[str, Any] = {}

    async def _record(server_name, method, tool_name, user_scopes, **kwargs):
        seen["server"] = server_name
        seen["method"] = method
        seen["scopes"] = list(user_scopes)
        return True

    with patch.object(server_module, "validate_server_tool_access", side_effect=_record):
        yield seen


def _validate(url: str, *, claims: dict[str, Any] | None = None, **headers: str):
    provider = MagicMock()
    provider.validate_token = MagicMock(return_value=dict(claims or BEARER_CLAIMS))
    provider.recover_bearer_groups = AsyncMock(return_value=None)
    provider.get_provider_info = MagicMock(return_value={"provider_type": "keycloak"})

    request_headers = {"Authorization": "Bearer token", "X-Original-URL": url}
    request_headers.update(headers)
    with patch.object(server_module, "get_auth_provider", return_value=provider):
        return TestClient(server_module.app).get("/validate", headers=request_headers)


class TestTheAuthorizationKeyComesFromTheUrl:
    """The server name is what scope rules match and audit records report."""

    def test_an_mcp_transport_suffix_is_not_part_of_the_server_name(self, authz):
        """/currenttime/mcp is the server "currenttime" reached over MCP.

        Treating the transport suffix as part of the name would make every scope
        rule miss, because rules are written against the registered path.
        """
        _validate("https://gw.example.com/currenttime/mcp")

        assert authz["server"] == "currenttime"

    @pytest.mark.parametrize("transport", ["mcp", "sse", "messages"])
    def test_every_supported_transport_suffix_is_stripped(self, authz, transport):
        _validate(f"https://gw.example.com/currenttime/{transport}")

        assert authz["server"] == "currenttime"

    def test_a_multi_segment_registered_path_is_kept_whole(self, authz):
        """Peer-federated servers register as <peer>/<server>.

        Keeping only the first segment would collapse every server behind one peer
        into a single authorization key.
        """
        _validate("https://gw.example.com/peer-registry-lob-1/cloudflare-docs/mcp")

        assert authz["server"] == "peer-registry-lob-1/cloudflare-docs"

    def test_a_path_without_a_transport_suffix_is_the_whole_server_name(self, authz):
        _validate("https://gw.example.com/peer-registry-lob-1/cloudflare-docs")

        assert authz["server"] == "peer-registry-lob-1/cloudflare-docs"

    def test_a_registry_api_path_is_not_treated_as_a_server(self, authz):
        """/api/* is the registry's own API, not a proxied entity.

        Deriving a server name here would run MCP scope rules against an API call.
        """
        response = _validate("https://gw.example.com/api/servers")

        assert response.status_code == 200
        assert "server" not in authz
        assert response.headers["X-Server-Name"] == ""

    def test_a_deployment_root_path_prefix_is_stripped(self, authz, monkeypatch):
        """Gateways deployed under a sub-path (REGISTRY_ROOT_PATH=/gateway) must
        not carry that prefix into the authorization key, or every rule misses."""
        monkeypatch.setattr(server_module, "REGISTRY_ROOT_PATH", "/gateway", raising=False)

        _validate("https://gw.example.com/gateway/currenttime/mcp")

        assert authz["server"] == "currenttime"


class TestGroupsAreResolvedBeforeScopes:
    """Enrichment fills late-arriving groups; scope resolution must see them."""

    def test_scopes_are_resolved_from_enriched_groups(self, authz):
        """The PingFederate case: the token carries no groups, the store does.

        If scope resolution ran before enrichment, this user would arrive with no
        scopes and be refused -- a legitimate user locked out by ordering.
        """
        claims = dict(
            BEARER_CLAIMS,
            method="pingfederate",
            groups=[],
            scopes=[],
            data={"sub": "alice-sub", "username": "alice", "provider": "pingfederate"},
        )

        with (
            patch(
                "auth_server.mongodb_groups_enrichment.should_enrich_user_groups", return_value=True
            ),
            patch(
                "auth_server.mongodb_groups_enrichment.enrich_user_groups_from_mongodb",
                new=AsyncMock(return_value=["mcp-servers-unrestricted"]),
            ),
            patch.object(
                server_module,
                "map_groups_to_scopes",
                new=AsyncMock(return_value=["mcp-servers-unrestricted/read"]),
            ),
        ):
            response = _validate("https://gw.example.com/currenttime/mcp", claims=claims)

        assert response.status_code == 200
        assert authz["scopes"] == ["mcp-servers-unrestricted/read"]
        assert response.json()["groups"] == ["mcp-servers-unrestricted"]

    def test_enrichment_failure_does_not_fail_the_request(self, authz):
        """A store blip must not lock out a user whose token already has groups."""
        claims = dict(BEARER_CLAIMS, method="pingfederate", groups=[], scopes=["direct/scope"])

        with (
            patch(
                "auth_server.mongodb_groups_enrichment.should_enrich_user_groups", return_value=True
            ),
            patch(
                "auth_server.mongodb_groups_enrichment.enrich_user_groups_from_mongodb",
                new=AsyncMock(side_effect=ConnectionError("documentdb down")),
            ),
        ):
            response = _validate("https://gw.example.com/currenttime/mcp", claims=claims)

        assert response.status_code == 200
        assert authz["scopes"] == ["direct/scope"]

    def test_a_token_that_already_carries_groups_is_not_enriched(self, authz):
        """Enrichment is a fallback, not a rewrite: the token wins."""
        claims = dict(
            BEARER_CLAIMS, method="pingfederate", groups=["from-token"], scopes=["direct/scope"]
        )
        enrich = AsyncMock(return_value=["from-store"])

        with (
            patch(
                "auth_server.mongodb_groups_enrichment.should_enrich_user_groups",
                return_value=False,
            ),
            patch(
                "auth_server.mongodb_groups_enrichment.enrich_user_groups_from_mongodb", new=enrich
            ),
            patch.object(
                server_module,
                "map_groups_to_scopes",
                new=AsyncMock(return_value=["direct/scope"]),
            ),
        ):
            response = _validate("https://gw.example.com/currenttime/mcp", claims=claims)

        assert response.status_code == 200
        enrich.assert_not_awaited()
        assert response.json()["groups"] == ["from-token"]


class TestTheAccessIsRecorded:
    """The MCP access audit record is a compliance control."""

    def _mcp_logger(self) -> MagicMock:
        logger_mock = MagicMock()
        logger_mock.log_mcp_access = AsyncMock()
        return logger_mock

    def test_a_permitted_request_is_audited_with_its_identity_and_target(self, authz):
        mcp_logger = self._mcp_logger()

        with patch.object(server_module, "get_mcp_logger", return_value=mcp_logger):
            response = _validate("https://gw.example.com/currenttime/mcp")

        assert response.status_code == 200
        mcp_logger.log_mcp_access.assert_awaited_once()
        recorded = mcp_logger.log_mcp_access.await_args.kwargs
        assert recorded["identity"].auth_method == "jwt"
        assert recorded["mcp_server"].name == "currenttime"
        assert recorded["request_id"]

    def test_the_audit_identity_reports_the_credential_type(self, authz):
        """Bearer vs cookie is what an incident responder filters on."""
        mcp_logger = self._mcp_logger()

        with patch.object(server_module, "get_mcp_logger", return_value=mcp_logger):
            _validate("https://gw.example.com/currenttime/mcp")

        identity = mcp_logger.log_mcp_access.await_args.kwargs["identity"]
        assert identity.credential_type == "bearer_token"

    def test_an_audit_failure_does_not_fail_the_request(self, authz):
        """Deliberate: a logging outage must not take the gateway down with it."""
        mcp_logger = self._mcp_logger()
        mcp_logger.log_mcp_access = AsyncMock(side_effect=ConnectionError("audit sink down"))

        with patch.object(server_module, "get_mcp_logger", return_value=mcp_logger):
            response = _validate("https://gw.example.com/currenttime/mcp")

        assert response.status_code == 200

    def test_a_rejected_token_is_also_audited(self, authz):
        """A failed authentication is exactly what an audit trail is for."""
        mcp_logger = self._mcp_logger()
        provider = MagicMock()
        provider.validate_token = MagicMock(side_effect=ValueError("signature mismatch"))
        provider.get_provider_info = MagicMock(return_value={"provider_type": "keycloak"})

        with (
            patch.object(server_module, "get_mcp_logger", return_value=mcp_logger),
            patch.object(server_module, "get_auth_provider", return_value=provider),
        ):
            response = TestClient(server_module.app).get(
                "/validate",
                headers={
                    "Authorization": "Bearer forged",
                    "X-Original-URL": "https://gw.example.com/currenttime/mcp",
                },
            )

        assert response.status_code == 401
        mcp_logger.log_mcp_access.assert_awaited_once()

    def test_a_registry_api_call_is_not_recorded_as_mcp_access(self, authz):
        """/api/* has its own audit middleware; recording it here would double-count."""
        mcp_logger = self._mcp_logger()

        with patch.object(server_module, "get_mcp_logger", return_value=mcp_logger):
            _validate("https://gw.example.com/api/servers")

        mcp_logger.log_mcp_access.assert_not_awaited()

    @pytest.mark.parametrize("path", ["/api/servers", "/v0.1/agents/", "/api/federation/servers"])
    def test_a_denied_registry_api_call_is_audited_once_as_registry_access(self, path):
        repo = AsyncMock()
        audit_logger = AuditLogger(mongodb_enabled=True, audit_repository=repo)
        mcp_logger = self._mcp_logger()
        provider = MagicMock()
        provider.validate_token = MagicMock(side_effect=ValueError("signature mismatch"))
        provider.get_provider_info = MagicMock(return_value={"provider_type": "keycloak"})

        with (
            patch.object(server_module, "get_mcp_logger", return_value=mcp_logger),
            patch.object(server_module, "get_audit_logger", return_value=audit_logger),
            patch.object(server_module, "get_auth_provider", return_value=provider),
        ):
            response = TestClient(server_module.app).get(
                "/validate",
                headers={
                    "Authorization": "Bearer forged",
                    "X-Original-URL": f"https://gw.example.com{path}?key=redacted-fixture",
                    "X-Original-Method": "GET",
                    "X-Registry-Api-Auth": "1",
                    "X-Validate-Source-Secret": server_module.settings.auth_server_nginx_marker_secret,
                },
            )

        assert response.status_code == 401
        mcp_logger.log_mcp_access.assert_not_awaited()
        assert repo.insert.await_count == 1
        record = repo.insert.await_args.args[0]
        assert record.log_type == "registry_api_access"
        assert record.request.path == path
        assert record.request.query_params == {}
        assert record.response.status_code == 401
        assert record.authorization.decision == "DENY"
        assert record.identity.username == "anonymous"

    def test_an_access_denied_scope_check_is_audited_as_a_denial(self):
        repo = AsyncMock()
        audit_logger = AuditLogger(mongodb_enabled=True, audit_repository=repo)

        with (
            patch.object(server_module, "get_mcp_logger", return_value=MCPLogger(audit_logger)),
            patch.object(
                server_module, "validate_server_tool_access", new=AsyncMock(return_value=False)
            ),
        ):
            response = _validate(
                "https://gw.example.com/currenttime/mcp?key=fixture-secret",
                **{
                    "X-Body": '{"method":"resources/read","params":'
                    '{"uri":"ui://Widget/Panel?key=fixture-secret"}}'
                },
            )

        assert response.status_code == 403
        record = repo.insert.await_args.args[0]
        assert record.identity.subject == "alice-sub"
        assert record.mcp_server.proxy_target == "https://gw.example.com/currenttime/mcp"
        assert record.mcp_request.resource_uri == "ui://Widget/Panel"
        assert record.mcp_response.error_code == 403
        assert record.mcp_response.error_message == "Request denied"

    def test_an_audit_failure_on_the_denial_path_does_not_escalate(self):
        """The caller is already being refused: an audit outage must not turn a
        clean 403 into a 500, which would look like a gateway fault instead."""
        mcp_logger = self._mcp_logger()
        mcp_logger.log_mcp_access = AsyncMock(side_effect=ConnectionError("audit sink down"))

        with (
            patch.object(server_module, "get_mcp_logger", return_value=mcp_logger),
            patch.object(
                server_module, "validate_server_tool_access", new=AsyncMock(return_value=False)
            ),
        ):
            response = _validate("https://gw.example.com/currenttime/mcp")

        assert response.status_code == 403

    def test_slow_audit_sink_is_cancelled_without_changing_the_denial(self, monkeypatch):
        async def stalled_write(**kwargs):
            await asyncio.sleep(0.1)
            pytest.fail("the denial audit outlived its deadline")

        mcp_logger = self._mcp_logger()
        mcp_logger.log_mcp_access.side_effect = stalled_write
        counter = MagicMock()
        monkeypatch.setattr(server_module, "_DENIAL_AUDIT_TIMEOUT_SECONDS", 0.01, raising=False)
        monkeypatch.setattr("common.observability.meters.audit_integrity_degraded_total", counter)

        with (
            patch.object(server_module, "get_mcp_logger", return_value=mcp_logger),
            patch.object(
                server_module, "validate_server_tool_access", new=AsyncMock(return_value=False)
            ),
        ):
            response = _validate("https://gw.example.com/currenttime/mcp")

        assert response.status_code == 403
        counter.add.assert_called_once_with(1, {"reason": "write_unconfirmed"})
