"""Invariants of the /validate credential paths that outlived some dead code.

Three cleanups on the auth chokepoint motivated these tests, and each test states
the contract the deleted code either contradicted or obscured:

1. A URL segment must never decide which tool is authorized. The handler used to
   ask a URL parser for a tool name (the parser could only ever return None), and
   that dead assignment made it look as though a path segment were a legitimate
   source for the authorized tool. It is not: the tool the upstream will execute
   is the one named in the JSON-RPC body, so that is the one the scope check must
   see.

2. One Authorization header must resolve to exactly one token value, whichever
   credential path reads it. The JWT branch used `split(" ")[1]` while every other
   path stripped the scheme properly, so `Bearer  <token>` (two spaces) produced
   an empty token on one path and the real token on the others.

3. A token the IdP rejects is a 401. The handler carried an unreachable
   pre-provider fallback that answered 400 "Missing X-User-Pool-Id" -- these
   tests pin that Cognito pool/region headers are not part of the /validate
   contract at all.
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

import auth_server.server as server_module

pytestmark = [pytest.mark.unit, pytest.mark.auth]

# An IdP token that already carries resolved scopes and no groups: the handler
# then skips the group->scope map (covered elsewhere) and these tests stay about
# the credential paths themselves.
VALID_CLAIMS = {
    "valid": True,
    "username": "alice",
    "groups": [],
    "scopes": ["mcp-servers-unrestricted/read", "mcp-servers-unrestricted/execute"],
    "method": "keycloak",
    "client_id": "mcp-gateway",
    "data": {"sub": "alice-sub"},
}


@pytest.fixture
def client():
    return TestClient(server_module.app)


def _provider(validate_token=None):
    provider = MagicMock()
    provider.validate_token = validate_token or MagicMock(return_value=dict(VALID_CLAIMS))
    provider.recover_bearer_groups = AsyncMock(return_value=None)
    provider.get_provider_info = MagicMock(return_value={"provider_type": "keycloak"})
    return provider


class TestAuthorizedToolComesFromTheBody:
    """The scope check must judge the tool the upstream will actually run."""

    def test_tool_checked_is_the_one_named_in_the_json_rpc_body(self, client):
        """A tools/call body names the tool; that name reaches the scope check."""
        seen: dict[str, object] = {}

        async def _record(server_name, method, tool_name, user_scopes, **kwargs):
            seen["server"] = server_name
            seen["method"] = method
            seen["tool"] = tool_name
            return True

        with (
            patch.object(server_module, "get_auth_provider", return_value=_provider()),
            patch.object(server_module, "validate_server_tool_access", side_effect=_record),
        ):
            response = client.get(
                "/validate",
                headers={
                    "Authorization": "Bearer token",
                    "X-Original-URL": "https://gw.example.com/currenttime/mcp",
                    "X-Body": '{"jsonrpc":"2.0","method":"tools/call",'
                    '"params":{"name":"current_time_by_timezone"}}',
                },
            )

        assert response.status_code == 200
        assert seen["server"] == "currenttime"
        assert seen["method"] == "tools/call"
        assert seen["tool"] == "current_time_by_timezone"

    def test_url_path_segment_cannot_stand_in_for_a_tool_name(self, client):
        """A URL that looks like /<server>/<tool> still authorizes on the body.

        If a path segment could supply the tool, a caller could aim the scope
        check at a tool they are allowed to run while the body executes another.
        The whole path remains the SERVER identity -- registered server paths are
        legitimately multi-segment -- and the tool comes only from the body.
        """
        seen: dict[str, object] = {}

        async def _record(server_name, method, tool_name, user_scopes, **kwargs):
            seen["server"] = server_name
            seen["method"] = method
            seen["tool"] = tool_name
            return True

        with (
            patch.object(server_module, "get_auth_provider", return_value=_provider()),
            patch.object(server_module, "validate_server_tool_access", side_effect=_record),
        ):
            response = client.get(
                "/validate",
                headers={
                    "Authorization": "Bearer token",
                    # The second segment is a tool name an attacker would like the
                    # scope check to use instead of the body's method.
                    "X-Original-URL": "https://gw.example.com/currenttime/allowed_tool",
                    "X-Body": '{"jsonrpc":"2.0","method":"tools/call",'
                    '"params":{"name":"denied_tool"}}',
                },
            )

        assert response.status_code == 200
        assert seen["server"] == "currenttime/allowed_tool"
        assert seen["method"] == "tools/call"
        assert seen["tool"] == "denied_tool"
        assert seen["tool"] != "allowed_tool"


class TestOneHeaderOneToken:
    """Every credential path must extract the same token from the same header."""

    @pytest.mark.parametrize(
        "header",
        [
            "Bearer token-value",
            "Bearer  token-value",  # repeated space
            "Bearer token-value  ",  # trailing whitespace
        ],
        ids=["single-space", "double-space", "trailing-space"],
    )
    def test_jwt_path_sees_the_same_token_regardless_of_header_padding(self, client, header):
        """Header padding is not part of the credential.

        nginx and intermediate proxies do not normalize this, and a caller that
        sends an extra space is not sending a different token.
        """
        validate = MagicMock(return_value=dict(VALID_CLAIMS))

        with patch.object(server_module, "get_auth_provider", return_value=_provider(validate)):
            response = client.get(
                "/validate",
                headers={
                    "Authorization": header,
                    "X-Original-URL": "https://gw.example.com/api/servers",
                },
            )

        assert response.status_code == 200
        assert validate.call_args.args[0] == "token-value"

    def test_static_registry_token_sees_the_same_token_as_the_jwt_path(self, client, monkeypatch):
        """The network-trusted path shares the extraction, so padding is equal here too."""
        monkeypatch.setattr(server_module, "REGISTRY_API_TOKEN", "a" * 40, raising=False)
        monkeypatch.setattr(
            server_module,
            "REGISTRY_API_KEYS",
            {"monitoring": {"key_bytes": ("a" * 40).encode(), "groups": [], "scopes": []}},
            raising=False,
        )

        assert server_module._bearer_value("Bearer  " + "a" * 40) == "a" * 40
        assert server_module._bearer_value("Bearer " + "a" * 40 + " ") == "a" * 40


class TestRejectedTokenIsUnauthorized:
    """A token the IdP refuses is 401 -- never a 400 about missing headers."""

    def test_provider_rejection_is_401(self, client):
        validate = MagicMock(side_effect=ValueError("signature mismatch"))

        with patch.object(server_module, "get_auth_provider", return_value=_provider(validate)):
            response = client.get(
                "/validate",
                headers={
                    "Authorization": "Bearer forged",
                    "X-Original-URL": "https://gw.example.com/api/servers",
                },
            )

        assert response.status_code == 401

    def test_cognito_pool_headers_are_not_required_to_validate(self, client):
        """X-User-Pool-Id / X-Client-Id / X-Region are not part of the contract.

        They were only read by a pre-provider fallback that could not be reached.
        A request that omits all three must validate normally.
        """
        with patch.object(server_module, "get_auth_provider", return_value=_provider()):
            response = client.get(
                "/validate",
                headers={
                    "Authorization": "Bearer token",
                    "X-Original-URL": "https://gw.example.com/api/servers",
                },
            )

        assert response.status_code == 200
        assert "X-User-Pool-Id" not in response.headers

    def test_missing_pool_headers_never_produce_a_400(self, client):
        """The deleted fallback answered 400; nothing may reintroduce that shape."""
        validate = MagicMock(side_effect=ValueError("bad token"))

        with patch.object(server_module, "get_auth_provider", return_value=_provider(validate)):
            response = client.get(
                "/validate",
                headers={
                    "Authorization": "Bearer forged",
                    "X-Original-URL": "https://gw.example.com/api/servers",
                },
            )

        assert response.status_code != 400
        assert "user-pool" not in response.text.lower()
