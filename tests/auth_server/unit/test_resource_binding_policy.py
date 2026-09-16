"""The resource-bound token policy, stated as a matrix.

``_enforce_resource_binding`` decides which tokens may make which requests. It is
pure -- validated claims plus the requested URL in, raise-or-return out -- so the
whole policy can be stated directly instead of inferred from endpoint responses.

The endpoint WIRING (that /validate calls this guard at all, after the scope check
and before rate limiting) is covered by
tests/auth_server/unit/test_resource_bound_tokens.py::TestValidateEdgeEnforcement.
What is covered here is the policy itself, including the combinations that are
awkward to reach through the endpoint.

Every deny in this matrix is a fail-closed decision: an unrecognised claim shape
must land on "denied", never on "unrestricted".
"""

from typing import Any

import pytest
from fastapi import HTTPException

from auth_server.server import AUTH_METHOD_SELF_SIGNED, _enforce_resource_binding
from common.auth.resource_binding import (
    RESOURCE_ID_CLAIM,
    RESOURCE_TYPE_CLAIM,
    TOKEN_KIND_CLAIM,
    ResourceType,
    TokenKind,
)

pytestmark = [pytest.mark.unit, pytest.mark.auth]

GW = "https://gw.example.com"


def _token(
    *,
    kind: str | None = None,
    resource_type: str | None = None,
    resource_id: str | None = None,
    method: str = "keycloak",
) -> dict[str, Any]:
    """A validated-token dict shaped the way /validate assembles one."""
    claims: dict[str, Any] = {"sub": "alice-sub"}
    if kind is not None:
        claims[TOKEN_KIND_CLAIM] = kind
    if resource_type is not None:
        claims[RESOURCE_TYPE_CLAIM] = resource_type
    if resource_id is not None:
        claims[RESOURCE_ID_CLAIM] = resource_id
    return {"username": "alice", "method": method, "data": claims}


def _denied(token: dict[str, Any], url: str) -> HTTPException:
    with pytest.raises(HTTPException) as exc:
        _enforce_resource_binding(token, url)
    assert exc.value.status_code == 403
    return exc.value


class TestUnboundTokensAreUnrestricted:
    """Tokens that carry no binding must pass through untouched."""

    def test_external_idp_token_without_a_kind_claim_is_allowed(self):
        """IdP and session tokens never carried token_kind; that is permanent."""
        _enforce_resource_binding(_token(method="keycloak"), f"{GW}/currenttime/mcp")

    def test_user_kind_token_is_allowed(self):
        """A user-kind token has no resource binding to enforce.

        It must not fall through to the unknown-kind branch: that would deny every
        interactively-minted gateway token.
        """
        _enforce_resource_binding(
            _token(kind=TokenKind.USER.value, method=AUTH_METHOD_SELF_SIGNED),
            f"{GW}/currenttime/mcp",
        )

    def test_session_token_reaches_admin_endpoints(self):
        """The deny-list applies to resource tokens only, not to normal callers."""
        _enforce_resource_binding(_token(method="session_cookie"), f"{GW}/api/admin/config")


class TestSelfSignedTokensMustDeclareTheirKind:
    """This gateway stamps token_kind on every token it mints."""

    def test_self_signed_without_a_kind_is_denied(self):
        """Either it outlived its deployment or the claim was stripped."""
        error = _denied(
            _token(method=AUTH_METHOD_SELF_SIGNED),
            f"{GW}/currenttime/mcp",
        )

        assert "token_kind" in error.detail

    def test_unknown_kind_is_denied(self):
        """A claim value this code does not understand cannot mean 'allow'."""
        _denied(_token(kind="superuser", method=AUTH_METHOD_SELF_SIGNED), f"{GW}/currenttime/mcp")


class TestResourceTokenNeedsCompleteClaims:
    """A binding that cannot be evaluated must not be accepted."""

    @pytest.mark.parametrize(
        ("resource_type", "resource_id"),
        [
            (None, "currenttime"),
            ("server", None),
            ("", "currenttime"),
            ("server", ""),
            ("   ", "currenttime"),
            ("server", "   "),
        ],
        ids=[
            "no-type",
            "no-id",
            "empty-type",
            "empty-id",
            "whitespace-type",
            "whitespace-id",
        ],
    )
    def test_incomplete_binding_claims_are_denied(self, resource_type, resource_id):
        error = _denied(
            _token(
                kind=TokenKind.RESOURCE.value,
                resource_type=resource_type,
                resource_id=resource_id,
                method=AUTH_METHOD_SELF_SIGNED,
            ),
            f"{GW}/currenttime/mcp",
        )

        assert "missing required claims" in error.detail

    def test_missing_request_url_is_denied(self):
        """Without the URL the binding cannot be checked, so it is not trusted.

        nginx forwards X-Original-URL on the auth subrequest; if a future edge
        config drops it, resource tokens must fail rather than pass unchecked.
        """
        error = _denied(
            _token(
                kind=TokenKind.RESOURCE.value,
                resource_type=ResourceType.SERVER.value,
                resource_id="currenttime",
                method=AUTH_METHOD_SELF_SIGNED,
            ),
            "",
        )

        assert "request URL unavailable" in error.detail


class TestResourceTokenReachesOnlyItsResource:
    """The whole point of the binding."""

    def _server_token(self, resource_id: str = "currenttime") -> dict[str, Any]:
        return _token(
            kind=TokenKind.RESOURCE.value,
            resource_type=ResourceType.SERVER.value,
            resource_id=resource_id,
            method=AUTH_METHOD_SELF_SIGNED,
        )

    def test_bound_resource_is_reachable(self):
        _enforce_resource_binding(self._server_token(), f"{GW}/currenttime/mcp")

    def test_sibling_resource_is_denied(self):
        error = _denied(self._server_token(), f"{GW}/fininfo/mcp")

        # Generic message: a leaked token must not disclose what it was issued for.
        assert "does not permit this request" in error.detail
        assert "currenttime" not in error.detail

    def test_same_id_different_type_is_denied(self):
        """A token bound to agent:x must not reach server:x."""
        token = _token(
            kind=TokenKind.RESOURCE.value,
            resource_type=ResourceType.AGENT.value,
            resource_id="currenttime",
            method=AUTH_METHOD_SELF_SIGNED,
        )

        _denied(token, f"{GW}/currenttime/mcp")

    @pytest.mark.parametrize("claim_id", ["currenttime", "/currenttime", "currenttime/"])
    def test_claim_id_is_compared_normalized(self, claim_id):
        """Mint side and edge side must canonicalize ids identically.

        A claim minted as "/foo" and a URL resolving to "foo" are the same
        resource; if the two sides normalized differently, valid tokens would be
        rejected at the edge.
        """
        _enforce_resource_binding(self._server_token(claim_id), f"{GW}/currenttime/mcp")

    def test_unclassifiable_url_is_denied(self):
        """If the edge cannot name the requested resource, it cannot match it."""
        _denied(self._server_token(), f"{GW}/api/auth/logout")


class TestResourceTokenCannotEscalate:
    """Deny-listed endpoints stay closed even for a correctly bound token."""

    def _agent_token(self) -> dict[str, Any]:
        return _token(
            kind=TokenKind.RESOURCE.value,
            resource_type=ResourceType.AGENT.value,
            resource_id="code-reviewer",
            method=AUTH_METHOD_SELF_SIGNED,
        )

    @pytest.mark.parametrize(
        "path",
        [
            "/api/tokens/generate",
            "/api/admin/config",
            "/api/search/servers",
        ],
    )
    def test_escalation_endpoints_are_denied(self, path):
        """A token that could mint tokens or change registry state is not bound.

        /api/tokens/generate is the escalation: a resource token that reached it
        could mint a user token.
        """
        error = _denied(self._agent_token(), f"{GW}{path}")

        assert "cannot access this endpoint" in error.detail

    def test_introspection_endpoint_stays_reachable(self):
        """A client must be able to ask "what am I?" with the token it holds.

        /api/auth/me classifies to no resource, so it is allow-listed explicitly
        rather than falling into the unclassifiable-URL deny.
        """
        _enforce_resource_binding(self._agent_token(), f"{GW}/api/auth/me")
