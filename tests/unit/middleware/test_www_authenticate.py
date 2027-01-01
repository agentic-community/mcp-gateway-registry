"""Tests for the WWW-Authenticate middleware (issue #989)."""

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

from registry.middleware.mcp_www_authenticate import WWWAuthenticateMiddleware

RESOURCE_METADATA_URL = "https://gw.example.com/.well-known/oauth-protected-resource"


def _build_app() -> FastAPI:
    app = FastAPI()
    app.add_middleware(
        WWWAuthenticateMiddleware,
        resource_metadata_url=RESOURCE_METADATA_URL,
    )

    @app.get("/airegistry-tools/mcp")
    async def airegistry_tools_mcp_unauth():
        return JSONResponse(status_code=401, content={"error": "auth required"})

    @app.get("/airegistry-tools/mcp/ok")
    async def airegistry_tools_mcp_ok():
        return JSONResponse(status_code=200, content={"ok": True})

    @app.get("/oauth/token")
    async def oauth_token_unauth():
        return JSONResponse(status_code=401, content={"error": "no token"})

    @app.get("/oauth/authorize")
    async def oauth_authorize_unauth():
        return JSONResponse(status_code=401, content={"error": "no auth"})

    @app.get("/api/auth/me")
    async def api_auth_me_unauth():
        return JSONResponse(status_code=401, content={"error": "no session"})

    @app.get("/airegistry-tools/mcp/forbidden")
    async def airegistry_tools_mcp_forbidden():
        return JSONResponse(status_code=403, content={"error": "scope mismatch"})

    return app


class TestWWWAuthenticateMiddleware:
    def test_header_added_on_401_for_mcp_path(self):
        client = TestClient(_build_app())
        response = client.get("/airegistry-tools/mcp")

        assert response.status_code == 401
        assert response.headers["www-authenticate"] == (
            f'Bearer realm="mcp", resource_metadata="{RESOURCE_METADATA_URL}"'
        )

    def test_header_not_added_on_200(self):
        client = TestClient(_build_app())
        response = client.get("/airegistry-tools/mcp/ok")

        assert response.status_code == 200
        assert "www-authenticate" not in {k.lower() for k in response.headers.keys()}

    def test_header_added_on_oauth_token_401(self):
        """Phase-1 routes don't exist yet, but the middleware regex includes them
        so #991's token proxy lights up automatically when it ships."""
        client = TestClient(_build_app())
        response = client.get("/oauth/token")

        assert response.status_code == 401
        assert "resource_metadata=" in response.headers["www-authenticate"]

    def test_header_added_on_oauth_authorize_401(self):
        client = TestClient(_build_app())
        response = client.get("/oauth/authorize")

        assert response.status_code == 401
        assert "resource_metadata=" in response.headers["www-authenticate"]

    def test_header_not_added_on_unrelated_401(self):
        """401 from /api/auth/me is a session-cookie concern, not MCP discovery."""
        client = TestClient(_build_app())
        response = client.get("/api/auth/me")

        assert response.status_code == 401
        assert "www-authenticate" not in {k.lower() for k in response.headers.keys()}

    def test_header_not_added_on_403(self):
        """403 (forbidden) is not the discovery trigger; only 401 is."""
        client = TestClient(_build_app())
        response = client.get("/airegistry-tools/mcp/forbidden")

        assert response.status_code == 403
        assert "www-authenticate" not in {k.lower() for k in response.headers.keys()}

    def test_resource_metadata_url_byte_for_byte(self):
        """The header's resource_metadata must equal exactly the URL passed at init."""
        client = TestClient(_build_app())
        response = client.get("/airegistry-tools/mcp")

        # The full embedded URL must round-trip without any normalization
        header = response.headers["www-authenticate"]
        embedded = header.split('resource_metadata="', 1)[1].rsplit('"', 1)[0]
        assert embedded == RESOURCE_METADATA_URL

    def test_invalid_token_error_when_bearer_presented(self):
        """RFC 6750 §3.1: an expired or rejected bearer must get error=invalid_token."""
        client = TestClient(_build_app())
        response = client.get(
            "/airegistry-tools/mcp",
            headers={"Authorization": "Bearer expired-token"},
        )

        assert response.status_code == 401
        challenge = response.headers["www-authenticate"]
        assert 'error="invalid_token"' in challenge
        assert "resource_metadata=" in challenge

    def test_no_invalid_token_error_without_authorization_header(self):
        """A 401 with no credentials must not claim invalid_token (RFC 6750 §3.1)."""
        client = TestClient(_build_app())
        response = client.get("/airegistry-tools/mcp")

        assert response.status_code == 401
        challenge = response.headers["www-authenticate"]
        assert "invalid_token" not in challenge
        assert "resource_metadata=" in challenge

    def test_invalid_token_error_when_bearer_in_x_authorization(self):
        """The auth server reads X-Authorization first; its bearer must count too."""
        client = TestClient(_build_app())
        response = client.get(
            "/airegistry-tools/mcp",
            headers={"X-Authorization": "Bearer expired-token"},
        )

        assert response.status_code == 401
        challenge = response.headers["www-authenticate"]
        assert 'error="invalid_token"' in challenge
        assert "resource_metadata=" in challenge

    def test_invalid_token_error_when_bearer_in_either_header(self):
        """A non-bearer X-Authorization must not hide a bearer in Authorization."""
        client = TestClient(_build_app())
        response = client.get(
            "/airegistry-tools/mcp",
            headers={
                "X-Authorization": "Basic abc",
                "Authorization": "Bearer expired-token",
            },
        )

        assert response.status_code == 401
        challenge = response.headers["www-authenticate"]
        assert 'error="invalid_token"' in challenge
