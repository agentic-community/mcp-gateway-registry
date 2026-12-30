"""GET /api/auth/me returns the caller's own owner account id and provider."""

from typing import Any

import pytest


def _context(
    auth_method: str,
    egress_user: str,
    login_provider: str,
) -> dict[str, Any]:
    """A minimal user context as nginx_proxied_auth builds it."""
    return {
        "username": "dana",
        "auth_method": auth_method,
        "provider": auth_method,
        "login_provider": login_provider,
        "egress_user": egress_user,
        "scopes": [],
        "groups": [],
        "ui_permissions": {},
        "is_admin": False,
    }


@pytest.mark.unit
class TestAuthMeOwnerFields:
    """The profile endpoint exposes the id new assets will record."""

    @pytest.mark.asyncio
    async def test_returns_owner_id_and_provider(
        self,
        mock_settings,
    ):
        """A per-user caller sees its account id and login provider."""
        from registry.main import get_current_user

        body = await get_current_user(
            user_context=_context("oauth2", "dana-account-id", "keycloak"),
        )
        assert body["owner_id"] == "dana-account-id"
        assert body["owner_provider"] == "keycloak"
        assert body["provider"] == "oauth2"

    @pytest.mark.asyncio
    async def test_static_key_caller_has_no_owner_id(
        self,
        mock_settings,
    ):
        """A network-trusted API key has no account id."""
        from registry.main import get_current_user

        body = await get_current_user(
            user_context=_context("network-trusted", "", ""),
        )
        assert body["owner_id"] is None
        assert body["owner_provider"] is None

    @pytest.mark.asyncio
    async def test_fallback_key_is_not_an_owner_id(
        self,
        mock_settings,
    ):
        """A name: fallback key is never reported as an account id."""
        from registry.main import get_current_user

        body = await get_current_user(
            user_context=_context("oauth2", "name:github:dana", "github"),
        )
        assert body["owner_id"] is None
        assert body["owner_provider"] is None

    @pytest.mark.asyncio
    @pytest.mark.parametrize("mode", ["legacy", "warn", "strict"])
    async def test_reports_id_match_mode(
        self,
        mock_settings,
        monkeypatch: pytest.MonkeyPatch,
        mode: str,
    ):
        """The profile reports the configured OWNERSHIP_ID_MATCH_MODE."""
        from registry.auth import ownership
        from registry.main import get_current_user

        monkeypatch.setattr(ownership.settings, "ownership_id_match_mode", mode)
        body = await get_current_user(
            user_context=_context("oauth2", "dana-account-id", "keycloak"),
        )
        assert body["id_match_mode"] == mode
