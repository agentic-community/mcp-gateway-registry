"""What each IdP's claims become in the session, pinned through /oauth2/callback.

The login callback turns an IdP's token response into ONE session shape --
username, email, name, subject, groups -- and every provider populates those five
from different claims. That per-IdP knowledge decides who the user IS and which
groups they carry into every later authorization check, and it had exactly one
happy-path test across six providers.

These tests drive the real endpoint and assert the SESSION that gets persisted,
which is the only thing downstream consumers read. They are written to be
refactor-invariant: they say nothing about where the mapping code lives, only what
each IdP's claims must resolve to.

Per-provider specifics that are contract, not incidental:

- Keycloak/Okta/PingFederate: preferred_username wins over email, sub is the last
  resort, and `name` falls back to given_name.
- Entra: preferred_username -> email -> upn -> sub, and groups may arrive as
  `roles` instead of `groups`.
- PingFederate: the groups claim NAME is configurable (PINGFEDERATE_GROUPS_CLAIM),
  because deployments put group memberships in a custom claim.
- Cognito: identity comes from validating the ACCESS token (its username is the
  email), not from an id_token.
"""

from contextlib import ExitStack
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

import auth_server.server as server_module

pytestmark = [pytest.mark.unit, pytest.mark.auth]

SECRET = "test-client-secret-for-testing-only"  # nosec B105 - test fixture


def _real_provider(name: str):
    """A REAL provider instance, so the mapping under test is the shipped one.

    A MagicMock would make every assertion here vacuous: the callback would get a
    Mock back from map_session_user and the test would prove nothing about how
    this IdP's claims become a session.
    """
    if name == "keycloak":
        from common.providers.keycloak import KeycloakProvider

        return KeycloakProvider(
            keycloak_url="https://kc.example.com",
            realm="mcp",
            client_id="gateway-web",
            client_secret=SECRET,
        )
    if name == "entra":
        from common.providers.entra import EntraIdProvider

        return EntraIdProvider(
            tenant_id="00000000-0000-0000-0000-000000000000",
            client_id="gateway-web",
            client_secret=SECRET,
        )
    if name == "okta":
        from common.providers.okta import OktaProvider

        return OktaProvider(
            okta_domain="example.okta.com",
            client_id="gateway-web",
            client_secret=SECRET,
        )
    if name == "auth0":
        from common.providers.auth0 import Auth0Provider

        return Auth0Provider(
            domain="example.auth0.com",
            client_id="gateway-web",
            client_secret=SECRET,
        )
    if name == "pingfederate":
        from common.providers.factory import get_auth_provider

        with patch.dict(
            "os.environ",
            {
                "PINGFEDERATE_BASE_URL": "https://pf.example.com",
                "PINGFEDERATE_CLIENT_ID": "gateway-web",
                "PINGFEDERATE_CLIENT_SECRET": SECRET,
            },
        ):
            return get_auth_provider("pingfederate")
    if name == "cognito":
        from common.providers.cognito import CognitoProvider

        return CognitoProvider(
            user_pool_id="us-east-1_ABCDEFGHI",
            client_id="gateway-web",
            client_secret=SECRET,
            region="us-east-1",
            domain="gateway-web",
        )
    raise AssertionError(f"no real provider for {name}")


def _drive(
    provider: str,
    *,
    claims: dict | None = None,
    token_data: dict | None = None,
    access_token_validation: dict | None = None,
    userinfo: dict | None = None,
    env: dict | None = None,
    requested_scopes: str | None = None,
    userinfo_claim_config: dict | None = None,
):
    """Run /oauth2/callback for one provider; return the persisted session kwargs.

    id_token VERIFICATION is stubbed (it has its own tests in
    tests/auth_server/unit/providers/test_id_token_verification.py and
    TestOAuth2CallbackIdTokenVerification); what is under test here is how
    verified claims become a session.
    """
    from auth_server.server import app, signer

    captured: dict = {}

    async def _fake_create_session(**kwargs):
        captured.update(kwargs)
        return "fake-session-id"

    temp_session = {
        "state": "test-state",
        "provider": provider,
        "callback_uri": f"http://localhost:8888/oauth2/callback/{provider}",
        "nonce": "test-nonce",
        "code_verifier": "test-code-verifier",
    }
    if requested_scopes is not None:
        temp_session["requested_scopes"] = requested_scopes

    instance = None
    if provider != "github":
        instance = _real_provider(provider)
        # Only the cryptographic step is stubbed; map_session_user stays real.
        instance.validate_id_token = MagicMock(return_value=claims or {})

    patched_config = dict(server_module.OAUTH2_CONFIG)
    patched_config["providers"] = dict(patched_config.get("providers", {}))
    patched_config["providers"][provider] = {
        "client_id": "gateway-web",
        "user_info_url": "https://idp.example.com/userinfo",
        "username_claim": "sub",
        "email_claim": "email",
        "name_claim": "name",
        **(userinfo_claim_config or {}),
    }

    contexts = [
        patch.object(server_module, "OAUTH2_CONFIG", patched_config),
        patch(
            "auth_server.server.exchange_code_for_token",
            new_callable=AsyncMock,
            return_value=token_data or {"access_token": "at", "id_token": "idt"},
        ),
        patch("common.session.store.create_session", _fake_create_session),
        # Imported function-locally inside the callback, so patch it at its home.
        patch(
            "auth_server.group_filter.filter_session_groups",
            new_callable=AsyncMock,
            side_effect=lambda groups, *a, **k: groups,
        ),
    ]
    if instance is not None:
        contexts.append(patch("auth_server.server.get_auth_provider", return_value=instance))
    if userinfo is not None:
        contexts.append(
            patch(
                "auth_server.server.get_user_info",
                new_callable=AsyncMock,
                return_value=userinfo,
            )
        )
    if access_token_validation is not None:
        validator = MagicMock()
        validator.validate_token = MagicMock(return_value=access_token_validation)
        contexts.append(
            patch.object(server_module, "SimplifiedCognitoValidator", return_value=validator)
        )
    if env is not None:
        contexts.append(patch.dict("os.environ", env))

    with ExitStack() as stack:
        for ctx in contexts:
            stack.enter_context(ctx)
        response = TestClient(app, raise_server_exceptions=False).get(
            f"/oauth2/callback/{provider}",
            params={"code": "test-code", "state": "test-state"},
            cookies={"oauth2_temp_session": signer.dumps(temp_session)},
            follow_redirects=False,
        )

    return response, captured


class TestKeycloakClaims:
    def test_preferred_username_wins_over_email(self):
        response, session = _drive(
            "keycloak",
            claims={
                "sub": "kc-sub-1",
                "preferred_username": "alice",
                "email": "alice@example.com",
                "name": "Alice Example",
                "groups": ["mcp-registry-user"],
            },
        )

        assert response.status_code == 302
        assert session["username"] == "alice"
        assert session["groups"] == ["mcp-registry-user"]

    def test_sub_is_the_last_resort_username(self):
        response, session = _drive("keycloak", claims={"sub": "kc-sub-2"})

        assert response.status_code == 302
        assert session["username"] == "kc-sub-2"

    def test_groups_absent_yields_empty_not_missing(self):
        """A user with no groups must still get a session, with no groups --
        never a KeyError and never someone else's groups."""
        response, session = _drive(
            "keycloak", claims={"sub": "kc-sub-3", "preferred_username": "bob"}
        )

        assert response.status_code == 302
        assert session["groups"] == []


class TestEntraClaims:
    def test_username_prefers_preferred_username(self):
        response, session = _drive(
            "entra",
            claims={
                "sub": "entra-oid",
                "preferred_username": "alice@contoso.com",
                "upn": "alice@contoso.onmicrosoft.com",
                "email": "alice@contoso.com",
                "name": "Alice",
                "groups": ["11111111-1111-1111-1111-111111111111"],
            },
        )

        assert response.status_code == 302
        assert session["username"] == "alice@contoso.com"

    def test_username_falls_back_through_email_then_upn(self):
        """Entra access/id tokens vary by tenant config: some carry email, some
        only upn. Both must produce a human identity rather than the raw oid."""
        _, session = _drive(
            "entra",
            claims={"sub": "entra-oid", "upn": "alice@contoso.onmicrosoft.com"},
        )

        assert session["username"] == "alice@contoso.onmicrosoft.com"

    def test_roles_are_read_when_groups_is_absent(self):
        """Entra emits app ROLES instead of groups depending on configuration;
        reading only `groups` would give the user an empty session."""
        _, session = _drive(
            "entra",
            claims={"sub": "entra-oid", "preferred_username": "alice", "roles": ["registry-admin"]},
        )

        assert session["groups"] == ["registry-admin"]

    def test_group_overage_resolves_via_graph(self):
        """Issue #929: past ~150 groups Entra omits them and signals overage.
        Without the Graph fallback the user lands in an empty session.

        The overage flag is the JSON boolean the token carries -- checked with
        `is True`, so a stray string cannot trigger a Graph round trip.
        """
        with patch(
            "common.providers.entra.EntraIdProvider.fetch_groups_via_graph",
            new_callable=AsyncMock,
            return_value=["graph-group-1", "graph-group-2"],
        ):
            _, session = _drive(
                "entra",
                claims={
                    "sub": "entra-oid",
                    "preferred_username": "alice",
                    "hasgroups": True,
                },
                requested_scopes="openid User.Read",
            )

        assert session["groups"] == ["graph-group-1", "graph-group-2"]

    def test_graph_failure_refuses_login(self):
        """A Graph failure cannot silently retain stale inline memberships."""
        from common.providers.entra import GraphGroupLookupError

        with patch(
            "common.providers.entra.EntraIdProvider.fetch_groups_via_graph",
            new_callable=AsyncMock,
            side_effect=GraphGroupLookupError("Graph unavailable", reason="transport"),
        ):
            response, session = _drive(
                "entra",
                claims={
                    "sub": "entra-oid",
                    "preferred_username": "alice",
                    "hasgroups": True,
                    "groups": ["inline-group"],
                },
                requested_scopes="openid User.Read",
            )

        assert response.status_code == 503
        assert session == {}


class TestOktaClaims:
    def test_preferred_username_then_email_then_sub(self):
        _, session = _drive(
            "okta",
            claims={"sub": "okta-sub", "email": "alice@example.com", "groups": ["everyone"]},
        )

        assert session["username"] == "alice@example.com"
        assert session["groups"] == ["everyone"]

    def test_sub_when_no_readable_claim(self):
        _, session = _drive("okta", claims={"sub": "okta-sub"})

        assert session["username"] == "okta-sub"


class TestPingFederateClaims:
    def test_groups_claim_name_is_configurable(self, monkeypatch):
        monkeypatch.setenv("PINGFEDERATE_GROUPS_CLAIM", "memberOf")
        _, session = _drive(
            "pingfederate",
            claims={
                "sub": "ping-sub",
                "preferred_username": "alice",
                "memberOf": ["cn=registry-admins"],
            },
            env={"PINGFEDERATE_GROUPS_CLAIM": "groups"},
        )

        assert session["groups"] == ["cn=registry-admins"]

    @pytest.mark.parametrize("configured_claim", [None, "", "  "])
    def test_default_groups_claim_is_groups(self, monkeypatch, configured_claim):
        if configured_claim is None:
            monkeypatch.delenv("PINGFEDERATE_GROUPS_CLAIM", raising=False)
        else:
            monkeypatch.setenv("PINGFEDERATE_GROUPS_CLAIM", configured_claim)
        _, session = _drive(
            "pingfederate",
            claims={"sub": "ping-sub", "preferred_username": "alice", "groups": ["g1"]},
        )

        assert session["groups"] == ["g1"]


class TestCognitoClaims:
    def test_identity_comes_from_access_token_validation(self):
        """Cognito is the outlier: groups live in the ACCESS token, and its
        username is the email."""
        _, session = _drive(
            "cognito",
            token_data={"access_token": "at"},
            access_token_validation={
                "username": "alice@example.com",
                "sub": "cognito-sub",
                "groups": ["mcp-registry-user"],
            },
            env={"COGNITO_USER_POOL_ID": "us-east-1_abc123", "AWS_REGION": "us-east-1"},
        )

        assert session["username"] == "alice@example.com"
        assert session["groups"] == ["mcp-registry-user"]


class TestUserInfoFallback:
    def test_provider_without_an_id_token_uses_userinfo(self):
        """GitHub is OAuth2, not OIDC: there is never an id_token, so identity
        comes from the IdP-authenticated userInfo response."""
        _, session = _drive(
            "github",
            token_data={"access_token": "at"},
            userinfo={"sub": "gh-1", "email": "alice@example.com", "name": "Alice"},
        )

        assert session["username"] == "gh-1"

    def test_oidc_provider_missing_its_id_token_falls_back_to_userinfo(self):
        """A configured OIDC provider that returns no id_token must not fail the
        login outright -- it falls back to the authenticated userInfo endpoint."""
        _, session = _drive(
            "keycloak",
            token_data={"access_token": "at"},
            userinfo={"sub": "kc-sub-9", "email": "alice@example.com", "name": "Alice"},
            userinfo_claim_config={"username_claim": "preferred_username"},
        )

        assert session["username"] == "kc-sub-9"

    def test_userinfo_keeps_configured_account_id(self):
        response, session = _drive(
            "keycloak",
            token_data={"access_token": "at"},
            userinfo={"account_id": "stable-account", "login": "alice"},
            userinfo_claim_config={"subject_claim": "account_id", "username_claim": "login"},
        )

        assert response.status_code == 302
        assert session["egress_user"] == "stable-account"

    @pytest.mark.parametrize("unconfigured_claim", ["permissions", "groups"])
    def test_auth0_userinfo_ignores_other_group_claims(self, monkeypatch, unconfigured_claim):
        monkeypatch.delenv("AUTH0_GROUPS_CLAIM", raising=False)
        config = server_module.load_oauth2_config()["providers"]["auth0"]
        _, session = _drive(
            "auth0",
            token_data={"access_token": "at"},
            userinfo={"sub": "auth0-account", unconfigured_claim: ["registry-admins"]},
            userinfo_claim_config=config,
        )

        assert session["groups"] == []

    def test_userinfo_rejects_a_string_membership(self):
        response, session = _drive(
            "pingfederate",
            token_data={"access_token": "at"},
            userinfo={"sub": "ping-account", "memberOf": "registry-admins"},
            userinfo_claim_config={"groups_claim": "memberOf"},
        )

        assert response.status_code == 401
        assert session == {}

    @pytest.mark.parametrize(
        ("provider", "env_var", "default_claim"),
        [
            ("pingfederate", "PINGFEDERATE_GROUPS_CLAIM", "groups"),
            ("auth0", "AUTH0_GROUPS_CLAIM", "https://mcp-gateway/groups"),
        ],
    )
    @pytest.mark.parametrize("configured_claim", [None, "", "  ", "memberOf"])
    def test_userinfo_uses_effective_group_claim(
        self, monkeypatch, provider, env_var, default_claim, configured_claim
    ):
        if configured_claim is None:
            monkeypatch.delenv(env_var, raising=False)
        else:
            monkeypatch.setenv(env_var, configured_claim)
        config = server_module.load_oauth2_config()["providers"][provider]
        _, session = _drive(
            provider,
            token_data={"access_token": "at"},
            userinfo={"sub": "idp-account", default_claim: ["default"], "memberOf": ["custom"]},
            userinfo_claim_config=config,
        )

        expected = ["custom"] if configured_claim == "memberOf" else ["default"]
        assert session["groups"] == expected

    @pytest.mark.parametrize("provider", ["auth0", "pingfederate"])
    def test_userinfo_preserves_explicit_yaml_group_claim(self, monkeypatch, provider):
        monkeypatch.setenv(f"{provider.upper()}_GROUPS_CLAIM", "envGroups")
        safe_load = server_module.yaml.safe_load

        def load_with_override(stream):
            config = safe_load(stream)
            config["providers"][provider]["groups_claim"] = "yamlGroups"
            return config

        monkeypatch.setattr(server_module.yaml, "safe_load", load_with_override)
        config = server_module.load_oauth2_config()["providers"][provider]
        _, session = _drive(
            provider,
            token_data={"access_token": "at"},
            userinfo={"sub": "idp-account", "yamlGroups": ["yaml"], "envGroups": ["env"]},
            userinfo_claim_config=config,
        )

        assert session["groups"] == ["yaml"]
