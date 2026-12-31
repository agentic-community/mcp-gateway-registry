"""/validate classifies a request by the path nginx routed on.

nginx picks a location using the normalized ``$uri`` and sends the raw
``$request_uri`` to /validate in ``X-Original-URL``. The two differ for paths
such as ``/api/..%2fagent/payroll-agent/``, which nginx routes to the payroll
agent's location.

These tests compare the canonical path with the ``$uri`` nginx computes, check
the classifiers that read it, and check that /validate authorizes the agent
whose location nginx selected (``X-Registered-Agent-Path``).
"""

from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

import auth_server.server as server_module

# Each raw request path paired with the ``$uri`` nginx 1.26.3 (the version in the
# registry image) routed it on. Recorded with ``curl --path-as-is`` against a
# config that echoes ``$uri``. Paths nginx refuses with 400 (one that climbs
# above the root, or an encoded NUL) never reach /validate and are not listed.
NGINX_URI_CASES = [
    ("/agent/payroll-agent/", "/agent/payroll-agent/"),
    ("/api/..%2fagent/payroll-agent/", "/agent/payroll-agent/"),
    ("/api/%2e%2e/agent/payroll-agent/", "/agent/payroll-agent/"),
    ("/api/%2E%2E%2Fagent/payroll-agent/", "/agent/payroll-agent/"),
    ("/api/../agent/payroll-agent/", "/agent/payroll-agent/"),
    ("/api/federation/..%2f..%2fagent/payroll-agent/", "/agent/payroll-agent/"),
    ("/agent/travel/..%2f..%2fagent/payroll-agent/", "/agent/payroll-agent/"),
    ("/agent/travel/.%2e/payroll-agent/", "/agent/payroll-agent/"),
    ("/agent/x/%2e%2e%2f%2e%2e%2fagent/payroll-agent/", "/agent/payroll-agent/"),
    ("/api/x/%2e%2e%2f..%2fagent%2fpayroll-agent%2f", "/agent/payroll-agent/"),
    ("//agent//payroll-agent//", "/agent/payroll-agent/"),
    ("/agent/./travel/", "/agent/travel/"),
    # ";" is an ordinary character to nginx, not a parameter separator.
    ("/agent/payroll-agent/;x/../../travel/", "/agent/travel/"),
    ("/api/x;/../../agent/payroll-agent/", "/agent/payroll-agent/"),
    # A raw "#" or "?" ends the path; a decoded one is a literal character.
    ("/agent/payroll-agent/#frag/../../api/", "/agent/payroll-agent/"),
    ("/api/x#/../../agent/payroll-agent/", "/api/x"),
    ("/api/x?/../../agent/payroll-agent/", "/api/x"),
    ("/api/x%23/../../agent/payroll-agent/", "/agent/payroll-agent/"),
    ("/agent/payroll-agent/%3f/../../../api/", "/api/"),
    # Decoded exactly once.
    ("/api/..%252fagent/payroll-agent/", "/api/..%2fagent/payroll-agent/"),
    ("/agent/payroll-agent/%252e%252e/x", "/agent/payroll-agent/%2e%2e/x"),
    ("/api/x/%2fagent/payroll-agent/", "/api/x/agent/payroll-agent/"),
    # A trailing dot segment leaves a trailing slash.
    ("/api/.", "/api/"),
    ("/api/%2e", "/api/"),
    ("/api/x/..", "/api/"),
    ("/api/..", "/"),
    ("/api/...", "/api/..."),
    ("/agent/payroll-agent/x/../../../agent/travel", "/agent/travel"),
    # A backslash is not a separator.
    ("/api/..%5cagent/payroll-agent/", "/api/..\\agent/payroll-agent/"),
    (
        "/agent/travel/.well-known/../.well-known/agent-card.json",
        "/agent/travel/.well-known/agent-card.json",
    ),
]

# Raw paths nginx routes to the payroll agent's location, spelled so that a
# raw-path reader sees something else.
TRAVERSAL_TO_PAYROLL = [
    "/api/..%2fagent/payroll-agent/",
    "/api/%2e%2e/agent/payroll-agent/",
    "/api/../agent/payroll-agent/",
    "/api/federation/..%2f..%2fagent/payroll-agent/",
    "/api/x;/../../agent/payroll-agent/",
    "/agent/travel/..%2f..%2fagent/payroll-agent/",
    "//agent//payroll-agent//",
]


def _url(path: str) -> str:
    return f"https://gateway.example.com{path}"


def _marker() -> str:
    return server_module.settings.auth_server_nginx_marker_secret


def _agent_route(agent_path: str) -> dict[str, str]:
    """The agent headers a current shared /validate block sends."""
    return {
        "X-Registered-Agent-Path": agent_path,
        "X-Validate-Agent-Binding-Secret": _marker(),
    }


class TestCanonicalRequestPath:
    """_canonical_request_path returns the $uri nginx routed on."""

    @pytest.mark.parametrize(("raw_path", "nginx_uri"), NGINX_URI_CASES)
    def test_matches_nginx_uri(self, raw_path, nginx_uri):
        assert server_module._canonical_request_path(_url(raw_path)) == nginx_uri

    @pytest.mark.parametrize("url", [None, "", "https://gateway.example.com"])
    def test_missing_or_empty_url_is_root(self, url):
        assert server_module._canonical_request_path(url) == "/"

    @pytest.mark.parametrize(
        "host",
        ["gw?x", "gw#x", "gw@x", "gw\\x", "[::1]", "gw:8443"],
    )
    def test_host_characters_do_not_hide_the_path(self, host):
        """nginx 1.26.3 accepts ?, #, @ and \\ in Host and copies them into
        X-Original-URL. The path must still be the request target after it."""
        url = f"http://{host}/api/..%2fagent/payroll-agent/?q=/../../api/"
        assert server_module._canonical_request_path(url) == "/agent/payroll-agent/"

    @pytest.mark.parametrize("url", ["/agent/x/", "gw/agent/x/", "http://gw"])
    def test_value_without_scheme_and_target_has_no_path(self, url):
        assert server_module._raw_request_path(url) == ""

    def test_query_string_is_not_part_of_the_path(self):
        url = _url("/api/agents?next=/../agent/payroll-agent/")
        assert server_module._canonical_request_path(url) == "/api/agents"


class TestClassifiersReadCanonicalPath:
    """Every path classifier agrees with the location nginx selected."""

    @pytest.mark.parametrize("path", TRAVERSAL_TO_PAYROLL)
    def test_traversal_is_an_agent_request(self, path):
        url = _url(path)
        assert server_module._get_a2a_agent_path(url) == "/payroll-agent"
        assert server_module._is_registry_api_request(url) is False
        assert server_module._is_federation_api_request(url) is False

    def test_registry_and_federation_paths_still_classify(self):
        assert server_module._is_registry_api_request(_url("/api/agents")) is True
        assert server_module._is_registry_api_request(_url("/v0.1/servers")) is True
        assert server_module._is_registry_api_request(_url("/api/.")) is True
        assert server_module._is_federation_api_request(_url("/api/federation/peers")) is True
        assert server_module._is_federation_api_request(_url("/api/peers")) is True
        assert server_module._get_a2a_agent_path(_url("/api/agents")) is None

    def test_traversal_out_of_an_agent_is_not_an_agent_request(self):
        """nginx routes /agent/x/../../api/ to /api/, so it is a registry call."""
        url = _url("/agent/payroll-agent/../../api/agents")
        assert server_module._get_a2a_agent_path(url) is None
        assert server_module._is_registry_api_request(url) is True

    def test_root_path_prefix_needs_a_segment_boundary(self):
        with patch.object(server_module, "REGISTRY_ROOT_PATH", "/registry"):
            assert server_module._get_a2a_agent_path(_url("/registry/agent/travel/")) == "/travel"
            assert server_module._get_a2a_agent_path(_url("/registryx/agent/travel/")) is None
            assert (
                server_module._get_a2a_agent_path(_url("/registry/api/..%2fagent/travel/"))
                == "/travel"
            )

    def test_rate_limit_target_is_the_authorized_agent(self):
        assert server_module._classify_rate_limit_target(None, "/travel") == (
            "a2a_agent",
            "/travel",
        )

    def test_rate_limit_target_for_mcp_server_under_agent_prefix(self):
        """The resolver returned no agent for an MCP route under /agent/, so the
        limit counts against the MCP server, not an agent parsed from the URL."""
        assert server_module._classify_rate_limit_target("agent/tools", None) == (
            "mcp_server",
            "agent/tools",
        )

    @pytest.mark.parametrize(
        ("path", "expected"),
        [
            ("/jira/mcp", True),
            ("//jira//mcp", True),
            ("/jira/x/../mcp", True),
            ("/api/..%2fjira/mcp", True),
            ("/jira/..%2fother/mcp", False),
            ("/jira-other/mcp", False),
        ],
    )
    def test_registered_proxy_url_uses_canonical_path(self, path, expected):
        assert (
            server_module._registered_proxy_url_matches(_url(path), "/jira", "direct") is expected
        )


class TestResolveA2AAgentPath:
    """/validate uses the agent nginx selected and checks the URL is inside its route."""

    def test_without_nginx_route_falls_back_to_canonical_url(self):
        url = _url("/api/..%2fagent/payroll-agent/")
        assert server_module._resolve_a2a_agent_path(url, "") == "/payroll-agent"

    @pytest.mark.parametrize(
        "path",
        [
            "/agent/travel/",
            "/agent/travel/.well-known/agent-card.json",
            "/agent/travel/v1/message:send",
            "//agent/travel//",
            "/api/..%2fagent/travel/",
        ],
    )
    def test_url_inside_nginx_route_authorizes_that_agent(self, path):
        assert server_module._resolve_a2a_agent_path(_url(path), "/travel") == "/travel"

    def test_nested_agent_route(self):
        url = _url("/agent/lob1/travel/")
        assert server_module._resolve_a2a_agent_path(url, "/lob1/travel") == "/lob1/travel"

    @pytest.mark.parametrize(
        "path",
        [
            "/agent/payroll-agent/",
            "/agent/travel-other/",
            "/agent/travel",
            "/api/agents",
            "/agent/travel/..%2f..%2fagent/payroll-agent/",
        ],
    )
    def test_url_outside_nginx_route_is_refused(self, path):
        with pytest.raises(server_module.HTTPException) as exc_info:
            server_module._resolve_a2a_agent_path(_url(path), "/travel")
        assert exc_info.value.status_code == 403

    @pytest.mark.parametrize("asserted", ["travel", "/", "/travel/", "/a//b", "/a/../b", "/a b"])
    def test_malformed_nginx_route_is_refused(self, asserted):
        with pytest.raises(server_module.HTTPException) as exc_info:
            server_module._resolve_a2a_agent_path(_url("/agent/travel/"), asserted)
        assert exc_info.value.status_code == 403

    def test_mcp_registration_under_agent_prefix_is_not_an_agent_call(self):
        """An MCP server may be registered at /agent/...; its nginx location
        asserts the MCP registration, so the request is handled as MCP."""
        url = _url("/agent/payroll-agent/tools/mcp")
        assert server_module._resolve_a2a_agent_path(url, "", nginx_mcp_route=True) is None

    def test_agent_and_mcp_assertions_together_are_refused(self):
        with pytest.raises(server_module.HTTPException) as exc_info:
            server_module._resolve_a2a_agent_path(
                _url("/agent/travel/"), "/travel", nginx_mcp_route=True
            )
        assert exc_info.value.status_code == 403

    def test_missing_url_with_nginx_route_is_refused(self):
        with pytest.raises(server_module.HTTPException):
            server_module._resolve_a2a_agent_path(None, "/travel")

    def test_nginx_route_under_root_path(self):
        with patch.object(server_module, "REGISTRY_ROOT_PATH", "/registry"):
            url = _url("/registry/agent/travel/")
            assert server_module._resolve_a2a_agent_path(url, "/travel") == "/travel"
            with pytest.raises(server_module.HTTPException):
                server_module._resolve_a2a_agent_path(_url("/agent/travel/"), "/travel")


class TestRegistrationMarkers:
    """Each marker vouches only for the headers the templates that send it set or clear."""

    @staticmethod
    def _registration(headers: dict[str, str]) -> dict[str, str]:
        request = type("R", (), {"headers": headers})()
        return server_module._nginx_registration(request)

    def test_binding_marker_does_not_vouch_for_the_agent_header(self):
        registration = self._registration(
            {
                "X-Registered-Server-Path": "/jira",
                "X-Registered-Agent-Path": "/lob1",
                "X-Validate-Binding-Secret": _marker(),
            }
        )
        assert registration["registered_path"] == "/jira"
        assert registration["agent_path"] == ""

    def test_agent_marker_does_not_vouch_for_the_mcp_headers(self):
        registration = self._registration(
            {"X-Registered-Server-Path": "/jira", **_agent_route("/lob1")}
        )
        assert registration["registered_path"] == ""
        assert registration["agent_path"] == "/lob1"

    def test_no_configured_marker_trusts_nothing(self):
        headers = {"X-Registered-Agent-Path": "/lob1", "X-Validate-Agent-Binding-Secret": ""}
        with patch.object(server_module.settings, "auth_server_nginx_marker_secret", ""):
            assert self._registration(headers)["agent_path"] == ""

    def test_agent_headers_are_stripped_on_egress(self):
        routing = server_module._GATEWAY_ROUTING_HEADERS
        assert "x-registered-agent-path" in routing
        assert "x-validate-agent-binding-secret" in routing


def _call_validate(mock_cognito_provider, scope_repo, url, extra_headers=None):
    """Call /validate with a valid user token and the invoke check denying."""
    check = AsyncMock(return_value=False)
    headers = {"X-Authorization": "Bearer test-token", "X-Original-URL": url}
    headers.update(extra_headers or {})
    with (
        patch("auth_server.server.get_auth_provider", return_value=mock_cognito_provider),
        patch("auth_server.server.get_scope_repository", return_value=scope_repo),
        patch("auth_server.server.validate_a2a_agent_access", check),
    ):
        response = TestClient(server_module.app).get("/validate", headers=headers)
    return response, check


@pytest.mark.usefixtures("auth_env_vars")
class TestValidateEnforcesAgentInvoke:
    """End to end through /validate: agent routes get the invoke check."""

    @pytest.mark.parametrize("path", TRAVERSAL_TO_PAYROLL)
    def test_traversal_runs_invoke_check_without_nginx_route(
        self, path, mock_cognito_provider, mock_scope_repository_with_data
    ):
        response, check = _call_validate(
            mock_cognito_provider, mock_scope_repository_with_data, _url(path)
        )
        assert response.status_code == 403
        check.assert_awaited_once()
        assert check.await_args.args[0] == "/payroll-agent"

    @pytest.mark.parametrize("path", TRAVERSAL_TO_PAYROLL)
    def test_traversal_runs_invoke_check_on_nginx_route(
        self, path, mock_cognito_provider, mock_scope_repository_with_data
    ):
        response, check = _call_validate(
            mock_cognito_provider,
            mock_scope_repository_with_data,
            _url(path),
            _agent_route("/payroll-agent"),
        )
        assert response.status_code == 403
        check.assert_awaited_once()
        assert check.await_args.args[0] == "/payroll-agent"

    def test_allowed_agent_passes(self, mock_cognito_provider, mock_scope_repository_with_data):
        check = AsyncMock(return_value=True)
        with (
            patch("auth_server.server.get_auth_provider", return_value=mock_cognito_provider),
            patch(
                "auth_server.server.get_scope_repository",
                return_value=mock_scope_repository_with_data,
            ),
            patch("auth_server.server.validate_a2a_agent_access", check),
        ):
            response = TestClient(server_module.app).get(
                "/validate",
                headers={
                    "X-Authorization": "Bearer test-token",
                    "X-Original-URL": _url("/agent/travel/v1/message:send"),
                    **_agent_route("/travel"),
                },
            )
        assert response.status_code == 200
        assert check.await_args.args[0] == "/travel"

    def test_url_outside_nginx_route_is_refused_before_authentication(
        self, mock_cognito_provider, mock_scope_repository_with_data
    ):
        response, check = _call_validate(
            mock_cognito_provider,
            mock_scope_repository_with_data,
            _url("/agent/payroll-agent/"),
            _agent_route("/travel"),
        )
        assert response.status_code == 403
        check.assert_not_awaited()
        mock_cognito_provider.validate_token.assert_not_called()

    @pytest.mark.parametrize("binding", [None, "", "wrong-marker"])
    def test_client_copy_of_agent_route_is_ignored(
        self, binding, mock_cognito_provider, mock_scope_repository_with_data
    ):
        """Without the agent binding marker the header is a client's own and is ignored."""
        extra = {"X-Registered-Agent-Path": "/travel"}
        if binding is not None:
            extra["X-Validate-Agent-Binding-Secret"] = binding
        response, check = _call_validate(
            mock_cognito_provider,
            mock_scope_repository_with_data,
            _url("/api/..%2fagent/payroll-agent/"),
            extra,
        )
        assert response.status_code == 403
        assert check.await_args.args[0] == "/payroll-agent"

    def test_agent_route_behind_an_older_template_comes_from_the_url(
        self, mock_cognito_provider, mock_scope_repository_with_data
    ):
        """Templates from 1.33.0 to 1.41.x send X-Validate-Binding-Secret but pass a
        client-supplied X-Registered-Agent-Path through. That marker alone does not
        make the agent header trusted, so the agent comes from the canonical path."""
        response, check = _call_validate(
            mock_cognito_provider,
            mock_scope_repository_with_data,
            _url("/agent/lob1/travel/v1/message:send"),
            {"X-Registered-Agent-Path": "/lob1", "X-Validate-Binding-Secret": _marker()},
        )
        assert response.status_code == 403
        check.assert_awaited_once()
        assert check.await_args.args[0] == "/lob1/travel/v1/message:send"

    def test_agent_route_with_the_agent_marker_is_honored(
        self, mock_cognito_provider, mock_scope_repository_with_data
    ):
        """A current template sends the agent marker, so the asserted agent is used."""
        response, check = _call_validate(
            mock_cognito_provider,
            mock_scope_repository_with_data,
            _url("/agent/lob1/travel/v1/message:send"),
            _agent_route("/lob1/travel"),
        )
        assert response.status_code == 403
        check.assert_awaited_once()
        assert check.await_args.args[0] == "/lob1/travel"

    def test_nginx_route_ignores_authorization_fallback(
        self, mock_cognito_provider, mock_scope_repository_with_data
    ):
        """On an agent route the gateway credential is read from X-Authorization only."""
        with (
            patch("auth_server.server.get_auth_provider", return_value=mock_cognito_provider),
            patch(
                "auth_server.server.get_scope_repository",
                return_value=mock_scope_repository_with_data,
            ),
            patch("auth_server.server.validate_a2a_agent_access", AsyncMock(return_value=True)),
        ):
            response = TestClient(server_module.app).get(
                "/validate",
                headers={
                    "Authorization": "Bearer test-token",
                    "X-Original-URL": _url("/api/..%2fagent/payroll-agent/"),
                },
            )
        assert response.status_code == 401
        mock_cognito_provider.validate_token.assert_not_called()

    def test_host_with_query_character_still_authorizes_the_agent(
        self, mock_cognito_provider, mock_scope_repository_with_data
    ):
        response, check = _call_validate(
            mock_cognito_provider,
            mock_scope_repository_with_data,
            "http://gw?x/api/..%2fagent/payroll-agent/",
            _agent_route("/payroll-agent"),
        )
        assert response.status_code == 403
        assert check.await_args.args[0] == "/payroll-agent"

    def test_mcp_server_under_agent_prefix_gets_the_mcp_scope_check(
        self, mock_cognito_provider, mock_scope_repository_with_data
    ):
        """With an MCP registration from nginx, the server scope check runs."""
        server_check = AsyncMock(return_value=False)
        with patch("auth_server.server.validate_server_tool_access", server_check):
            response, agent_check = _call_validate(
                mock_cognito_provider,
                mock_scope_repository_with_data,
                _url("/agent/payroll-agent/tools/mcp"),
                {
                    "X-Registered-Server-Path": "/agent/payroll-agent/tools",
                    "X-Registered-Route-Mode": "direct",
                    "X-Resolved-Upstream": "https://backend.example.com/mcp",
                    "X-Validate-Binding-Secret": _marker(),
                },
            )
        assert response.status_code == 403
        agent_check.assert_not_awaited()
        server_check.assert_awaited()
        assert server_check.await_args.args[0] == "agent/payroll-agent/tools"

    def test_mcp_server_under_agent_prefix_is_rate_limited_as_that_server(
        self, mock_cognito_provider, mock_scope_repository_with_data
    ):
        """The limit counts against the MCP server /validate authorized, not an
        agent parsed again from the /agent/... URL."""
        limiter = AsyncMock()
        limiter.check = AsyncMock(return_value=type("D", (), {"allowed": True})())
        with (
            patch("auth_server.server.validate_server_tool_access", AsyncMock(return_value=True)),
            patch("rate_limiting_config.RATE_LIMITING_ENABLED", True),
            patch("rate_limiting_config.get_rate_limiter", return_value=limiter),
        ):
            response, _ = _call_validate(
                mock_cognito_provider,
                mock_scope_repository_with_data,
                _url("/agent/payroll-agent/tools/mcp"),
                {
                    "X-Registered-Server-Path": "/agent/payroll-agent/tools",
                    "X-Registered-Route-Mode": "direct",
                    "X-Resolved-Upstream": "https://backend.example.com/mcp",
                    "X-Validate-Binding-Secret": _marker(),
                },
            )
        assert response.status_code == 200, response.text
        limiter.check.assert_awaited_once()
        assert limiter.check.await_args.kwargs["target_entity_type"] == "mcp_server"
        assert limiter.check.await_args.kwargs["target_name"] == "agent/payroll-agent/tools"

    def test_registry_api_call_is_unchanged(
        self, mock_cognito_provider, mock_scope_repository_with_data
    ):
        response, check = _call_validate(
            mock_cognito_provider, mock_scope_repository_with_data, _url("/api/agents")
        )
        assert response.status_code == 200
        check.assert_not_awaited()


class TestStaticTokensStayOnTheirPaths:
    """Registry and federation static tokens apply only to their own paths."""

    _FEDERATION_TOKEN = "f" * 40

    def test_federation_token_refused_on_traversal_to_agent(self):
        with (
            patch.object(server_module, "FEDERATION_STATIC_TOKEN_AUTH_ENABLED", True),
            patch.object(server_module, "FEDERATION_STATIC_TOKEN", self._FEDERATION_TOKEN),
        ):
            response = TestClient(server_module.app).get(
                "/validate",
                headers={
                    "X-Authorization": f"Bearer {self._FEDERATION_TOKEN}",
                    "X-Original-URL": _url("/api/federation/..%2f..%2fagent/payroll-agent/"),
                },
            )
        assert response.status_code in (401, 403)
        assert response.headers.get("X-Auth-Method") != "federation-static"

    def test_registry_static_token_refused_on_traversal_to_agent(self):
        from tests.auth_server.unit.test_server import _make_legacy_token_map

        with (
            patch.object(server_module, "REGISTRY_STATIC_TOKEN_AUTH_ENABLED", True),
            patch.object(server_module, "REGISTRY_API_TOKEN", "test-api-key"),
            patch.object(
                server_module, "_STATIC_TOKEN_MAP", _make_legacy_token_map("test-api-key")
            ),
        ):
            response = TestClient(server_module.app).get(
                "/validate",
                headers={
                    "X-Authorization": "Bearer test-api-key",
                    "X-Original-URL": _url("/api/..%2fagent/payroll-agent/"),
                },
            )
        assert response.status_code in (401, 403)
        assert response.headers.get("X-Auth-Method") != "network-trusted"


class TestCrossOriginCookieCheckOnAgentRoutes:
    """A cookie request to an agent route gets the Origin check, however the path is spelled."""

    def test_traversal_is_not_exempt_as_a_registry_call(self):
        request = type("R", (), {"headers": {"Origin": "https://evil.example"}})()
        with (
            patch.object(server_module, "_gateway_trusted_origins", return_value=set()),
            pytest.raises(server_module.HTTPException) as exc_info,
        ):
            server_module._refuse_cross_origin_cookie_request(
                request,
                "session_cookie",
                _url("/api/..%2fagent/payroll-agent/"),
                "POST",
                None,
                None,
            )
        assert exc_info.value.status_code == 403
