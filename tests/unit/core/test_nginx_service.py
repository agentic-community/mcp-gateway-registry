"""
Unit tests for registry/core/nginx_service.py

Tests the NginxConfigService for configuration generation and reload.
"""

import asyncio
import hashlib
import re
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, mock_open, patch
from urllib.parse import urlparse

import httpx
import pytest

from registry.constants import HealthStatus
from registry.core import nginx_service as nginx_module
from registry.core.nginx_service import NginxConfigService
from registry.exceptions import UrlValidationError
from registry.utils import url_guard

# Capture the real write-validate-promote helpers before the autouse fixture
# stubs the module attributes, so the dedicated validation tests can exercise
# the genuine flow (temp write, nginx -t gate, promote-or-restore).
_REAL_WRITE_AND_VALIDATE = nginx_module._write_and_validate_config
_REAL_ATOMIC_WRITE = nginx_module._atomic_write_text

# =============================================================================
# TEST FIXTURES
# =============================================================================


@pytest.fixture(autouse=True)
def mock_atomic_write():
    """Stub the config write + validate path so tests don't touch /etc/nginx.

    The real helpers do tempfile + os.replace against
    settings.nginx_config_path and run ``nginx -t``. In unit tests the path is a
    fixture string ('/etc/nginx/conf.d/nginx_rev_proxy.conf') that the test user
    typically can't write to, and no nginx binary is present. Patching here keeps
    every test that reaches generate_config_async hermetic.

    ``_write_and_validate_config`` is stubbed to delegate to the (mocked)
    ``_atomic_write_text`` so tests that inspect what was written can declare
    this fixture as a parameter and read ``mock_atomic_write.call_args_list`` -
    each call is (path, content). The dedicated validation tests below opt out
    of this stub to exercise the real write-validate-promote flow.
    """
    with patch("registry.core.nginx_service._atomic_write_text") as mock_write:
        with patch(
            "registry.core.nginx_service._write_and_validate_config",
            side_effect=lambda path, content: mock_write(path, content),
        ):
            yield mock_write


@pytest.fixture
def nginx_service():
    """Create a NginxConfigService instance."""
    with patch("registry.core.nginx_service.Path") as mock_path_class:
        # Mock SSL certificate existence checks
        mock_ssl_cert = MagicMock()
        mock_ssl_cert.exists.return_value = False
        mock_ssl_key = MagicMock()
        mock_ssl_key.exists.return_value = False

        # Mock template path existence
        mock_template = MagicMock()
        mock_template.exists.return_value = True

        mock_path_class.return_value = mock_template

        # Mock settings.nginx_updates_enabled to True for testing
        with patch("registry.core.nginx_service.settings") as mock_settings:
            mock_settings.nginx_updates_enabled = True
            mock_settings.auth_provider = "keycloak"
            mock_settings.deployment_mode = MagicMock()
            mock_settings.deployment_mode.value = "with-gateway"
            mock_settings.nginx_config_path = "/etc/nginx/conf.d/nginx_rev_proxy.conf"
            mock_settings.auth_server_url = "http://auth-server:8888"
            mock_settings.registry_url = "https://gateway.example.com"
            mock_settings.keycloak_url = "http://keycloak:8080"
            mock_settings.keycloak_external_url = "http://localhost:8080"
            mock_settings.auth_server_nginx_marker_secret = (
                "test-nginx-marker-secret-0123456789abcdef"
            )

            service = NginxConfigService()
            yield service


@pytest.fixture
def sample_servers():
    """Create sample server configuration."""
    return {
        "/test-server": {
            "server_name": "test-server",
            "proxy_pass_url": "http://localhost:8000/mcp",
            "supported_transports": ["streamable-http"],
            "headers": [{"X-Custom-Header": "value"}],
        },
        "/test-server-2": {
            "server_name": "test-server-2",
            "proxy_pass_url": "https://external.example.com/sse",
            "supported_transports": ["sse"],
        },
    }


@pytest.fixture
def mock_health_service():
    """Create mock health service."""
    mock_service = MagicMock()
    mock_service.server_health_status = {}
    return mock_service


# =============================================================================
# INITIALIZATION TESTS
# =============================================================================


# =============================================================================
# REAL-IP CONFIG RENDERING TESTS (_render_real_ip_config)
# =============================================================================


@pytest.mark.unit
def test_render_real_ip_config_empty_when_unset():
    """Unset TRUSTED_REAL_IP_CIDRS emits nothing (edge deploy, no rewrite)."""
    with patch.dict("os.environ", {}, clear=True):
        assert nginx_module._render_real_ip_config() == ""


@pytest.mark.unit
def test_render_real_ip_config_empty_when_blank():
    """Whitespace-only value is treated as unset."""
    with patch.dict("os.environ", {"TRUSTED_REAL_IP_CIDRS": "   "}):
        assert nginx_module._render_real_ip_config() == ""


@pytest.mark.unit
def test_render_real_ip_config_single_cidr_no_recursion():
    """A single VPC CIDR renders set_real_ip_from + header, but NOT recursion.

    One trusted hop needs no recursion — nginx takes the single right-most entry
    (what that proxy appended). Recursion is reserved for stacked proxies.
    """
    with patch.dict("os.environ", {"TRUSTED_REAL_IP_CIDRS": "10.0.0.0/16"}):
        out = nginx_module._render_real_ip_config()

    assert "set_real_ip_from 10.0.0.0/16;" in out
    assert "real_ip_header X-Forwarded-For;" in out
    assert "real_ip_recursive" not in out


@pytest.mark.unit
def test_render_real_ip_config_multiple_enables_recursion():
    """More than one trusted CIDR (stacked proxies) enables real_ip_recursive on."""
    with patch.dict(
        "os.environ",
        {"TRUSTED_REAL_IP_CIDRS": "10.0.0.0/16, 130.176.0.0/16"},
    ):
        out = nginx_module._render_real_ip_config()

    assert "set_real_ip_from 10.0.0.0/16;" in out
    assert "set_real_ip_from 130.176.0.0/16;" in out
    assert "real_ip_recursive on;" in out


@pytest.mark.unit
def test_render_real_ip_config_multiple_and_bare_ip():
    """Multiple entries render in order; a bare IP normalizes to /32."""
    with patch.dict(
        "os.environ",
        {"TRUSTED_REAL_IP_CIDRS": "10.0.0.0/16, 192.168.1.5 , 2001:db8::/32"},
    ):
        out = nginx_module._render_real_ip_config()

    assert "set_real_ip_from 10.0.0.0/16;" in out
    assert "set_real_ip_from 192.168.1.5/32;" in out
    assert "set_real_ip_from 2001:db8::/32;" in out


@pytest.mark.unit
def test_render_real_ip_config_drops_malformed_entries():
    """Malformed entries are dropped (fail closed) but valid ones survive."""
    with patch.dict(
        "os.environ",
        {"TRUSTED_REAL_IP_CIDRS": "10.0.0.0/16, not-an-ip, 999.999.999.999"},
    ):
        out = nginx_module._render_real_ip_config()

    assert "set_real_ip_from 10.0.0.0/16;" in out
    assert "not-an-ip" not in out
    assert "999.999.999.999" not in out


@pytest.mark.unit
def test_render_real_ip_config_all_invalid_emits_nothing():
    """When every entry is malformed, emit nothing rather than a broken directive."""
    with patch.dict("os.environ", {"TRUSTED_REAL_IP_CIDRS": "garbage, also-bad"}):
        assert nginx_module._render_real_ip_config() == ""


@pytest.mark.unit
def test_render_real_ip_config_rejects_ipv4_catch_all():
    """0.0.0.0/0 is rejected (would trust every peer -> spoofable, fail-open)."""
    with patch.dict("os.environ", {"TRUSTED_REAL_IP_CIDRS": "0.0.0.0/0"}):
        assert nginx_module._render_real_ip_config() == ""


@pytest.mark.unit
def test_render_real_ip_config_rejects_ipv6_catch_all():
    """::/0 is rejected for the same reason as the IPv4 catch-all."""
    with patch.dict("os.environ", {"TRUSTED_REAL_IP_CIDRS": "::/0"}):
        assert nginx_module._render_real_ip_config() == ""


@pytest.mark.unit
def test_render_real_ip_config_drops_catch_all_keeps_valid():
    """A catch-all mixed with a valid CIDR drops only the catch-all."""
    with patch.dict(
        "os.environ",
        {"TRUSTED_REAL_IP_CIDRS": "0.0.0.0/0, 10.0.0.0/16"},
    ):
        out = nginx_module._render_real_ip_config()

    assert "set_real_ip_from 10.0.0.0/16;" in out
    assert "0.0.0.0/0" not in out
    # Only one valid CIDR survived -> no recursion.
    assert "real_ip_recursive" not in out


@pytest.mark.unit
def test_render_real_ip_config_warns_but_honours_broad_range(caplog):
    """A broad non-catch-all range (e.g. /1) is warned about but still emitted.

    Unlike /0 (rejected outright), a /1 is honoured — an operator may have a
    reason — but a warning flags that it trusts an implausibly large peer range.
    """
    import logging

    with patch.dict("os.environ", {"TRUSTED_REAL_IP_CIDRS": "0.0.0.0/1"}):
        with caplog.at_level(logging.WARNING, logger="registry.core.nginx_service"):
            out = nginx_module._render_real_ip_config()

    assert "set_real_ip_from 0.0.0.0/1;" in out
    assert any("very broad" in r.message for r in caplog.records)


@pytest.mark.unit
def test_render_real_ip_config_normal_v6_subnet_no_broad_warning(caplog):
    """A normal IPv6 proxy subnet (/48) must NOT trip the broad-range warning."""
    import logging

    with patch.dict("os.environ", {"TRUSTED_REAL_IP_CIDRS": "2001:db8::/48"}):
        with caplog.at_level(logging.WARNING, logger="registry.core.nginx_service"):
            out = nginx_module._render_real_ip_config()

    assert "set_real_ip_from 2001:db8::/48;" in out
    assert not any("very broad" in r.message for r in caplog.records)


@pytest.mark.unit
def test_nginx_service_init_http_only():
    """Test NginxConfigService initialization with HTTP-only template."""
    with patch("registry.core.nginx_service.Path") as mock_path_class:
        # Mock SSL certificates as not existing
        mock_ssl_cert = MagicMock()
        mock_ssl_cert.exists.return_value = False
        mock_ssl_key = MagicMock()
        mock_ssl_key.exists.return_value = False

        # Mock template paths - return Path-like mocks that stringify correctly
        mock_http_only_template = MagicMock()
        mock_http_only_template.exists.return_value = True
        mock_http_only_template.__str__ = MagicMock(return_value="/templates/nginx_http_only.conf")

        def path_side_effect(path_str):
            if "fullchain.pem" in str(path_str):
                return mock_ssl_cert
            elif "privkey.pem" in str(path_str):
                return mock_ssl_key
            elif "http_only" in str(path_str).lower():
                return mock_http_only_template
            else:
                # For any other path (like http_and_https), return non-existent
                mock = MagicMock()
                mock.exists.return_value = False
                return mock

        mock_path_class.side_effect = path_side_effect

        service = NginxConfigService()

        # Should use HTTP-only template
        assert "http_only" in str(service.nginx_template_path).lower()


@pytest.mark.unit
def test_nginx_service_init_http_and_https():
    """Test NginxConfigService initialization with HTTPS template."""
    with patch("registry.core.nginx_service.Path") as mock_path_class:
        # Mock SSL certificates as existing
        mock_ssl_cert = MagicMock()
        mock_ssl_cert.exists.return_value = True
        mock_ssl_key = MagicMock()
        mock_ssl_key.exists.return_value = True

        # Mock template path with proper string representation
        mock_https_template = MagicMock()
        mock_https_template.exists.return_value = True
        mock_https_template.__str__ = MagicMock(return_value="/templates/nginx_http_and_https.conf")

        def path_side_effect(path_str):
            if "fullchain.pem" in str(path_str):
                return mock_ssl_cert
            elif "privkey.pem" in str(path_str):
                return mock_ssl_key
            elif "http_and_https" in str(path_str).lower():
                return mock_https_template
            else:
                mock = MagicMock()
                mock.exists.return_value = False
                return mock

        mock_path_class.side_effect = path_side_effect

        service = NginxConfigService()

        # Should use HTTP+HTTPS template
        assert "http_and_https" in str(service.nginx_template_path).lower()


# =============================================================================
# GET_ADDITIONAL_SERVER_NAMES TESTS
# =============================================================================


@pytest.mark.unit
@pytest.mark.asyncio
async def test_get_additional_server_names_from_env(nginx_service):
    """Test getting additional server names from environment variable."""
    with patch.dict("os.environ", {"GATEWAY_ADDITIONAL_SERVER_NAMES": "custom.example.com"}):
        result = await nginx_service.get_additional_server_names()

        assert result == "custom.example.com"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_get_additional_server_names_ec2_metadata(nginx_service):
    """Test getting additional server names from EC2 metadata."""
    with patch.dict("os.environ", {}, clear=True):
        mock_client = AsyncMock()

        # Mock token response
        mock_token_response = MagicMock()
        mock_token_response.status_code = 200
        mock_token_response.text = "test-token"

        # Mock IP response
        mock_ip_response = MagicMock()
        mock_ip_response.status_code = 200
        mock_ip_response.text = "10.0.1.100"

        mock_client.put.return_value = mock_token_response
        mock_client.get.return_value = mock_ip_response

        with patch("httpx.AsyncClient") as mock_async_client:
            mock_async_client.return_value.__aenter__.return_value = mock_client

            result = await nginx_service.get_additional_server_names()

            assert result == "10.0.1.100"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_get_additional_server_names_ecs_metadata(nginx_service):
    """Test getting additional server names from ECS metadata."""

    with patch.dict("os.environ", {"ECS_CONTAINER_METADATA_URI": "http://169.254.170.2/v4/test"}):
        mock_client = AsyncMock()
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.text = '{"Networks": [{"IPv4Addresses": ["172.17.0.5"]}]}'

        mock_client.get.return_value = mock_response

        with patch("httpx.AsyncClient") as mock_async_client:
            mock_async_client.return_value.__aenter__.return_value = mock_client

            result = await nginx_service.get_additional_server_names()

            assert result == "172.17.0.5"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_get_additional_server_names_pod_ip(nginx_service):
    """Test getting additional server names from Kubernetes POD_IP."""
    # Mock httpx to fail (simulating no EC2/ECS metadata available)
    mock_client = AsyncMock()
    mock_client.put.side_effect = httpx.ConnectTimeout("Connection timed out")
    mock_client.get.side_effect = httpx.ConnectTimeout("Connection timed out")

    with patch.dict("os.environ", {"POD_IP": "192.168.1.50"}, clear=False):
        # Clear metadata-related env vars
        with patch.dict("os.environ", {"ECS_CONTAINER_METADATA_URI": ""}, clear=False):
            with patch("httpx.AsyncClient") as mock_async_client:
                mock_async_client.return_value.__aenter__.return_value = mock_client

                result = await nginx_service.get_additional_server_names()

                assert result == "192.168.1.50"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_get_additional_server_names_hostname_command(nginx_service):
    """Test getting additional server names from hostname command."""
    with patch.dict("os.environ", {}, clear=True):
        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = "10.1.1.1 192.168.1.1 "

        with patch("subprocess.run", return_value=mock_result):
            with patch("httpx.AsyncClient") as mock_client:
                # Mock EC2 metadata failure
                mock_client.return_value.__aenter__.return_value.put.side_effect = (
                    httpx.ConnectError("No connection")
                )

                result = await nginx_service.get_additional_server_names()

                assert result == "10.1.1.1"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_get_additional_server_names_fallback_empty(nginx_service):
    """Test getting additional server names with no available sources."""
    with patch.dict("os.environ", {}, clear=True):
        with patch("httpx.AsyncClient") as mock_client:
            # Mock EC2 metadata failure
            mock_client.return_value.__aenter__.return_value.put.side_effect = httpx.ConnectError(
                "No connection"
            )

            with patch("subprocess.run") as mock_subprocess:
                # Mock hostname command failure
                mock_subprocess.side_effect = Exception("Command failed")

                result = await nginx_service.get_additional_server_names()

                assert result == ""


@pytest.mark.unit
@pytest.mark.asyncio
async def test_get_additional_server_names_metadata_probes_ignore_proxy_env(nginx_service):
    """Both metadata probes use the direct instance-metadata client, never the env proxy."""
    env = {
        "ECS_CONTAINER_METADATA_URI": "http://169.254.170.2/v4/test",
        "HTTP_PROXY": "http://corp-proxy.internal:3128",
    }
    with patch.dict("os.environ", env, clear=True):
        with patch("httpx.AsyncClient") as mock_async_client:
            mock_async_client.return_value.__aenter__.return_value.put.side_effect = (
                httpx.ConnectError("No connection")
            )
            mock_async_client.return_value.__aenter__.return_value.get.side_effect = (
                httpx.ConnectError("No connection")
            )
            with patch("subprocess.run", side_effect=Exception("Command failed")):
                await nginx_service.get_additional_server_names()

    assert mock_async_client.call_count == 2
    for call in mock_async_client.call_args_list:
        assert call.kwargs["trust_env"] is False
        assert isinstance(call.kwargs["transport"], url_guard._InstanceMetadataAsyncTransport)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_get_additional_server_names_refuses_a_non_metadata_ecs_uri(nginx_service):
    """An ECS metadata URI that is not the metadata address is refused, not fetched."""
    env = {"ECS_CONTAINER_METADATA_URI": "http://attacker.example/v4/test", "POD_IP": "10.9.8.7"}
    with (
        patch.dict("os.environ", env, clear=True),
        patch.object(httpx.AsyncHTTPTransport, "handle_async_request") as direct,
    ):
        result = await nginx_service.get_additional_server_names()

    assert result == "10.9.8.7"
    for call in direct.call_args_list:
        assert call.args[0].url.host == "169.254.169.254"


# =============================================================================
# GENERATE_CONFIG TESTS
# =============================================================================


@pytest.mark.unit
def test_generate_config_from_async_context(nginx_service):
    """Test that generate_config logs error when called from async context."""

    async def async_test():
        result = nginx_service.generate_config({})
        assert result is False

    asyncio.run(async_test())


@pytest.mark.unit
@pytest.mark.asyncio
async def test_generate_config_async_success(nginx_service, sample_servers, mock_health_service):
    """Test successful configuration generation."""
    template_content = """
server {
    listen 80;
    server_name localhost {{ADDITIONAL_SERVER_NAMES}};

{{LOCATION_BLOCKS}}
}
"""

    with patch.object(nginx_service.nginx_template_path, "exists", return_value=True):
        with patch("builtins.open", mock_open(read_data=template_content)):
            with patch("registry.health.service.health_service", mock_health_service):
                # Mark servers as healthy
                mock_health_service.server_health_status = {
                    "/test-server": HealthStatus.HEALTHY,
                    "/test-server-2": HealthStatus.HEALTHY,
                }

                with patch.object(
                    nginx_service, "get_additional_server_names", return_value="10.0.0.1"
                ):
                    with patch.object(nginx_service, "reload_nginx", return_value=True):
                        env_values = {
                            "AUTH_PROVIDER": "keycloak",
                            "KEYCLOAK_URL": "http://keycloak:8080",
                            "NGINX_DISABLE_API_AUTH_REQUEST": "false",
                        }
                        with patch(
                            "os.environ.get",
                            side_effect=lambda key, default=None: env_values.get(key, default),
                        ):
                            result = await nginx_service.generate_config_async(sample_servers)

                            assert result is True


@pytest.mark.unit
@pytest.mark.asyncio
async def test_a2a_blocks_emitted_when_flag_enabled(
    nginx_service, sample_servers, mock_health_service, mock_atomic_write
):
    """A2A location blocks are rendered when the reverse-proxy flag is on."""
    template_content = "server {\n    listen 80;\n{{AGENT_LOCATION_BLOCKS}}\n}\n"

    with patch("registry.core.nginx_service.settings") as mock_settings:
        mock_settings.nginx_updates_enabled = True
        mock_settings.a2a_reverse_proxy_enabled = True
        mock_settings.a2a_reverse_proxy_effective = True
        mock_settings.nginx_config_path = "/etc/nginx/conf.d/nginx_rev_proxy.conf"
        mock_settings.auth_server_url = "http://auth-server:8888"
        mock_settings.registry_url = "https://gateway.example.com"
        mock_settings.keycloak_url = "http://keycloak:8080"
        mock_settings.keycloak_external_url = "http://localhost:8080"
        mock_settings.auth_server_nginx_marker_secret = "test-nginx-marker-secret-0123456789abcdef"
        with patch.object(nginx_service.nginx_template_path, "exists", return_value=True):
            with patch("builtins.open", mock_open(read_data=template_content)):
                with patch("registry.health.service.health_service", mock_health_service):
                    with patch.object(
                        nginx_service, "get_additional_server_names", return_value=""
                    ):
                        with patch.object(nginx_service, "reload_nginx", return_value=True):
                            with patch.object(
                                nginx_service,
                                "_generate_agent_location_blocks",
                                new=AsyncMock(return_value="# A2A_BLOCK_SENTINEL"),
                            ) as gen:
                                result = await nginx_service.generate_config_async(sample_servers)

    assert result is True
    gen.assert_awaited_once()
    written = mock_atomic_write.call_args_list[-1][0][1]
    assert "# A2A_BLOCK_SENTINEL" in written


@pytest.mark.unit
@pytest.mark.asyncio
async def test_a2a_blocks_skipped_when_flag_disabled(
    nginx_service, sample_servers, mock_health_service, mock_atomic_write
):
    """No A2A blocks are generated when the reverse-proxy flag is off (default)."""
    template_content = "server {\n    listen 80;\n{{AGENT_LOCATION_BLOCKS}}\n}\n"

    with patch("registry.core.nginx_service.settings") as mock_settings:
        mock_settings.nginx_updates_enabled = True
        mock_settings.a2a_reverse_proxy_enabled = False
        mock_settings.a2a_reverse_proxy_effective = False
        mock_settings.nginx_config_path = "/etc/nginx/conf.d/nginx_rev_proxy.conf"
        mock_settings.auth_server_url = "http://auth-server:8888"
        mock_settings.registry_url = "https://gateway.example.com"
        mock_settings.keycloak_url = "http://keycloak:8080"
        mock_settings.keycloak_external_url = "http://localhost:8080"
        mock_settings.auth_server_nginx_marker_secret = "test-nginx-marker-secret-0123456789abcdef"
        with patch.object(nginx_service.nginx_template_path, "exists", return_value=True):
            with patch("builtins.open", mock_open(read_data=template_content)):
                with patch("registry.health.service.health_service", mock_health_service):
                    with patch.object(
                        nginx_service, "get_additional_server_names", return_value=""
                    ):
                        with patch.object(nginx_service, "reload_nginx", return_value=True):
                            with patch.object(
                                nginx_service,
                                "_generate_agent_location_blocks",
                                new=AsyncMock(return_value="# A2A_BLOCK_SENTINEL"),
                            ) as gen:
                                result = await nginx_service.generate_config_async(sample_servers)

    assert result is True
    gen.assert_not_awaited()
    written = mock_atomic_write.call_args_list[-1][0][1]
    assert "# A2A_BLOCK_SENTINEL" not in written
    assert "{{AGENT_LOCATION_BLOCKS}}" not in written


@pytest.mark.unit
@pytest.mark.asyncio
async def test_enabling_agent_changes_rendered_config_hash(
    nginx_service, sample_servers, mock_health_service, mock_atomic_write
):
    """Enabling a healthy A2A agent changes the rendered config and its hash.

    Exercises the real render-to-hash path: the agent generator is NOT mocked,
    so the scheduler's hash-based change detection would see a new hash and
    trigger an nginx reload once an agent becomes eligible for proxying.
    """
    import hashlib
    from types import SimpleNamespace

    template_content = "server {\n    listen 80;\n{{AGENT_LOCATION_BLOCKS}}\n}\n"
    healthy_agent = SimpleNamespace(
        path="/flight-booking-agent",
        url="https://flight-booking.dev.example.com",
        name="Flight Booking Agent",
        supported_protocol="a2a",
        health_status="healthy",
    )

    async def _render(enabled_paths, agent_info):
        with patch("registry.core.nginx_service.settings") as mock_settings:
            mock_settings.nginx_updates_enabled = True
            mock_settings.a2a_reverse_proxy_enabled = True
            mock_settings.nginx_config_path = "/etc/nginx/conf.d/nginx_rev_proxy.conf"
            mock_settings.auth_server_url = "http://auth-server:8888"
            mock_settings.registry_url = "https://gateway.example.com"
            mock_settings.keycloak_url = "http://keycloak:8080"
            mock_settings.keycloak_external_url = "http://localhost:8080"
            mock_settings.auth_server_nginx_marker_secret = (
                "test-nginx-marker-secret-0123456789abcdef"
            )
            with patch.object(nginx_service.nginx_template_path, "exists", return_value=True):
                with patch("builtins.open", mock_open(read_data=template_content)):
                    with patch("registry.health.service.health_service", mock_health_service):
                        with patch.object(
                            nginx_service, "get_additional_server_names", return_value=""
                        ):
                            with patch.object(nginx_service, "reload_nginx", return_value=True):
                                with (
                                    patch(
                                        "registry.services.agent_service.agent_service"
                                    ) as mock_agent_svc,
                                    # The backend DNS resolvability guard is an
                                    # environmental dependency; stub it True so the
                                    # test exercises the render path deterministically.
                                    patch.object(
                                        type(nginx_service),
                                        "_agent_backend_resolves",
                                        AsyncMock(return_value=True),
                                    ),
                                ):
                                    mock_agent_svc.get_enabled_agents = AsyncMock(
                                        return_value=enabled_paths
                                    )
                                    mock_agent_svc.get_agent_info = AsyncMock(
                                        return_value=agent_info
                                    )
                                    await nginx_service.generate_config_async(sample_servers)
        return mock_atomic_write.call_args_list[-1][0][1]

    without_agent = await _render([], None)
    with_agent = await _render(["/flight-booking-agent"], healthy_agent)

    assert "/agent/flight-booking-agent/" not in without_agent
    assert "/agent/flight-booking-agent/" in with_agent
    assert (
        hashlib.sha256(without_agent.encode()).hexdigest()
        != hashlib.sha256(with_agent.encode()).hexdigest()
    )


@pytest.mark.unit
@pytest.mark.asyncio
async def test_generate_config_async_template_not_found(nginx_service, sample_servers):
    """Test configuration generation when template is not found."""
    with patch.object(nginx_service.nginx_template_path, "exists", return_value=False):
        result = await nginx_service.generate_config_async(sample_servers)

        assert result is False


@pytest.mark.unit
@pytest.mark.asyncio
async def test_generate_config_async_unhealthy_servers(
    nginx_service, sample_servers, mock_health_service
):
    """Test configuration generation with unhealthy servers."""
    template_content = """
server {
    listen 80;
{{LOCATION_BLOCKS}}
}
"""

    with patch.object(nginx_service.nginx_template_path, "exists", return_value=True):
        with patch("builtins.open", mock_open(read_data=template_content)) as mock_file:
            with patch("registry.health.service.health_service", mock_health_service):
                # Mark servers as unhealthy
                mock_health_service.server_health_status = {
                    "/test-server": HealthStatus.UNHEALTHY_TIMEOUT,
                    "/test-server-2": HealthStatus.UNHEALTHY_CONNECTION_ERROR,
                }

                with patch.object(nginx_service, "get_additional_server_names", return_value=""):
                    with patch.object(nginx_service, "reload_nginx", return_value=True):
                        with patch("os.environ.get", return_value="http://keycloak:8080"):
                            result = await nginx_service.generate_config_async(sample_servers)

                            assert result is True

                            # Verify that config was written
                            mock_file.assert_called()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_generate_config_async_exception(nginx_service, sample_servers):
    """Test configuration generation with exception."""
    with patch.object(nginx_service.nginx_template_path, "exists", return_value=True):
        with patch("builtins.open", side_effect=Exception("File error")):
            result = await nginx_service.generate_config_async(sample_servers)

            assert result is False


# =============================================================================
# RELOAD_NGINX TESTS
# =============================================================================


@pytest.mark.unit
def test_reload_nginx_success(nginx_service):
    """Test successful Nginx reload."""
    mock_test_result = MagicMock()
    mock_test_result.returncode = 0

    mock_reload_result = MagicMock()
    mock_reload_result.returncode = 0

    with patch("subprocess.run") as mock_run:
        mock_run.side_effect = [mock_test_result, mock_reload_result]

        result = nginx_service.reload_nginx()

        assert result is True
        assert mock_run.call_count == 2


@pytest.mark.unit
def test_reload_nginx_config_test_failure(nginx_service):
    """Test Nginx reload when config test fails."""
    mock_test_result = MagicMock()
    mock_test_result.returncode = 1
    mock_test_result.stderr = "Config error"

    with patch("subprocess.run", return_value=mock_test_result):
        result = nginx_service.reload_nginx()

        assert result is False


@pytest.mark.unit
def test_reload_nginx_reload_failure(nginx_service):
    """Test Nginx reload when reload command fails."""
    mock_test_result = MagicMock()
    mock_test_result.returncode = 0

    mock_reload_result = MagicMock()
    mock_reload_result.returncode = 1
    mock_reload_result.stderr = "Reload failed"

    with patch("subprocess.run") as mock_run:
        mock_run.side_effect = [mock_test_result, mock_reload_result]

        result = nginx_service.reload_nginx()

        assert result is False


@pytest.mark.unit
def test_reload_nginx_not_found(nginx_service):
    """Test Nginx reload when nginx command is not found."""
    with patch("subprocess.run", side_effect=FileNotFoundError("nginx not found")):
        result = nginx_service.reload_nginx()

        assert result is False


@pytest.mark.unit
def test_reload_nginx_exception(nginx_service):
    """Test Nginx reload with unexpected exception."""
    with patch("subprocess.run", side_effect=Exception("Unexpected error")):
        result = nginx_service.reload_nginx()

        assert result is False


# =============================================================================
# TRANSPORT LOCATION BLOCKS TESTS
# =============================================================================


@pytest.mark.unit
def test_generate_transport_location_blocks_streamable_http(nginx_service):
    """Test generating location blocks for streamable-http transport."""
    server_info = {
        "proxy_pass_url": "http://localhost:8000/mcp",
        "supported_transports": ["streamable-http"],
    }

    blocks = nginx_service._generate_transport_location_blocks("/test", server_info)

    assert len(blocks) == 1
    assert "location {{ROOT_PATH}}/test" in blocks[0]
    # Issue #1026 - MCP traffic is routed through auth_server mcp-proxy.
    assert "proxy_pass http://auth-server:8888/mcp-proxy/test/" in blocks[0]
    # $backend_url is set in the rewrite phase so the /validate
    # subrequest can bind it into the internal token, then forwarded as X-Upstream-Url.
    assert 'set $backend_url "http://localhost:8000/mcp"' in blocks[0]
    assert "proxy_set_header X-Upstream-Url $backend_url" in blocks[0]


@pytest.mark.unit
def test_obo_location_block_sets_per_server_resource_metadata(nginx_service):
    """An obo_exchange server's location block overrides $mcp_resource_metadata
    with its per-server PRM so RFC 9728 clients discover the per-server resource."""
    import registry.core.nginx_service as ns

    # The nginx_service fixture patches registry.core.nginx_service.settings with a
    # MagicMock; set the concrete registry_url the obo PRM builder needs (a bare
    # MagicMock attr has no scheme and build_per_server_prm_url would raise).
    ns.settings.registry_url = "https://gw.example.com"
    server_info = {
        "proxy_pass_url": "http://localhost:8000/mcp",
        "supported_transports": ["streamable-http"],
        "egress_auth_mode": "obo_exchange",
    }

    blocks = nginx_service._generate_transport_location_blocks("/obo-echo", server_info)

    assert len(blocks) == 1
    assert "set $mcp_resource_metadata " in blocks[0]
    # The per-server PRM path segment is present.
    assert "oauth-protected-resource/obo-echo" in blocks[0]


@pytest.mark.unit
def test_per_server_prm_toggle_adds_override_for_lenient_plain_server(nginx_service):
    """With per_server_prm_all_providers on, a plain server on a lenient IdP
    (Keycloak) also overrides
    $mcp_resource_metadata with its per-server PRM, so spec-strict clients get
    the path-qualified challenge instead of the gateway-wide one."""
    import registry.api.wellknown_routes as wkr
    import registry.core.nginx_service as ns

    ns.settings.registry_url = "https://gw.example.com"
    server_info = {
        "proxy_pass_url": "http://localhost:8000/mcp",
        "supported_transports": ["streamable-http"],
        "egress_auth_mode": "none",
    }

    with (
        patch.object(wkr.settings, "per_server_prm_all_providers", True),
        patch.object(wkr.settings, "auth_provider", "keycloak"),
    ):
        blocks = nginx_service._generate_transport_location_blocks("/demo", server_info)

    assert len(blocks) == 1
    assert "set $mcp_resource_metadata " in blocks[0]
    assert "oauth-protected-resource/demo" in blocks[0]


@pytest.mark.unit
def test_per_server_prm_toggle_off_keeps_lenient_plain_server_on_global_prm(nginx_service):
    """REGRESSION GUARD: with the toggle off (the shipped default) a plain
    Keycloak server's location must NOT override $mcp_resource_metadata; the
    401 keeps pointing at the gateway-wide PRM (unchanged behavior)."""
    import registry.api.wellknown_routes as wkr
    import registry.core.nginx_service as ns

    ns.settings.registry_url = "https://gw.example.com"
    server_info = {
        "proxy_pass_url": "http://localhost:8000/mcp",
        "supported_transports": ["streamable-http"],
        "egress_auth_mode": "none",
    }

    with (
        patch.object(wkr.settings, "per_server_prm_all_providers", False),
        patch.object(wkr.settings, "auth_provider", "keycloak"),
    ):
        blocks = nginx_service._generate_transport_location_blocks("/demo", server_info)

    assert len(blocks) == 1
    assert "set $mcp_resource_metadata" not in blocks[0]


@pytest.mark.unit
def test_obo_location_block_sanitizes_hostile_path(nginx_service):
    """Defense-in-depth: a hostile persisted path (pre-validator legacy data) must
    not break out of the quoted `set $mcp_resource_metadata "..."` directive.

    ServerInfo now rejects such a path at registration, but the render layer still
    escapes it (the per-site guard behind the model validator). A raw quote must be
    backslash-escaped and a newline collapsed, so no bare `";` can terminate the
    directive and inject nginx config."""
    import registry.core.nginx_service as ns

    ns.settings.registry_url = "https://gw.example.com"
    hostile_path = '/x" ; return 200 "pwned"; #'
    server_info = {
        "proxy_pass_url": "http://localhost:8000/mcp",
        "supported_transports": ["streamable-http"],
        "egress_auth_mode": "obo_exchange",
    }

    blocks = nginx_service._generate_transport_location_blocks(hostile_path, server_info)

    assert len(blocks) == 1
    block = blocks[0]
    # The obo override must be present (proves we're exercising the obo path).
    assert "set $mcp_resource_metadata " in block
    # The set directive renders on a single line (no newline in the hostile path
    # survived to split it) ...
    set_lines = [ln for ln in block.splitlines() if "set $mcp_resource_metadata" in ln]
    assert len(set_lines) == 1
    directive = set_lines[0]
    # ... and every embedded double-quote from the hostile path is backslash-
    # escaped, leaving exactly two REAL (unescaped) string delimiters. A successful
    # break-out (bare `"` closing the string early) would leave an odd count of
    # real delimiters, so this is the injection invariant.
    real_delimiters = directive.count('"') - directive.count('\\"')
    assert real_delimiters == 2
    # The trailing `; return 200 ...` only ever appears INSIDE the quoted value
    # (preceded by the escaped quote), never as a bare directive break-out.
    assert '\\" ; return 200 ' in directive


@pytest.mark.unit
def test_generate_transport_location_blocks_sse(nginx_service):
    """Test generating location blocks for SSE transport."""
    server_info = {
        "proxy_pass_url": "http://localhost:8000/sse",
        "supported_transports": ["sse"],
    }

    blocks = nginx_service._generate_transport_location_blocks("/test", server_info)

    assert len(blocks) == 1
    assert "location {{ROOT_PATH}}/test" in blocks[0]
    # Issue #1026 - MCP traffic is routed through auth_server mcp-proxy.
    assert "proxy_pass http://auth-server:8888/mcp-proxy/test/" in blocks[0]
    assert 'set $backend_url "http://localhost:8000/sse"' in blocks[0]
    assert "proxy_set_header X-Upstream-Url $backend_url" in blocks[0]


@pytest.mark.unit
def test_generate_transport_location_blocks_both_transports(nginx_service):
    """Test generating location blocks when both transports are supported."""
    server_info = {
        "proxy_pass_url": "http://localhost:8000/mcp",
        "supported_transports": ["streamable-http", "sse"],
    }

    blocks = nginx_service._generate_transport_location_blocks("/test", server_info)

    # Should prefer streamable-http
    assert len(blocks) == 1
    assert "location {{ROOT_PATH}}/test" in blocks[0]


@pytest.mark.unit
def test_generate_transport_location_blocks_no_transports(nginx_service):
    """Test generating location blocks with no specified transports."""
    server_info = {
        "proxy_pass_url": "http://localhost:8000",
        "supported_transports": [],
    }

    blocks = nginx_service._generate_transport_location_blocks("/test", server_info)

    # Should default to streamable-http
    assert len(blocks) == 1
    assert "location {{ROOT_PATH}}/test" in blocks[0]


# =============================================================================
# CREATE_LOCATION_BLOCK TESTS
# =============================================================================


@pytest.mark.unit
def test_create_location_block_streamable_http(nginx_service):
    """Test creating location block for streamable-http."""
    block = nginx_service._create_location_block(
        "/test", "http://localhost:8000/mcp", "streamable-http"
    )

    assert "location {{ROOT_PATH}}/test" in block
    # Issue #1026 - proxy hop lands on auth_server mcp-proxy, upstream goes in header.
    assert "proxy_pass http://auth-server:8888/mcp-proxy/test/" in block
    assert 'set $backend_url "http://localhost:8000/mcp"' in block
    assert "proxy_set_header X-Upstream-Url $backend_url" in block
    # capture + forward the /validate-minted internal token.
    assert "auth_request_set $auth_internal_token $upstream_http_x_internal_token" in block
    assert "proxy_set_header X-Internal-Token $auth_internal_token" in block
    # Rate-limit passthrough (issue #295): capture the throttle marker + headers so
    # @forbidden_error can rewrite a throttle-403 into a real 429 + Retry-After.
    assert "auth_request_set $rl_throttled $upstream_http_x_ratelimit_throttled" in block
    assert "auth_request_set $rl_limit $upstream_http_x_ratelimit_limit" in block
    assert "auth_request_set $rl_reset $upstream_http_x_ratelimit_reset" in block
    assert "auth_request_set $rl_retry $upstream_http_retry_after" in block
    # Issue #2006: capture the JSON-RPC error body @forbidden_error returns.
    assert "auth_request_set $mcp_error_body $upstream_http_x_mcp_error_body" in block
    assert "proxy_buffering off" in block
    assert "auth_request /validate" in block
    # Upstream timeouts derived from MCP_PROXY_TIMEOUT so long-running MCP tool
    # calls aren't severed by nginx before the inner auth-server hop times out.
    # The exact read/send value is asserted in TestResolveMcpProxyReadTimeout;
    # here we only assert the directives are emitted (no unresolved f-string).
    assert "proxy_read_timeout " in block
    assert "proxy_send_timeout " in block
    assert "proxy_connect_timeout 10s" in block
    assert "{mcp_proxy_read_timeout}" not in block


@pytest.mark.unit
def test_create_location_block_selects_version_in_its_own_location(nginx_service):
    """A pinned direct request selects this registration's own version.

    Selection is rewrite-phase ``set`` directives in the registration's location,
    so /validate reads the shared ``$resolved_version``. A ``$uri``-keyed global
    map first read inside /validate evaluates against ``/validate`` and loses it.
    """
    from registry.core.nginx_service import _VersionRoute

    active = {"proxy_pass_url": "https://jira.example.com/mcp", "version": "v2"}
    routes = [
        _VersionRoute("v2", "", active),
        _VersionRoute(
            "v1", "/jira:v1", {"path": "/jira:v1", "proxy_pass_url": "https://old.example.com/mcp"}
        ),
    ]
    block = nginx_service._create_location_block(
        "/jira", active["proxy_pass_url"], "streamable-http", active, version_routes=routes
    )

    selection = (
        'if ($http_x_mcp_server_version = "v1") {\n'
        '            set $backend_url "https://old.example.com/mcp";\n'
        '            set $resolved_version "/jira:v1";\n'
        "        }"
    )
    assert selection in block
    assert "$versioned_backend" not in block
    assert 'add_header X-MCP-Version-Routing "enabled" always;' in block


@pytest.mark.unit
def test_create_location_block_sse(nginx_service):
    """Test creating location block for SSE."""
    block = nginx_service._create_location_block("/test", "http://localhost:8000/sse", "sse")

    assert "location {{ROOT_PATH}}/test" in block
    # Issue #1026 - proxy hop lands on auth_server mcp-proxy, upstream goes in header.
    assert "proxy_pass http://auth-server:8888/mcp-proxy/test/" in block
    assert 'set $backend_url "http://localhost:8000/sse"' in block
    assert "proxy_set_header X-Upstream-Url $backend_url" in block
    assert "proxy_buffering off" in block
    assert "proxy_set_header Connection $http_connection" in block


@pytest.mark.unit
def test_create_location_block_external_service(nginx_service):
    """Test creating location block for external HTTPS service."""
    block = nginx_service._create_location_block(
        "/test", "https://api.example.com/mcp", "streamable-http"
    )

    assert "location {{ROOT_PATH}}/test" in block
    # Issue #1026 - proxy hop lands on auth_server mcp-proxy, upstream goes in header.
    assert "proxy_pass http://auth-server:8888/mcp-proxy/test/" in block
    assert 'set $backend_url "https://api.example.com/mcp"' in block
    assert "proxy_set_header X-Upstream-Url $backend_url" in block
    # Should use upstream hostname for external services
    assert "proxy_set_header Host api.example.com" in block


@pytest.mark.unit
def test_create_location_block_internal_service(nginx_service):
    """Test creating location block for internal service."""
    block = nginx_service._create_location_block(
        "/test", "http://backend:8000/mcp", "streamable-http"
    )

    assert "location {{ROOT_PATH}}/test" in block
    # Issue #1026 - proxy hop lands on auth_server mcp-proxy, upstream goes in header.
    assert "proxy_pass http://auth-server:8888/mcp-proxy/test/" in block
    assert 'set $backend_url "http://backend:8000/mcp"' in block
    assert "proxy_set_header X-Upstream-Url $backend_url" in block
    # Should preserve original host for internal services
    assert "proxy_set_header Host $host" in block


@pytest.mark.unit
@pytest.mark.parametrize("transport", ["streamable-http", "sse", "direct"])
@pytest.mark.parametrize("egress_mode", ["none", "oauth_user", "pat", "obo_exchange"])
def test_direct_route_location_only_proxies_to_mcp_proxy(nginx_service, transport, egress_mode):
    """Every proxy_pass in a direct-route location targets the mcp-proxy hop.

    The auth-server authorizes the synthetic connect tool (issue #1860) as
    tools/list on a direct route, which is safe only because the mcp-proxy hop
    answers that tool itself and never forwards it (see _scope_check_target in
    auth_server/server.py). A direct location that proxied straight to a backend
    would turn that exemption into a tool-grant bypass, so this pins the nginx
    side of the contract.
    """
    server_info = {
        "proxy_pass_url": "https://api.example.com/mcp",
        "egress_auth_mode": egress_mode,
    }
    block = nginx_service._create_location_block(
        "/test", "https://api.example.com/mcp", transport, server_info
    )

    assert 'set $registered_route_mode "direct";' in block
    proxy_passes = [
        line.strip() for line in block.splitlines() if line.strip().startswith("proxy_pass ")
    ]
    assert proxy_passes == ["proxy_pass http://auth-server:8888/mcp-proxy/test/;"]


@pytest.mark.unit
def test_create_location_block_direct_transport(nginx_service):
    """Test creating location block for direct transport."""
    block = nginx_service._create_location_block("/test", "http://localhost:8000", "direct")

    assert "location {{ROOT_PATH}}/test" in block
    # Issue #1026 - proxy hop lands on auth_server mcp-proxy, upstream goes in header.
    assert "proxy_pass http://auth-server:8888/mcp-proxy/test/" in block
    assert 'set $backend_url "http://localhost:8000"' in block
    assert "proxy_set_header X-Upstream-Url $backend_url" in block
    assert "proxy_cache off" in block


@pytest.mark.unit
def test_create_location_block_appends_trailing_slash(nginx_service):
    """Issue #1501: a server path without a trailing slash must render as a
    trailing-slash location so nginx does a subtree prefix match (`/a/`) instead
    of hijacking any URL that merely starts with the path (`/a` matches /api/...).
    """
    block = nginx_service._create_location_block(
        "/a", "http://localhost:8000/mcp", "streamable-http"
    )

    # The location directive is normalised to end with a slash ...
    assert "location {{ROOT_PATH}}/a/ {" in block
    # ... and must NOT emit the bare-path form that prefix-matches /api, /auth, etc.
    assert "location {{ROOT_PATH}}/a {" not in block


@pytest.mark.unit
def test_create_location_block_preserves_single_trailing_slash(nginx_service):
    """A path already ending in a slash stays a single-slash location (no `//`)."""
    block = nginx_service._create_location_block(
        "/test/", "http://localhost:8000/mcp", "streamable-http"
    )

    assert "location {{ROOT_PATH}}/test/ {" in block
    assert "location {{ROOT_PATH}}/test// {" not in block


@pytest.mark.unit
def test_create_location_block_normalises_multi_segment_path(nginx_service):
    """A multi-segment path (e.g. a peer-registry namespaced server) keeps its
    inner segments and only gains a single trailing slash."""
    block = nginx_service._create_location_block(
        "/peer-registry/server-name", "http://localhost:8000/mcp", "streamable-http"
    )

    assert "location {{ROOT_PATH}}/peer-registry/server-name/ {" in block
    assert "location {{ROOT_PATH}}/peer-registry/server-name {" not in block


def _location_bodies(block: str) -> dict[str, str]:
    """Map each `location ... {` header line in a rendered block to its body."""
    bodies: dict[str, str] = {}
    for chunk in block.split("\n    location ")[1:]:
        header, _, body = chunk.partition("\n")
        bodies[f"location {header.strip()}"] = body.rstrip().removesuffix("}").rstrip()
    return bodies


@pytest.mark.unit
def test_create_location_block_root_endpoint_serves_bare_path(nginx_service):
    """A root-endpoint server (append_mcp_path=False) is reached at the bare path,
    so it also gets an exact-match location there. Without it nginx answers the
    bare path with a 301 to the trailing-slash form, which MCP clients do not
    follow on a POST."""
    block = nginx_service._create_location_block(
        "/aws-knowledge",
        "https://knowledge-mcp.example.com",
        "streamable-http",
        {"append_mcp_path": False},
    )

    bodies = _location_bodies(block)
    assert set(bodies) == {
        "location {{ROOT_PATH}}/aws-knowledge/ {",
        "location = {{ROOT_PATH}}/aws-knowledge {",
    }
    # Same auth_request, rate limits, body capture and headers: one body, rendered twice.
    assert (
        bodies["location = {{ROOT_PATH}}/aws-knowledge {"]
        == (bodies["location {{ROOT_PATH}}/aws-knowledge/ {"])
    )
    assert "auth_request /validate;" in bodies["location = {{ROOT_PATH}}/aws-knowledge {"]
    # Never the bare prefix form that issue #1501 removed.
    assert "location {{ROOT_PATH}}/aws-knowledge {" not in block


@pytest.mark.unit
@pytest.mark.parametrize("server_info", [None, {}, {"append_mcp_path": True}])
def test_create_location_block_no_bare_path_unless_root_endpoint(nginx_service, server_info):
    """Only an explicit append_mcp_path=False adds the exact-match location."""
    block = nginx_service._create_location_block(
        "/aws-knowledge",
        "https://knowledge-mcp.example.com/mcp",
        "streamable-http",
        server_info,
    )

    assert list(_location_bodies(block)) == ["location {{ROOT_PATH}}/aws-knowledge/ {"]


@pytest.mark.unit
@pytest.mark.parametrize("path", sorted(nginx_module.TEMPLATE_EXACT_LOCATIONS))
def test_create_location_block_skips_bare_path_the_template_owns(nginx_service, path):
    """A root-endpoint server registered at a path the template already declares
    with `location =` keeps only its prefix block: a duplicate exact-match
    location would fail `nginx -t` for the whole config."""
    block = nginx_service._create_location_block(
        path, "https://backend.example.com", "streamable-http", {"append_mcp_path": False}
    )

    assert list(_location_bodies(block)) == [f"location {{{{ROOT_PATH}}}}{path}/ {{"]


@pytest.mark.unit
def test_template_exact_locations_match_the_bundled_templates():
    """TEMPLATE_EXACT_LOCATIONS lists every `location =` the bundled templates
    declare, so a template change cannot silently reopen the duplicate."""
    docker_dir = Path(__file__).resolve().parents[3] / "docker"
    exact = re.compile(r"^\s*location\s+=\s+(\S+)\s+\{", re.MULTILINE)
    declared: set[str] = set()
    for template in ("nginx_rev_proxy_http_only.conf", "nginx_rev_proxy_http_and_https.conf"):
        text = (docker_dir / template).read_text()
        declared |= {p.replace("{{ROOT_PATH}}", "") for p in exact.findall(text)}

    assert declared == nginx_module.TEMPLATE_EXACT_LOCATIONS


@pytest.mark.unit
@pytest.mark.parametrize("path", ["/", "//", "///", ""])
def test_generate_transport_location_blocks_skips_empty_path(nginx_service, path):
    """Issue #1501 render-time mirror of validate_server_path: a persisted path
    that normalizes to empty (bypassed registration validation) must NOT render
    a gateway-wide `location /` block. The offending server is skipped; the rest
    of the config is unaffected."""
    blocks = nginx_service._generate_transport_location_blocks(
        path, {"proxy_pass_url": "http://localhost:8000/mcp"}
    )

    assert blocks == []


# =============================================================================


@pytest.mark.unit
@pytest.mark.asyncio
async def test_generate_config_async_keycloak_parsing(
    nginx_service, sample_servers, mock_health_service, mock_atomic_write
):
    """Test Keycloak URL parsing in configuration generation."""
    template_content = """
server {
    proxy_pass {{KEYCLOAK_SCHEME}}://{{KEYCLOAK_HOST}}:{{KEYCLOAK_PORT}};
{{LOCATION_BLOCKS}}
}
"""

    with patch.object(nginx_service.nginx_template_path, "exists", return_value=True):
        with patch("builtins.open", mock_open(read_data=template_content)) as mock_file:
            with patch("registry.health.service.health_service", mock_health_service):
                mock_health_service.server_health_status = {
                    "/test-server": HealthStatus.HEALTHY,
                }

                with patch.object(nginx_service, "get_additional_server_names", return_value=""):
                    with patch.object(nginx_service, "reload_nginx", return_value=True):
                        env_values = {
                            "AUTH_PROVIDER": "keycloak",
                            "KEYCLOAK_URL": "https://keycloak.example.com:8443",
                            "NGINX_DISABLE_API_AUTH_REQUEST": "false",
                        }
                        with patch(
                            "os.environ.get",
                            side_effect=lambda key, default=None: env_values.get(key, default),
                        ):
                            result = await nginx_service.generate_config_async(sample_servers)

                            assert result is True

                            # Verify file was written with parsed Keycloak values
                            write_calls = list(mock_atomic_write.call_args_list)
                            assert len(write_calls) > 0
                            written_content = write_calls[0][0][1]
                            # Verify the template variables were substituted with
                            # the parsed Keycloak URL components
                            parsed_keycloak = urlparse("https://keycloak.example.com:8443")
                            assert parsed_keycloak.hostname in written_content
                            assert str(parsed_keycloak.port) in written_content


# =============================================================================
# KEYCLOAK CONDITIONAL LOCATION TESTS
# =============================================================================


@pytest.mark.unit
@pytest.mark.asyncio
async def test_generate_config_async_strips_keycloak_locations_for_entra(
    nginx_service, sample_servers, mock_health_service, mock_atomic_write
):
    """Test that Keycloak location blocks are stripped when AUTH_PROVIDER is entra."""
    template_content = """
server {
    listen 80;
    server_name localhost {{ADDITIONAL_SERVER_NAMES}};

    # {{KEYCLOAK_LOCATIONS_START}}
    location /keycloak/ {
        proxy_pass {{KEYCLOAK_SCHEME}}://{{KEYCLOAK_HOST}}:{{KEYCLOAK_PORT}}/;
    }

    location /realms/ {
        proxy_pass {{KEYCLOAK_SCHEME}}://{{KEYCLOAK_HOST}}:{{KEYCLOAK_PORT}}/realms/;
    }
    # {{KEYCLOAK_LOCATIONS_END}}

{{LOCATION_BLOCKS}}
}
"""

    env_values = {
        "AUTH_PROVIDER": "entra",
        "KEYCLOAK_URL": "http://keycloak:8080",
        "NGINX_DISABLE_API_AUTH_REQUEST": "false",
    }

    with patch.object(nginx_service.nginx_template_path, "exists", return_value=True):
        with patch("builtins.open", mock_open(read_data=template_content)) as mock_file:
            with patch("registry.health.service.health_service", mock_health_service):
                mock_health_service.server_health_status = {
                    "/test-server": HealthStatus.HEALTHY,
                }

                with patch.object(nginx_service, "get_additional_server_names", return_value=""):
                    with patch.object(nginx_service, "reload_nginx", return_value=True):
                        with patch(
                            "os.environ.get",
                            side_effect=lambda key, default=None: env_values.get(key, default),
                        ):
                            result = await nginx_service.generate_config_async(sample_servers)

                            assert result is True

                            # Verify the written config does not contain keycloak locations
                            write_calls = mock_atomic_write.call_args_list
                            assert len(write_calls) > 0
                            written_content = write_calls[0][0][1]
                            assert "/keycloak/" not in written_content
                            assert "/realms/" not in written_content
                            assert "KEYCLOAK_LOCATIONS_START" not in written_content


@pytest.mark.unit
@pytest.mark.asyncio
async def test_generate_config_async_keeps_keycloak_locations_for_keycloak(
    nginx_service, sample_servers, mock_health_service, mock_atomic_write
):
    """Test that Keycloak location blocks are kept when AUTH_PROVIDER is keycloak."""
    template_content = """
server {
    listen 80;
    server_name localhost {{ADDITIONAL_SERVER_NAMES}};

    # {{KEYCLOAK_LOCATIONS_START}}
    location /keycloak/ {
        proxy_pass {{KEYCLOAK_SCHEME}}://{{KEYCLOAK_HOST}}:{{KEYCLOAK_PORT}}/;
    }

    location /realms/ {
        proxy_pass {{KEYCLOAK_SCHEME}}://{{KEYCLOAK_HOST}}:{{KEYCLOAK_PORT}}/realms/;
    }
    # {{KEYCLOAK_LOCATIONS_END}}

{{LOCATION_BLOCKS}}
}
"""

    env_values = {
        "AUTH_PROVIDER": "keycloak",
        "KEYCLOAK_URL": "https://keycloak.example.com:8443",
        "NGINX_DISABLE_API_AUTH_REQUEST": "false",
    }

    with patch.object(nginx_service.nginx_template_path, "exists", return_value=True):
        with patch("builtins.open", mock_open(read_data=template_content)) as mock_file:
            with patch("registry.health.service.health_service", mock_health_service):
                mock_health_service.server_health_status = {
                    "/test-server": HealthStatus.HEALTHY,
                }

                with patch.object(nginx_service, "get_additional_server_names", return_value=""):
                    with patch.object(nginx_service, "reload_nginx", return_value=True):
                        with patch(
                            "os.environ.get",
                            side_effect=lambda key, default=None: env_values.get(key, default),
                        ):
                            result = await nginx_service.generate_config_async(sample_servers)

                            assert result is True

                            # Verify the written config contains keycloak locations with substituted values
                            write_calls = mock_atomic_write.call_args_list
                            assert len(write_calls) > 0
                            written_content = write_calls[0][0][1]
                            assert "/keycloak/" in written_content
                            assert "/realms/" in written_content
                            # Verify the template variables were substituted with
                            # the parsed Keycloak URL components
                            parsed_keycloak = urlparse("https://keycloak.example.com:8443")
                            assert parsed_keycloak.hostname in written_content
                            assert str(parsed_keycloak.port) in written_content


@pytest.mark.unit
@pytest.mark.asyncio
async def test_generate_config_async_strips_keycloak_locations_for_cognito(
    nginx_service, sample_servers, mock_health_service, mock_atomic_write
):
    """Test that Keycloak location blocks are stripped when AUTH_PROVIDER is cognito."""
    template_content = """
server {
    listen 80;
    server_name localhost {{ADDITIONAL_SERVER_NAMES}};

    # {{KEYCLOAK_LOCATIONS_START}}
    location /keycloak/ {
        proxy_pass {{KEYCLOAK_SCHEME}}://{{KEYCLOAK_HOST}}:{{KEYCLOAK_PORT}}/;
    }
    # {{KEYCLOAK_LOCATIONS_END}}

{{LOCATION_BLOCKS}}
}
"""

    env_values = {
        "AUTH_PROVIDER": "cognito",
        "NGINX_DISABLE_API_AUTH_REQUEST": "false",
    }

    with patch.object(nginx_service.nginx_template_path, "exists", return_value=True):
        with patch("builtins.open", mock_open(read_data=template_content)) as mock_file:
            with patch("registry.health.service.health_service", mock_health_service):
                mock_health_service.server_health_status = {}

                with patch.object(nginx_service, "get_additional_server_names", return_value=""):
                    with patch.object(nginx_service, "reload_nginx", return_value=True):
                        with patch(
                            "os.environ.get",
                            side_effect=lambda key, default=None: env_values.get(key, default),
                        ):
                            result = await nginx_service.generate_config_async(sample_servers)

                            assert result is True

                            write_calls = mock_atomic_write.call_args_list
                            assert len(write_calls) > 0
                            written_content = write_calls[0][0][1]
                            assert "/keycloak/" not in written_content


# =============================================================================
# AUTH_SERVER_URL PLACEHOLDER SUBSTITUTION (#553)
# =============================================================================


@pytest.mark.unit
@pytest.mark.asyncio
async def test_generate_config_async_auth_server_url_parsing(
    nginx_service, sample_servers, mock_health_service, mock_atomic_write
):
    """Test AUTH_SERVER_URL parsing substitutes placeholders (#553)."""
    template_content = """
server {
    proxy_pass http://{{AUTH_SERVER_HOST}}:{{AUTH_SERVER_PORT}}/validate;
{{LOCATION_BLOCKS}}
}
"""

    with patch.object(nginx_service.nginx_template_path, "exists", return_value=True):
        with patch("builtins.open", mock_open(read_data=template_content)):
            with patch("registry.health.service.health_service", mock_health_service):
                mock_health_service.server_health_status = {
                    "/test-server": HealthStatus.HEALTHY,
                }

                with patch.object(nginx_service, "get_additional_server_names", return_value=""):
                    with patch.object(nginx_service, "reload_nginx", return_value=True):
                        env_values = {
                            "AUTH_PROVIDER": "keycloak",
                            "KEYCLOAK_URL": "http://keycloak:8080",
                            "AUTH_SERVER_URL": "http://auth.internal.svc.cluster.local:8888",
                            "NGINX_DISABLE_API_AUTH_REQUEST": "false",
                        }
                        with patch(
                            "os.environ.get",
                            side_effect=lambda key, default=None: env_values.get(key, default),
                        ):
                            result = await nginx_service.generate_config_async(sample_servers)

                            assert result is True

                            written_content = mock_atomic_write.call_args_list[0][0][1]
                            assert "auth.internal.svc.cluster.local" in written_content
                            assert "8888" in written_content
                            assert "{{AUTH_SERVER_HOST}}" not in written_content
                            assert "{{AUTH_SERVER_PORT}}" not in written_content


@pytest.mark.unit
@pytest.mark.asyncio
async def test_generate_config_async_auth_server_url_default(
    nginx_service, sample_servers, mock_health_service, mock_atomic_write
):
    """Test AUTH_SERVER_URL defaults to auth-server:8888 when unset (#553)."""
    template_content = """
server {
    proxy_pass http://{{AUTH_SERVER_HOST}}:{{AUTH_SERVER_PORT}}/validate;
{{LOCATION_BLOCKS}}
}
"""

    with patch.object(nginx_service.nginx_template_path, "exists", return_value=True):
        with patch("builtins.open", mock_open(read_data=template_content)):
            with patch("registry.health.service.health_service", mock_health_service):
                mock_health_service.server_health_status = {}

                with patch.object(nginx_service, "get_additional_server_names", return_value=""):
                    with patch.object(nginx_service, "reload_nginx", return_value=True):
                        env_values = {
                            "AUTH_PROVIDER": "keycloak",
                            "KEYCLOAK_URL": "http://keycloak:8080",
                            "NGINX_DISABLE_API_AUTH_REQUEST": "false",
                        }
                        with patch(
                            "os.environ.get",
                            side_effect=lambda key, default=None: env_values.get(key, default),
                        ):
                            result = await nginx_service.generate_config_async(sample_servers)

                            assert result is True
                            written_content = mock_atomic_write.call_args_list[0][0][1]
                            assert "auth-server" in written_content
                            assert "8888" in written_content


@pytest.mark.unit
@pytest.mark.asyncio
async def test_generate_config_async_auth_server_url_parse_fallback(
    nginx_service, sample_servers, mock_health_service, mock_atomic_write
):
    """Test AUTH_SERVER_URL falls back to defaults on parse exception (#553)."""
    template_content = """
server {
    proxy_pass http://{{AUTH_SERVER_HOST}}:{{AUTH_SERVER_PORT}}/validate;
{{LOCATION_BLOCKS}}
}
"""

    env_values = {
        "AUTH_PROVIDER": "keycloak",
        "KEYCLOAK_URL": "http://keycloak:8080",
        "AUTH_SERVER_URL": "http://auth.example.com:9999",
        "NGINX_DISABLE_API_AUTH_REQUEST": "false",
    }

    with patch.object(nginx_service.nginx_template_path, "exists", return_value=True):
        with patch("builtins.open", mock_open(read_data=template_content)):
            with patch("registry.health.service.health_service", mock_health_service):
                mock_health_service.server_health_status = {}

                with patch.object(nginx_service, "get_additional_server_names", return_value=""):
                    with patch.object(nginx_service, "reload_nginx", return_value=True):
                        with patch(
                            "os.environ.get",
                            side_effect=lambda key, default=None: env_values.get(key, default),
                        ):
                            # Force urlparse to raise when parsing AUTH_SERVER_URL.
                            # We need a targeted side_effect: let Keycloak/PF parses
                            # succeed but fail the auth-server parse.
                            original_urlparse = urlparse
                            call_count = {"n": 0}

                            def _selective_urlparse(url):
                                call_count["n"] += 1
                                # The auth-server parse is the 3rd urlparse call
                                # (after Keycloak and PingFederate).
                                if "auth.example.com" in url:
                                    raise Exception("parse error")
                                return original_urlparse(url)

                            with patch(
                                "registry.core.nginx_service.urlparse",
                                side_effect=_selective_urlparse,
                            ):
                                result = await nginx_service.generate_config_async(sample_servers)

                                assert result is True
                                written_content = mock_atomic_write.call_args_list[0][0][1]
                                # Should fall back to defaults
                                assert "auth-server" in written_content
                                assert "8888" in written_content


# =============================================================================
# server-scope $backend_url default must NOT exist in conf templates
# =============================================================================


@pytest.mark.unit
def test_no_server_scope_backend_url_default_in_conf_templates():
    """A server-scope `set $backend_url "";` re-runs inside the /validate
    auth_request subrequest (subrequests share the parent's variable array and
    re-run the server rewrite phase), blanking the per-server upstream the
    /mcp-proxy/ location set. That makes /validate forward an empty
    X-Resolved-Upstream, skip minting the internal token, and 401 every MCP
    call with "Missing internal proxy token". $backend_url must be set ONLY in
    the generated /mcp-proxy/ location blocks -- never at server scope.
    """
    import re
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[3]
    conf_files = [
        repo_root / "docker" / "nginx_rev_proxy_http_and_https.conf",
        repo_root / "docker" / "nginx_rev_proxy_http_only.conf",
    ]
    # Match an actual directive (line starting with optional whitespace then
    # `set $backend_url`), NOT the explanatory NOTE comments (which start with #).
    directive = re.compile(r"^\s*set\s+\$backend_url\b", re.MULTILINE)
    for conf in conf_files:
        text = conf.read_text()
        offenders = [
            line
            for line in text.splitlines()
            if directive.match(line) and not line.lstrip().startswith("#")
        ]
        assert not offenders, (
            f"{conf.name} contains a `set $backend_url` directive outside the "
            f"generated /mcp-proxy/ blocks: {offenders}. This re-runs in the "
            f"/validate subrequest and breaks internal-token minting. See the "
            f"NOTE comment in the server block."
        )


def test_backend_url_declared_at_http_scope():
    """$backend_url is referenced in the shared `location = /validate` block but only
    `set` inside the generated /mcp-proxy/ blocks. When no such block renders (no healthy
    MCP server / registry-only mode), an undeclared variable makes nginx fail to START
    with `[emerg] unknown "backend_url" variable`. It must be DECLARED at http scope via
    a `map ... { default ""; }` (clobber-safe, unlike a server-scope `set`)."""
    import re
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[3]
    conf_files = [
        repo_root / "docker" / "nginx_rev_proxy_http_and_https.conf",
        repo_root / "docker" / "nginx_rev_proxy_http_only.conf",
    ]
    backend_map = re.compile(r"^\s*map\s+\$\S+\s+\$backend_url\s*\{", re.MULTILINE)
    for conf in conf_files:
        text = conf.read_text()
        assert backend_map.search(text), (
            f'{conf.name} is missing the http-scope `map ... $backend_url {{ default ""; }}` '
            f"declaration. Without it nginx fails to start when no /mcp-proxy/ block renders."
        )


def test_registry_api_auth_declared_at_http_scope():
    """$registry_api_auth has the same requirement as $backend_url: it is referenced in
    the shared /validate block but only `set` inside the /api/ location blocks, so it must
    be declared at http scope via a `map ... { default ""; }` or nginx fails to start on
    requests that don't render an /api/ block."""
    import re
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[3]
    conf_files = [
        repo_root / "docker" / "nginx_rev_proxy_http_and_https.conf",
        repo_root / "docker" / "nginx_rev_proxy_http_only.conf",
    ]
    api_auth_map = re.compile(r"^\s*map\s+\$\S+\s+\$registry_api_auth\s*\{", re.MULTILINE)
    for conf in conf_files:
        text = conf.read_text()
        assert api_auth_map.search(text), (
            f'{conf.name} is missing the http-scope `map ... $registry_api_auth {{ default ""; }}` '
            f"declaration. Without it nginx fails to start on non-API requests."
        )


def test_no_server_scope_registry_api_auth_default_in_conf_templates():
    """Same footgun as $backend_url: a server-scope `set $registry_api_auth "";`
    would re-run inside the /validate auth_request subrequest and blank the marker
    the /api/ location set, so /validate would never mint the registry-UI token.
    The marker must be set ONLY inside the protected /api/ location blocks.
    """
    import re
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[3]
    conf_files = [
        repo_root / "docker" / "nginx_rev_proxy_http_and_https.conf",
        repo_root / "docker" / "nginx_rev_proxy_http_only.conf",
    ]
    directive = re.compile(r'^\s*set\s+\$registry_api_auth\s+""', re.MULTILINE)
    for conf in conf_files:
        text = conf.read_text()
        offenders = [
            line
            for line in text.splitlines()
            if directive.match(line) and not line.lstrip().startswith("#")
        ]
        assert not offenders, (
            f'{conf.name} contains a `set $registry_api_auth ""` default outside '
            f"the protected /api/ blocks: {offenders}. This re-runs in the /validate "
            f"subrequest and breaks registry-UI token minting."
        )


def test_registry_api_locations_forward_internal_token():
    """Every protected registry-API location in the static confs sets the marker
    and forwards the registry-UI token; the shared /validate block forwards the
    marker. Guards Phase 4 against a partial wiring that would 401 /api/ calls.
    """
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[3]
    conf_files = [
        repo_root / "docker" / "nginx_rev_proxy_http_and_https.conf",
        repo_root / "docker" / "nginx_rev_proxy_http_only.conf",
    ]
    for conf in conf_files:
        text = conf.read_text()
        # The count of protected registry-API locations equals the count of
        # `auth_request /validate;` directives (only registry-API locations use it).
        n_protected = text.count("auth_request /validate;")
        assert n_protected > 0, f"{conf.name}: expected protected /api/ locations"
        # Marker set + token capture + token forward appear once per protected location.
        # The nested OpenAPI MCP location inherits everything but `set`, so it
        # restates the marker: one extra per nested block.
        n_nested = text.count(OPENAPI_NESTED_LOCATION)
        assert text.count('set $registry_api_auth "1";') == n_protected + n_nested, conf.name
        assert (
            text.count(
                "auth_request_set $auth_internal_token_registry "
                "$upstream_http_x_internal_token_registry;"
            )
            == n_protected
        ), conf.name
        assert (
            text.count("proxy_set_header X-Internal-Token-Registry $auth_internal_token_registry;")
            == n_protected
        ), conf.name
        # The shared /validate block forwards the marker (once per server block).
        assert "proxy_set_header X-Registry-Api-Auth $registry_api_auth;" in text, conf.name


OPENAPI_NESTED_LOCATION: str = "location {{ROOT_PATH}}/api/openapi-servers {"


def _nested_openapi_blocks(
    text: str,
) -> list[tuple[str, str]]:
    """(enclosing /api/ block, nested block) for each nested OpenAPI MCP location."""
    found = []
    start = 0
    while (i := text.find("    location {{ROOT_PATH}}/api/ {\n", start)) >= 0:
        end = text.find("\n    }\n", i)
        outer = text[i:end]
        j = outer.find(OPENAPI_NESTED_LOCATION)
        if j >= 0:
            found.append((outer[:j], outer[j : outer.find("\n        }", j)]))
        start = end
    return found


def test_openapi_upload_location_is_nested_in_every_api_block():
    """The larger body limit for spec uploads lives only in a nested location that
    inherits the parent's auth wiring. A proxy_set_header of its own would stop
    that inheritance and drop the header clearing, so it must define none.
    """
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[3]
    for name in ("nginx_rev_proxy_http_and_https.conf", "nginx_rev_proxy_http_only.conf"):
        text = (repo_root / "docker" / name).read_text()
        blocks = _nested_openapi_blocks(text)
        assert len(blocks) == text.count("    location {{ROOT_PATH}}/api/ {\n"), name
        assert len(blocks) == text.count(OPENAPI_NESTED_LOCATION), name
        for outer, nested in blocks:
            assert "auth_request /validate;" in outer, name
            assert "client_max_body_size 8m;" in nested, name
            assert 'set $registry_api_auth "1";' in nested, name
            assert "proxy_pass http://127.0.0.1:7860/api/openapi-servers;" in nested, name
            for inherited in ("proxy_set_header", "auth_request", "error_page", "limit_req"):
                assert inherited not in nested, f"{name}: nested block overrides {inherited}"
        # A trailing-slash prefix makes nginx 301 the bare list/create path
        # (/api/openapi-servers) to a path the registry does not serve.
        assert "location {{ROOT_PATH}}/api/openapi-servers/ {" not in text, name
        # Every other API route keeps nginx's 1m default.
        assert text.count("client_max_body_size 8m;") == len(blocks), name


def _nginx_size(value: str) -> int:
    """Bytes for an nginx size such as `64k`."""
    return int(value[:-1]) * 1024 if value.endswith("k") else int(value)


def test_validate_locations_fit_the_registry_token():
    """Issue #1939: every `location = /validate` block reads the auth_request
    response into a buffer that fits the largest registry token the auth server
    will mint, with buffer directives nginx -t accepts; pins its own failure
    handling (so a server-level error_page can never decide the auth verdict);
    and no location captures the removed X-Groups header (a second copy of the
    groups overflowed 16k), while every location that forwards the registry
    token clears a client-sent X-Groups instead of passing it through.
    """
    from auth_server.internal_request_token import (
        INTERNAL_TOKEN_MAX_BYTES,
        VALIDATE_RESPONSE_HEADER_BUDGET,
    )

    for conf_path in (_HTTP_AND_HTTPS_CONF, _HTTP_ONLY_CONF):
        name = conf_path.name
        text = conf_path.read_text()
        blocks = [
            chunk.split("\n    }", 1)[0] for chunk in text.split("location = /validate {")[1:]
        ]
        assert blocks, f"{name}: no `location = /validate` block"
        for block in blocks:
            size = _nginx_size(re.search(r"proxy_buffer_size (\w+);", block).group(1))
            count, each = re.search(r"proxy_buffers (\d+) (\w+);", block).groups()
            busy = _nginx_size(re.search(r"proxy_busy_buffers_size (\w+);", block).group(1))
            each_bytes = _nginx_size(each)

            # The auth server lets a response grow to the budget, so the buffer must
            # hold the budget; the budget in turn must hold a maximum-size token.
            assert size > VALIDATE_RESPONSE_HEADER_BUDGET > INTERNAL_TOKEN_MAX_BYTES, name
            assert max(size, each_bytes) <= busy <= (int(count) - 1) * each_bytes, name
            assert "error_page 500 502 504 = @auth_subrequest_failed;" in block, name
        assert "upstream_http_x_groups" not in text, name
        for chunk in text.split("\n    location ")[1:]:
            location = chunk.split("\n    }", 1)[0]
            forwards = (
                "proxy_set_header X-Internal-Token-Registry $auth_internal_token_registry;"
                in location
            )
            clears = 'proxy_set_header X-Groups "";' in location
            assert forwards == clears, f"{name}: {location.splitlines()[0]}"


def test_validate_locations_blank_the_client_cognito_headers():
    """Every `location = /validate` block sends the auth server an empty
    X-User-Pool-Id, X-Client-Id and X-Region, so no client value reaches it.

    nginx passes the client's request headers on the auth subrequest unless the
    location sets them, and these named the Cognito pool and client a removed
    /validate fallback validated the bearer against.
    """
    for conf_path in (_HTTP_AND_HTTPS_CONF, _HTTP_ONLY_CONF):
        name = conf_path.name
        text = conf_path.read_text()
        blocks = [
            chunk.split("\n    }", 1)[0] for chunk in text.split("location = /validate {")[1:]
        ]
        assert blocks, f"{name}: no `location = /validate` block"
        for block in blocks:
            for header in ("X-User-Pool-Id", "X-Client-Id", "X-Region"):
                assert f'proxy_set_header {header} "";' in block, (name, header)
        for variable in ("$http_x_user_pool_id", "$http_x_client_id", "$http_x_region"):
            assert variable not in text, (name, variable)


@pytest.mark.unit
class TestResolveMcpProxyReadTimeout:
    """Tests for the nginx MCP proxy_read_timeout derivation helper.

    The nginx read/send timeout for the /mcp-proxy/ location blocks is derived
    from settings.mcp_proxy_timeout (MCP_PROXY_TIMEOUT) plus a fixed buffer, so
    the inner auth-server hop always times out first. Credit: derivation
    approach contributed by @go-faustino (PR #1321).
    """

    def test_default_is_upstream_plus_buffer(self):
        """Default 30s upstream timeout yields 60s (30s + 30s buffer)."""
        from registry.core import nginx_service as ns

        fake_settings = MagicMock(mcp_proxy_timeout=30.0)
        with patch.object(ns, "settings", fake_settings):
            assert ns._resolve_mcp_proxy_read_timeout_seconds() == 60

    def test_raised_upstream_scales(self):
        """A raised upstream timeout scales the nginx read timeout with headroom."""
        from registry.core import nginx_service as ns

        fake_settings = MagicMock(mcp_proxy_timeout=300.0)
        with patch.object(ns, "settings", fake_settings):
            assert ns._resolve_mcp_proxy_read_timeout_seconds() == 330

    def test_fractional_upstream_rounds_up(self):
        """A fractional upstream timeout is rounded up before adding the buffer."""
        from registry.core import nginx_service as ns

        fake_settings = MagicMock(mcp_proxy_timeout=45.5)
        with patch.object(ns, "settings", fake_settings):
            assert ns._resolve_mcp_proxy_read_timeout_seconds() == 76

    def test_invalid_value_falls_back_to_default(self):
        """A non-numeric value falls back to the 30s default (-> 60s)."""
        from registry.core import nginx_service as ns

        fake_settings = MagicMock(mcp_proxy_timeout="not-a-float")
        with patch.object(ns, "settings", fake_settings):
            assert ns._resolve_mcp_proxy_read_timeout_seconds() == 60

    def test_none_value_falls_back_to_default(self):
        """A missing (None) value falls back to the 30s default (-> 60s)."""
        from registry.core import nginx_service as ns

        fake_settings = MagicMock(mcp_proxy_timeout=None)
        with patch.object(ns, "settings", fake_settings):
            assert ns._resolve_mcp_proxy_read_timeout_seconds() == 60


# =============================================================================
# CONFIG-INJECTION DEFENSE: proxy_pass_url is escaped at interpolation
# =============================================================================


@pytest.mark.unit
def test_location_block_escapes_backend_url_metacharacters(nginx_service):
    """A crafted proxy_pass_url cannot break out of the quoted set directive.

    Registration validation already rejects nginx metacharacters, but the
    location-block builder escapes defensively so legacy/persisted values still
    cannot inject nginx directives.
    """
    malicious = 'http://evil.com/";}\nlocation /x { proxy_pass http://attacker;'

    block = nginx_service._create_location_block(
        path="/evil",
        proxy_pass_url=malicious,
        transport_type="streamable-http",
        server_info={"server_name": "evil"},
    )

    # The raw injection payload must not appear verbatim: quotes/backslashes are
    # escaped and newlines collapsed, so the "; }" directive terminator cannot
    # close the `set $backend_url "..."` string context.
    assert 'set $backend_url "http://evil.com/";}' not in block
    # A real newline must not survive inside the generated directive value.
    assert "\nlocation /x { proxy_pass http://attacker;" not in block
    # The escaped form (backslash-quote) is what lands in the config.
    assert '\\"' in block


@pytest.mark.unit
def test_sanitize_for_nginx_set_escapes_quotes_and_newlines():
    """The nginx sanitizer escapes quotes/backslashes and collapses newlines."""
    out = NginxConfigService._sanitize_for_nginx_set('a"b\\c\nd')
    assert '"' not in out.replace('\\"', "")  # only escaped quotes remain
    assert "\n" not in out


# =============================================================================
# Config validation before persistence (cold-start DoS protection)
# =============================================================================
#
# A malformed generated config must never overwrite the live config on disk:
# even though a bad reload is skipped, a broken file on disk takes down the
# NEXT nginx cold start (container restart), downing the whole gateway. These
# tests exercise the real _write_and_validate_config flow (the autouse fixture
# stubs the module attribute, so we call the captured real function directly).


class TestConfigValidationBeforePersist:
    @pytest.fixture(autouse=True)
    def _real_atomic_write(self):
        """Restore the real _atomic_write_text so these tests actually write to
        the tmp_path (the module-level autouse fixture stubs it), and make the
        nginx binary appear present by default so the validation branch runs.
        Tests that model a missing binary re-patch shutil.which themselves."""
        with (
            patch.object(nginx_module, "_atomic_write_text", _REAL_ATOMIC_WRITE),
            patch("shutil.which", return_value="/usr/sbin/nginx"),
        ):
            yield

    def test_valid_config_is_promoted(self, tmp_path):
        """A candidate that passes nginx -t replaces the live config."""
        live = tmp_path / "nginx_rev_proxy.conf"
        live.write_text("# last good\n")

        with patch.object(nginx_module, "_run_nginx_config_test", return_value=(True, "")):
            _REAL_WRITE_AND_VALIDATE(live, "# new valid config\n")

        assert live.read_text() == "# new valid config\n"
        # No backup left behind on success.
        assert not (tmp_path / (live.name + nginx_module._LAST_GOOD_SUFFIX)).exists()

    def test_invalid_config_does_not_overwrite_live_config(self, tmp_path):
        """A candidate rejected by nginx -t must not persist; the last-good
        config is restored so a subsequent cold start still boots."""
        live = tmp_path / "nginx_rev_proxy.conf"
        live.write_text("# last good\n")

        with patch.object(
            nginx_module,
            "_run_nginx_config_test",
            return_value=(False, "nginx: [emerg] unexpected }"),
        ):
            with pytest.raises(RuntimeError, match="nginx config rejected"):
                _REAL_WRITE_AND_VALIDATE(live, "# broken }\ninjected junk\n")

        # The broken candidate never survives on disk: last-good is intact.
        assert live.read_text() == "# last good\n"
        # No stray backup file remains.
        assert not (tmp_path / (live.name + nginx_module._LAST_GOOD_SUFFIX)).exists()

    def test_invalid_config_with_no_prior_config_leaves_nothing_on_disk(self, tmp_path):
        """When there is no prior live config, a rejected candidate is removed
        entirely so a cold start does not load a broken file."""
        live = tmp_path / "nginx_rev_proxy.conf"
        assert not live.exists()

        with patch.object(nginx_module, "_run_nginx_config_test", return_value=(False, "bad")):
            with pytest.raises(RuntimeError, match="nginx config rejected"):
                _REAL_WRITE_AND_VALIDATE(live, "# broken\n")

        assert not live.exists()

    def test_missing_nginx_binary_promotes_without_validation(self, tmp_path):
        """On a single-container host with no nginx (default), the candidate is
        promoted without a test — there is no nginx cold start to protect."""
        live = tmp_path / "nginx_rev_proxy.conf"
        live.write_text("# last good\n")

        settings_stub = MagicMock()
        settings_stub.nginx_config_validation_required = False
        settings_stub.nginx_updates_enabled = True
        with (
            patch.object(nginx_module, "settings", settings_stub),
            patch("shutil.which", return_value=None),
        ):
            _REAL_WRITE_AND_VALIDATE(live, "# new config, unvalidatable\n")

        assert live.read_text() == "# new config, unvalidatable\n"

    def test_missing_nginx_binary_fails_closed_when_validation_required(self, tmp_path):
        """In a split/sidecar topology (nginx in another container) the operator
        sets nginx_config_validation_required=True. When the registry cannot run
        nginx -t, an unvalidated config must NOT be promoted — and the candidate
        must never even touch the live path (no TOCTOU window for the sidecar)."""
        live = tmp_path / "nginx_rev_proxy.conf"
        live.write_text("# last good\n")

        settings_stub = MagicMock()
        settings_stub.nginx_config_validation_required = True
        with (
            patch.object(nginx_module, "settings", settings_stub),
            patch("shutil.which", return_value=None),
        ):
            with pytest.raises(RuntimeError, match="nginx config rejected"):
                _REAL_WRITE_AND_VALIDATE(live, "# unvalidatable candidate\n")

        # Last-good config is intact; the unvalidated candidate never reached disk.
        assert live.read_text() == "# last good\n"

    def test_rejected_first_render_does_not_restore_raw_template(self, tmp_path):
        """Issue #1575: the entrypoint copies the raw template into the live
        path before the first render. When nginx -t rejects that render, the
        raw template must not come back as last-good, because nginx then fails
        on a placeholder and hides the real error."""
        live = tmp_path / "nginx_rev_proxy.conf"
        live.write_text("server {\n    {{REAL_IP_CONFIG}}\n    {{LOCATION_BLOCKS}}\n}\n")

        with patch.object(
            nginx_module,
            "_run_nginx_config_test",
            return_value=(False, "open() nginx-access.log failed (13: Permission denied)"),
        ):
            with pytest.raises(RuntimeError, match="Permission denied"):
                _REAL_WRITE_AND_VALIDATE(live, "# rendered config\n")

        assert not live.exists()
        assert not (tmp_path / (live.name + nginx_module._LAST_GOOD_SUFFIX)).exists()

    def test_accepted_first_render_replaces_raw_template(self, tmp_path):
        """A first render that passes nginx -t replaces the raw template and
        leaves no backup behind."""
        live = tmp_path / "nginx_rev_proxy.conf"
        live.write_text("server {\n    {{LOCATION_BLOCKS}}\n}\n")

        with patch.object(nginx_module, "_run_nginx_config_test", return_value=(True, "")):
            _REAL_WRITE_AND_VALIDATE(live, "# rendered config\n")

        assert live.read_text() == "# rendered config\n"
        assert not (tmp_path / (live.name + nginx_module._LAST_GOOD_SUFFIX)).exists()


class TestUnrenderedTemplateMarkers:
    """The marker list must match what the shipped templates and the entrypoint use."""

    @pytest.mark.parametrize(
        "template_name",
        ["nginx_rev_proxy_http_only.conf", "nginx_rev_proxy_http_and_https.conf"],
    )
    def test_shipped_templates_are_detected_as_unrendered(self, template_name):
        template = Path(__file__).parents[3] / "docker" / template_name

        assert nginx_module._is_unrendered_template(template)

    def test_rendered_config_is_not_detected_as_unrendered(self, tmp_path):
        rendered = tmp_path / "nginx_rev_proxy.conf"
        rendered.write_text("server {\n    listen 8080;\n}\n")

        assert not nginx_module._is_unrendered_template(rendered)

    def test_markers_match_entrypoint_wait_loop(self):
        entrypoint = Path(__file__).parents[3] / "docker" / "registry-entrypoint.sh"
        entrypoint_markers = re.findall(
            r'grep -q "(\{\{[A-Z_]+\}\})" "/etc/nginx/conf\.d/nginx_rev_proxy\.conf"',
            entrypoint.read_text(),
        )

        assert sorted(entrypoint_markers) == sorted(nginx_module._UNRENDERED_TEMPLATE_MARKERS)


class TestRunNginxConfigTest:
    def test_returns_no_binary_sentinel_when_nginx_absent(self):
        with patch("subprocess.run", side_effect=FileNotFoundError):
            passed, message = nginx_module._run_nginx_config_test()
        assert passed is False
        assert message == nginx_module._NGINX_TEST_NO_BINARY

    def test_returns_false_on_nonzero_exit(self):
        result = MagicMock()
        result.returncode = 1
        result.stderr = "nginx: [emerg] boom"
        with patch("subprocess.run", return_value=result):
            passed, message = nginx_module._run_nginx_config_test()
        assert passed is False
        assert "boom" in message

    def test_returns_false_on_timeout(self):
        import subprocess

        with patch("subprocess.run", side_effect=subprocess.TimeoutExpired("nginx", 5)):
            passed, message = nginx_module._run_nginx_config_test()
        assert passed is False
        assert "timed out" in message

    def test_returns_true_on_success(self):
        result = MagicMock()
        result.returncode = 0
        result.stderr = "syntax is ok"
        with patch("subprocess.run", return_value=result):
            passed, _message = nginx_module._run_nginx_config_test()
        assert passed is True


def _scheduler_settings(live):
    """A settings stub exposing just the attributes the scheduler reload path
    reads, so the read-only nginx_config_path property can be redirected."""
    s = MagicMock()
    s.nginx_config_path = live
    s.nginx_updates_enabled = True
    s.deployment_mode = MagicMock()
    s.deployment_mode.value = "with-gateway"
    return s


@pytest.mark.asyncio
async def test_scheduler_still_reloads_valid_config(monkeypatch, tmp_path):
    """The debounced scheduler applies a changed, valid config and advances its
    last-applied hash (validation is wired in without breaking the reload)."""
    from registry.core.nginx_service import NginxReloadScheduler

    scheduler = NginxReloadScheduler(debounce_seconds=0.0, poll_external=False)

    live = tmp_path / "nginx_rev_proxy.conf"

    async def _fake_fetch():
        return {}

    monkeypatch.setattr(nginx_module, "settings", _scheduler_settings(live))
    monkeypatch.setattr(nginx_module, "_atomic_write_text", _REAL_ATOMIC_WRITE)
    monkeypatch.setattr(nginx_module, "_write_and_validate_config", _REAL_WRITE_AND_VALIDATE)
    monkeypatch.setattr(nginx_module, "_fetch_all_enabled_servers", _fake_fetch)
    monkeypatch.setattr(
        nginx_module.nginx_service, "render_config", AsyncMock(return_value="# valid config\n")
    )
    monkeypatch.setattr(nginx_module.nginx_service, "_commit_virtual_server_mappings", AsyncMock())
    # nginx binary present; nginx -t accepts the candidate; reload succeeds.
    monkeypatch.setattr("shutil.which", lambda _name: "/usr/sbin/nginx")
    monkeypatch.setattr(nginx_module, "_run_nginx_config_test", lambda: (True, ""))
    monkeypatch.setattr(nginx_module.nginx_service, "reload_nginx", MagicMock(return_value=True))

    await scheduler._do_reload_if_changed()

    assert live.read_text() == "# valid config\n"
    assert scheduler._last_config_hash != ""


@pytest.mark.asyncio
async def test_scheduler_rejects_invalid_config_and_keeps_last_good(monkeypatch, tmp_path):
    """When nginx -t rejects the rendered config, the scheduler must NOT
    overwrite the live config, must NOT advance its hash, and must stay dirty
    for a later retry."""
    from registry.core.nginx_service import NginxReloadScheduler

    scheduler = NginxReloadScheduler(debounce_seconds=0.0, poll_external=False)

    live = tmp_path / "nginx_rev_proxy.conf"
    live.write_text("# last good\n")

    async def _fake_fetch():
        return {}

    monkeypatch.setattr(nginx_module, "settings", _scheduler_settings(live))
    monkeypatch.setattr(nginx_module, "_atomic_write_text", _REAL_ATOMIC_WRITE)
    monkeypatch.setattr(nginx_module, "_write_and_validate_config", _REAL_WRITE_AND_VALIDATE)
    monkeypatch.setattr(nginx_module, "_fetch_all_enabled_servers", _fake_fetch)
    monkeypatch.setattr(
        nginx_module.nginx_service, "render_config", AsyncMock(return_value="# broken }\n")
    )
    monkeypatch.setattr(nginx_module.nginx_service, "_commit_virtual_server_mappings", AsyncMock())
    # nginx binary present; nginx -t rejects the candidate.
    monkeypatch.setattr("shutil.which", lambda _name: "/usr/sbin/nginx")
    monkeypatch.setattr(nginx_module, "_run_nginx_config_test", lambda: (False, "emerg"))
    reload_mock = MagicMock(return_value=True)
    monkeypatch.setattr(nginx_module.nginx_service, "reload_nginx", reload_mock)

    await scheduler._do_reload_if_changed()

    # Live config untouched, hash never advanced (stays initial ""), reload
    # never issued, dirty stays set for a later retry.
    assert live.read_text() == "# last good\n"
    assert scheduler._last_config_hash == ""
    reload_mock.assert_not_called()
    assert scheduler._dirty is True


# =============================================================================
# Inbound rate limiting (DoS protection for the shared /validate subrequest)
# =============================================================================

from pathlib import Path  # noqa: E402

_DOCKER_DIR = Path(__file__).resolve().parents[3] / "docker"
_HTTP_ONLY_CONF = _DOCKER_DIR / "nginx_rev_proxy_http_only.conf"
_HTTP_AND_HTTPS_CONF = _DOCKER_DIR / "nginx_rev_proxy_http_and_https.conf"


@pytest.mark.unit
def test_generated_mcp_proxy_block_is_rate_limited(nginx_service):
    """Generated /mcp-proxy/ location blocks must carry the inbound edge limits.

    Every MCP request fans out to the shared /validate auth subrequest; without
    an inbound limit_req/limit_conn a flood on one server's path exhausts
    /validate for all servers.
    """
    for transport in ("streamable-http", "sse", "direct"):
        block = nginx_service._create_location_block(
            "/test", "http://localhost:8000/mcp", transport
        )
        assert "limit_req zone=mcp_gateway_edge burst=100 nodelay;" in block, transport
        assert "limit_conn mcp_gateway_conn 100;" in block, transport
        # The limit must sit inside the location, before auth_request (so the
        # fan-out is bounded), never on the /validate subrequest itself.
        assert block.index("limit_req") < block.index("auth_request /validate")


@pytest.mark.unit
@pytest.mark.asyncio
async def test_generated_virtual_server_block_is_rate_limited(nginx_service):
    """Client-facing virtual-server blocks must also carry the inbound limits."""

    class _VS:
        path = "/virtual/dev-essentials"
        server_name = "Dev Essentials"

    repo = MagicMock()
    repo.list_enabled = AsyncMock(return_value=[_VS()])
    with patch(
        "registry.repositories.factory.get_virtual_server_repository",
        return_value=repo,
    ):
        blocks = await nginx_service._generate_virtual_server_blocks()

    assert "limit_req zone=mcp_gateway_edge burst=100 nodelay;" in blocks
    assert "limit_conn mcp_gateway_conn 100;" in blocks


@pytest.mark.unit
@pytest.mark.parametrize("conf_path", [_HTTP_ONLY_CONF, _HTTP_AND_HTTPS_CONF])
def test_conf_declares_rate_limit_zones(conf_path):
    """Both nginx conf templates must declare the rate-limit zones at http scope."""
    text = conf_path.read_text()
    assert "limit_req_zone $binary_remote_addr zone=mcp_gateway_edge:10m rate=50r/s;" in text
    assert (
        "limit_req_zone $mcp_gateway_register_key zone=mcp_gateway_register:10m rate=5r/s;" in text
    )
    assert "limit_conn_zone $binary_remote_addr zone=mcp_gateway_conn:10m;" in text
    assert "limit_req_zone $binary_remote_addr zone=mcp_gateway_wellknown:5m rate=2r/s;" in text
    # Registration classifier map + fail-safe empty default (skip when non-register).
    assert "map $uri $mcp_gateway_register_key {" in text
    assert re.search(r'default\s+"";', text)
    # Registration patterns must allow an optional trailing slash so a request to
    # /api/register/ cannot bypass the stricter registration cap (only the generous
    # edge limit would apply). Match must be anchored to the register path suffix.
    for register_path in ("register", "servers/register"):
        assert f'"~*/api/{register_path}/?$"' in text, (
            f"register classifier for /api/{register_path} must accept an optional "
            "trailing slash to prevent a trailing-slash throttle bypass"
        )
    # 429 status so clients back off.
    assert "limit_req_status 429;" in text
    assert "limit_conn_status 429;" in text


@pytest.mark.unit
@pytest.mark.parametrize("conf_path", [_HTTP_ONLY_CONF, _HTTP_AND_HTTPS_CONF])
def test_conf_applies_edge_limit_on_general_api_location(conf_path):
    """The general /api/ location (covers registration) must carry both limits."""
    text = conf_path.read_text()
    # Locate the general /api/ location body and assert the limits are inside it.
    marker = "location {{ROOT_PATH}}/api/ {"
    assert marker in text
    idx = text.index(marker)
    body = text[idx : idx + 800]
    assert "limit_req zone=mcp_gateway_edge burst=100 nodelay;" in body
    # Registration endpoints (/api/register, /api/servers/register) fall through
    # this location and get the tighter cap.
    assert "limit_req zone=mcp_gateway_register burst=10 nodelay;" in body
    assert "limit_conn mcp_gateway_conn 100;" in body


@pytest.mark.unit
@pytest.mark.parametrize("conf_path", [_HTTP_ONLY_CONF, _HTTP_AND_HTTPS_CONF])
def test_internal_routes_blocked_on_public_listeners(conf_path):
    """Service-to-service /api/internal/* routes must not be reachable on the
    public listeners.

    The public `/api/` catch-all would otherwise proxy every `/api/internal/*`
    path (egress-token vend, virtual-server sessions, service management) to the
    app, leaving the app-level gates as the sole defense. Each public server
    block must `return 404` for the prefix. The egress vend and session subsets
    keep their own dedicated internal locations (/_egress_internal/egress-token
    on :8091, /_internal/sessions/ subrequest); the management routes are
    superseded by the user-authenticated /api/servers/* endpoints, so nothing
    proxies the /api/internal/ prefix through on any listener.
    """
    text = conf_path.read_text()
    expected_public_blocks = 2 if conf_path == _HTTP_AND_HTTPS_CONF else 1
    assert text.count("location ^~ {{ROOT_PATH}}/api/internal/ {") == expected_public_blocks, (
        "each public server block must 404 the /api/internal/ prefix"
    )
    # No listener proxies the /api/internal/ prefix through to the app: the vend
    # endpoint has its own exact-match location, and the management routes are no
    # longer nginx-routable (migrated to the public /api/servers/* siblings).
    assert "location ^~ /api/internal/ {" not in text
    assert "proxy_pass http://127.0.0.1:7860/api/internal/;" not in text
    # The egress vend endpoint is still served on the internal listener.
    assert "proxy_pass http://127.0.0.1:7860/api/internal/egress-token;" in text
    # The dead public register-rate-limit classifier for internal/register is gone
    # (the endpoint is no longer publicly routable, so it needs no throttle key).
    assert '"~*/api/internal/register/?$"' not in text


def _assert_all_locations_rate_limited(
    text: str,
    marker: str,
    expected_count: int,
) -> None:
    """Assert every occurrence of a location marker carries the edge limits.

    Uses an EXACT expected count (not ``>= 1``) so that deleting one of the
    duplicated server blocks in the http+https template — which has two listeners
    (:8080 and :8443) — fails the test instead of silently passing on the survivor.
    """
    assert text.count(marker) == expected_count, (
        f"expected {expected_count} occurrence(s) of {marker!r}, found {text.count(marker)}"
    )
    start = 0
    seen = 0
    while True:
        idx = text.find(marker, start)
        if idx == -1:
            break
        seen += 1
        body = text[idx : idx + 800]
        assert "limit_req zone=mcp_gateway_edge burst=100 nodelay;" in body, (
            f"{marker!r} occurrence {seen} is missing the edge rate limit"
        )
        assert "limit_conn mcp_gateway_conn 100;" in body, (
            f"{marker!r} occurrence {seen} is missing the connection limit"
        )
        start = idx + len(marker)
    assert seen == expected_count


@pytest.mark.unit
@pytest.mark.parametrize(
    ("conf_path", "expected_count"),
    [(_HTTP_ONLY_CONF, 1), (_HTTP_AND_HTTPS_CONF, 2)],
)
def test_conf_rate_limits_exact_match_auth_me_location(conf_path, expected_count):
    """The exact-match /api/auth/me location fans out to /validate too.

    Being an exact match it does NOT fall through to the rate-limited /api/
    prefix, so every instance must carry its own edge limit. The http+https
    template renders it twice (one per listener); assert the exact count so a
    dropped instance is caught.
    """
    _assert_all_locations_rate_limited(
        conf_path.read_text(),
        "location = {{ROOT_PATH}}/api/auth/me {",
        expected_count,
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    ("conf_path", "expected_count"),
    [(_HTTP_ONLY_CONF, 1), (_HTTP_AND_HTTPS_CONF, 2)],
)
def test_conf_rate_limits_ard_location(conf_path, expected_count):
    """The ^~ /api/ard/ location has its own auth_request /validate fan-out.

    It uses ^~ priority over the general /api/ prefix, so it does not inherit the
    /api/ limits and must carry its own.
    """
    _assert_all_locations_rate_limited(
        conf_path.read_text(),
        "location ^~ {{ROOT_PATH}}/api/ard/ {",
        expected_count,
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    ("conf_path", "expected_count"),
    [(_HTTP_ONLY_CONF, 1), (_HTTP_AND_HTTPS_CONF, 2)],
)
def test_conf_rate_limits_anthropic_api_location(conf_path, expected_count):
    """The Anthropic-API version location fans out to /validate and must be capped."""
    _assert_all_locations_rate_limited(
        conf_path.read_text(),
        "location {{ROOT_PATH}}/{{ANTHROPIC_API_VERSION}}/ {",
        expected_count,
    )


@pytest.mark.unit
@pytest.mark.parametrize("conf_path", [_HTTP_ONLY_CONF, _HTTP_AND_HTTPS_CONF])
def test_conf_does_not_rate_limit_validate_subrequest(conf_path):
    """The internal /validate subrequest must NOT be rate-limited directly.

    Limiting the fan-out target would throttle legitimate authenticated traffic;
    the bound belongs on the inbound edge locations instead.
    """
    text = conf_path.read_text()
    marker = "location = /validate {"
    assert marker in text
    idx = text.index(marker)
    # /validate body ends at the next top-level 4-space-indented closing brace;
    # grab a generous window and assert no limit_req/limit_conn inside it.
    body = text[idx : idx + 1600]
    # Trim at the block's closing to avoid spilling into the next location.
    end = body.find("\n    }")
    body = body[: end if end != -1 else len(body)]
    assert "limit_req" not in body
    assert "limit_conn" not in body


# =============================================================================
# PingFederate upstream TLS verification (MITM / auth-bypass guard)
# =============================================================================
#
# The nginx -> PingFederate runtime reverse proxy carries the token exchange,
# JWKS, and OIDC discovery. If nginx does not verify the upstream cert over TLS,
# a MITM can substitute JWKS (forge tokens) or intercept the token exchange =
# authentication bypass for every PingFederate user. The intent pinned here:
# when the upstream is https, verification is ON with a trusted CA bundle, and
# the rendered/static config NEVER contains `proxy_ssl_verify off` for these
# locations. Same class as the internal-mtls and lambda-tls verify-off fixes.

# Marker comments delimiting the PingFederate location blocks in both confs.
_PF_START_MARKER = "# {{PINGFEDERATE_LOCATIONS_START}}"
_PF_END_MARKER = "# {{PINGFEDERATE_LOCATIONS_END}}"


def _pingfederate_block_bodies(text: str) -> list[str]:
    """Return every PingFederate location block body from a conf template.

    The http+https template carries two copies (one per listener), so this
    returns a list and callers assert against all of them.
    """
    bodies = []
    start = 0
    while True:
        s = text.find(_PF_START_MARKER, start)
        if s == -1:
            break
        e = text.find(_PF_END_MARKER, s)
        assert e != -1, "unbalanced PingFederate location markers"
        bodies.append(text[s:e])
        start = e + len(_PF_END_MARKER)
    return bodies


@pytest.mark.unit
def test_render_pingfederate_proxy_ssl_https_is_fail_closed():
    """When the upstream scheme is https, verification MUST be ON with a CA bundle.

    This is the core invariant: a MITM cannot present an untrusted cert because
    proxy_ssl_verify is enforced and a trusted CA bundle is pinned. Hostname
    verification (SNI + proxy_ssl_name) binds the cert to the configured host.
    """
    rendered = nginx_module._render_pingfederate_proxy_ssl("https", "pf.example.com")
    assert "proxy_ssl_verify on;" in rendered
    assert "proxy_ssl_verify off" not in rendered
    assert "proxy_ssl_trusted_certificate " in rendered
    assert "proxy_ssl_server_name on;" in rendered
    assert "proxy_ssl_name pf.example.com;" in rendered


@pytest.mark.unit
def test_render_pingfederate_proxy_ssl_https_uses_configured_ca_bundle(monkeypatch):
    """The CA bundle path is operator-configurable via PINGFEDERATE_CA_BUNDLE."""
    monkeypatch.setenv("PINGFEDERATE_CA_BUNDLE", "/custom/pf-root.pem")
    rendered = nginx_module._render_pingfederate_proxy_ssl("https", "pf.example.com")
    assert "proxy_ssl_trusted_certificate /custom/pf-root.pem;" in rendered


@pytest.mark.unit
def test_render_pingfederate_proxy_ssl_https_defaults_ca_bundle(monkeypatch):
    """With no env override, a documented default CA bundle path is emitted."""
    monkeypatch.delenv("PINGFEDERATE_CA_BUNDLE", raising=False)
    rendered = nginx_module._render_pingfederate_proxy_ssl("https", "pf.example.com")
    assert (
        f"proxy_ssl_trusted_certificate {nginx_module._PINGFEDERATE_CA_BUNDLE_DEFAULT};" in rendered
    )


@pytest.mark.unit
def test_render_pingfederate_proxy_ssl_http_does_not_disable_verification():
    """An http upstream has nothing to verify, but must NOT emit `proxy_ssl_verify off`.

    Emitting verify-off would be dead config for http and a latent footgun if the
    scheme later flips to https; instead we emit only an explanatory comment.
    """
    rendered = nginx_module._render_pingfederate_proxy_ssl("http", "pingfederate")
    assert "proxy_ssl_verify off" not in rendered
    assert "proxy_ssl_verify on" not in rendered


@pytest.mark.unit
@pytest.mark.parametrize("conf_path", [_HTTP_ONLY_CONF, _HTTP_AND_HTTPS_CONF])
def test_conf_pingfederate_blocks_never_disable_ssl_verify(conf_path):
    """Neither static conf may hardcode `proxy_ssl_verify off` in a PingFederate block.

    Regression guard for the two duplicated templates: the fix must not silently
    persist in one file while the other keeps the MITM hole. The blocks use the
    {{PINGFEDERATE_PROXY_SSL}} placeholder that nginx_service renders fail-closed.
    """
    text = conf_path.read_text()
    bodies = _pingfederate_block_bodies(text)
    assert bodies, f"{conf_path.name}: no PingFederate location blocks found"
    for body in bodies:
        assert "proxy_ssl_verify off" not in body, (
            f"{conf_path.name}: a PingFederate location still disables TLS "
            f"verification (proxy_ssl_verify off) -- MITM/auth-bypass hole."
        )
        assert "{{PINGFEDERATE_PROXY_SSL}}" in body, (
            f"{conf_path.name}: PingFederate blocks must use the "
            f"{{{{PINGFEDERATE_PROXY_SSL}}}} placeholder rendered by nginx_service."
        )


@pytest.mark.unit
def test_conf_templates_have_no_leftover_proxy_ssl_verify_off():
    """No nginx conf template anywhere should hardcode `proxy_ssl_verify off`."""
    for conf_path in (_HTTP_ONLY_CONF, _HTTP_AND_HTTPS_CONF):
        assert "proxy_ssl_verify off" not in conf_path.read_text(), (
            f"{conf_path.name} still contains a hardcoded `proxy_ssl_verify off`."
        )


# =============================================================================
# Keycloak upstream TLS verification (MITM / auth-bypass guard)
# =============================================================================
#
# The nginx -> Keycloak runtime reverse proxy (/keycloak/, /realms/, /resources/)
# carries Keycloak's JWKS, token, and OIDC discovery traffic. The shipped default
# upstream is in-cluster http://keycloak:8080 (plaintext), but an operator may
# point KEYCLOAK_URL at an https endpoint (BYO Keycloak). If nginx does not verify
# the upstream cert over TLS, a MITM can substitute JWKS (forge tokens) or
# intercept the token exchange = authentication bypass for every Keycloak user.
# Before this fix these locations set NO proxy_ssl_verify directive at all and
# relied on nginx's insecure DEFAULT-OFF. The intent pinned here: when the
# upstream is https, verification is ON with a trusted CA bundle, and the
# rendered/static config NEVER contains `proxy_ssl_verify off` for these
# locations. Same class as the PingFederate front-channel verify fix.

# Marker comments delimiting the Keycloak location blocks in both confs.
_KC_START_MARKER = "# {{KEYCLOAK_LOCATIONS_START}}"
_KC_END_MARKER = "# {{KEYCLOAK_LOCATIONS_END}}"


def _keycloak_block_bodies(text: str) -> list[str]:
    """Return every Keycloak location block body from a conf template.

    The http+https template carries two copies (one per listener), so this
    returns a list and callers assert against all of them.
    """
    bodies = []
    start = 0
    while True:
        s = text.find(_KC_START_MARKER, start)
        if s == -1:
            break
        e = text.find(_KC_END_MARKER, s)
        assert e != -1, "unbalanced Keycloak location markers"
        bodies.append(text[s:e])
        start = e + len(_KC_END_MARKER)
    return bodies


@pytest.mark.unit
def test_render_keycloak_proxy_ssl_https_is_fail_closed():
    """When the Keycloak upstream is https, verification MUST be ON with a CA bundle.

    Core invariant: a MITM cannot present an untrusted cert to the Keycloak
    upstream because verification is enforced when https and a trusted CA bundle
    is pinned. Hostname verification (SNI + proxy_ssl_name) binds the cert to the
    configured host.
    """
    rendered = nginx_module._render_keycloak_proxy_ssl("https", "keycloak.example.com")
    assert "proxy_ssl_verify on;" in rendered
    assert "proxy_ssl_verify off" not in rendered
    assert "proxy_ssl_trusted_certificate " in rendered
    assert "proxy_ssl_server_name on;" in rendered
    assert "proxy_ssl_name keycloak.example.com;" in rendered


@pytest.mark.unit
def test_render_keycloak_proxy_ssl_https_uses_configured_ca_bundle(monkeypatch):
    """The CA bundle path is operator-configurable via KEYCLOAK_CA_BUNDLE."""
    monkeypatch.setenv("KEYCLOAK_CA_BUNDLE", "/custom/kc-root.pem")
    rendered = nginx_module._render_keycloak_proxy_ssl("https", "keycloak.example.com")
    assert "proxy_ssl_trusted_certificate /custom/kc-root.pem;" in rendered


@pytest.mark.unit
def test_render_keycloak_proxy_ssl_https_defaults_ca_bundle(monkeypatch):
    """With no env override, a documented default CA bundle path is emitted."""
    monkeypatch.delenv("KEYCLOAK_CA_BUNDLE", raising=False)
    rendered = nginx_module._render_keycloak_proxy_ssl("https", "keycloak.example.com")
    assert f"proxy_ssl_trusted_certificate {nginx_module._KEYCLOAK_CA_BUNDLE_DEFAULT};" in rendered


@pytest.mark.unit
def test_render_keycloak_proxy_ssl_http_does_not_disable_verification():
    """The in-cluster http default has nothing to verify, but must NOT emit verify-off.

    Emitting verify-off would be dead config for http and a latent footgun if the
    scheme later flips to https; instead we emit only an explanatory comment.
    """
    rendered = nginx_module._render_keycloak_proxy_ssl("http", "keycloak")
    assert "proxy_ssl_verify off" not in rendered
    assert "proxy_ssl_verify on" not in rendered


@pytest.mark.unit
@pytest.mark.parametrize("conf_path", [_HTTP_ONLY_CONF, _HTTP_AND_HTTPS_CONF])
def test_conf_keycloak_blocks_never_disable_ssl_verify(conf_path):
    """Neither static conf may hardcode `proxy_ssl_verify off` in a Keycloak block.

    Regression guard for the two duplicated templates: the fix must not silently
    persist in one file while the other keeps the MITM hole. The blocks use the
    {{KEYCLOAK_PROXY_SSL}} placeholder that nginx_service renders fail-closed.
    """
    text = conf_path.read_text()
    bodies = _keycloak_block_bodies(text)
    assert bodies, f"{conf_path.name}: no Keycloak location blocks found"
    for body in bodies:
        assert "proxy_ssl_verify off" not in body, (
            f"{conf_path.name}: a Keycloak location still disables TLS "
            f"verification (proxy_ssl_verify off) -- MITM/auth-bypass hole."
        )
        assert "{{KEYCLOAK_PROXY_SSL}}" in body, (
            f"{conf_path.name}: Keycloak upstream blocks must use the "
            f"{{{{KEYCLOAK_PROXY_SSL}}}} placeholder rendered by nginx_service."
        )


async def _render_real_conf(
    nginx_service,
    sample_servers,
    mock_health_service,
    mock_atomic_write,
    conf_path,
    env_values,
):
    """Render a real conf template through generate_config_async and return the output.

    Feeds the on-disk conf template into the genuine ``_render_config_impl`` path
    (so the ``.replace("{{...PROXY_SSL}}", ...)`` wiring actually runs) and
    returns the string handed to the atomic writer.
    """
    template_content = conf_path.read_text()
    mock_health_service.server_health_status = {}
    with patch.object(nginx_service.nginx_template_path, "exists", return_value=True):
        with patch("builtins.open", mock_open(read_data=template_content)):
            with patch("registry.health.service.health_service", mock_health_service):
                with patch.object(nginx_service, "get_additional_server_names", return_value=""):
                    with patch.object(nginx_service, "reload_nginx", return_value=True):
                        with patch(
                            "os.environ.get",
                            side_effect=lambda key, default=None: env_values.get(key, default),
                        ):
                            result = await nginx_service.generate_config_async(sample_servers)
    assert result is True
    return mock_atomic_write.call_args_list[0][0][1]


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("conf_path", [_HTTP_ONLY_CONF, _HTTP_AND_HTTPS_CONF])
async def test_proxy_ssl_placeholder_is_substituted_end_to_end(
    conf_path, nginx_service, sample_servers, mock_health_service, mock_atomic_write
):
    """The {{*_PROXY_SSL}} placeholders must be substituted by the real render path.

    Finding B: the per-helper unit tests and the static-conf guards prove the
    helpers render fail-closed and the templates carry the placeholder, but
    NOTHING pinned the ``.replace("{{...PROXY_SSL}}", ...)`` wiring in
    ``_render_config_impl``. If that wiring were deleted or the placeholder name
    typo'd, both existing checks still pass and a literal ``{{KEYCLOAK_PROXY_SSL}}``
    / ``{{PINGFEDERATE_PROXY_SSL}}`` would survive into the rendered config -- only
    caught by ``nginx -t`` at deploy (and not even that when the nginx binary is
    absent and validation is skipped -> broken cold start).

    Because each provider's location blocks are stripped when the other provider
    is active, this renders the real conf ONCE PER PROVIDER (https Keycloak URL,
    https PingFederate URL) and asserts for each: (a) ``proxy_ssl_verify on``
    appears in the rendered output, and (b) NO ``{{...PROXY_SSL}}`` literal
    placeholder remains anywhere in the rendered output.
    """
    # --- Keycloak provider: https KEYCLOAK_URL ---
    keycloak_env = {
        "AUTH_PROVIDER": "keycloak",
        "KEYCLOAK_URL": "https://keycloak.example.com:8443",
        "NGINX_DISABLE_API_AUTH_REQUEST": "false",
    }
    keycloak_rendered = await _render_real_conf(
        nginx_service,
        sample_servers,
        mock_health_service,
        mock_atomic_write,
        conf_path,
        keycloak_env,
    )
    assert "proxy_ssl_verify on;" in keycloak_rendered, (
        f"{conf_path.name} (keycloak): rendered config missing proxy_ssl_verify on -- "
        "the {{KEYCLOAK_PROXY_SSL}} placeholder was not substituted fail-closed."
    )
    assert "proxy_ssl_verify off" not in keycloak_rendered
    assert "{{KEYCLOAK_PROXY_SSL}}" not in keycloak_rendered, (
        f"{conf_path.name} (keycloak): {{{{KEYCLOAK_PROXY_SSL}}}} placeholder was NOT "
        "substituted -- the .replace() wiring in _render_config_impl is broken."
    )

    mock_atomic_write.reset_mock()

    # --- PingFederate provider: https PINGFEDERATE_BASE_URL ---
    pingfederate_env = {
        "AUTH_PROVIDER": "pingfederate",
        "PINGFEDERATE_BASE_URL": "https://pf.example.com:9031",
        "NGINX_DISABLE_API_AUTH_REQUEST": "false",
    }
    pingfederate_rendered = await _render_real_conf(
        nginx_service,
        sample_servers,
        mock_health_service,
        mock_atomic_write,
        conf_path,
        pingfederate_env,
    )
    assert "proxy_ssl_verify on;" in pingfederate_rendered, (
        f"{conf_path.name} (pingfederate): rendered config missing proxy_ssl_verify on -- "
        "the {{PINGFEDERATE_PROXY_SSL}} placeholder was not substituted fail-closed."
    )
    assert "proxy_ssl_verify off" not in pingfederate_rendered
    assert "{{PINGFEDERATE_PROXY_SSL}}" not in pingfederate_rendered, (
        f"{conf_path.name} (pingfederate): {{{{PINGFEDERATE_PROXY_SSL}}}} placeholder was NOT "
        "substituted -- the .replace() wiring in _render_config_impl is broken."
    )


def _location_blocks(text: str) -> list[str]:
    """Split a config into its four-space-indented ``location`` blocks."""
    return [
        "    location " + chunk.split("\n    }", 1)[0]
        for chunk in text.split("\n    location ")[1:]
    ]


def _is_api_location(block: str) -> bool:
    """True for the registry ``/api/`` catch-all location (rendered or raw)."""
    return re.match(r"    location (\{\{ROOT_PATH\}\})?/api/ \{", block) is not None


@pytest.mark.parametrize("conf_path", [_HTTP_ONLY_CONF, _HTTP_AND_HTTPS_CONF])
def test_api_auth_request_markers_wrap_only_the_api_auth_request(conf_path):
    """Issue #1962: every /api/ location (one per frontend server block) carries the
    API_AUTH_REQUEST markers, no other location does, and the markers bracket
    nothing but ``auth_request /validate;``. So NGINX_DISABLE_API_AUTH_REQUEST can
    never drop a header clear, a rate limit or another location's auth check.
    """
    text = conf_path.read_text()
    blocks = _location_blocks(text)
    api_blocks = [b for b in blocks if _is_api_location(b)]
    marked = [b for b in blocks if "{{API_AUTH_REQUEST_START}}" in b]
    assert api_blocks, f"{conf_path.name}: no /api/ location"
    assert marked == api_blocks, f"{conf_path.name}: markers must be in every /api/ only"
    assert text.count("{{API_AUTH_REQUEST_START}}") == len(api_blocks)
    assert text.count("{{API_AUTH_REQUEST_END}}") == len(api_blocks)

    for block in marked:
        region = block.split("{{API_AUTH_REQUEST_START}}", 1)[1]
        region = region.split("{{API_AUTH_REQUEST_END}}", 1)[0]
        directives = [
            line.strip()
            for line in region.splitlines()[1:-1]
            if line.strip() and not line.strip().startswith("#")
        ]
        assert directives == ["auth_request /validate;"], conf_path.name


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("conf_path", [_HTTP_ONLY_CONF, _HTTP_AND_HTTPS_CONF])
async def test_disable_api_auth_request_drops_auth_request_from_api_only(
    conf_path, nginx_service, sample_servers, mock_health_service, mock_atomic_write
):
    """Issue #1962: NGINX_DISABLE_API_AUTH_REQUEST=true must change the rendered
    config, and only by removing ``auth_request`` from the /api/ location.

    The flag used to text-match a stale copy of the /api/ location, so the
    lookup silently failed and nginx kept ``auth_request`` while the registry
    (which reads the same flag) assumed it was gone. This renders the real
    templates with the flag off and on and checks the difference directly.
    """
    base_env = {"AUTH_PROVIDER": "keycloak"}
    rendered_off = await _render_real_conf(
        nginx_service,
        sample_servers,
        mock_health_service,
        mock_atomic_write,
        conf_path,
        {**base_env, "NGINX_DISABLE_API_AUTH_REQUEST": "false"},
    )
    mock_atomic_write.reset_mock()
    rendered_on = await _render_real_conf(
        nginx_service,
        sample_servers,
        mock_health_service,
        mock_atomic_write,
        conf_path,
        {**base_env, "NGINX_DISABLE_API_AUTH_REQUEST": "true"},
    )

    for rendered in (rendered_off, rendered_on):
        assert "API_AUTH_REQUEST_" not in rendered, f"{conf_path.name}: marker leaked"

    assert rendered_on != rendered_off, f"{conf_path.name}: flag did not change nginx output"

    blocks_off = _location_blocks(rendered_off)
    blocks_on = _location_blocks(rendered_on)
    assert len(blocks_off) == len(blocks_on)
    api_off = [b for b in blocks_off if _is_api_location(b)]
    api_on = [b for b in blocks_on if _is_api_location(b)]
    assert api_off
    assert len(api_off) == len(api_on)

    for off, on in zip(api_off, api_on, strict=True):
        # Flag off: the template's /api/ location is rendered as written.
        assert "auth_request /validate;" in off

        # Flag on: auth_request is gone from /api/, and nothing else in it changed.
        assert "auth_request /validate;" not in on
        on_lines = on.splitlines()
        assert [line for line in off.splitlines() if line not in on_lines] == [
            "        # Authenticate request via auth server (validates JWT Bearer tokens)",
            "        auth_request /validate;",
        ]
        for kept in (
            'proxy_set_header X-Internal-Secret "";',
            'proxy_set_header X-Groups "";',
            "proxy_set_header X-Internal-Token-Registry $auth_internal_token_registry;",
            "limit_req zone=mcp_gateway_edge burst=100 nodelay;",
            "limit_req zone=mcp_gateway_register burst=10 nodelay;",
            "limit_conn mcp_gateway_conn 100;",
            "error_page 502 = @upstream_unavailable;",
        ):
            assert kept in on, f"{conf_path.name}: /api/ lost {kept!r}"
        assert "proxy_set_header X-Forwarded-Proto $scheme;" not in on

    # Every other location (including /api/auth/me and /api/ard/, which also
    # run auth_request) is identical with the flag on and off.
    others_off = [b for b in blocks_off if not _is_api_location(b)]
    others_on = [b for b in blocks_on if not _is_api_location(b)]
    assert others_on == others_off
    assert any("auth_request /validate;" in b for b in others_on)


def test_api_auth_request_markers_without_markers_leave_template_unchanged(caplog):
    """A template with no markers (e.g. a custom one) is left as is, and enabling
    the flag logs that /api/ keeps auth_request instead of failing silently.
    """
    template = "location /api/ {\n    auth_request /validate;\n}\n"
    assert nginx_module._apply_api_auth_request_markers(template, True) == template
    with caplog.at_level("WARNING"):
        assert nginx_module._apply_api_auth_request_markers(template, False) == template
    assert "/api/ keeps auth_request" in caplog.text


@pytest.mark.unit
@pytest.mark.asyncio
async def test_one_unroutable_server_does_not_drop_the_others(
    nginx_service, sample_servers, mock_health_service, mock_atomic_write
):
    """A server whose blocks cannot be generated is skipped, not fatal to the render.

    ``_version_selection_directives`` raises ``UrlValidationError`` when a
    registration has no routable endpoint, where the code it replaced degraded
    to an empty ``$backend_url``. Without a per-server guard that raise escapes
    the whole loop and EVERY server's location disappears from the rendered
    config, taking the gateway down instead of failing closed for the one bad
    record. Pin that the healthy sibling still renders.
    """
    template_content = "{{LOCATION_BLOCKS}}\n{{VIRTUAL_SERVER_BLOCKS}}\n{{AGENT_LOCATION_BLOCKS}}"
    mock_health_service.server_health_status = {
        "/test-server": HealthStatus.HEALTHY,
        "/test-server-2": HealthStatus.HEALTHY,
    }
    real_generate = nginx_service._generate_transport_location_blocks

    def _raise_for_the_first_server(path, server_info, version_routes=None):
        if path == "/test-server":
            raise UrlValidationError(path, "active version has no routable endpoint")
        return real_generate(path, server_info, version_routes=version_routes)

    with patch.object(nginx_service.nginx_template_path, "exists", return_value=True):
        with patch("builtins.open", mock_open(read_data=template_content)):
            with patch("registry.health.service.health_service", mock_health_service):
                with patch.object(nginx_service, "get_additional_server_names", return_value=""):
                    with patch.object(nginx_service, "reload_nginx", return_value=True):
                        with patch.object(
                            nginx_service,
                            "_generate_transport_location_blocks",
                            side_effect=_raise_for_the_first_server,
                        ):
                            result = await nginx_service.generate_config_async(sample_servers)

    assert result is True, "one unroutable server must not fail the whole render"
    rendered = mock_atomic_write.call_args_list[0][0][1]
    assert "/test-server-2" in rendered, "the healthy sibling's location was dropped"


_GENERATED_BLOCK_PLACEHOLDERS: tuple[str, ...] = (
    "{{LOCATION_BLOCKS}}",
    "{{AGENT_LOCATION_BLOCKS}}",
    "{{VIRTUAL_SERVER_BLOCKS}}",
)


def _nginx_code(text: str) -> str:
    """Drop comments and quoted-string contents so braces and `@` are structural."""
    out: list[str] = []
    quote = ""
    in_comment = False
    for ch in text:
        if in_comment:
            if ch == "\n":
                in_comment = False
                out.append(ch)
        elif quote:
            if ch == quote:
                quote = ""
                out.append(ch)
        elif ch == "#":
            in_comment = True
        elif ch in "'\"":
            quote = ch
            out.append(ch)
        else:
            out.append(ch)
    return "".join(out)


def _server_blocks(text: str) -> list[str]:
    """Return the body of every top-level `server { ... }` block."""
    code = _nginx_code(text)
    blocks: list[str] = []
    for match in re.finditer(r"^server\s*\{", code, re.MULTILINE):
        depth = 0
        for end in range(match.end() - 1, len(code)):
            depth += {"{": 1, "}": -1}.get(code[end], 0)
            if depth == 0:
                blocks.append(code[match.end() : end])
                break
    return blocks


def _unresolved_named_locations(server_block: str) -> set[str]:
    """Named locations a server block references but does not define.

    Only `error_page ... =@name` / `error_page ... @name` and `try_files ... @name`
    can name a location, so only those count; a userinfo `@` in a URL does not.
    """
    defined = set(re.findall(r"location\s+@(\w+)", server_block))
    referenced = set(re.findall(r"error_page[^;]*?=?\s*@(\w+)\s*;", server_block))
    referenced |= set(re.findall(r"try_files[^;]*\s@(\w+)\s*;", server_block))
    return referenced - defined


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("conf_path", [_HTTP_ONLY_CONF, _HTTP_AND_HTTPS_CONF])
async def test_rendered_named_locations_resolve_in_their_server_block(
    conf_path, nginx_service, sample_servers, mock_health_service, mock_atomic_write
):
    """nginx -t does not check that `error_page ... = @name` resolves: a missing
    named location only fails at request time, with a 500. Render the real
    template with healthy MCP servers and require every named location a server
    block references, including those in generated locations, to be defined in
    that same server block.
    """
    mock_health_service.server_health_status = dict.fromkeys(sample_servers, HealthStatus.HEALTHY)
    env_values = {
        "AUTH_PROVIDER": "keycloak",
        "KEYCLOAK_URL": "http://keycloak:8080",
        "NGINX_DISABLE_API_AUTH_REQUEST": "false",
    }
    with patch.object(nginx_service.nginx_template_path, "exists", return_value=True):
        with patch("builtins.open", mock_open(read_data=conf_path.read_text())):
            with patch("registry.health.service.health_service", mock_health_service):
                with patch.object(nginx_service, "get_additional_server_names", return_value=""):
                    with patch.object(nginx_service, "reload_nginx", return_value=True):
                        with patch(
                            "os.environ.get",
                            side_effect=lambda key, default=None: env_values.get(key, default),
                        ):
                            assert await nginx_service.generate_config_async(sample_servers)
    rendered = mock_atomic_write.call_args_list[0][0][1]
    hosting = [block for block in _server_blocks(rendered) if "/test-server-2/" in block]

    assert hosting, f"{conf_path.name}: no server block carries the generated MCP locations"
    for block in _server_blocks(rendered):
        assert not _unresolved_named_locations(block), conf_path.name


@pytest.mark.unit
@pytest.mark.parametrize("conf_path", [_HTTP_ONLY_CONF, _HTTP_AND_HTTPS_CONF])
def test_generated_block_named_locations_exist_where_blocks_land(conf_path):
    """Agent, virtual-server and generic-proxy locations only render with live
    repositories, so check them by source: every named location the generator
    can emit must be defined in each template server block that hosts generated
    locations.
    """
    import registry.core.nginx_service as generator

    emitted = set(re.findall(r"= @(\w+)", Path(generator.__file__).read_text()))
    hosting = [
        block
        for block in _server_blocks(conf_path.read_text())
        if any(placeholder in block for placeholder in _GENERATED_BLOCK_PLACEHOLDERS)
    ]

    assert hosting, f"{conf_path.name}: no server block hosts generated locations"
    for block in hosting:
        defined = set(re.findall(r"location\s+@(\w+)", block))
        assert emitted <= defined, f"{conf_path.name}: missing {sorted(emitted - defined)}"


@pytest.mark.unit
@pytest.mark.parametrize("conf_path", [_HTTP_ONLY_CONF, _HTTP_AND_HTTPS_CONF])
def test_cors_502_handler_only_serves_locations_that_already_send_cors(conf_path):
    """`@upstream_unavailable_cors` adds `Access-Control-Allow-Origin *`. Using it
    from a location that sends no CORS header would let any website read that
    route's 502, and a CORS location without it would answer its own browser
    clients' 502 with an unreadable body. So the handler and the header must
    appear together in every location.
    """
    for chunk in conf_path.read_text().split("\n    location ")[1:]:
        location = chunk.split("\n    }", 1)[0]
        if location.startswith("@"):
            continue
        sends_cors = "add_header 'Access-Control-Allow-Origin'" in location
        uses_cors_handler = "error_page 502 = @upstream_unavailable_cors;" in location
        assert uses_cors_handler == sends_cors, location.splitlines()[0]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_marker_secret_renders_from_settings_not_process_env(
    nginx_service, sample_servers, mock_health_service, mock_atomic_write
):
    """Settings can load the marker from .env without it reaching os.environ.
    Rendering it from os.environ would then emit an empty marker, and the auth
    server, which refuses to mint without a matching marker, would 401 every
    registry API request.
    """
    rendered = await _render_real_conf(
        nginx_service,
        sample_servers,
        mock_health_service,
        mock_atomic_write,
        _HTTP_ONLY_CONF,
        {"AUTH_PROVIDER": "cognito", "NGINX_DISABLE_API_AUTH_REQUEST": "false"},
    )

    assert (
        'proxy_set_header X-Validate-Source-Secret "test-nginx-marker-secret-0123456789abcdef";'
        in rendered
    )


# =============================================================================
# REQUEST BODY CAPTURE SIZE (bodies over ~10 KB returned a bare 500)
# =============================================================================


@pytest.mark.unit
@pytest.mark.parametrize("transport", ["streamable-http", "sse"])
def test_body_capturing_location_keeps_whole_body_in_memory(nginx_service, transport):
    """capture_body.lua can only read an in-memory body for /validate.

    client_body_buffer_size must equal client_max_body_size, or a body between the
    two is spilled to a temp file, /validate refuses it (413), and auth_request turns
    that into a 500 for the client.
    """
    from registry.core.nginx_service import MCP_MAX_REQUEST_BODY_SIZE

    server_info = {
        "proxy_pass_url": "http://localhost:8000/mcp",
        "supported_transports": [transport],
    }

    block = nginx_service._generate_transport_location_blocks("/test", server_info)[0]

    assert "capture_body.lua" in block
    assert f"client_max_body_size {MCP_MAX_REQUEST_BODY_SIZE};" in block
    assert f"client_body_buffer_size {MCP_MAX_REQUEST_BODY_SIZE};" in block


@pytest.mark.unit
def test_every_capture_body_site_sets_the_body_size_directives():
    """Every location that runs capture_body.lua, including virtual servers, must
    also set the body size directives, so a new location cannot reintroduce the 500."""
    import inspect

    from registry.core import nginx_service as module

    lines = inspect.getsource(module).splitlines()
    capture_lines = [i for i, line in enumerate(lines) if "lua/capture_body.lua;" in line]

    assert len(capture_lines) >= 5
    for index in capture_lines:
        assert lines[index - 1].strip() == "{_MCP_BODY_CAPTURE_SIZE_DIRECTIVES}", (
            f"capture_body.lua at module line {index + 1} lacks the body size directives"
        )


@pytest.mark.asyncio
async def test_scheduler_writes_virtual_mappings_even_when_config_is_unchanged(
    monkeypatch, tmp_path
):
    """Adding a tool on a backend a virtual server already uses changes only its
    mapping file, not the nginx config. The mapping must still be written, and
    nginx must not be rewritten or reloaded."""
    from registry.core.nginx_service import NginxReloadScheduler

    scheduler = NginxReloadScheduler(debounce_seconds=0.0, poll_external=False)
    live = tmp_path / "nginx_rev_proxy.conf"

    async def _fake_fetch():
        return {}

    commit = AsyncMock()
    write_and_validate = MagicMock()
    reload_nginx = MagicMock(return_value=True)
    monkeypatch.setattr(nginx_module, "settings", _scheduler_settings(live))
    monkeypatch.setattr(nginx_module, "_fetch_all_enabled_servers", _fake_fetch)
    monkeypatch.setattr(
        nginx_module.nginx_service, "render_config", AsyncMock(return_value="# same config\n")
    )
    monkeypatch.setattr(nginx_module.nginx_service, "_commit_virtual_server_mappings", commit)
    monkeypatch.setattr(nginx_module, "_write_and_validate_config", write_and_validate)
    monkeypatch.setattr(nginx_module.nginx_service, "reload_nginx", reload_nginx)
    scheduler._last_config_hash = hashlib.sha256(b"# same config\n").hexdigest()

    await scheduler._do_reload_if_changed()

    commit.assert_awaited_once()
    write_and_validate.assert_not_called()
    reload_nginx.assert_not_called()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_scheduler_skips_lock_and_fetch_when_nginx_updates_disabled(monkeypatch, tmp_path):
    """When NGINX updates are disabled, _do_reload_if_changed must clear _dirty
    and return before acquiring _flush_lock or querying the DB."""
    from registry.core.nginx_service import NginxReloadScheduler

    scheduler = NginxReloadScheduler(debounce_seconds=0.0, poll_external=False)
    scheduler._dirty = True
    live = tmp_path / "nginx_rev_proxy.conf"

    disabled_settings = _scheduler_settings(live)
    disabled_settings.nginx_updates_enabled = False
    disabled_settings.deployment_mode.value = "registry-only"

    fetch_mock = AsyncMock(return_value={})
    render_mock = AsyncMock()
    commit_mock = AsyncMock()

    monkeypatch.setattr(nginx_module, "settings", disabled_settings)
    monkeypatch.setattr(nginx_module, "_fetch_all_enabled_servers", fetch_mock)
    monkeypatch.setattr(nginx_module.nginx_service, "render_config", render_mock)
    monkeypatch.setattr(nginx_module.nginx_service, "_commit_virtual_server_mappings", commit_mock)

    await scheduler._do_reload_if_changed()

    assert scheduler._dirty is False
    fetch_mock.assert_not_awaited()
    render_mock.assert_not_awaited()
    commit_mock.assert_not_awaited()


def test_validate_skips_the_repeated_body_size_check():
    """auth_request copies the parent's Content-Length into /validate. Without its
    own `client_max_body_size 0`, nginx's 1m default turned every larger body that
    the parent location allows into a 500. The location must stay internal, since
    the parent location is what enforces the real limit.
    """
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[3]
    for name in ("nginx_rev_proxy_http_and_https.conf", "nginx_rev_proxy_http_only.conf"):
        text = (repo_root / "docker" / name).read_text()
        blocks = text.split("    location = /validate {\n")[1:]
        assert blocks, name
        for block in blocks:
            body = block[: block.find("\n    }\n")]
            assert body.lstrip().startswith("internal;"), name
            assert "client_max_body_size 0;" in body, name


@pytest.mark.parametrize(
    "realm",
    [
        "master",
        "MASTER",
        "",
        "   ",
        "mcp-gateway/ { return 200; } location /x",
        "mcp-gateway;",
        "../master",
        "a" * 65,
        None,
    ],
)
def test_keycloak_realm_for_nginx_refuses_unsafe_or_master(realm) -> None:
    """The realm becomes a location path and proxy_pass URI: refuse anything unsafe."""
    with pytest.raises(ValueError):
        nginx_module._resolve_keycloak_realm_for_nginx(realm)


def test_keycloak_realm_for_nginx_accepts_gateway_realm() -> None:
    """A normal realm name passes through unchanged (surrounding space trimmed)."""
    assert nginx_module._resolve_keycloak_realm_for_nginx(" mcp-gateway ") == "mcp-gateway"


@pytest.mark.parametrize(
    "url",
    [
        "",
        "keycloak:8080",
        "ftp://keycloak.example.com",
        "https://user:secret@keycloak.example.com",
        "https://keycloak.example.com:99999",
        "https://keycloak.example.com:0",
        "https://keycloak.example.com/$host",
        "https://keycloak.example.com/..",
        "https://keycloak.example.com/a//b",
        "https://keycloak.example.com/%2e%2e",
        "https://keycloak.example.com?host=other.example",
        "https://keycloak.example.com#other",
        "https://keycloak.example.com/;return 200",
        "https://keycloak.example.com\nreturn 200;",
    ],
)
@pytest.mark.parametrize("setting", ["KEYCLOAK_URL", "KEYCLOAK_EXTERNAL_URL"])
def test_keycloak_proxy_url_rejects_ambiguous_or_injectable_endpoints(url, setting):
    with pytest.raises(ValueError):
        nginx_module._parse_keycloak_proxy_url(url, setting)


@pytest.mark.parametrize(
    ("url", "host", "port", "path"),
    [
        ("http://keycloak:8080", "keycloak", 8080, ""),
        ("https://sso.example.com:9443/keycloak/", "sso.example.com", 9443, "/keycloak"),
        ("https://sso.example.com/identity/auth", "sso.example.com", None, "/identity/auth"),
        ("http://[::1]:18080", "::1", 18080, ""),
    ],
)
def test_keycloak_proxy_url_preserves_authority_and_base_path(url, host, port, path):
    parsed = nginx_module._parse_keycloak_proxy_url(url, "KEYCLOAK_EXTERNAL_URL")
    assert (parsed.hostname, parsed.port, parsed.path) == (host, port, path)


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["entra", "cognito", "okta", "auth0", "pingfederate"])
@pytest.mark.parametrize("conf_path", [_HTTP_ONLY_CONF, _HTTP_AND_HTTPS_CONF])
async def test_inactive_keycloak_configuration_cannot_block_other_idps(
    provider, conf_path, nginx_service, sample_servers, mock_health_service, mock_atomic_write
):
    rendered = await _render_real_conf(
        nginx_service,
        sample_servers,
        mock_health_service,
        mock_atomic_write,
        conf_path,
        {
            "AUTH_PROVIDER": provider,
            "KEYCLOAK_URL": "not a URL",
            "KEYCLOAK_EXTERNAL_URL": "https://invalid:99999",
            "KEYCLOAK_REALM": "master",
            "NGINX_DISABLE_API_AUTH_REQUEST": "false",
        },
    )
    assert "location /realms/" not in rendered
    assert "location /keycloak/" not in rendered
    assert "location /resources/" not in rendered
    assert "/oauth2/login/keycloak" not in rendered
    assert "/oauth2/callback/keycloak" not in rendered
    assert "location /oauth2/" in rendered


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["okta", "keycloak"])
async def test_nginx_uses_resolved_provider_when_environment_is_unset(
    provider, nginx_service, mock_health_service, mock_atomic_write
):
    nginx_module.settings.auth_provider = provider
    rendered = await _render_real_conf(
        nginx_service,
        {},
        mock_health_service,
        mock_atomic_write,
        _HTTP_ONLY_CONF,
        {
            "KEYCLOAK_URL": "http://external-keycloak:8080",
            "KEYCLOAK_EXTERNAL_URL": "https://sso.example.com",
            "NGINX_DISABLE_API_AUTH_REQUEST": "false",
        },
    )
    assert ("location /keycloak/" in rendered) is (provider == "keycloak")


@pytest.mark.asyncio
@pytest.mark.parametrize("setting", ["KEYCLOAK_URL", "KEYCLOAK_EXTERNAL_URL"])
async def test_invalid_active_keycloak_endpoint_does_not_replace_live_config(
    setting, nginx_service, sample_servers, mock_health_service, mock_atomic_write
):
    environment = {
        "AUTH_PROVIDER": "keycloak",
        "KEYCLOAK_URL": "http://keycloak:8080",
        "KEYCLOAK_EXTERNAL_URL": "https://login.example.com",
        setting: "https://login.example.com:99999",
    }
    with (
        patch.object(nginx_service.nginx_template_path, "exists", return_value=True),
        patch("builtins.open", mock_open(read_data=_HTTP_ONLY_CONF.read_text())),
        patch("registry.health.service.health_service", mock_health_service),
        patch.object(nginx_service, "get_additional_server_names", return_value=""),
        patch(
            "os.environ.get", side_effect=lambda key, default=None: environment.get(key, default)
        ),
    ):
        assert await nginx_service.generate_config_async(sample_servers) is False
    mock_atomic_write.assert_not_called()


@pytest.mark.parametrize("conf_path", [_HTTP_ONLY_CONF, _HTTP_AND_HTTPS_CONF])
@pytest.mark.parametrize(
    ("prefix", "root_path"),
    [
        ("/resources", ""),
        ("/keycloak/resources", ""),
        ("/realms/mcp-gateway", ""),
        ("/api", ""),
        ("/identity", "/identity"),
        ("/identity/api", "/identity"),
    ],
)
def test_keycloak_canonical_prefix_cannot_replace_gateway_namespace(conf_path, prefix, root_path):
    template = conf_path.read_text().replace("{{ROOT_PATH}}", root_path)
    with pytest.raises(ValueError, match="conflicts with an existing gateway route"):
        nginx_module._render_keycloak_proxy_config(
            template,
            "http://keycloak:8080",
            f"https://gateway.example.com{prefix}",
            "mcp-gateway",
        )


# =============================================================================
# ROUTES WHILE HEALTH IS PENDING
# =============================================================================


async def _render_with_health(nginx_service, servers, health_service, write_mock, statuses):
    """Render the config with the given health statuses; return the written text."""
    template_content = """
server {
    listen 80;
{{LOCATION_BLOCKS}}
}
"""
    with patch.object(nginx_service.nginx_template_path, "exists", return_value=True):
        with patch("builtins.open", mock_open(read_data=template_content)):
            with patch("registry.health.service.health_service", health_service):
                health_service.server_health_status = statuses
                with patch.object(nginx_service, "get_additional_server_names", return_value=""):
                    with patch.object(nginx_service, "reload_nginx", return_value=True):
                        assert await nginx_service.generate_config_async(servers) is True
    return write_mock.call_args_list[-1][0][1]


def _active_route(content, path):
    """True when an uncommented nginx location for path is in the config."""
    return any(line.lstrip().startswith(f"location {path}/") for line in content.splitlines())


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "statuses",
    [
        {},
        {"/test-server": HealthStatus.UNKNOWN},
        {"/test-server": HealthStatus.CHECKING},
    ],
    ids=["never-checked", "unknown", "checking"],
)
async def test_server_not_checked_yet_or_being_checked_keeps_its_route(
    nginx_service, sample_servers, mock_health_service, mock_atomic_write, statuses
):
    """A registry start must not drop routes until each server's first check."""
    content = await _render_with_health(
        nginx_service, sample_servers, mock_health_service, mock_atomic_write, statuses
    )
    assert _active_route(content, "/test-server")


@pytest.mark.unit
@pytest.mark.asyncio
async def test_server_whose_check_failed_still_loses_its_route(
    nginx_service, sample_servers, mock_health_service, mock_atomic_write
):
    """Only a failed check removes the route."""
    content = await _render_with_health(
        nginx_service,
        sample_servers,
        mock_health_service,
        mock_atomic_write,
        {"/test-server": HealthStatus.UNHEALTHY_TIMEOUT, "/test-server-2": HealthStatus.HEALTHY},
    )
    assert not _active_route(content, "/test-server")
    assert _active_route(content, "/test-server-2")
