"""Unit tests for use_standalone_egress_settings().

A standalone tool such as cli/sync_okta_m2m.py calls registry code that uses the
plain pooled client, but cannot build the registry's Settings, which require
SECRET_KEY. use_standalone_egress_settings() configures the pool from the
EGRESS_HTTP_POOL_* environment variables alone, with the registry's defaults and
bounds, and refuses to run in a process that already has the registry settings.
"""

from __future__ import annotations

import sys
import types

import pytest

from registry.core.config import Settings
from registry.utils import url_guard

POOL_ENV_VARS: tuple[str, ...] = (
    "EGRESS_HTTP_POOL_MAX_CONNECTIONS",
    "EGRESS_HTTP_POOL_MAX_KEEPALIVE",
    "EGRESS_HTTP_POOL_KEEPALIVE_EXPIRY_SECONDS",
    "EGRESS_HTTP_POOL_CONNECT_RETRIES",
    "OPENAPI_MCP_INTERNAL_URL",
)

POOL_FIELDS: dict[str, str] = {
    "EGRESS_HTTP_POOL_MAX_CONNECTIONS": "egress_http_pool_max_connections",
    "EGRESS_HTTP_POOL_MAX_KEEPALIVE": "egress_http_pool_max_keepalive",
    "EGRESS_HTTP_POOL_KEEPALIVE_EXPIRY_SECONDS": "egress_http_pool_keepalive_expiry_seconds",
    "EGRESS_HTTP_POOL_CONNECT_RETRIES": "egress_http_pool_connect_retries",
}


@pytest.fixture(autouse=True)
async def _standalone_process(monkeypatch):
    """Look like a standalone tool: no settings, and the registry config not loaded."""
    # monkeypatch restores url_guard.settings and sys.modules after each test.
    monkeypatch.setattr(url_guard, "settings", None)
    monkeypatch.delitem(sys.modules, "registry.core.config", raising=False)
    for name in POOL_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    url_guard.reset_shared_clients_for_tests()
    yield
    await url_guard.aclose_shared_clients()
    url_guard.reset_shared_clients_for_tests()
    url_guard._skill_allowlist.cache_clear()
    url_guard._proxy_allowlist.cache_clear()
    url_guard._credentialed_oauth_allowlist.cache_clear()


async def test_the_plain_client_builds_without_the_registry_settings(monkeypatch):
    # Importing registry.core.config would fail without SECRET_KEY; block it outright.
    monkeypatch.setitem(sys.modules, "registry.core.config", None)
    url_guard.use_standalone_egress_settings()
    client = url_guard.shared_plain_async_client()
    pool = client._transport._pool
    assert pool._max_connections == 100
    assert pool._max_keepalive_connections == 20
    assert pool._keepalive_expiry == 30.0
    assert pool._retries == 1


async def test_the_sync_plain_client_builds_too(monkeypatch):
    monkeypatch.setitem(sys.modules, "registry.core.config", None)
    url_guard.use_standalone_egress_settings()
    assert not url_guard.shared_plain_client().is_closed


async def test_environment_values_are_honored(monkeypatch):
    monkeypatch.setenv("EGRESS_HTTP_POOL_MAX_CONNECTIONS", "7")
    monkeypatch.setenv("EGRESS_HTTP_POOL_MAX_KEEPALIVE", "3")
    monkeypatch.setenv("EGRESS_HTTP_POOL_KEEPALIVE_EXPIRY_SECONDS", "4.5")
    monkeypatch.setenv("EGRESS_HTTP_POOL_CONNECT_RETRIES", "0")
    url_guard.use_standalone_egress_settings()
    settings = url_guard.settings
    assert settings.egress_http_pool_max_connections == 7
    assert settings.egress_http_pool_max_keepalive == 3
    assert settings.egress_http_pool_keepalive_expiry_seconds == 4.5
    assert settings.egress_http_pool_connect_retries == 0


async def test_keepalive_is_clamped_to_the_connection_limit(monkeypatch):
    monkeypatch.setenv("EGRESS_HTTP_POOL_MAX_CONNECTIONS", "5")
    monkeypatch.setenv("EGRESS_HTTP_POOL_MAX_KEEPALIVE", "50")
    url_guard.use_standalone_egress_settings()
    assert url_guard.settings.egress_http_pool_max_keepalive == 5


@pytest.mark.parametrize(
    "name,value",
    [
        ("EGRESS_HTTP_POOL_MAX_CONNECTIONS", "many"),
        ("EGRESS_HTTP_POOL_MAX_CONNECTIONS", "0"),
        ("EGRESS_HTTP_POOL_MAX_CONNECTIONS", "10001"),
        ("EGRESS_HTTP_POOL_MAX_KEEPALIVE", "-1"),
        ("EGRESS_HTTP_POOL_CONNECT_RETRIES", "-1"),
        ("EGRESS_HTTP_POOL_CONNECT_RETRIES", "6"),
        ("EGRESS_HTTP_POOL_KEEPALIVE_EXPIRY_SECONDS", "soon"),
        ("EGRESS_HTTP_POOL_KEEPALIVE_EXPIRY_SECONDS", "601"),
    ],
)
async def test_a_bad_or_out_of_bounds_value_fails_loudly(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=name):
        url_guard.use_standalone_egress_settings()
    assert url_guard.settings is None


async def test_refuses_when_settings_are_already_configured(monkeypatch):
    existing = object()
    monkeypatch.setattr(url_guard, "settings", existing)
    with pytest.raises(RuntimeError, match="standalone tools only"):
        url_guard.use_standalone_egress_settings()
    assert url_guard.settings is existing


async def test_refuses_when_the_registry_settings_are_loaded(monkeypatch):
    monkeypatch.setitem(sys.modules, "registry.core.config", types.ModuleType("config"))
    with pytest.raises(RuntimeError, match="standalone tools only"):
        url_guard.use_standalone_egress_settings()
    assert url_guard.settings is None


async def test_the_openapi_mcp_host_stays_reserved():
    url_guard.use_standalone_egress_settings()
    assert url_guard._openapi_mcp_reserved_host() == "openapi-mcp"


async def test_the_openapi_mcp_host_follows_its_environment_variable(monkeypatch):
    monkeypatch.setenv("OPENAPI_MCP_INTERNAL_URL", "http://bridge.internal:9876")
    url_guard.use_standalone_egress_settings()
    assert url_guard._openapi_mcp_reserved_host() == "bridge.internal"


async def test_cached_allowlists_are_cleared(monkeypatch):
    class _Earlier:
        github_extra_hosts = ""
        ssrf_allowed_hosts = "earlier.example"
        ssrf_allowed_cidrs = ""
        gateway_proxy_allow_private_targets = False

    monkeypatch.setattr(url_guard, "settings", _Earlier())
    url_guard._skill_allowlist.cache_clear()
    url_guard._skill_allowlist()
    assert url_guard._skill_allowlist.cache_info().currsize == 1
    monkeypatch.setattr(url_guard, "settings", None)

    url_guard.use_standalone_egress_settings()

    assert url_guard._skill_allowlist.cache_info().currsize == 0


async def test_a_guarded_client_fails_closed_on_standalone_settings():
    url_guard.use_standalone_egress_settings()
    # The SSRF allowlists are not part of the standalone settings.
    with pytest.raises(AttributeError):
        url_guard._proxy_allowlist()


def _bounds(field_name: str) -> tuple[float, float]:
    low = high = None
    for constraint in Settings.model_fields[field_name].metadata:
        low = getattr(constraint, "ge", low)
        high = getattr(constraint, "le", high)
    return low, high


def test_defaults_and_bounds_match_the_registry_settings():
    defaults = url_guard._StandaloneEgressSettings()
    for env_name, field in POOL_FIELDS.items():
        assert getattr(defaults, field) == Settings.model_fields[field].default, field
        assert url_guard._STANDALONE_POOL_BOUNDS[env_name] == _bounds(field), field
    assert (
        defaults.openapi_mcp_internal_url
        == Settings.model_fields["openapi_mcp_internal_url"].default
    )
