"""Unit tests for use_standalone_egress_settings().

A standalone tool such as cli/sync_okta_m2m.py calls registry code that uses the
plain pooled client, but cannot build the registry's Settings, which require
SECRET_KEY. use_standalone_egress_settings() configures the pool from the
EGRESS_HTTP_POOL_* environment variables alone.
"""

from __future__ import annotations

import sys

import pytest

from registry.utils import url_guard

POOL_ENV_VARS: tuple[str, ...] = (
    "EGRESS_HTTP_POOL_MAX_CONNECTIONS",
    "EGRESS_HTTP_POOL_MAX_KEEPALIVE",
    "EGRESS_HTTP_POOL_KEEPALIVE_EXPIRY_SECONDS",
    "EGRESS_HTTP_POOL_CONNECT_RETRIES",
)


@pytest.fixture(autouse=True)
async def _clean(monkeypatch):
    # monkeypatch restores url_guard.settings after each test.
    monkeypatch.setattr(url_guard, "settings", None)
    for name in POOL_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    url_guard.reset_shared_clients_for_tests()
    yield
    await url_guard.aclose_shared_clients()
    url_guard.reset_shared_clients_for_tests()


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
        ("EGRESS_HTTP_POOL_CONNECT_RETRIES", "-1"),
        ("EGRESS_HTTP_POOL_KEEPALIVE_EXPIRY_SECONDS", "soon"),
    ],
)
async def test_a_bad_value_fails_loudly(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=name):
        url_guard.use_standalone_egress_settings()


async def test_a_guarded_client_fails_closed_on_standalone_settings():
    url_guard.use_standalone_egress_settings()
    # The SSRF allowlists are not part of the standalone settings.
    with pytest.raises(AttributeError):
        url_guard._proxy_allowlist.cache_clear()
        url_guard._proxy_allowlist()
    url_guard._proxy_allowlist.cache_clear()


def test_defaults_match_the_registry_settings():
    from registry.core.config import Settings

    defaults = url_guard._StandaloneEgressSettings()
    for field in (
        "egress_http_pool_max_connections",
        "egress_http_pool_max_keepalive",
        "egress_http_pool_keepalive_expiry_seconds",
        "egress_http_pool_connect_retries",
    ):
        assert getattr(defaults, field) == Settings.model_fields[field].default, field
