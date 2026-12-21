"""Unit tests for the IdP HTTP helpers on the auth-server provider base.

Every provider calls its IdP through provider_http_get / provider_http_post (or
the AuthProvider._http_get / _http_post methods that wrap them). They use the
process-wide plain pooled client, apply the provider timeout, keep honoring the
REQUESTS_CA_BUNDLE / CURL_CA_BUNDLE trust the providers had under `requests`,
and follow no redirects.
"""

from __future__ import annotations

import json
import ssl
from pathlib import Path
from unittest.mock import MagicMock, patch

import certifi
import httpx
import pytest

from auth_server.providers import base
from auth_server.providers.base import (
    PROVIDER_HTTP_ERRORS,
    PROVIDER_HTTP_TIMEOUT_SECONDS,
    AuthProvider,
    provider_http_get,
    provider_http_post,
)
from registry.exceptions import UrlValidationError
from registry.utils import url_guard

pytestmark = pytest.mark.unit

CA_ENV_CLEARED: dict[str, str] = {"REQUESTS_CA_BUNDLE": "", "CURL_CA_BUNDLE": ""}


@pytest.fixture(autouse=True)
def _clean_ca_cache():
    base._ca_bundle_context.cache_clear()
    yield
    base._ca_bundle_context.cache_clear()


@pytest.fixture
def ca_bundle(tmp_path: Path) -> Path:
    bundle = tmp_path / "idp-ca.pem"
    bundle.write_text(Path(certifi.where()).read_text(encoding="utf-8"), encoding="utf-8")
    return bundle


def _pooled_with(handler) -> url_guard._PooledClient:
    return url_guard._PooledClient(transport=httpx.MockTransport(handler))


class TestRequestHelpers:
    def test_get_uses_the_pooled_client_with_the_provider_timeout(self):
        client = MagicMock()
        with (
            patch.dict("os.environ", CA_ENV_CLEARED),
            patch.object(base, "shared_plain_client", return_value=client) as accessor,
        ):
            provider_http_get("https://idp.example/jwks")
        accessor.assert_called_once_with(verify=True)
        client.get.assert_called_once_with(
            "https://idp.example/jwks", timeout=PROVIDER_HTTP_TIMEOUT_SECONDS
        )

    def test_an_explicit_timeout_wins(self):
        client = MagicMock()
        with (
            patch.dict("os.environ", CA_ENV_CLEARED),
            patch.object(base, "shared_plain_client", return_value=client),
        ):
            provider_http_get("https://idp.example/health", timeout=5.0)
        client.get.assert_called_once_with("https://idp.example/health", timeout=5.0)

    def test_post_passes_the_body_and_the_provider_timeout(self):
        client = MagicMock()
        with (
            patch.dict("os.environ", CA_ENV_CLEARED),
            patch.object(base, "shared_plain_client", return_value=client),
        ):
            provider_http_post("https://idp.example/token", data={"grant_type": "x"})
        client.post.assert_called_once_with(
            "https://idp.example/token",
            data={"grant_type": "x"},
            timeout=PROVIDER_HTTP_TIMEOUT_SECONDS,
        )

    def test_methods_delegate_to_the_module_helpers(self):
        with (
            patch.object(base, "provider_http_get") as get,
            patch.object(base, "provider_http_post") as post,
        ):
            AuthProvider._http_get(None, "https://idp.example/a", headers={"x": "1"})
            AuthProvider._http_post(None, "https://idp.example/b", data={"y": "2"})
        get.assert_called_once_with("https://idp.example/a", headers={"x": "1"})
        post.assert_called_once_with("https://idp.example/b", data={"y": "2"})

    def test_a_redirect_is_returned_not_followed(self):
        seen: list[str] = []

        def _handler(request: httpx.Request) -> httpx.Response:
            seen.append(str(request.url))
            return httpx.Response(307, headers={"location": "https://elsewhere.example/token"})

        with (
            patch.dict("os.environ", CA_ENV_CLEARED),
            patch.object(base, "shared_plain_client", return_value=_pooled_with(_handler)),
        ):
            response = provider_http_post("https://idp.example/token", data={"client_secret": "s"})
        assert response.status_code == 307
        assert seen == ["https://idp.example/token"]

    def test_a_malformed_idp_url_is_a_provider_error(self):
        with patch.dict("os.environ", CA_ENV_CLEARED):
            with pytest.raises(PROVIDER_HTTP_ERRORS):
                provider_http_get("http://[::1")

    def test_a_non_utf8_body_is_a_provider_error(self):
        response = httpx.Response(
            200,
            content=b"\xff\xfe not json",
            headers={"content-type": "application/json; charset=utf-8"},
            request=httpx.Request("GET", "https://idp.example/jwks"),
        )
        with pytest.raises(PROVIDER_HTTP_ERRORS):
            response.json()

    def test_none_form_values_are_left_out(self):
        client = MagicMock()
        with (
            patch.dict("os.environ", CA_ENV_CLEARED),
            patch.object(base, "shared_plain_client", return_value=client),
        ):
            provider_http_post(
                "https://idp.example/token",
                data={"grant_type": "client_credentials", "client_secret": None},
            )
        assert client.post.call_args.kwargs["data"] == {"grant_type": "client_credentials"}

    def test_none_values_are_never_sent_on_the_wire(self):
        seen: list[httpx.Request] = []

        def _handler(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            return httpx.Response(200, json={})

        with (
            patch.dict("os.environ", CA_ENV_CLEARED),
            patch.object(base, "shared_plain_client", return_value=_pooled_with(_handler)),
        ):
            provider_http_post("https://idp.example/token", data={"a": "1", "b": None})
        assert seen[0].content == b"a=1"


class TestCaBundle:
    def test_no_bundle_verifies_against_the_default_store(self):
        with patch.dict("os.environ", CA_ENV_CLEARED):
            assert base._provider_tls_verify() is True

    def test_requests_ca_bundle_is_honored_and_reused(self, ca_bundle):
        with patch.dict("os.environ", {**CA_ENV_CLEARED, "REQUESTS_CA_BUNDLE": str(ca_bundle)}):
            first = base._provider_tls_verify()
            second = base._provider_tls_verify()
        assert isinstance(first, ssl.SSLContext)
        # One context per path, so the pooled client keyed by it is reused.
        assert first is second

    def test_curl_ca_bundle_is_the_fallback(self, ca_bundle):
        with patch.dict("os.environ", {**CA_ENV_CLEARED, "CURL_CA_BUNDLE": str(ca_bundle)}):
            assert isinstance(base._provider_tls_verify(), ssl.SSLContext)

    def test_requests_ca_bundle_wins_over_curl_ca_bundle(self, ca_bundle, tmp_path):
        env = {"REQUESTS_CA_BUNDLE": str(ca_bundle), "CURL_CA_BUNDLE": str(tmp_path / "missing")}
        with patch.dict("os.environ", env):
            assert isinstance(base._provider_tls_verify(), ssl.SSLContext)

    def test_a_directory_bundle_is_accepted(self, tmp_path):
        with patch.dict("os.environ", {**CA_ENV_CLEARED, "REQUESTS_CA_BUNDLE": str(tmp_path)}):
            assert isinstance(base._provider_tls_verify(), ssl.SSLContext)

    def test_a_missing_bundle_fails_closed(self, tmp_path):
        missing = str(tmp_path / "nope.pem")
        with patch.dict("os.environ", {**CA_ENV_CLEARED, "REQUESTS_CA_BUNDLE": missing}):
            with pytest.raises(ValueError, match="CA bundle"):
                base._provider_tls_verify()

    def test_an_unreadable_bundle_fails_closed(self, tmp_path):
        bad = tmp_path / "bad.pem"
        bad.write_text("not a certificate", encoding="utf-8")
        with patch.dict("os.environ", {**CA_ENV_CLEARED, "REQUESTS_CA_BUNDLE": str(bad)}):
            with pytest.raises(ValueError, match="CA bundle"):
                base._provider_tls_verify()

    def test_the_bundle_reaches_the_pooled_client(self, ca_bundle):
        with (
            patch.dict("os.environ", {**CA_ENV_CLEARED, "REQUESTS_CA_BUNDLE": str(ca_bundle)}),
            patch.object(base, "shared_plain_client") as accessor,
        ):
            base.provider_http_client()
        assert isinstance(accessor.call_args.kwargs["verify"], ssl.SSLContext)


class TestErrors:
    @pytest.mark.parametrize(
        "error",
        [
            httpx.ConnectError("refused"),
            httpx.HTTPStatusError(
                "bad", request=httpx.Request("GET", "https://x"), response=httpx.Response(500)
            ),
            json.JSONDecodeError("bad", "doc", 0),
            UrlValidationError("http://idp.example", "refused"),
            httpx.InvalidURL("bad url"),
            UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte"),
        ],
    )
    def test_provider_errors_cover_what_requests_used_to_raise(self, error):
        assert isinstance(error, PROVIDER_HTTP_ERRORS)

    @pytest.mark.parametrize(
        "side_effect",
        [httpx.ConnectError("refused"), None],
    )
    def test_discovery_fetch_failure_becomes_value_error(self, side_effect):
        provider = MagicMock()
        if side_effect is not None:
            provider._http_get.side_effect = side_effect
        else:
            provider._http_get.return_value = httpx.Response(
                200, content=b"<html>", request=httpx.Request("GET", "https://x")
            )
        AuthProvider._clear_shared_discovery_cache()
        with pytest.raises(ValueError, match="OpenID configuration retrieval failed"):
            AuthProvider._fetch_shared_openid_configuration(
                provider, "https://idp.example/.well-known/openid-configuration"
            )
