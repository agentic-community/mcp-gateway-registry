"""Tests for the Auth0 M2M token helper's response handling.

A token endpoint must only succeed on HTTP 200 with a real access_token.
Redirects (3xx), other 2xx, and error statuses must fail closed even when
the body happens to contain an access_token field, and the credential-
bearing POST must never follow a redirect.
"""

import importlib.util
import logging
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import requests

# Load by file location under a unique module name, rather than the
# sys.path import used for the OAuth flow test: the Okta helper has the
# same get_m2m_token.py basename and would collide in sys.modules.
_AUTH0_HELPER = Path(__file__).resolve().parents[3] / "credentials-provider/auth0/get_m2m_token.py"
_spec = importlib.util.spec_from_file_location("auth0_get_m2m_token", _AUTH0_HELPER)
auth0 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(auth0)


def _response(status_code: int, body: object) -> MagicMock:
    response = MagicMock()
    response.status_code = status_code
    if isinstance(body, Exception):
        response.json.side_effect = body
    else:
        response.json.return_value = body
    return response


def _request(response: MagicMock) -> tuple[dict, MagicMock]:
    with patch.object(auth0.requests, "post", return_value=response) as post:
        result = auth0._request_m2m_token(
            "tenant.example.auth0.com",
            "client-id",
            "client-secret",
        )
    return result, post


class TestAuth0M2mTokenResponse:
    def test_valid_200_returns_token_and_disables_redirects(self):
        body = {"access_token": "token", "expires_in": 3600}
        result, post = _request(_response(200, body))
        assert result == body
        assert post.call_args.kwargs["allow_redirects"] is False

    @pytest.mark.parametrize("status_code", [301, 302, 303, 307, 308, 201, 400, 401, 500])
    def test_non_200_with_token_body_fails_closed(self, status_code):
        body = {"access_token": "token", "expires_in": 3600}
        with patch.object(auth0.requests, "post", return_value=_response(status_code, body)):
            with pytest.raises(ValueError, match=f"HTTP {status_code}"):
                auth0._request_m2m_token(
                    "tenant.example.auth0.com",
                    "client-id",
                    "client-secret",
                )

    @pytest.mark.parametrize(
        "body",
        [
            {},
            {"access_token": ""},
            {"access_token": "   "},
            {"access_token": " token "},
            {"access_token": "tok\nen"},
            {"access_token": 123},
            ["access_token"],
        ],
    )
    def test_200_without_string_access_token_fails(self, body):
        with patch.object(auth0.requests, "post", return_value=_response(200, body)):
            with pytest.raises(ValueError, match="access_token"):
                auth0._request_m2m_token(
                    "tenant.example.auth0.com",
                    "client-id",
                    "client-secret",
                )

    def test_200_non_json_fails(self):
        response = _response(200, ValueError("not json"))
        with patch.object(auth0.requests, "post", return_value=response):
            with pytest.raises(ValueError, match="not valid JSON"):
                auth0._request_m2m_token(
                    "tenant.example.auth0.com",
                    "client-id",
                    "client-secret",
                )

    def test_200_deeply_nested_json_fails_as_value_error(self):
        response = _response(200, RecursionError("too deep"))
        with patch.object(auth0.requests, "post", return_value=response):
            with pytest.raises(ValueError, match="not valid JSON"):
                auth0._request_m2m_token(
                    "tenant.example.auth0.com",
                    "client-id",
                    "client-secret",
                )

    def test_connection_error_keeps_value_error_contract(self):
        with patch.object(
            auth0.requests,
            "post",
            side_effect=requests.ConnectionError("unreachable"),
        ):
            with pytest.raises(ValueError, match="M2M token request failed"):
                auth0._request_m2m_token(
                    "tenant.example.auth0.com",
                    "client-id",
                    "client-secret",
                )

    def test_error_code_logged_but_description_never_logged(self, caplog):
        body = {"error": "invalid_client", "error_description": "secret-sentinel"}
        with caplog.at_level(logging.ERROR):
            with patch.object(auth0.requests, "post", return_value=_response(401, body)):
                with pytest.raises(ValueError, match="HTTP 401"):
                    auth0._request_m2m_token(
                        "tenant.example.auth0.com", "client-id", "client-secret"
                    )
        assert "error=invalid_client" in caplog.text
        assert "secret-sentinel" not in caplog.text

    @pytest.mark.parametrize(
        "error_value",
        ["bad\ninjected", "x" * 65, {"nested": True}, "café"],
    )
    def test_malformed_error_code_logs_unknown(self, caplog, error_value):
        with caplog.at_level(logging.ERROR):
            with patch.object(
                auth0.requests, "post", return_value=_response(401, {"error": error_value})
            ):
                with pytest.raises(ValueError, match="HTTP 401"):
                    auth0._request_m2m_token(
                        "tenant.example.auth0.com", "client-id", "client-secret"
                    )
        assert "error=unknown" in caplog.text

    def test_redirect_with_non_json_body_fails_closed(self):
        response = _response(302, ValueError("html redirect page"))
        with patch.object(auth0.requests, "post", return_value=response):
            with pytest.raises(ValueError, match="HTTP 302"):
                auth0._request_m2m_token("tenant.example.auth0.com", "client-id", "client-secret")

    def test_non_integer_expires_in_not_logged_verbatim(self, caplog):
        body = {"access_token": "token", "expires_in": "3600\ninjected"}
        with caplog.at_level(logging.INFO):
            result, _post = _request(_response(200, body))
        assert result == body
        assert "injected" not in caplog.text
        assert "expires in unknown seconds" in caplog.text
