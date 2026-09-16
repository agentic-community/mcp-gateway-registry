"""Security contract for shared credentialed OIDC transport."""

from contextlib import contextmanager
from typing import Any

import pytest

from common.providers import base
from common.providers.auth0 import Auth0Provider
from common.url_guard import CREDENTIALED_OAUTH_PROFILE


class _Response:
    def __init__(
        self,
        payload: dict[str, Any],
    ) -> None:
        self._payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict[str, Any]:
        return self._payload


class _RecordingClient:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, dict[str, Any]]] = []

    def post(
        self,
        url: str,
        **kwargs: Any,
    ) -> _Response:
        self.calls.append(("POST", url, kwargs))
        return _Response({"access_token": "issued"})

    def get(
        self,
        url: str,
        **kwargs: Any,
    ) -> _Response:
        self.calls.append(("GET", url, kwargs))
        return _Response({"sub": "subject-1"})


def _provider() -> Auth0Provider:
    return Auth0Provider(
        domain="tenant.example.com",
        client_id="client-id",
        client_secret="client-secret",
        audience="https://api.example.com",
    )


@pytest.mark.unit
def test_token_exchange_uses_pinned_credentialed_transport(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    validated: list[tuple[str, object, bool]] = []
    client = _RecordingClient()
    client_profiles: list[object] = []

    monkeypatch.setattr(
        base,
        "validate_url",
        lambda url, *, profile, resolve: validated.append((url, profile, resolve)),
    )

    @contextmanager
    def _client(*, profile, **kwargs):
        client_profiles.append(profile)
        yield client

    monkeypatch.setattr(base, "guarded_client", _client)

    result = _provider().exchange_code_for_token("code", "https://gateway.example/callback")

    assert result == {"access_token": "issued"}
    assert validated == [
        ("https://tenant.example.com/oauth/token", CREDENTIALED_OAUTH_PROFILE, False)
    ]
    assert client_profiles == [CREDENTIALED_OAUTH_PROFILE]
    method, url, kwargs = client.calls[0]
    assert method == "POST"
    assert "client-secret" not in url
    assert kwargs["data"]["client_secret"] == "client-secret"


@pytest.mark.unit
def test_userinfo_uses_pinned_credentialed_transport(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _RecordingClient()
    profiles: list[object] = []

    monkeypatch.setattr(base, "validate_url", lambda *args, **kwargs: None)

    @contextmanager
    def _client(*, profile, **kwargs):
        profiles.append(profile)
        yield client

    monkeypatch.setattr(base, "guarded_client", _client)

    result = _provider().get_user_info("bearer-token")

    assert result == {"sub": "subject-1"}
    assert profiles == [CREDENTIALED_OAUTH_PROFILE]
    method, _, kwargs = client.calls[0]
    assert method == "GET"
    assert kwargs["headers"] == {"Authorization": "Bearer bearer-token"}
