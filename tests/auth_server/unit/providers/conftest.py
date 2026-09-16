"""Transport fixture for provider flow unit tests."""

from contextlib import contextmanager
from typing import Any

import httpx
import pytest
import requests

from common.providers import base


class _RequestsAdapter:
    """Route existing request mocks through the shared client boundary."""

    def post(
        self,
        url: str,
        **kwargs: Any,
    ) -> Any:
        try:
            return requests.post(url, **kwargs)
        except requests.RequestException as exc:
            raise httpx.RequestError(str(exc)) from exc

    def get(
        self,
        url: str,
        **kwargs: Any,
    ) -> Any:
        try:
            return requests.get(url, **kwargs)
        except requests.RequestException as exc:
            raise httpx.RequestError(str(exc)) from exc


@pytest.fixture(autouse=True)
def _mock_shared_oidc_transport(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep provider unit tests offline while exercising shared flow logic."""
    monkeypatch.setattr(base, "validate_url", lambda *args, **kwargs: None)

    @contextmanager
    def _client(*args: Any, **kwargs: Any):
        yield _RequestsAdapter()

    monkeypatch.setattr(base, "guarded_client", _client)
