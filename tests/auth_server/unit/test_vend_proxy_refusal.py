"""The auth-server's registry vends handle the plain client's proxy refusal.

With EGRESS_FORWARD_PROXY_ENABLED on, the plain client refuses a public
plain-http target and raises UrlValidationError, which is not an httpx error.
Both vends must treat it like an unreachable registry.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from registry.exceptions import UrlValidationError

pytestmark = pytest.mark.unit


def _refusing_post() -> AsyncMock:
    return AsyncMock(side_effect=UrlValidationError("http://public.example/x", "refused"))


async def test_generic_headers_vend_returns_none_on_a_refusal():
    import auth_server.server as server_module

    post = _refusing_post()
    with (
        patch("registry.utils.url_guard.shared_plain_async_client", return_value=MagicMock()),
        patch("registry.utils.url_guard.post_with_reconnect", new=post),
    ):
        result = await server_module._vend_generic_upstream_headers(
            "generic-token", "server", "/srv"
        )

    assert result is None
    post.assert_awaited_once()


async def test_egress_vend_signals_unavailable_on_a_refusal():
    import auth_server.server as server_module

    post = _refusing_post()
    with (
        patch("registry.utils.url_guard.shared_plain_async_client", return_value=MagicMock()),
        patch("registry.utils.url_guard.post_with_reconnect", new=post),
    ):
        with pytest.raises(server_module.EgressVendUnavailable):
            await server_module._vend_egress_token("proxy-token", "srv")

    post.assert_awaited_once()
