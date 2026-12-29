"""Two Auth0 accounts that share a nickname get the same username.

The registry therefore decides ownership by the account id (``sub``), which
differs between the two accounts, and never by the username.
"""

from unittest.mock import patch

import pytest

from auth_server.providers.auth0 import Auth0Provider

ACCOUNTS: list[dict] = [
    {
        "sub": "auth0|aaa111",
        "nickname": "alice",
        "email": "alice@corp.example",
        "https://mcp-gateway/groups": ["register-team"],
    },
    {
        "sub": "auth0|bbb222",
        "nickname": "alice",
        "email": "alice@supplier.example",
        "https://mcp-gateway/groups": ["register-team"],
    },
]


@pytest.mark.unit
def test_two_accounts_same_nickname_get_same_username():
    """Same username, different subject: only the subject tells them apart."""
    provider = Auth0Provider(
        domain="tenant.example.auth0.com",
        client_id="client",
        client_secret="YOUR_CLIENT_SECRET",
    )
    results = []
    for claims in ACCOUNTS:
        with patch.object(provider, "validate_id_token", return_value=claims):
            results.append(
                provider.extract_user_from_tokens({"id_token": "x", "access_token": "y"})
            )

    assert results[0]["subject"] != results[1]["subject"]
    assert results[0]["username"] == results[1]["username"] == "alice"
