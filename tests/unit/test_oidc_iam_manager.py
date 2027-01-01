"""The generic OIDC IAM manager is read-only and fails closed.

OpenID Connect has no admin API, so the manager never reports a user, group
or client change as applied in the IdP.
"""

import pytest

from registry.utils import iam_manager
from registry.utils.iam_errors import IdPNotFoundError

pytestmark = [pytest.mark.unit]


def test_factory_returns_oidc_manager(monkeypatch):
    monkeypatch.setattr(iam_manager, "AUTH_PROVIDER", "oidc")
    assert isinstance(iam_manager.get_iam_manager(), iam_manager.OidcIAMManager)


def test_satisfies_the_protocol():
    assert isinstance(iam_manager.OidcIAMManager(), iam_manager.IAMManager)


@pytest.mark.asyncio
async def test_list_groups_is_empty():
    assert await iam_manager.OidcIAMManager().list_groups() == []


@pytest.mark.asyncio
async def test_group_exists_is_false():
    assert await iam_manager.OidcIAMManager().group_exists("mcp-users") is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "kwargs"),
    [
        ("list_users", {}),
        (
            "create_human_user",
            {
                "username": "a",
                "email": "a@example.com",
                "first_name": "A",
                "last_name": "B",
                "groups": [],
            },
        ),
        ("delete_user", {"username": "a"}),
        ("create_group", {"group_name": "g"}),
        ("create_service_account", {"client_id": "c", "groups": ["g"]}),
        ("update_user_groups", {"username": "a", "groups": ["g"]}),
    ],
)
async def test_writes_and_user_listing_raise_not_implemented(method, kwargs):
    with pytest.raises(NotImplementedError, match="does not manage"):
        await getattr(iam_manager.OidcIAMManager(), method)(**kwargs)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "kwargs"),
    [("delete_group", {"group_name": "g"}), ("update_group", {"group_name": "g"})],
)
async def test_group_delete_and_update_report_not_in_idp(method, kwargs):
    with pytest.raises(IdPNotFoundError):
        await getattr(iam_manager.OidcIAMManager(), method)(**kwargs)


def test_not_implemented_translates_to_501():
    from registry.api.management_routes import _translate_iam_error

    exc = _translate_iam_error(NotImplementedError("anything"))
    assert exc.status_code == 501
    assert "anything" not in exc.detail
