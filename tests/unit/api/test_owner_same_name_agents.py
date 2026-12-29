"""Two accounts with the same username must not share agent ownership.

Covers the agent owner routes, private agent visibility, batch jobs and their
items, the ANS link service and the duplicate-check owner test, in every
OWNERSHIP_ID_MATCH_MODE.
"""

from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from registry.api.agent_routes import (
    _filter_agents_by_access,
    router,
)
from registry.auth import ownership
from registry.schemas.agent_models import (
    AgentBatchJob,
    AgentBatchJobState,
)
from registry.services import ans_service
from registry.services.agent_batch_item_processor import _authorize
from registry.services.duplicate_check_service import DuplicateCheckService
from registry.services.visibility import user_can_access_agent_from_doc
from tests.fixtures.factories import AgentCardFactory

DANA_ID: str = "kc-sub-dana-original"
OTHER_DANA_ID: str = "kc-sub-dana-different-person"
MODE_SETTING: str = "registry.auth.ownership.settings.ownership_id_match_mode"
AGENT_PATH: str = "/agents/dana-agent"
ALL_MODES: list[str] = ["legacy", "warn", "strict"]
NAME_MODES: list[str] = ["legacy", "warn"]


@pytest.fixture(autouse=True)
def _fresh_warn_log():
    """Each test starts with an empty warn-log suppression map."""
    ownership._last_warned.clear()
    yield
    ownership._last_warned.clear()


def _ctx(
    username: str = "dana",
    account_id: str | None = DANA_ID,
    is_admin: bool = False,
) -> dict[str, Any]:
    """A caller holding every agent grant, so only ownership decides."""
    return {
        "username": username,
        "is_admin": is_admin,
        "groups": ["test-group"],
        "scopes": [],
        "accessible_agents": ["all"],
        "accessible_servers": ["all"],
        "accessible_services": ["all"],
        "ui_permissions": {
            "modify_agent": ["all"],
            "delete_agent": ["all"],
            "toggle_agent": ["all"],
            "publish_agent": ["all"],
            "list_agents": ["all"],
        },
        "auth_method": "keycloak" if account_id else "network-trusted",
        "egress_user": account_id or "",
    }


def _agent(
    owner_id: str | None = DANA_ID,
    visibility: str = "public",
    **extra: Any,
):
    """An agent card registered by dana."""
    return AgentCardFactory(
        path=AGENT_PATH,
        registered_by="dana",
        owner_id=owner_id,
        visibility=visibility,
        **extra,
    )


@contextmanager
def _client(
    user_context: dict[str, Any],
    agent_card,
):
    """A TestClient on the agent router with auth, CSRF and the service mocked."""
    from registry.api.agent_routes import nginx_proxied_auth
    from registry.auth.csrf import verify_csrf_token_flexible

    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[nginx_proxied_auth] = lambda: user_context
    app.dependency_overrides[verify_csrf_token_flexible] = lambda: None
    with (
        patch("registry.api.agent_routes.agent_service") as service,
        patch("registry.api.agent_routes.get_search_repository", return_value=AsyncMock()),
    ):
        service.get_agent_info = AsyncMock(return_value=agent_card)
        service.remove_agent = AsyncMock(return_value=True)
        service.update_agent = AsyncMock(return_value=agent_card)
        # A failure after the ownership gate shows as a 500, not an exception.
        yield TestClient(app, raise_server_exceptions=False)


ROUTES: list[tuple[str, str, dict[str, Any]]] = [
    ("DELETE", "/agents/dana-agent", {}),
    ("PATCH", "/agents/dana-agent", {"json": {"description": "patched"}}),
]
ROUTE_IDS: list[str] = [f"{method} {url}" for method, url, _ in ROUTES]


def _call(
    caller: dict[str, Any],
    agent_card,
    route: tuple[str, str, dict[str, Any]],
    mode: str,
) -> int:
    """Send one request and return its status code."""
    method, url, kwargs = route
    with _client(caller, agent_card) as client, patch(MODE_SETTING, mode):
        return client.request(method, url, **kwargs).status_code


@pytest.mark.unit
@pytest.mark.parametrize("route", ROUTES, ids=ROUTE_IDS)
class TestAgentOwnerRoutes:
    """Agent owner routes follow the account id rule."""

    @pytest.mark.parametrize("mode", ALL_MODES)
    def test_owner_account_allowed(self, route, mode):
        assert _call(_ctx("dana.smith"), _agent(), route, mode) != 403

    @pytest.mark.parametrize("mode", ALL_MODES)
    def test_same_name_other_account_refused(self, route, mode):
        assert _call(_ctx(account_id=OTHER_DANA_ID), _agent(), route, mode) == 403

    @pytest.mark.parametrize("mode", NAME_MODES)
    def test_legacy_record_name_match_allowed(self, route, mode):
        caller = _ctx(account_id=OTHER_DANA_ID)
        assert _call(caller, _agent(owner_id=None), route, mode) != 403

    def test_legacy_record_refused_in_strict(self, route):
        assert _call(_ctx(), _agent(owner_id=None), route, "strict") == 403

    @pytest.mark.parametrize("mode", ALL_MODES)
    def test_admin_allowed(self, route, mode):
        admin = _ctx("root", "kc-sub-root", is_admin=True)
        assert _call(admin, _agent(), route, mode) != 403
        assert _call(admin, _agent(owner_id=None), route, mode) != 403


@pytest.mark.unit
class TestPrivateAgentVisibility:
    """A private agent is visible to its owner by account id."""

    @pytest.mark.parametrize("mode", ALL_MODES)
    def test_list_filter(self, mode):
        card = _agent(visibility="private")
        with patch(MODE_SETTING, mode):
            assert _filter_agents_by_access([card], _ctx("dana.smith")) == [card]
            assert _filter_agents_by_access([card], _ctx(account_id=OTHER_DANA_ID)) == []

    def test_list_filter_legacy_record_per_mode(self):
        card = _agent(owner_id=None, visibility="private")
        caller = _ctx(account_id=OTHER_DANA_ID)
        for mode, expected in (("legacy", [card]), ("warn", [card]), ("strict", [])):
            with patch(MODE_SETTING, mode):
                assert _filter_agents_by_access([card], caller) == expected

    @pytest.mark.parametrize("nested", [True, False])
    @pytest.mark.parametrize("mode", ALL_MODES)
    def test_document_check(self, mode, nested):
        card = {
            "path": AGENT_PATH,
            "visibility": "private",
            "registered_by": "dana",
            "owner_id": DANA_ID,
        }
        document = {"path": AGENT_PATH, "agent_card": card} if nested else card
        with patch(MODE_SETTING, mode):
            assert user_can_access_agent_from_doc(document, _ctx("dana.smith"))
            assert not user_can_access_agent_from_doc(document, _ctx(account_id=OTHER_DANA_ID))


@pytest.mark.unit
class TestToggleAccess:
    """Toggle admits an owner who lacks the agent in accessible_agents."""

    @pytest.mark.parametrize("mode", ALL_MODES)
    def test_toggle_owner_by_account_id(self, mode):
        owner = _ctx("dana.smith")
        owner["accessible_agents"] = []
        other = _ctx(account_id=OTHER_DANA_ID)
        other["accessible_agents"] = []
        with patch("registry.api.agent_routes._apply_agent_enabled_state", AsyncMock()):
            assert (
                _call(
                    owner, _agent(), ("POST", "/agents/dana-agent/toggle?enabled=false", {}), mode
                )
                != 403
            )
            assert (
                _call(
                    other, _agent(), ("POST", "/agents/dana-agent/toggle?enabled=false", {}), mode
                )
                == 403
            )


def _job(
    submitter_owner_id: str | None,
) -> AgentBatchJob:
    """A batch job submitted by dana."""
    now = datetime.now(UTC)
    return AgentBatchJob(
        job_id="job-1",
        state=AgentBatchJobState.queued,
        submitted_by="dana",
        submitted_at=now,
        updated_at=now,
        submitted_body_hash="h",
        submitter_is_admin=False,
        submitter_ui_permissions={},
        submitter_owner_id=submitter_owner_id,
        total=0,
        items=[],
    )


def _get_job_status(
    caller: dict[str, Any],
    job: AgentBatchJob,
    mode: str,
) -> int:
    """GET /agents/batch/{job_id} and return its status code."""
    with (
        _client(caller, None) as client,
        patch("registry.api.agent_routes.agent_batch_service") as batch_service,
        patch(MODE_SETTING, mode),
    ):
        batch_service.get = AsyncMock(return_value=job)
        return client.get("/agents/batch/job-1").status_code


@pytest.mark.unit
class TestBatchJobAccess:
    """Only the submitting account (or an admin) reads a batch job."""

    @pytest.mark.parametrize("mode", ALL_MODES)
    def test_submitter_account(self, mode):
        assert _get_job_status(_ctx("dana.smith"), _job(DANA_ID), mode) == 200
        assert _get_job_status(_ctx(account_id=OTHER_DANA_ID), _job(DANA_ID), mode) == 403

    def test_legacy_job_per_mode(self):
        caller = _ctx(account_id=OTHER_DANA_ID)
        assert _get_job_status(caller, _job(None), "warn") == 200
        assert _get_job_status(caller, _job(None), "strict") == 403

    def test_admin_reads_any_job(self):
        admin = _ctx("root", "kc-sub-root", is_admin=True)
        assert _get_job_status(admin, _job(DANA_ID), "strict") == 200


@pytest.mark.unit
@pytest.mark.asyncio
class TestBatchItemAuthorize:
    """The worker re-checks ownership with the job's submitter fields."""

    async def _authorize(self, agent_card, submitter_owner_id: str | None, mode: str):
        from registry.schemas.agent_models import _DeleteItem

        item = _DeleteItem(op="delete", path=AGENT_PATH)
        with (
            patch(
                "registry.services.agent_batch_item_processor.agent_service.get_agent_info",
                AsyncMock(return_value=agent_card),
            ),
            patch(MODE_SETTING, mode),
        ):
            return await _authorize(
                item,
                "dana",
                False,
                {"delete_agent": ["all"]},
                submitter_owner_id=submitter_owner_id,
            )

    @pytest.mark.parametrize("mode", ALL_MODES)
    async def test_id_record(self, mode):
        assert (await self._authorize(_agent(), DANA_ID, mode))[0] is True
        assert (await self._authorize(_agent(), OTHER_DANA_ID, mode))[0] is False
        assert (await self._authorize(_agent(), None, mode))[0] is False

    async def test_legacy_record_per_mode(self):
        assert (await self._authorize(_agent(owner_id=None), OTHER_DANA_ID, "warn"))[0] is True
        assert (await self._authorize(_agent(owner_id=None), DANA_ID, "strict"))[0] is False


@pytest.mark.unit
@pytest.mark.asyncio
class TestAnsLinkOwnership:
    """ANS link and unlink on an agent need its owner or an admin."""

    async def _unlink(self, agent_card, caller, mode):
        repo = MagicMock()
        repo.get = AsyncMock(return_value=agent_card)
        repo.update_field = AsyncMock()
        with (
            patch.object(ans_service, "get_agent_repository", return_value=repo),
            patch(MODE_SETTING, mode),
        ):
            return await ans_service.unlink_ans_from_agent(AGENT_PATH, user_context=caller)

    @pytest.mark.parametrize("mode", ALL_MODES)
    async def test_unlink_by_account_id(self, mode):
        assert (await self._unlink(_agent(), _ctx("dana.smith"), mode))["success"] is True
        other = _ctx(account_id=OTHER_DANA_ID)
        assert (await self._unlink(_agent(), other, mode))["success"] is False

    async def test_unlink_legacy_record_refused_in_strict(self):
        result = await self._unlink(_agent(owner_id=None), _ctx(), "strict")
        assert result["success"] is False

    async def test_unlink_admin(self):
        admin = _ctx("root", "kc-sub-root", is_admin=True)
        assert (await self._unlink(_agent(), admin, "strict"))["success"] is True


@pytest.mark.unit
class TestDuplicateCheckOwnership:
    """The duplicate check's owner test uses the account id."""

    @pytest.mark.parametrize("mode", ALL_MODES)
    def test_agent_and_server_documents(self, mode):
        card = {"path": AGENT_PATH, "registered_by": "dana", "owner_id": DANA_ID}
        with patch(MODE_SETTING, mode):
            for entity_type, document in (
                ("a2a_agent", {"path": AGENT_PATH, "agent_card": card}),
                ("mcp_server", dict(card)),
                ("skill", {"path": "/s", "owner": "dana", "owner_id": DANA_ID}),
            ):
                assert DuplicateCheckService._caller_owns_match(
                    entity_type, document, _ctx("dana.smith")
                )
                assert not DuplicateCheckService._caller_owns_match(
                    entity_type, document, _ctx(account_id=OTHER_DANA_ID)
                )
