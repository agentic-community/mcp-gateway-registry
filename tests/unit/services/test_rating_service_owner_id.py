"""Ratings record the rater's account id and find the rater's entry by it.

An entry with an ``owner_id`` belongs only to the account with that id, in
every mode. An entry without one (saved before account ids were recorded)
matches by username in ``legacy`` and ``warn`` and never in ``strict``, and it
never gains an id. Every entry counts in the average.
"""

import logging
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException

from registry.api import (
    agent_routes,
    custom_entity_routes,
    server_routes,
    skill_routes,
    virtual_server_routes,
)
from registry.api._rating_rater import rater_for_request
from registry.auth import ownership
from registry.services.agent_service import AgentService
from registry.services.custom_entity_service import CustomEntityService
from registry.services.rating_service import (
    MAX_RATINGS_PER_RESOURCE,
    RATING_NEEDS_ACCOUNT_ID,
    Rater,
    calculate_average_rating,
    rater_from_context,
    rater_may_rate,
    update_rating_details,
)
from registry.services.server_service import ServerService
from registry.services.skill_service import SkillService

DANA_ID: str = "kc-sub-dana-original"
OTHER_DANA_ID: str = "kc-sub-dana-different-person"
MODE_SETTING: str = "registry.auth.ownership.settings.ownership_id_match_mode"
ALL_MODES: list[str] = ["legacy", "warn", "strict"]
NAME_MODES: list[str] = ["legacy", "warn"]
PATH: str = "/dana-tools"
OWNERSHIP_LOGGER: str = "registry.auth.ownership"


@pytest.fixture(autouse=True)
def _fresh_warn_log():
    """Each test starts with an empty warn-log suppression map."""
    ownership._last_warned.clear()
    yield
    ownership._last_warned.clear()


def _rate(
    details: list[dict[str, Any]],
    rater: Rater,
    rating: int,
) -> tuple[list[dict[str, Any]], bool]:
    """Apply one rating to a server's rating list."""
    return update_rating_details(details, rater, rating, entity_type="server", path=PATH)


def _dana(
    owner_id: str | None = DANA_ID,
    username: str = "dana",
) -> Rater:
    """A rater named dana."""
    return Rater(username=username, owner_id=owner_id, owner_provider="keycloak")


def _legacy_entry(
    rating: int = 2,
) -> dict[str, Any]:
    """A rating saved before account ids were recorded."""
    return {"user": "dana", "rating": rating}


def _ctx(
    username: str = "dana",
    account_id: str | None = DANA_ID,
) -> dict[str, Any]:
    """A caller who can see every asset, so only the rater rule decides."""
    return {
        "username": username,
        "is_admin": True,
        "groups": [],
        "auth_method": "keycloak" if account_id else "network-trusted",
        "egress_user": account_id or "",
        "login_provider": "keycloak",
    }


@pytest.mark.unit
class TestRatingEntries:
    """update_rating_details on its own."""

    @pytest.mark.parametrize("mode", ALL_MODES)
    def test_new_entry_stores_owner_fields(self, mode):
        with patch(MODE_SETTING, mode):
            details, is_new = _rate([], _dana(), 4)
        assert is_new
        assert details == [
            {"user": "dana", "owner_id": DANA_ID, "owner_provider": "keycloak", "rating": 4}
        ]

    @pytest.mark.parametrize("mode", ALL_MODES)
    def test_rerate_found_by_id_after_rename(self, mode):
        with patch(MODE_SETTING, mode):
            details, _ = _rate([], _dana(), 4)
            details, is_new = _rate(details, _dana(username="dana.smith"), 5)
        assert not is_new
        assert len(details) == 1
        assert details[0]["rating"] == 5

    @pytest.mark.parametrize("mode", ALL_MODES)
    def test_namesake_adds_own_entry(self, mode):
        with patch(MODE_SETTING, mode):
            details, _ = _rate([], _dana(), 4)
            details, is_new = _rate(details, _dana(owner_id=OTHER_DANA_ID), 1)
        assert is_new
        assert [entry["rating"] for entry in details] == [4, 1]
        assert details[0]["owner_id"] == DANA_ID

    @pytest.mark.parametrize("mode", NAME_MODES)
    def test_legacy_entry_name_match_updates_value_only(self, mode):
        with patch(MODE_SETTING, mode):
            details, is_new = _rate([_legacy_entry()], _dana(), 5)
        assert not is_new
        assert details == [{"user": "dana", "rating": 5}]

    def test_legacy_entry_frozen_in_strict(self):
        with patch(MODE_SETTING, "strict"):
            details, is_new = _rate([_legacy_entry()], _dana(), 5)
        assert is_new
        assert details[0] == {"user": "dana", "rating": 2}
        assert details[1]["owner_id"] == DANA_ID
        assert details[1]["rating"] == 5

    @pytest.mark.parametrize("mode", NAME_MODES)
    def test_id_entry_preferred_over_legacy_entry(self, mode):
        id_entry = {"user": "dana", "owner_id": DANA_ID, "rating": 3}
        with patch(MODE_SETTING, mode):
            details, _ = _rate([_legacy_entry(), id_entry], _dana(), 5)
        assert details[0]["rating"] == 2
        assert details[1]["rating"] == 5

    @pytest.mark.parametrize("mode", ALL_MODES)
    def test_unusable_entry_id_matches_nobody(self, mode):
        entry = {"user": "dana", "owner_id": "", "rating": 3}
        with patch(MODE_SETTING, mode):
            details, is_new = _rate([entry], _dana(), 5)
        assert is_new
        assert details[0]["rating"] == 3

    def test_warn_logs_legacy_rating_match(self, caplog):
        with patch(MODE_SETTING, "warn"), caplog.at_level(logging.WARNING, OWNERSHIP_LOGGER):
            _rate([_legacy_entry()], _dana(), 5)
        warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 1
        assert warnings[0].startswith("Rating matched by name on an entry with no owner_id")
        assert f"path={PATH}" in warnings[0]
        assert "would add a new entry instead" in warnings[0]

    def test_legacy_mode_does_not_log(self, caplog):
        with patch(MODE_SETTING, "legacy"), caplog.at_level(logging.WARNING, OWNERSHIP_LOGGER):
            _rate([_legacy_entry()], _dana(), 5)
        assert not [r for r in caplog.records if r.levelno == logging.WARNING]

    @pytest.mark.parametrize("mode", ALL_MODES)
    def test_average_counts_legacy_entries_in_every_mode(self, mode):
        details = [_legacy_entry(rating=1), {"user": "erin", "owner_id": "sub-erin", "rating": 5}]
        with patch(MODE_SETTING, mode):
            assert calculate_average_rating(details) == 3.0

    def test_id_less_rater_refused_in_strict(self):
        with patch(MODE_SETTING, "strict"), pytest.raises(ValueError, match="account id"):
            _rate([], _dana(owner_id=None), 4)

    @pytest.mark.parametrize("mode", NAME_MODES)
    def test_id_less_rater_by_name_outside_strict(self, mode):
        with patch(MODE_SETTING, mode):
            details, first_new = _rate([], Rater(username="dana"), 4)
            details, second_new = _rate(details, Rater(username="dana"), 2)
        assert first_new
        assert not second_new
        assert details == [{"user": "dana", "owner_id": None, "owner_provider": None, "rating": 2}]

    @pytest.mark.parametrize("mode", ALL_MODES)
    def test_buffer_limit_kept(self, mode):
        details = [
            {"user": f"user{i}", "owner_id": f"sub-{i}", "rating": 3}
            for i in range(MAX_RATINGS_PER_RESOURCE)
        ]
        with patch(MODE_SETTING, mode):
            details, _ = _rate(details, _dana(), 5)
        assert len(details) == MAX_RATINGS_PER_RESOURCE
        assert details[0]["user"] == "user1"
        assert details[-1]["owner_id"] == DANA_ID

    def test_none_details_start_a_list(self):
        with patch(MODE_SETTING, "warn"):
            details, is_new = update_rating_details(
                None, _dana(), 3, entity_type="agent", path="/a"
            )
        assert is_new
        assert len(details) == 1


@pytest.mark.unit
class TestRater:
    """Building the rater from a user context."""

    def test_rater_from_context_reads_id_and_provider(self):
        rater = rater_from_context(_ctx())
        assert rater == Rater(username="dana", owner_id=DANA_ID, owner_provider="keycloak")

    def test_rater_from_context_without_id(self):
        rater = rater_from_context(_ctx(account_id=None))
        assert rater.owner_id is None
        assert rater.owner_provider is None

    def test_provider_never_changes_the_decision(self):
        with patch(MODE_SETTING, "strict"):
            details, _ = _rate([], _dana(), 4)
            other = Rater(username="dana", owner_id=DANA_ID, owner_provider="entra")
            details, is_new = _rate(details, other, 5)
        assert not is_new
        assert details[0]["rating"] == 5

    @pytest.mark.parametrize(
        ("mode", "expected"),
        [("legacy", True), ("warn", True), ("strict", False), ("stric", False)],
    )
    def test_rater_may_rate_without_id(self, mode, expected):
        with patch(MODE_SETTING, mode):
            assert rater_may_rate(_dana(owner_id=None)) is expected

    @pytest.mark.parametrize("mode", ALL_MODES)
    def test_rater_with_id_may_always_rate(self, mode):
        with patch(MODE_SETTING, mode):
            assert rater_may_rate(_dana())

    def test_rater_for_request_refuses_with_403(self):
        with patch(MODE_SETTING, "strict"), pytest.raises(HTTPException) as caught:
            rater_for_request(_ctx(account_id=None), PATH)
        assert caught.value.status_code == 403
        assert caught.value.detail == RATING_NEEDS_ACCOUNT_ID


def _request() -> MagicMock:
    """A request double that accepts an audit action."""
    request = MagicMock()
    request.state = MagicMock()
    return request


async def _call_server_route(ctx: dict[str, Any]) -> AsyncMock:
    service = MagicMock()
    service.get_server_info = AsyncMock(return_value={"path": PATH})
    service.update_rating = AsyncMock(return_value=4.0)
    with patch.object(server_routes, "server_service", service):
        await server_routes.rate_server(
            _request(), PATH, server_routes.RatingRequest(rating=4), ctx
        )
    return service.update_rating


async def _call_agent_route(ctx: dict[str, Any]) -> AsyncMock:
    service = MagicMock()
    service.get_agent_info = AsyncMock(return_value=MagicMock())
    service.update_rating = AsyncMock(return_value=4.0)
    with (
        patch.object(agent_routes, "agent_service", service),
        patch.object(agent_routes, "_filter_agents_by_access", return_value=[MagicMock()]),
    ):
        await agent_routes.rate_agent(_request(), PATH, agent_routes.RatingRequest(rating=4), ctx)
    return service.update_rating


async def _call_skill_route(ctx: dict[str, Any]) -> AsyncMock:
    service = MagicMock()
    service.get_skill = AsyncMock(return_value=MagicMock())
    service.update_rating = AsyncMock(return_value=4.0)
    with (
        patch.object(skill_routes, "get_skill_service", return_value=service),
        patch.object(skill_routes, "_user_can_access_skill", return_value=True),
    ):
        await skill_routes.rate_skill(
            _request(), skill_routes.RatingRequest(rating=4), ctx, skill_path="dana-skill"
        )
    return service.update_rating


async def _call_custom_entity_route(ctx: dict[str, Any]) -> AsyncMock:
    service = MagicMock()
    service.update_rating = AsyncMock(return_value=4.0)
    with (
        patch.object(custom_entity_routes, "_get_service", return_value=service),
        patch.object(custom_entity_routes, "_require_view_scope"),
    ):
        await custom_entity_routes.rate_custom_entity(
            _request(),
            custom_entity_routes.RatingRequest(rating=4),
            ctx,
            type="widget",
            uuid="0000",
        )
    return service.update_rating


async def _call_virtual_server_route(ctx: dict[str, Any]) -> AsyncMock:
    service = MagicMock()
    service.rate_virtual_server = AsyncMock(return_value={"average_rating": 4.0})
    with (
        patch.object(virtual_server_routes, "get_virtual_server_service", return_value=service),
        patch.object(virtual_server_routes, "_require_virtual_server_access"),
    ):
        await virtual_server_routes.rate_virtual_server(
            _request(),
            virtual_server_routes.RatingRequest(rating=4),
            ctx,
            vs_path="/virtual/dana",
        )
    return service.rate_virtual_server


ROUTE_CALLERS = [
    _call_server_route,
    _call_agent_route,
    _call_skill_route,
    _call_custom_entity_route,
    _call_virtual_server_route,
]


@pytest.mark.unit
class TestRateRoutes:
    """The five rate routes build the rater the same way."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("call_route", ROUTE_CALLERS)
    async def test_id_less_rater_refused_in_strict(self, call_route):
        with patch(MODE_SETTING, "strict"), pytest.raises(HTTPException) as caught:
            await call_route(_ctx(account_id=None))
        assert caught.value.status_code == 403
        assert caught.value.detail == RATING_NEEDS_ACCOUNT_ID

    @pytest.mark.asyncio
    @pytest.mark.parametrize("call_route", ROUTE_CALLERS)
    @pytest.mark.parametrize("mode", NAME_MODES)
    async def test_id_less_rater_allowed_outside_strict(self, call_route, mode):
        with patch(MODE_SETTING, mode):
            rate = await call_route(_ctx(account_id=None))
        rate.assert_awaited_once()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("call_route", ROUTE_CALLERS)
    async def test_route_passes_the_rater_with_its_id(self, call_route):
        with patch(MODE_SETTING, "strict"):
            rate = await call_route(_ctx())
        call = rate.await_args
        rater = call.kwargs.get("rater") or call.args[1]
        assert rater == Rater(username="dana", owner_id=DANA_ID, owner_provider="keycloak")


@pytest.mark.unit
class TestServiceRatings:
    """The services pass the rater through and store the id keys."""

    @pytest.mark.asyncio
    async def test_server_service_stores_owner_fields(self):
        service = ServerService.__new__(ServerService)
        service._repo = MagicMock()
        service._repo.get = AsyncMock(return_value={"path": PATH, "rating_details": None})
        service._repo.update = AsyncMock(return_value=True)
        with patch(MODE_SETTING, "warn"):
            average = await service.update_rating(PATH, _dana(), 4)
        saved = service._repo.update.await_args.args[1]
        assert average == 4.0
        assert saved["rating_details"][0]["owner_id"] == DANA_ID

    @pytest.mark.asyncio
    async def test_agent_service_finds_entry_by_id(self):
        service = AgentService.__new__(AgentService)
        card = MagicMock()
        card.model_dump.return_value = {
            "path": "/a",
            "rating_details": [{"user": "dana", "owner_id": DANA_ID, "rating": 1}],
        }
        service._repo = MagicMock()
        service._repo.get = AsyncMock(return_value=card)
        service._repo.update = AsyncMock(return_value=True)
        with patch(MODE_SETTING, "strict"):
            average = await service.update_rating("/a", _dana(username="dana.smith"), 5)
        saved = service._repo.update.await_args.args[1]
        assert average == 5.0
        assert len(saved["rating_details"]) == 1

    @pytest.mark.asyncio
    async def test_skill_service_keeps_legacy_entry_in_strict(self):
        service = SkillService()
        skill = MagicMock()
        skill.model_dump.return_value = {"path": "/skills/s", "rating_details": [_legacy_entry()]}
        repo = MagicMock()
        repo.get = AsyncMock(return_value=skill)
        repo.update = AsyncMock(return_value=skill)
        service._repo = repo
        with patch(MODE_SETTING, "strict"):
            average = await service.update_rating("/skills/s", _dana(), 4)
        saved = repo.update.await_args.args[1]
        assert average == 3.0
        assert saved["rating_details"][0] == {"user": "dana", "rating": 2}

    @pytest.mark.asyncio
    async def test_custom_entity_service_stores_owner_fields(self):
        service = CustomEntityService.__new__(CustomEntityService)
        record = MagicMock()
        record.rating_details = []
        entities = MagicMock()
        entities.get = AsyncMock(return_value=record)
        entities.update = AsyncMock(return_value=record)
        with (
            patch.object(CustomEntityService, "_get_entities", return_value=entities),
            patch("registry.services.custom_entity_service._user_can_view", return_value=True),
            patch(MODE_SETTING, "warn"),
        ):
            average = await service.update_rating("/widget/1", _dana(), 4, _ctx())
        saved = entities.update.await_args.args[1]
        assert average == 4.0
        assert saved["rating_details"][0]["owner_id"] == DANA_ID
