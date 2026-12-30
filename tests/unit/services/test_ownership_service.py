"""Counting records without an owner id, and the startup messages about them."""

import asyncio
import logging
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from registry.core.config import settings
from registry.observability.meters import registry_records_without_owner_id
from registry.services import ownership_service
from registry.services.ownership_service import (
    ENTITY_COLLECTIONS,
    _without_owner_id_filter,
    count_records_without_owner_id,
    log_records_without_owner_id,
    start_owner_count_refresher,
    stop_owner_count_refresher,
)

LOGGER_NAME: str = "registry.services.ownership_service"
CLIENT_PATH: str = "registry.services.ownership_service.get_documentdb_client"
COUNT_PATH: str = "registry.services.ownership_service.count_records_without_owner_id"


def _fake_db(
    counts: dict[str, int],
) -> tuple[MagicMock, dict[str, AsyncMock]]:
    """Build a database double whose collections return the given counts.

    Args:
        counts: Entity type to the count its collection returns.

    Returns:
        The database double and each collection's ``count_documents`` mock,
        keyed by full collection name.
    """
    count_mocks: dict[str, AsyncMock] = {}
    for entity_type, base_name in ENTITY_COLLECTIONS.items():
        full_name = f"{base_name}_{settings.documentdb_namespace}"
        count_mocks[full_name] = AsyncMock(return_value=counts.get(entity_type, 0))

    def _collection(name: str) -> MagicMock:
        collection = MagicMock()
        collection.count_documents = count_mocks[name]
        return collection

    db = MagicMock()
    db.__getitem__.side_effect = _collection
    return db, count_mocks


def _observed_gauge() -> dict[str, Any]:
    """Read the gauge the way an export cycle would."""
    observed = {}
    for observation in registry_records_without_owner_id._observe(None):
        observed[observation.attributes["entity_type"]] = observation.value
    return observed


def _messages(
    caplog: pytest.LogCaptureFixture,
    level: int,
) -> list[str]:
    """Return the module's log messages at exactly ``level``."""
    return [r.getMessage() for r in caplog.records if r.name == LOGGER_NAME and r.levelno == level]


@pytest.mark.unit
class TestWithoutOwnerIdFilter:
    """The query matches what the ownership helper treats as having no owner id."""

    def test_filter_matches_missing_empty_and_fallback_ids(self):
        """A missing, null, empty or name: fallback owner_id all count as none."""
        owner_clause = _without_owner_id_filter()["$and"][0]["$or"]
        assert {"owner_id": None} in owner_clause
        assert {"owner_id": ""} in owner_clause
        assert {"owner_id": {"$regex": "^name:"}} in owner_clause

    def test_filter_leaves_out_external_records(self):
        """Peer copies, catalog copies and ASOR agents have no local owner."""
        clauses = _without_owner_id_filter()["$and"]
        assert {"sync_metadata": {"$in": [None, {}]}} in clauses
        assert {"source": {"$nin": ["agentcore", "anthropic", "asor"]}} in clauses
        assert {"registered_by": {"$nin": ["asor-federation"]}} in clauses

    def test_filter_leaves_out_server_version_documents(self):
        """Version documents ({path}:{version}) are not records of their own."""
        clauses = _without_owner_id_filter()["$and"]
        assert {"_id": {"$not": {"$regex": ":"}}} in clauses


@pytest.mark.unit
class TestCountRecordsWithoutOwnerId:
    """One count query per asset collection."""

    @pytest.mark.asyncio
    async def test_counts_each_collection_once(self):
        """Every entity type gets one count_documents call with a time limit."""
        db, count_mocks = _fake_db({"server": 3, "skill": 1})
        with patch(CLIENT_PATH, AsyncMock(return_value=db)):
            counts = await count_records_without_owner_id()

        assert counts == {
            "server": 3,
            "agent": 0,
            "skill": 1,
            "custom_entity": 0,
            "virtual_server": 0,
        }
        for count_mock in count_mocks.values():
            count_mock.assert_awaited_once()
            query = count_mock.await_args.args[0]
            assert query == _without_owner_id_filter()
            assert count_mock.await_args.kwargs["maxTimeMS"] > 0

    @pytest.mark.asyncio
    async def test_counts_feed_the_gauge(self):
        """The gauge reports the last counts, labeled by entity type only."""
        db, _ = _fake_db({"agent": 2, "virtual_server": 5})
        with patch(CLIENT_PATH, AsyncMock(return_value=db)):
            await count_records_without_owner_id()

        observed = _observed_gauge()
        assert observed["agent"] == 2
        assert observed["virtual_server"] == 5
        for observation in registry_records_without_owner_id._observe(None):
            assert set(observation.attributes) == {"entity_type"}

    @pytest.mark.asyncio
    async def test_failure_raises_and_keeps_the_gauge(self):
        """A database error reaches the caller and leaves the gauge as it was."""
        registry_records_without_owner_id.set_counts({"server": 7})
        with patch(CLIENT_PATH, AsyncMock(side_effect=RuntimeError("db down"))):
            with pytest.raises(RuntimeError):
                await count_records_without_owner_id()
        assert _observed_gauge() == {"server": 7}


@pytest.mark.unit
class TestStartupMessages:
    """test_startup_messages_per_mode: INFO always, WARNING when records remain."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("mode", ["legacy", "warn", "strict"])
    async def test_info_line_in_every_mode(
        self,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
        mode: str,
    ):
        """With nothing to report, one INFO line and no WARNING."""
        monkeypatch.setattr(settings, "ownership_id_match_mode", mode)
        with patch(COUNT_PATH, AsyncMock(return_value={"server": 0, "skill": 0})):
            with caplog.at_level(logging.INFO, logger=LOGGER_NAME):
                await log_records_without_owner_id()

        assert _messages(caplog, logging.INFO) == [
            f"OWNERSHIP_ID_MATCH_MODE={mode}; records without owner_id: 0"
        ]
        assert _messages(caplog, logging.WARNING) == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("mode", "wording"),
        [
            ("legacy", "they are matched by owner name."),
            ("warn", "they are matched by owner name and each match is logged."),
        ],
    )
    async def test_warning_outside_strict_names_the_next_default(
        self,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
        mode: str,
        wording: str,
    ):
        """Legacy and warn say what they do and that strict becomes the default."""
        monkeypatch.setattr(settings, "ownership_id_match_mode", mode)
        counts = {"server": 3, "agent": 0, "skill": 1}
        with patch(COUNT_PATH, AsyncMock(return_value=counts)):
            with caplog.at_level(logging.INFO, logger=LOGGER_NAME):
                await log_records_without_owner_id()

        assert _messages(caplog, logging.INFO) == [
            f"OWNERSHIP_ID_MATCH_MODE={mode}; records without owner_id: 4"
        ]
        warnings = _messages(caplog, logging.WARNING)
        assert len(warnings) == 1
        assert warnings[0].startswith("4 records have no owner_id (server=3, skill=1); ")
        assert wording in warnings[0]
        assert "The default becomes strict no earlier than 1.43.0." in warnings[0]

    @pytest.mark.asyncio
    async def test_warning_in_strict_says_admin_only(
        self,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ):
        """Strict says only admins can change the records until an owner id is set."""
        monkeypatch.setattr(settings, "ownership_id_match_mode", "strict")
        with patch(COUNT_PATH, AsyncMock(return_value={"custom_entity": 2})):
            with caplog.at_level(logging.INFO, logger=LOGGER_NAME):
                await log_records_without_owner_id()

        warnings = _messages(caplog, logging.WARNING)
        assert len(warnings) == 1
        assert "custom_entity=2" in warnings[0]
        assert (
            "only admins can change them, and only admins and read-only admins see the "
            "private ones, until an admin sets an owner id." in warnings[0]
        )
        assert "1.43.0" not in warnings[0]

    @pytest.mark.asyncio
    async def test_count_failure_logs_and_continues(
        self,
        caplog: pytest.LogCaptureFixture,
    ):
        """A failed count is an ERROR plus the INFO line; nothing is raised."""
        with patch(COUNT_PATH, AsyncMock(side_effect=RuntimeError("db down"))):
            with caplog.at_level(logging.INFO, logger=LOGGER_NAME):
                await log_records_without_owner_id()

        errors = _messages(caplog, logging.ERROR)
        assert len(errors) == 1
        assert "db down" in errors[0]
        assert "unknown (count failed)" in _messages(caplog, logging.INFO)[0]
        assert _messages(caplog, logging.WARNING) == []

    @pytest.mark.asyncio
    async def test_slow_count_times_out_and_continues(
        self,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ):
        """A count that runs past the time limit is abandoned, not awaited forever."""

        async def _slow_count() -> dict[str, int]:
            await asyncio.sleep(5)
            return {}

        monkeypatch.setattr(ownership_service, "COUNT_TIMEOUT_SECONDS", 0.01)
        with patch(COUNT_PATH, _slow_count):
            with caplog.at_level(logging.INFO, logger=LOGGER_NAME):
                await log_records_without_owner_id()

        errors = _messages(caplog, logging.ERROR)
        assert len(errors) == 1
        assert "longer than" in errors[0]


@pytest.mark.unit
class TestCountRefresher:
    """The background task that keeps the gauge current."""

    @pytest.mark.asyncio
    async def test_refresher_recounts_and_stops(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """The task recounts on its interval and stops cleanly."""
        monkeypatch.setattr(ownership_service, "COUNT_REFRESH_INTERVAL_SECONDS", 0)
        count_mock = AsyncMock(return_value={"server": 1})
        with patch(COUNT_PATH, count_mock):
            await start_owner_count_refresher()
            for _ in range(20):
                if count_mock.await_count:
                    break
                await asyncio.sleep(0.01)
            await stop_owner_count_refresher()

        assert count_mock.await_count >= 1
        assert ownership_service._refresh_task is None

    @pytest.mark.asyncio
    async def test_stop_without_start_is_harmless(self):
        """Stopping a refresher that never started does nothing."""
        await stop_owner_count_refresher()
        assert ownership_service._refresh_task is None
