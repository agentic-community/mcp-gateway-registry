"""The admin ownership report, bulk backfill, per-record set and change owner."""

from datetime import UTC, datetime
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import ValidationError

from registry.repositories.documentdb._owner_writes import set_owner_fields_if_unchanged
from registry.schemas.ownership_models import (
    BulkApplyRequest,
    BulkOwnerRequest,
    ChangeOwnerRequest,
    SetOwnerIdRequest,
)
from registry.services import ownership_service
from registry.services.ownership_service import (
    BULK_WARNING,
    MAX_BULK_RECORDS,
    USER_CHECK_MAX_USERS,
    OwnershipError,
    apply_bulk_owner,
    assets_owned_by_name,
    build_ownership_report,
    change_record_owner,
    preview_bulk_owner,
    set_record_owner_id,
)
from tests.unit.services.fake_owner_collections import FakeDatabase

ALICE_ID: str = "kc-sub-alice-original"
BOB_ID: str = "kc-sub-bob"
MODE_SETTING: str = "registry.auth.ownership.settings.ownership_id_match_mode"
CUTOFF: datetime = datetime(2026, 11, 30, tzinfo=UTC)


def _seed(
    db: FakeDatabase,
) -> None:
    """Records of every kind, most of them named alice."""
    db.base("mcp_servers").docs.extend(
        [
            {
                "_id": "/alice-tools",
                "server_name": "Alice Tools",
                "registered_by": "alice",
                "registered_at": "2026-03-04T08:00:00",
                "is_enabled": True,
                "rating_details": [{"user": "carol", "rating": 4}],
            },
            {"_id": "/alice-tools:v2", "registered_by": "alice"},
            {"_id": "/alice-new", "registered_by": "alice", "registered_at": "2026-12-20T09:00:00"},
            {"_id": "/alice-owned", "registered_by": "alice", "owner_id": ALICE_ID},
            {"_id": "/alice-peer", "registered_by": "alice", "sync_metadata": {"peer": "p1"}},
            {"_id": "/alicex", "registered_by": "alicex", "registered_at": "2026-01-01T00:00:00"},
            {"_id": "/catalog", "registered_by": "alice", "source": "anthropic"},
            {"_id": "/nobody", "server_name": "Nobody"},
            {
                "_id": "/dana@example.com-tools",
                "registered_by": "dana@example.com",
                "registered_at": "2026-02-01T00:00:00",
            },
        ]
    )
    db.base("agent_skills").docs.append(
        {
            "_id": "/skills/alice-pdf",
            "name": "alice-pdf",
            "owner": "alice",
            "created_at": datetime(2026, 6, 10, 12, 30),
        },
    )
    db.base("mcp_agents").docs.append(
        {"_id": "/alice-bot", "name": "alice-bot", "registered_by": "alice"},
    )
    db.base("mcp_agent_batch_jobs").docs.append(
        {
            "_id": "job1",
            "job_id": "job1",
            "submitted_by": "alice",
            "submitted_at": datetime(2026, 5, 1),
        },
    )


class _FakeRepository:
    """A repository whose set_owner_fields writes the fake collection."""

    def __init__(
        self,
        collection: Any,
    ) -> None:
        self.collection = collection
        self.calls: list[str] = []

    async def set_owner_fields(
        self,
        path: str,
        expected: dict[str, Any],
        fields: dict[str, Any],
    ) -> bool:
        self.calls.append(path)
        return await set_owner_fields_if_unchanged(self.collection, "fake", path, expected, fields)


@pytest.fixture
def fake_db():
    """A seeded fake database wired into the ownership service."""
    db = FakeDatabase()
    _seed(db)
    repositories: dict[str, _FakeRepository] = {}
    for entity_type, adapter in ownership_service._ADAPTERS.items():
        repositories[entity_type] = _FakeRepository(db.base(adapter.base_collection))
    search = MagicMock()
    search.set_owner_fields = AsyncMock(return_value=True)
    with (
        patch.object(ownership_service, "get_documentdb_client", AsyncMock(return_value=db)),
        patch.object(ownership_service, "_repository_for", side_effect=repositories.get),
        patch.object(ownership_service, "get_search_repository", return_value=search),
        patch.object(ownership_service.settings, "auth_provider", "keycloak"),
        patch(MODE_SETTING, "warn"),
    ):
        db.repositories = repositories
        db.search = search
        yield db


def _bulk(
    **overrides: Any,
) -> BulkOwnerRequest:
    values = {"owner_name": "alice", "owner_id": ALICE_ID, "owner_provider": "keycloak"}
    values.update(overrides)
    return BulkOwnerRequest(**values)


def _server(
    db: FakeDatabase,
    path: str,
) -> dict[str, Any]:
    return next(doc for doc in db.base("mcp_servers").docs if doc["_id"] == path)


@pytest.mark.unit
class TestRequestValidation:
    """Bodies the API refuses with 422."""

    @pytest.mark.parametrize("owner_id", ["", "   ", "name:github:alice", " sub-1"])
    def test_bad_owner_id(self, owner_id):
        with pytest.raises(ValidationError):
            _bulk(owner_id=owner_id)

    def test_cutoff_without_timezone(self):
        with pytest.raises(ValidationError):
            _bulk(registered_before=datetime(2026, 11, 30))

    def test_unknown_entity_type(self):
        with pytest.raises(ValidationError):
            _bulk(entity_types=["toolbox"])

    def test_blank_name_and_reason(self):
        with pytest.raises(ValidationError):
            _bulk(owner_name="  ")
        with pytest.raises(ValidationError):
            SetOwnerIdRequest(owner_id=ALICE_ID, reason=" ")
        with pytest.raises(ValidationError):
            SetOwnerIdRequest(owner_id=ALICE_ID)


@pytest.mark.unit
@pytest.mark.asyncio
class TestBulkPreview:
    """Preview lists exactly what apply would write, and writes nothing."""

    async def test_preview_lists_only_exact_legacy_matches(self, fake_db):
        preview = await preview_bulk_owner(_bulk())
        paths = {(r.entity_type, r.path) for r in preview.records}
        assert paths == {
            ("server", "/alice-tools"),
            ("server", "/alice-new"),
            ("skill", "/skills/alice-pdf"),
            ("agent", "/alice-bot"),
        }
        assert preview.warning == BULK_WARNING

    async def test_preview_cutoff_and_missing_timestamp(self, fake_db):
        preview = await preview_bulk_owner(_bulk(registered_before=CUTOFF))
        assert {r.path for r in preview.records} == {"/alice-tools", "/skills/alice-pdf"}
        assert [r.path for r in preview.excluded_newer] == ["/alice-new"]
        assert [r.path for r in preview.excluded_no_timestamp] == ["/alice-bot"]

    async def test_preview_entity_type_filter(self, fake_db):
        preview = await preview_bulk_owner(_bulk(entity_types=["skill", "skill"]))
        assert [r.path for r in preview.records] == ["/skills/alice-pdf"]

    async def test_preview_writes_nothing(self, fake_db):
        await preview_bulk_owner(_bulk())
        for collection in fake_db.collections.values():
            assert collection.writes == []

    async def test_digest_stable_and_utc_normalized(self, fake_db):
        first = await preview_bulk_owner(_bulk(registered_before=CUTOFF))
        same = await preview_bulk_owner(
            _bulk(registered_before=datetime.fromisoformat("2026-11-30T01:00:00+01:00"))
        )
        other = await preview_bulk_owner(_bulk(registered_before=CUTOFF, owner_id=BOB_ID))
        assert first.digest == same.digest
        assert first.digest != other.digest
        assert first.digest.startswith("sha256:")

    async def test_preview_refuses_too_many(self, fake_db):
        collection = fake_db.base("virtual_servers")
        for index in range(MAX_BULK_RECORDS + 1):
            collection.docs.append({"_id": f"/virtual/v{index}", "created_by": "alice"})
        with pytest.raises(OwnershipError) as caught:
            await preview_bulk_owner(_bulk())
        assert caught.value.status_code == 400


@pytest.mark.unit
@pytest.mark.asyncio
class TestBulkApply:
    """Apply checks the digest and writes each record compare-and-set."""

    async def _apply(
        self,
        request: BulkOwnerRequest,
        digest: str,
    ):
        body = BulkApplyRequest(**request.model_dump(), digest=digest, reason="backfill")
        return await apply_bulk_owner(body, admin_username="admin")

    async def test_apply_writes_previewed_records(self, fake_db):
        request = _bulk(registered_before=CUTOFF)
        preview = await preview_bulk_owner(request)
        result = await self._apply(request, preview.digest)
        assert result.applied == 2
        assert _server(fake_db, "/alice-tools")["owner_id"] == ALICE_ID
        assert _server(fake_db, "/alice-tools")["owner_provider"] == "keycloak"
        assert _server(fake_db, "/alice-tools")["registered_by"] == "alice"
        assert "owner_id" not in _server(fake_db, "/alice-new")

    async def test_apply_refuses_changed_set(self, fake_db):
        request = _bulk()
        preview = await preview_bulk_owner(request)
        fake_db.base("virtual_servers").docs.append({"_id": "/virtual/late", "created_by": "alice"})
        with pytest.raises(OwnershipError) as caught:
            await self._apply(request, preview.digest)
        assert caught.value.status_code == 409
        for repository in fake_db.repositories.values():
            assert repository.calls == []

    async def test_apply_compare_and_set_skips_changed_record(self, fake_db):
        request = _bulk(entity_types=["server"])
        preview = await preview_bulk_owner(request)
        server_repo = fake_db.repositories["server"]
        original = server_repo.set_owner_fields

        async def _assigned_meanwhile(path, expected, fields):
            if path == "/alice-new":
                _server(fake_db, path)["owner_id"] = BOB_ID
            return await original(path, expected, fields)

        server_repo.set_owner_fields = _assigned_meanwhile
        result = await self._apply(request, preview.digest)
        outcomes = {item.path: item.result for item in result.results}
        assert outcomes == {"/alice-tools": "applied", "/alice-new": "skipped_changed"}
        assert _server(fake_db, "/alice-new")["owner_id"] == BOB_ID

    async def test_apply_updates_search_documents(self, fake_db):
        request = _bulk(entity_types=["skill", "agent"])
        preview = await preview_bulk_owner(request)
        await self._apply(request, preview.digest)
        calls = {
            call.args[0]: call.args[1] for call in fake_db.search.set_owner_fields.await_args_list
        }
        assert calls["/skills/alice-pdf"] == {"owner_id": ALICE_ID, "owner_provider": "keycloak"}
        assert calls["/alice-bot"] == {
            "metadata.owner_id": ALICE_ID,
            "metadata.owner_provider": "keycloak",
        }

    async def test_apply_leaves_ratings_alone(self, fake_db):
        request = _bulk(entity_types=["server"])
        preview = await preview_bulk_owner(request)
        await self._apply(request, preview.digest)
        assert _server(fake_db, "/alice-tools")["rating_details"] == [
            {"user": "carol", "rating": 4}
        ]

    async def test_apply_copies_owner_to_openapi_record(self, fake_db):
        fake_db.base("mcp_servers").docs.append(
            {
                "_id": "/alice-api",
                "registered_by": "alice",
                "metadata": {"openapi_server": {"slug": "alice-api"}},
            }
        )
        request = _bulk(entity_types=["server"])
        preview = await preview_bulk_owner(request)
        with patch(
            "registry.services.openapi_server_service.set_owner_fields",
            AsyncMock(),
        ) as sync:
            await self._apply(request, preview.digest)
        sync.assert_awaited_once_with("alice-api", ALICE_ID, "keycloak", None)


@pytest.mark.unit
@pytest.mark.asyncio
class TestPerRecord:
    """Setting the owner id of one record, and changing an owner."""

    async def test_set_id_keeps_the_name(self, fake_db):
        body = SetOwnerIdRequest(owner_id=ALICE_ID, owner_provider="keycloak", reason="checked")
        result = await set_record_owner_id("server", "alice-tools", body, "admin")
        assert result.path == "/alice-tools"
        assert result.previous_owner_id is None
        assert _server(fake_db, "/alice-tools")["owner_id"] == ALICE_ID
        assert _server(fake_db, "/alice-tools")["registered_by"] == "alice"

    async def test_set_id_refuses_record_with_id(self, fake_db):
        body = SetOwnerIdRequest(owner_id=BOB_ID, reason="checked")
        with pytest.raises(OwnershipError) as caught:
            await set_record_owner_id("server", "/alice-owned", body, "admin")
        assert caught.value.status_code == 409

    @pytest.mark.parametrize("path", ["/alice-peer", "/catalog"])
    async def test_external_records_refused(self, fake_db, path):
        set_body = SetOwnerIdRequest(owner_id=BOB_ID, reason="checked")
        change_body = ChangeOwnerRequest(owner_id=BOB_ID, owner_name="bob", reason="move")
        for call, body in ((set_record_owner_id, set_body), (change_record_owner, change_body)):
            with pytest.raises(OwnershipError) as caught:
                await call("server", path, body, "admin")
            assert caught.value.status_code == 409

    async def test_unknown_record_and_version_document(self, fake_db):
        body = SetOwnerIdRequest(owner_id=BOB_ID, reason="checked")
        for path in ("/missing", "/alice-tools:v2"):
            with pytest.raises(OwnershipError) as caught:
                await set_record_owner_id("server", path, body, "admin")
            assert caught.value.status_code == 404

    async def test_batch_jobs_cannot_be_set(self, fake_db):
        body = SetOwnerIdRequest(owner_id=BOB_ID, reason="checked")
        with pytest.raises(OwnershipError) as caught:
            await set_record_owner_id("agent_batch_job", "job1", body, "admin")
        assert caught.value.status_code == 422

    async def test_change_owner_writes_all_three(self, fake_db):
        body = ChangeOwnerRequest(
            owner_id=BOB_ID, owner_provider="keycloak", owner_name="bob", reason="transfer"
        )
        result = await change_record_owner("server", "/alice-owned", body, "admin")
        doc = _server(fake_db, "/alice-owned")
        assert (doc["owner_id"], doc["registered_by"]) == (BOB_ID, "bob")
        assert result.previous_owner_id == ALICE_ID
        assert result.previous_owner_name == "alice"

    async def test_change_owner_of_skill_by_bare_name(self, fake_db):
        body = ChangeOwnerRequest(owner_id=BOB_ID, owner_name="bob", reason="transfer")
        result = await change_record_owner("skill", "alice-pdf", body, "admin")
        assert result.path == "/skills/alice-pdf"
        call = fake_db.search.set_owner_fields.await_args
        assert call.args[1]["owner"] == "bob"

    async def test_change_owner_refuses_concurrent_change(self, fake_db):
        server_repo = fake_db.repositories["server"]
        server_repo.set_owner_fields = AsyncMock(return_value=False)
        body = ChangeOwnerRequest(owner_id=BOB_ID, owner_name="bob", reason="transfer")
        with pytest.raises(OwnershipError) as caught:
            await change_record_owner("server", "/alice-owned", body, "admin")
        assert caught.value.status_code == 409


@pytest.mark.unit
@pytest.mark.asyncio
class TestReport:
    """The report's ranking, notes and optional user check."""

    async def test_report_sort_and_ranks(self, fake_db):
        report = await build_ownership_report(state="legacy")
        ranks = [(row.path, row.risk_rank) for row in report.items]
        assert ranks[-1] == ("/dana@example.com-tools", 4)
        assert all(rank == 2 for _, rank in ranks[:-1])
        assert report.items[0].owner_name == "alice"
        assert all(row.user_check == "not_checked" for row in report.items)

    async def test_report_lists_every_type_and_state(self, fake_db):
        report = await build_ownership_report(limit=500)
        by_path = {row.path: row for row in report.items}
        assert by_path["/alice-peer"].state == "federated"
        assert by_path["/catalog"].state == "federated"
        assert by_path["/nobody"].state == "unowned"
        assert by_path["/alice-owned"].state == "verified"
        assert by_path["job1"].entity_type == "agent_batch_job"
        assert "/alice-tools:v2" not in by_path
        assert report.total == len(report.items)

    async def test_report_paging(self, fake_db):
        report = await build_ownership_report(limit=2, offset=1)
        assert len(report.items) == 2
        assert report.offset == 1

    async def test_cognito_email_rank(self, fake_db):
        with patch.object(ownership_service.settings, "auth_provider", "cognito"):
            report = await build_ownership_report(entity_type="server", state="legacy")
        email_row = next(r for r in report.items if r.owner_name == "dana@example.com")
        assert email_row.risk_rank == 3

    @pytest.mark.parametrize(
        ("mode", "fragment"),
        [
            ("legacy", "matched by owner name. In strict mode"),
            ("warn", "each match is logged. In strict mode"),
            ("strict", "only admins can change them, and only admins and read-only admins"),
        ],
    )
    async def test_report_mode_note_per_mode(self, fake_db, mode, fragment):
        with patch(MODE_SETTING, mode):
            report = await build_ownership_report()
        assert report.id_match_mode == mode
        assert fragment in report.mode_note
        assert ("1.43.0" in report.mode_note) is (mode != "strict")
        assert report.records_without_owner_id == 7

    async def test_report_user_check_present_and_missing(self, fake_db):
        iam = MagicMock()
        iam.list_users = AsyncMock(return_value=[{"username": "alice"}, {"email": "x@y.z"}])
        with patch.object(ownership_service, "get_iam_manager", return_value=iam):
            report = await build_ownership_report(state="legacy", check_users=True)
        checks = {row.path: (row.user_check, row.risk_rank) for row in report.items}
        assert checks["/alice-tools"] == ("present", 2)
        assert checks["/alicex"] == ("missing", 1)
        assert report.items[0].path in {"/alicex", "/dana@example.com-tools"}
        iam.list_users.assert_awaited_once_with(
            max_results=USER_CHECK_MAX_USERS, include_groups=False
        )

    @pytest.mark.parametrize(
        "listing",
        [
            AsyncMock(side_effect=RuntimeError("down")),
            AsyncMock(side_effect=NotImplementedError("no listing")),
            AsyncMock(return_value=[{"username": f"u{i}"} for i in range(USER_CHECK_MAX_USERS)]),
        ],
    )
    async def test_report_user_check_unavailable(self, fake_db, listing):
        iam = MagicMock()
        iam.list_users = listing
        with patch.object(ownership_service, "get_iam_manager", return_value=iam):
            report = await build_ownership_report(state="legacy", check_users=True)
        assert {row.user_check for row in report.items} == {"unavailable"}
        assert any("unavailable" in note for note in report.notes)

    async def test_report_user_check_unsupported_provider(self, fake_db):
        iam = MagicMock()
        with (
            patch.object(ownership_service.settings, "auth_provider", "github"),
            patch.object(ownership_service, "get_iam_manager", return_value=iam),
        ):
            report = await build_ownership_report(check_users=True)
        assert not report.user_check_provider_supported
        iam.list_users.assert_not_called()

    async def test_report_user_check_writes_nothing(self, fake_db):
        iam = MagicMock()
        iam.list_users = AsyncMock(return_value=[])
        with patch.object(ownership_service, "get_iam_manager", return_value=iam):
            await build_ownership_report(check_users=True)
        for collection in fake_db.collections.values():
            assert collection.writes == []

    async def test_report_unknown_entity_type(self, fake_db):
        with pytest.raises(OwnershipError) as caught:
            await build_ownership_report(entity_type="toolbox")
        assert caught.value.status_code == 422


@pytest.mark.unit
@pytest.mark.asyncio
class TestOwnedAssets:
    """The records listed when a user is deleted."""

    @pytest.mark.parametrize("mode", ["legacy", "warn"])
    async def test_lists_id_and_legacy_records_outside_strict(self, fake_db, mode):
        with patch(MODE_SETTING, mode):
            owned = await assets_owned_by_name("alice")
        paths = {(asset.entity_type, asset.path, asset.state) for asset in owned}
        assert ("server", "/alice-owned", "verified") in paths
        assert ("server", "/alice-tools", "legacy") in paths
        assert ("skill", "/skills/alice-pdf", "legacy") in paths
        assert not any(
            path in {"/alice-peer", "/catalog", "/alice-tools:v2"} for _, path, _ in paths
        )

    async def test_lists_only_id_records_in_strict(self, fake_db):
        with patch(MODE_SETTING, "strict"):
            owned = await assets_owned_by_name("alice")
        assert [(asset.path, asset.owner_id) for asset in owned] == [("/alice-owned", ALICE_ID)]

    async def test_lists_nothing_for_unknown_name(self, fake_db):
        assert await assets_owned_by_name("zed") == []
