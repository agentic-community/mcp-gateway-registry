"""Registration scans own the first route decision for a particular backend."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException

from registry.api import server_routes as routes
from registry.core.config import settings
from registry.core.nginx_service import _virtual_backend_is_routable
from registry.schemas.security import SecurityScanConfig, SecurityScanResult
from registry.services.server_scan_hold import route_scan_pending
from registry.services.server_service import ServerService

pytestmark = [pytest.mark.unit, pytest.mark.servers]
PATH = "/sample"
URL = "https://example.com/mcp"


def _result(safe=True, failed=False, raw=None):
    return SecurityScanResult(
        server_path=PATH,
        server_url=URL,
        scan_timestamp="2026-01-01T00:00:00Z",
        is_safe=safe,
        scan_failed=failed,
        raw_output=raw or {},
    )


def _pending():
    return {
        "path": PATH,
        "proxy_pass_url": URL,
        "is_enabled": True,
        "pending_route_scan_id": "first",
        "updated_at": "revision-1",
        "tags": ["kept"],
    }


@pytest.fixture
def service(monkeypatch):
    for name in (
        "security_scan_enabled",
        "security_scan_on_registration",
        "security_scan_hold_route_enabled",
    ):
        monkeypatch.setattr(settings, name, True)
    svc = ServerService.__new__(ServerService)
    svc._repo = AsyncMock()
    svc._repo.get.return_value = _pending()
    svc._repo.update.return_value = True
    svc._repo.get_state.return_value = True
    svc._search_repo = AsyncMock()
    with (
        patch.object(routes, "server_service", svc),
        patch("registry.services.server_service.validate_proxy_pass_url"),
        patch("registry.core.nginx_service.nginx_reload_scheduler") as scheduler,
    ):
        svc.scheduler = scheduler
        yield svc


@pytest.fixture
def scanner():
    mock = AsyncMock()
    mock.get_scan_config = MagicMock(return_value=SecurityScanConfig())
    mock.get_scan_result.return_value = None
    mock.scan_server.return_value = _result()
    with (
        patch.object(routes, "security_scanner_service", mock),
        patch.object(routes, "_build_scan_auth_headers", AsyncMock(return_value=None)),
        patch.object(routes, "fire_scan_complete_event"),
    ):
        yield mock


@pytest.mark.parametrize(
    ("local_scan", "deployment", "held"),
    [(True, "remote", True), (True, "local", False), (False, "remote", False)],
)
async def test_create_writes_hold_with_target_only_for_local_scans(
    service, local_scan, deployment, held
):
    service._repo.get.return_value = None

    async def create(doc):
        doc["updated_at"] = "initial"
        doc.setdefault("is_enabled", False)
        return True

    service._repo.create.side_effect = create
    data = {"path": PATH, "deployment": deployment, "proxy_pass_url": URL}
    await service.register_server(data, scan_on_registration=local_scan)
    assert data["updated_at"] == "initial"
    assert data["is_enabled"] is False
    doc = service._repo.create.await_args.args[0]
    assert bool(doc.get("pending_route_scan_id")) is held
    assert "pending_route_scan_id" not in data
    assert route_scan_pending(data) is held


@pytest.mark.parametrize("fields", [None, ["proxy_pass_url"]], ids=["put", "patch"])
async def test_repoint_replaces_hold_in_same_write(service, fields):
    updated = {**_pending(), "proxy_pass_url": "https://new.example.com/mcp"}
    await service.update_server(PATH, updated, updated_fields=fields, scan_on_registration=True)
    call = service._repo.update.await_args
    assert call.args[1]["proxy_pass_url"] == updated["proxy_pass_url"]
    assert call.args[1]["pending_route_scan_id"] != "first"
    assert call.kwargs["expected_updated_at"] == "revision-1"
    assert updated["security_scan_pending"] is True
    assert "pending_route_scan_id" not in updated
    if fields:
        assert "pending_route_scan_id" in call.kwargs["updated_fields"]


async def test_full_edit_does_not_restore_a_stale_hold_or_write_public_flag(service):
    await service.update_server(
        PATH,
        {
            **_pending(),
            "pending_route_scan_id": "old",
            "security_scan_pending": False,
            "owner_id": "stale-owner",
            "owner_provider": "github",
        },
        scan_on_registration=True,
    )
    change = service._repo.update.await_args.args[1]
    assert "pending_route_scan_id" not in change
    assert "security_scan_pending" not in change
    assert "owner_id" not in change
    assert "owner_provider" not in change


@pytest.mark.parametrize(
    "name",
    ["security_scan_enabled", "security_scan_on_registration", "security_scan_hold_route_enabled"],
)
async def test_opt_out_ignores_interrupted_holds_and_never_adds_one(service, monkeypatch, name):
    monkeypatch.setattr(settings, name, False)
    assert not route_scan_pending(_pending())
    service._repo.get.return_value = None
    await service.register_server({"path": PATH, "proxy_pass_url": URL}, scan_on_registration=True)
    assert not route_scan_pending(service._repo.create.await_args.args[0])
    await routes.resume_pending_server_scans()
    service._repo.list_all.assert_not_awaited()


async def test_public_projection_and_virtual_route(service):
    public = await service.get_server_info(PATH)
    assert public["security_scan_pending"] is True
    assert "pending_route_scan_id" not in public
    legacy = {"is_enabled": True}
    with patch("registry.core.nginx_service._server_health_status", return_value="healthy"):
        assert _virtual_backend_is_routable(legacy, PATH)
        assert not _virtual_backend_is_routable(public, PATH)
        assert not _virtual_backend_is_routable(_pending(), PATH)


@pytest.mark.parametrize(
    ("safe", "failed", "block_failure", "disabled"),
    [
        (True, False, True, False),
        (False, False, True, True),
        (False, True, True, True),
        (False, True, False, False),
    ],
)
async def test_registration_scan_applies_policy_before_releasing(
    service, scanner, safe, failed, block_failure, disabled
):
    scanner.get_scan_config.return_value.block_on_scan_failure = block_failure
    scanner.scan_server.return_value = _result(safe, failed)
    await routes._perform_security_scan_on_registration(PATH, URL, {})
    call = service._repo.update.await_args
    assert call.kwargs["expected_updated_at"] == "revision-1"
    assert call.args[1]["pending_route_scan_id"] is None
    assert (call.args[1].get("is_enabled") is False) is disabled
    if not safe:
        assert call.args[1]["tags"] == ["kept", "security-pending"]
    assert scanner.scan_server.await_args.kwargs["persist"] is False
    scanner.save_scan_result.assert_awaited_once_with(scanner.scan_server.return_value)
    service.scheduler.mark_dirty.assert_called_once()


async def test_per_tool_block_is_atomic_and_preserves_admin_choice(service, scanner):
    admin = {"blocked": False, "source": "admin"}
    service._repo.get.return_value["tool_overrides"] = {"reviewed": admin}
    scanner.get_scan_config.return_value.allow_unsafe_servers = True
    raw = {
        "tool_results": [
            {"tool_name": t, "findings": {"review": {"severity": "high"}}}
            for t in ["reviewed", "flagged"]
        ]
    }
    scanner.scan_server.return_value = _result(False, raw=raw)
    await routes._perform_security_scan_on_registration(PATH, URL, {})
    change = service._repo.update.await_args.args[1]
    assert change["pending_route_scan_id"] is None
    assert "is_enabled" not in change
    assert change["tool_overrides"]["reviewed"] == admin
    assert change["tool_overrides"]["flagged"]["blocked"]


@pytest.mark.parametrize(
    "change",
    [
        {"proxy_pass_url": "https://new.example.com/mcp"},
        {"pending_route_scan_id": "replaced"},
        {"pending_route_scan_id": None},
    ],
)
async def test_discard_late_result_after_repoint_recreate_or_manual_scan(service, scanner, change):
    service._repo.get.side_effect = [_pending(), {**_pending(), **change}]
    scanner.scan_server.return_value = _result(False)
    await routes._perform_security_scan_on_registration(PATH, URL, {})
    service._repo.update.assert_not_awaited()
    scanner.save_scan_result.assert_not_awaited()
    service.scheduler.mark_dirty.assert_not_called()


async def test_concurrent_edit_retries_against_fresh_revision(service):
    newer = {**_pending(), "updated_at": "revision-2", "tags": ["edited"]}
    service._repo.get.side_effect = [_pending(), newer, newer]
    service._repo.update.side_effect = [False, True]
    disabled = await service.finish_route_scan(
        PATH, _pending(), _result(False), SecurityScanConfig()
    )
    assert disabled
    call = service._repo.update.await_args
    assert call.kwargs["expected_updated_at"] == "revision-2"
    assert call.args[1]["tags"] == ["edited", "security-pending"]


async def test_failure_before_scanner_returns_obeys_failure_policy(service, scanner):
    scanner.scan_server.side_effect = RuntimeError("service unavailable")
    await routes._perform_security_scan_on_registration(PATH, URL, {})
    assert service._repo.update.await_args.args[1]["is_enabled"] is False
    assert scanner.save_scan_result.await_args.args[0].scan_failed


async def test_admin_rescan_of_held_server_enforces_initial_verdict(service, scanner):
    scanner.scan_server.return_value = _result(False)
    result = await routes.rescan_server(PATH, user_context={"username": "test", "is_admin": True})
    assert result["auto_disabled"] is True
    assert service._repo.update.await_args.args[1]["pending_route_scan_id"] is None
    scanner.save_scan_result.assert_awaited_once()


async def test_stale_admin_rescan_returns_conflict(service, scanner):
    service._repo.get.side_effect = [_pending(), None]
    with pytest.raises(HTTPException) as exc:
        await routes.rescan_server(PATH, user_context={"username": "test", "is_admin": True})
    assert exc.value.status_code == 409
    scanner.save_scan_result.assert_not_awaited()


async def test_restart_only_resumes_interrupted_scans(service):
    service._repo.list_all.return_value = {PATH: _pending(), "/old": {"proxy_pass_url": URL}}
    tasks = []
    with patch.object(routes.asyncio, "create_task", side_effect=tasks.append):
        with patch.object(routes, "_perform_security_scan_on_registration", AsyncMock()) as scan:
            await routes.resume_pending_server_scans()
            for task in tasks:
                await task
    scan.assert_awaited_once()
    assert scan.await_args.args[:2] == (PATH, URL)
    service._repo.update.assert_not_awaited()


async def test_queued_task_skips_server_already_released_by_admin(service, scanner):
    service._repo.get.return_value["pending_route_scan_id"] = None
    await routes._perform_security_scan_on_registration(PATH, URL, {"security_scan_pending": True})
    scanner.scan_server.assert_not_awaited()


async def test_queued_task_does_not_scan_the_replacement_url(service, scanner):
    service._repo.get.return_value["proxy_pass_url"] = "https://new.example.com/mcp"
    await routes._perform_security_scan_on_registration(PATH, URL, {})
    scanner.scan_server.assert_not_awaited()


async def test_first_safe_scan_keeps_manually_added_pending_tag(service, scanner):
    service._repo.get.return_value["tags"] = ["security-pending"]
    await routes._perform_security_scan_on_registration(PATH, URL, {})
    assert "tags" not in service._repo.update.await_args.args[1]


async def test_admin_scan_error_uses_failure_policy(service, scanner):
    scanner.scan_server.side_effect = RuntimeError("unavailable")
    scanner.get_scan_config.return_value.block_on_scan_failure = False
    result = await routes.rescan_server(PATH, user_context={"username": "test", "is_admin": True})
    assert result["scan_failed"] and not result["auto_disabled"]
    assert service._repo.update.await_args.args[1]["pending_route_scan_id"] is None
    scanner.save_scan_result.assert_awaited_once()
