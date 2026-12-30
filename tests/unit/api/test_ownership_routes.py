"""The admin ownership routes: who may call them, status codes and audit records."""

from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from registry.api.ownership_routes import router
from registry.auth.csrf import verify_csrf_token_flexible
from registry.auth.dependencies import nginx_proxied_auth
from registry.schemas.ownership_models import (
    BulkApplyRecordResult,
    BulkApplyResponse,
    BulkPreviewResponse,
    OwnershipReport,
    OwnerUpdateResponse,
)
from registry.services.ownership_service import OwnershipError

SERVICE: str = "registry.api.ownership_routes.ownership_service"
ALICE_ID: str = "kc-sub-alice-original"
ADMIN: dict[str, Any] = {"username": "admin", "is_admin": True}
READ_ONLY_ADMIN: dict[str, Any] = {"username": "viewer", "is_admin": False, "view_all": True}
SET_BODY: dict[str, Any] = {"owner_id": ALICE_ID, "owner_provider": "keycloak", "reason": "checked"}
CHANGE_BODY: dict[str, Any] = {**SET_BODY, "owner_name": "alice"}
BULK_BODY: dict[str, Any] = {"owner_name": "alice", "owner_id": ALICE_ID}


def _client(
    user: dict[str, Any],
    audit: list[dict[str, Any]],
) -> TestClient:
    """A test app with the ownership router, a fixed caller and an audit recorder."""
    app = FastAPI()
    app.include_router(router, prefix="/api")
    app.dependency_overrides[nginx_proxied_auth] = lambda: user
    app.dependency_overrides[verify_csrf_token_flexible] = lambda: None

    @app.middleware("http")
    async def _record_audit(request: Request, call_next):
        response = await call_next(request)
        action = getattr(request.state, "audit_action", None)
        if action:
            audit.append(action)
        return response

    return TestClient(app)


def _report() -> OwnershipReport:
    return OwnershipReport(
        id_match_mode="warn",
        records_without_owner_id=0,
        mode_note="Every record has an owner id.",
        auth_provider="keycloak",
        user_check_provider_supported=True,
        total=0,
        limit=100,
        offset=0,
        items=[],
    )


def _update(
    previous_id: str | None = None,
) -> OwnerUpdateResponse:
    return OwnerUpdateResponse(
        entity_type="server",
        path="/alice-tools",
        owner_name="alice",
        owner_id=ALICE_ID,
        owner_provider="keycloak",
        previous_owner_name="alice",
        previous_owner_id=previous_id,
    )


@pytest.mark.unit
class TestAdminOnly:
    """Every route refuses anyone but a full admin."""

    @pytest.mark.parametrize("user", [READ_ONLY_ADMIN, {"username": "u", "is_admin": False}])
    @pytest.mark.parametrize(
        ("method", "url", "body"),
        [
            ("get", "/api/admin/ownership/report", None),
            ("post", "/api/admin/ownership/bulk/preview", BULK_BODY),
            (
                "post",
                "/api/admin/ownership/bulk/apply",
                {**BULK_BODY, "digest": "d", "reason": "r"},
            ),
            ("put", "/api/admin/ownership/server/alice-tools/owner-id", SET_BODY),
            ("put", "/api/admin/ownership/server/alice-tools", CHANGE_BODY),
        ],
    )
    def test_non_admin_gets_403(self, user, method, url, body):
        with patch(SERVICE) as service:
            client = _client(user, [])
            response = getattr(client, method)(url, json=body) if body else client.get(url)
        assert response.status_code == 403
        assert not service.method_calls


@pytest.mark.unit
class TestRoutes:
    """Status codes and the audit record of each route."""

    def test_report_passes_filters(self):
        with patch(f"{SERVICE}.build_ownership_report", AsyncMock(return_value=_report())) as build:
            response = _client(ADMIN, []).get(
                "/api/admin/ownership/report?entity_type=skill&state=legacy&check_users=true&limit=5"
            )
        assert response.status_code == 200
        build.assert_awaited_once_with(
            entity_type="skill", state="legacy", check_users=True, limit=5, offset=0
        )

    @pytest.mark.parametrize(
        "query",
        ["entity_type=toolbox", "state=odd", "limit=0", "limit=501", "offset=-1"],
    )
    def test_report_rejects_bad_query(self, query):
        response = _client(ADMIN, []).get(f"/api/admin/ownership/report?{query}")
        assert response.status_code == 422

    def test_preview_rejects_fallback_id(self):
        body = {**BULK_BODY, "owner_id": "name:github:alice"}
        response = _client(ADMIN, []).post("/api/admin/ownership/bulk/preview", json=body)
        assert response.status_code == 422

    def test_preview_rejects_naive_cutoff(self):
        body = {**BULK_BODY, "registered_before": "2026-11-30T00:00:00"}
        response = _client(ADMIN, []).post("/api/admin/ownership/bulk/preview", json=body)
        assert response.status_code == 422

    def test_preview_returns_records(self):
        preview = BulkPreviewResponse(
            owner_name="alice",
            owner_id=ALICE_ID,
            records=[],
            excluded_newer=[],
            excluded_no_timestamp=[],
            digest="sha256:x",
            warning="w",
        )
        with patch(f"{SERVICE}.preview_bulk_owner", AsyncMock(return_value=preview)):
            response = _client(ADMIN, []).post("/api/admin/ownership/bulk/preview", json=BULK_BODY)
        assert response.status_code == 200
        assert response.json()["digest"] == "sha256:x"

    def test_apply_maps_changed_set_to_409(self):
        audit: list[dict[str, Any]] = []
        error = OwnershipError(409, "The set of records changed since the preview. Preview again.")
        with patch(f"{SERVICE}.apply_bulk_owner", AsyncMock(side_effect=error)):
            response = _client(ADMIN, audit).post(
                "/api/admin/ownership/bulk/apply",
                json={**BULK_BODY, "digest": "sha256:x", "reason": "backfill"},
            )
        assert response.status_code == 409
        assert "Preview again" in response.json()["detail"]
        assert audit == []

    def test_apply_requires_reason(self):
        response = _client(ADMIN, []).post(
            "/api/admin/ownership/bulk/apply", json={**BULK_BODY, "digest": "sha256:x"}
        )
        assert response.status_code == 422

    def test_apply_audits_applied_records(self):
        audit: list[dict[str, Any]] = []
        result = BulkApplyResponse(
            owner_name="alice",
            applied=1,
            skipped_changed=1,
            results=[
                BulkApplyRecordResult(entity_type="server", path="/a", result="applied"),
                BulkApplyRecordResult(
                    entity_type="skill", path="/skills/b", result="skipped_changed"
                ),
            ],
        )
        with patch(f"{SERVICE}.apply_bulk_owner", AsyncMock(return_value=result)):
            response = _client(ADMIN, audit).post(
                "/api/admin/ownership/bulk/apply",
                json={**BULK_BODY, "digest": "sha256:x", "reason": "backfill"},
            )
        assert response.status_code == 200
        metadata = audit[0]["metadata"]
        assert metadata["source"] == "bulk"
        assert metadata["owner_id"] == ALICE_ID
        assert metadata["reason"] == "backfill"
        assert metadata["applied"] == [{"entity_type": "server", "path": "/a"}]

    def test_set_owner_id_audits(self):
        audit: list[dict[str, Any]] = []
        with patch(f"{SERVICE}.set_record_owner_id", AsyncMock(return_value=_update())) as call:
            response = _client(ADMIN, audit).put(
                "/api/admin/ownership/server/alice-tools/owner-id", json=SET_BODY
            )
        assert response.status_code == 200
        assert call.await_args.args[:2] == ("server", "alice-tools")
        assert audit[0]["operation"] == "update"
        assert audit[0]["resource_type"] == "server"
        assert audit[0]["metadata"]["source"] == "record"
        assert audit[0]["metadata"]["previous_owner_id"] is None

    def test_change_owner_audits(self):
        audit: list[dict[str, Any]] = []
        update = _update(previous_id="kc-sub-old")
        with patch(f"{SERVICE}.change_record_owner", AsyncMock(return_value=update)) as call:
            response = _client(ADMIN, audit).put(
                "/api/admin/ownership/custom_entity/widget/1234", json=CHANGE_BODY
            )
        assert response.status_code == 200
        assert call.await_args.args[:2] == ("custom_entity", "widget/1234")
        assert audit[0]["metadata"]["source"] == "change"
        assert audit[0]["metadata"]["previous_owner_id"] == "kc-sub-old"

    @pytest.mark.parametrize("status_code", [404, 409])
    def test_service_errors_pass_through(self, status_code):
        error = OwnershipError(status_code, "refused")
        with patch(f"{SERVICE}.set_record_owner_id", AsyncMock(side_effect=error)):
            response = _client(ADMIN, []).put(
                "/api/admin/ownership/server/alice-tools/owner-id", json=SET_BODY
            )
        assert response.status_code == status_code

    def test_unknown_entity_type_is_422(self):
        response = _client(ADMIN, []).put(
            "/api/admin/ownership/agent_batch_job/job1/owner-id", json=SET_BODY
        )
        assert response.status_code == 422

    def test_set_owner_id_requires_reason(self):
        body = {key: value for key, value in SET_BODY.items() if key != "reason"}
        response = _client(ADMIN, []).put(
            "/api/admin/ownership/server/alice-tools/owner-id", json=body
        )
        assert response.status_code == 422
