"""Route-level tests for the PATCH and batch endpoints (issue #956).

Exercises agent_routes.patch_agent, submit_agent_batch, and get_agent_batch_job
through a FastAPI TestClient with the auth dependency overridden. Service-layer
collaborators (agent_service, agent_batch_service, validator, gate,
webhook) are mocked so these stay unit-level.
"""

from datetime import UTC, datetime
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from registry.api.agent_routes import router
from registry.schemas.agent_models import (
    AgentBatchJob,
    AgentBatchJobState,
)
from tests.fixtures.factories import AgentCardFactory


@pytest.fixture
def user_context() -> dict[str, Any]:
    return {
        "username": "alice",
        "groups": ["g"],
        "scopes": ["write:agents"],
        "auth_method": "session",
        "provider": "local",
        "accessible_agents": ["all"],
        "ui_permissions": {
            "publish_agent": ["all"],
            "modify_agent": ["all"],
        },
        "is_admin": False,
    }


@pytest.fixture
def client(user_context):
    app = FastAPI()
    app.include_router(router)
    from registry.api.agent_routes import nginx_proxied_auth
    from registry.auth.csrf import verify_csrf_token_flexible

    app.dependency_overrides[nginx_proxied_auth] = lambda: user_context
    app.dependency_overrides[verify_csrf_token_flexible] = lambda: None
    yield TestClient(app)
    app.dependency_overrides.clear()


def _agent(registered_by="alice", updated_at=None, sync_metadata=None):
    return AgentCardFactory(
        name="existing-agent",
        path="/agents/existing",
        registered_by=registered_by,
        updated_at=updated_at or datetime(2026, 1, 1, tzinfo=UTC),
        sync_metadata=sync_metadata,
    )


# =============================================================================
# PATCH /api/agents/{path}
# =============================================================================


@pytest.mark.unit
class TestPatchAgent:
    def test_patch_not_found_returns_404(self, client):
        with patch("registry.api.agent_routes.agent_service") as svc:
            svc.get_agent_info = AsyncMock(return_value=None)
            r = client.patch("/agents/existing", json={"description": "new"})
        assert r.status_code == 404

    def test_patch_federated_returns_403(self, client):
        agent = _agent(sync_metadata={"is_federated": True, "source_peer_id": "peer-1"})
        with patch("registry.api.agent_routes.agent_service") as svc:
            svc.get_agent_info = AsyncMock(return_value=agent)
            r = client.patch("/agents/existing", json={"description": "new"})
        assert r.status_code == 403
        assert "peer-1" in r.json()["detail"]

    def test_patch_non_owner_non_admin_returns_403(self, client):
        agent = _agent(registered_by="bob")
        with (
            patch("registry.api.agent_routes.agent_service") as svc,
            patch(
                "registry.auth.dependencies.user_has_ui_permission_for_service",
                return_value=True,
            ),
        ):
            svc.get_agent_info = AsyncMock(return_value=agent)
            r = client.patch("/agents/existing", json={"description": "new"})
        assert r.status_code == 403
        assert "only patch agents you registered" in r.json()["detail"]

    def test_patch_empty_body_returns_400(self, client):
        agent = _agent()
        with (
            patch("registry.api.agent_routes.agent_service") as svc,
            patch(
                "registry.auth.dependencies.user_has_ui_permission_for_service",
                return_value=True,
            ),
        ):
            svc.get_agent_info = AsyncMock(return_value=agent)
            r = client.patch("/agents/existing", json={})
        assert r.status_code == 400
        assert "Empty patch body" in r.json()["detail"]

    def test_patch_registrant_only_field_returns_422(self, client):
        """AgentCardPatch rejects registrant-only fields before the handler runs."""
        agent = _agent()
        with patch("registry.api.agent_routes.agent_service") as svc:
            svc.get_agent_info = AsyncMock(return_value=agent)
            r = client.patch("/agents/existing", json={"registered_by": "mallory"})
        assert r.status_code == 422

    def test_patch_if_match_mismatch_returns_412(self, client):
        agent = _agent(updated_at=datetime(2026, 1, 1, tzinfo=UTC))
        with (
            patch("registry.api.agent_routes.agent_service") as svc,
            patch(
                "registry.auth.dependencies.user_has_ui_permission_for_service",
                return_value=True,
            ),
        ):
            svc.get_agent_info = AsyncMock(return_value=agent)
            r = client.patch(
                "/agents/existing",
                json={"description": "new"},
                headers={"If-Match": 'W/"1"'},
            )
        assert r.status_code == 412

    def test_patch_if_match_malformed_returns_400(self, client):
        agent = _agent()
        with (
            patch("registry.api.agent_routes.agent_service") as svc,
            patch(
                "registry.auth.dependencies.user_has_ui_permission_for_service",
                return_value=True,
            ),
        ):
            svc.get_agent_info = AsyncMock(return_value=agent)
            r = client.patch(
                "/agents/existing",
                json={"description": "new"},
                headers={"If-Match": "not-an-etag"},
            )
        assert r.status_code == 400

    def test_patch_success_returns_200_with_etag(self, client):
        agent = _agent(updated_at=datetime(2026, 1, 1, tzinfo=UTC))
        updated = _agent(updated_at=datetime(2026, 2, 2, tzinfo=UTC))
        validation = MagicMock(is_valid=True, errors=[])
        gate = MagicMock(allowed=True, error_message=None)
        with (
            patch("registry.api.agent_routes.agent_service") as svc,
            patch(
                "registry.auth.dependencies.user_has_ui_permission_for_service",
                return_value=True,
            ),
            patch("registry.utils.agent_validator.agent_validator") as validator,
            patch(
                "registry.api.agent_routes.check_registration_gate",
                AsyncMock(return_value=gate),
            ),
            patch("registry.api.agent_routes.send_registration_webhook", AsyncMock()),
        ):
            svc.get_agent_info = AsyncMock(side_effect=[agent, updated])
            svc.update_agent = AsyncMock()
            validator.validate_agent_card = AsyncMock(return_value=validation)
            r = client.patch("/agents/existing", json={"description": "new desc"})
        assert r.status_code == 200
        expected_ms = int(datetime(2026, 2, 2, tzinfo=UTC).timestamp() * 1000)
        assert r.headers["ETag"] == f'W/"{expected_ms}"'

    def test_patch_success_does_not_disclose_proxied_backend(self, client):
        agent = _agent()
        agent.url = "https://gw.example.com/agent/agents/existing/"
        agent.proxy_pass_url = "https://backend.example.com/a2a"
        with (
            patch("registry.api.agent_routes.agent_service") as svc,
            patch("registry.utils.agent_validator.agent_validator") as validator,
            patch(
                "registry.api.agent_routes.check_registration_gate",
                AsyncMock(return_value=MagicMock(allowed=True)),
            ),
            patch("registry.api.agent_routes.send_registration_webhook", AsyncMock()),
        ):
            svc.get_agent_info = AsyncMock(side_effect=[agent, agent])
            svc.update_agent = AsyncMock()
            validator.validate_agent_card = AsyncMock(return_value=MagicMock(is_valid=True))
            response = client.patch("/agents/existing", json={"description": "updated"})

        assert response.status_code == 200
        assert "backend.example.com" not in str(response.json())

    def test_patch_if_match_match_succeeds(self, client):
        ts = datetime(2026, 1, 1, tzinfo=UTC)
        agent = _agent(updated_at=ts)
        updated = _agent(updated_at=datetime(2026, 2, 2, tzinfo=UTC))
        validation = MagicMock(is_valid=True, errors=[])
        gate = MagicMock(allowed=True, error_message=None)
        etag = f'W/"{int(ts.timestamp() * 1000)}"'
        with (
            patch("registry.api.agent_routes.agent_service") as svc,
            patch(
                "registry.auth.dependencies.user_has_ui_permission_for_service",
                return_value=True,
            ),
            patch("registry.utils.agent_validator.agent_validator") as validator,
            patch(
                "registry.api.agent_routes.check_registration_gate",
                AsyncMock(return_value=gate),
            ),
            patch("registry.api.agent_routes.send_registration_webhook", AsyncMock()),
        ):
            svc.get_agent_info = AsyncMock(side_effect=[agent, updated])
            svc.update_agent = AsyncMock()
            validator.validate_agent_card = AsyncMock(return_value=validation)
            r = client.patch(
                "/agents/existing",
                json={"description": "new desc"},
                headers={"If-Match": etag},
            )
        assert r.status_code == 200


# =============================================================================
# PATCH metadata merge and is_enabled (issue #2178)
# =============================================================================


@pytest.fixture
def toggle_user_context(user_context) -> dict[str, Any]:
    """The default user plus the toggle_agent permission."""
    context = dict(user_context)
    context["ui_permissions"] = {**user_context["ui_permissions"], "toggle_agent": ["all"]}
    return context


@pytest.fixture
def toggle_client(toggle_user_context):
    app = FastAPI()
    app.include_router(router)
    from registry.api.agent_routes import nginx_proxied_auth
    from registry.auth.csrf import verify_csrf_token_flexible

    app.dependency_overrides[nginx_proxied_auth] = lambda: toggle_user_context
    app.dependency_overrides[verify_csrf_token_flexible] = lambda: None
    yield TestClient(app)
    app.dependency_overrides.clear()


def _agent_with_metadata(metadata: dict[str, Any], is_enabled: bool = False):
    agent = _agent()
    agent.metadata = metadata
    agent.is_enabled = is_enabled
    return agent


class _PatchMocks:
    """Service-layer mocks for one PATCH call, with an ordered call log."""

    def __init__(self, existing, updated=None):
        self.calls: list[str] = []
        self.saved: dict[str, Any] = {}
        self.existing = existing
        self.updated = updated or existing

    async def _update_agent(self, path, data):
        self.calls.append("update_agent")
        self.saved = data

    async def _toggle_agent(self, path, enabled):
        self.calls.append(f"toggle_agent:{enabled}")
        return True

    def start(self, stack):
        """Enter every patch on an ExitStack and return the named mocks."""
        svc = stack.enter_context(patch("registry.api.agent_routes.agent_service"))
        svc.get_agent_info = AsyncMock(side_effect=[self.existing, self.updated, self.updated])
        svc.update_agent = AsyncMock(side_effect=self._update_agent)
        svc.toggle_agent = AsyncMock(side_effect=self._toggle_agent)
        validator = stack.enter_context(patch("registry.utils.agent_validator.agent_validator"))
        validator.validate_agent_card = AsyncMock(return_value=MagicMock(is_valid=True, errors=[]))
        stack.enter_context(
            patch(
                "registry.api.agent_routes.check_registration_gate",
                AsyncMock(return_value=MagicMock(allowed=True, error_message=None)),
            )
        )
        webhook = stack.enter_context(
            patch("registry.api.agent_routes.send_registration_webhook", AsyncMock())
        )
        health = stack.enter_context(
            patch("registry.api.agent_routes._refresh_agent_health", AsyncMock())
        )
        nginx = stack.enter_context(patch("registry.core.nginx_service.nginx_reload_scheduler"))
        search = stack.enter_context(patch("registry.api.agent_routes.get_search_repository"))
        search.return_value.index_agent = AsyncMock()
        audit = stack.enter_context(patch("registry.api.agent_routes.set_audit_action"))
        return {
            "svc": svc,
            "webhook": webhook,
            "health": health,
            "nginx": nginx,
            "search": search,
            "audit": audit,
        }


@pytest.mark.unit
class TestPatchAgentProxyStreaming:
    """proxy_streaming is patchable like the other gateway-proxy opt-in fields."""

    @pytest.mark.parametrize("field", ["proxy_streaming", "proxyStreaming"])
    def test_patch_saves_proxy_streaming(self, client, field):
        from contextlib import ExitStack

        mocks = _PatchMocks(_agent())
        with ExitStack() as stack:
            mocks.start(stack)
            response = client.patch("/agents/existing", json={field: True})

        assert response.status_code == 200
        assert mocks.saved["proxy_streaming"] is True


@pytest.mark.unit
class TestPatchAgentMetadata:
    """metadata is merged per RFC 7396 onto the stored metadata."""

    def _patch(self, client, stored, body):
        from contextlib import ExitStack

        mocks = _PatchMocks(_agent_with_metadata(stored))
        with ExitStack() as stack:
            mocks.start(stack)
            response = client.patch("/agents/existing", json=body)
        return response, mocks

    def test_patch_metadata_merges_by_key(self, client):
        stored = {"team": "core", "legacy_id": "A-12", "limits": {"rps": 5, "burst": 10}}

        response, mocks = self._patch(client, stored, {"metadata": {"team": "payments"}})

        assert response.status_code == 200
        assert mocks.saved["metadata"] == {
            "team": "payments",
            "legacy_id": "A-12",
            "limits": {"rps": 5, "burst": 10},
        }

    def test_patch_metadata_null_key_removes_and_nested_merges(self, client):
        stored = {"team": "core", "legacy_id": "A-12", "limits": {"rps": 5, "burst": 10}}
        body = {"metadata": {"legacy_id": None, "limits": {"rps": 20}}}

        response, mocks = self._patch(client, stored, body)

        assert response.status_code == 200
        assert mocks.saved["metadata"] == {"team": "core", "limits": {"rps": 20, "burst": 10}}

    def test_patch_metadata_null_clears(self, client):
        response, mocks = self._patch(client, {"team": "core"}, {"metadata": None})

        assert response.status_code == 200
        assert mocks.saved["metadata"] == {}

    def test_patch_metadata_patch_over_limit_returns_422(self, client):
        response, mocks = self._patch(client, {}, {"metadata": {"blob": "x" * 11000}})

        assert response.status_code == 422
        assert "update_agent" not in mocks.calls

    def test_patch_merged_metadata_over_limit_returns_422(self, client):
        stored = {"a": "x" * 6000}

        response, mocks = self._patch(client, stored, {"metadata": {"b": "y" * 6000}})

        assert response.status_code == 422
        assert "10240" in response.text or "10,240" in response.text
        assert "update_agent" not in mocks.calls

    def test_patch_without_metadata_keeps_stored_metadata(self, client):
        stored = {"team": "core"}

        response, mocks = self._patch(client, stored, {"description": "new desc"})

        assert response.status_code == 200
        assert mocks.saved["metadata"] == {"team": "core"}


@pytest.mark.unit
class TestPatchAgentEnable:
    """is_enabled goes through the toggle logic, after the fields are saved."""

    def _patch(self, client, body, is_enabled=False):
        from contextlib import ExitStack

        existing = _agent_with_metadata({}, is_enabled=is_enabled)
        updated = _agent_with_metadata({}, is_enabled=bool(body.get("is_enabled")))
        mocks = _PatchMocks(existing, updated)
        with ExitStack() as stack:
            named = mocks.start(stack)
            response = client.patch("/agents/existing", json=body)
        return response, mocks, named

    def test_fields_saved_then_enabled_in_order(self, toggle_client):
        body = {"description": "updated and enabled", "is_enabled": True}

        response, mocks, named = self._patch(toggle_client, body)

        assert response.status_code == 200
        assert mocks.calls == ["update_agent", "toggle_agent:True"]
        assert mocks.saved["description"] == "updated and enabled"
        assert "is_enabled" not in mocks.saved or mocks.saved["is_enabled"] is False
        named["health"].assert_awaited_once()
        named["nginx"].mark_dirty.assert_called_once()
        named["search"].return_value.index_agent.assert_awaited_once()

    def test_camel_case_alias_accepted(self, toggle_client):
        response, mocks, _ = self._patch(toggle_client, {"isEnabled": True})

        assert response.status_code == 200
        assert mocks.calls == ["toggle_agent:True"]

    def test_enable_only_skips_update_and_webhook(self, toggle_client):
        response, mocks, named = self._patch(toggle_client, {"is_enabled": True})

        assert response.status_code == 200
        assert "update_agent" not in mocks.calls
        named["webhook"].assert_not_called()

    def test_disable_skips_health_refresh(self, toggle_client):
        response, mocks, named = self._patch(toggle_client, {"is_enabled": False}, is_enabled=True)

        assert response.status_code == 200
        assert mocks.calls == ["toggle_agent:False"]
        named["health"].assert_not_awaited()
        named["nginx"].mark_dirty.assert_not_called()

    def test_is_enabled_null_returns_422(self, toggle_client):
        response, mocks, _ = self._patch(toggle_client, {"is_enabled": None})

        assert response.status_code == 422
        assert "is_enabled must be true or false" in response.text
        assert mocks.calls == []

    def test_without_toggle_permission_returns_403_and_writes_nothing(self, client):
        body = {"description": "should not save", "is_enabled": True}

        response, mocks, _ = self._patch(client, body)

        assert response.status_code == 403
        assert "toggle" in response.json()["detail"]
        assert mocks.calls == []

    def test_webhook_fires_after_state_change_with_new_state(self, toggle_client):
        body = {"description": "updated and enabled", "is_enabled": True}

        response, _, named = self._patch(toggle_client, body)

        assert response.status_code == 200
        card = named["webhook"].call_args.kwargs["card_data"]
        assert card["is_enabled"] is True

    def test_audit_records_requested_state(self, toggle_client):
        response, _, named = self._patch(toggle_client, {"is_enabled": True})

        assert response.status_code == 200
        kwargs = named["audit"].call_args.kwargs
        assert kwargs["metadata"] == {"is_enabled": True}
        assert kwargs["description"].endswith("and enable")

    def test_audit_has_no_enabled_metadata_for_plain_patch(self, toggle_client):
        response, _, named = self._patch(toggle_client, {"description": "plain"})

        assert response.status_code == 200
        assert named["audit"].call_args.kwargs["metadata"] is None

    def test_state_change_failure_returns_500(self, toggle_client):
        from contextlib import ExitStack

        mocks = _PatchMocks(_agent_with_metadata({}))
        with ExitStack() as stack:
            named = mocks.start(stack)
            named["svc"].toggle_agent = AsyncMock(return_value=False)
            response = toggle_client.patch(
                "/agents/existing", json={"description": "saved", "is_enabled": True}
            )

        assert response.status_code == 500
        assert "fields were saved" in response.json()["detail"]

    def test_disable_without_toggle_permission_returns_403_and_writes_nothing(self, client):
        body = {"description": "should not save", "is_enabled": False}

        response, mocks, _ = self._patch(client, body, is_enabled=True)

        assert response.status_code == 403
        assert "toggle" in response.json()["detail"]
        assert mocks.calls == []

    def test_state_change_failure_still_fires_webhook_for_saved_fields(self, toggle_client):
        from contextlib import ExitStack

        mocks = _PatchMocks(_agent_with_metadata({}))
        with ExitStack() as stack:
            named = mocks.start(stack)
            named["svc"].toggle_agent = AsyncMock(return_value=False)
            response = toggle_client.patch(
                "/agents/existing", json={"description": "saved", "is_enabled": True}
            )

        assert response.status_code == 500
        assert "update_agent" in mocks.calls
        named["webhook"].assert_called_once()

    def test_enable_only_failure_says_nothing_was_saved(self, toggle_client):
        from contextlib import ExitStack

        mocks = _PatchMocks(_agent_with_metadata({}))
        with ExitStack() as stack:
            named = mocks.start(stack)
            named["svc"].toggle_agent = AsyncMock(return_value=False)
            response = toggle_client.patch("/agents/existing", json={"is_enabled": True})

        assert response.status_code == 500
        assert response.json()["detail"] == "Agent enabled state could not be changed"
        named["webhook"].assert_not_called()

    def test_state_write_error_returns_structured_500(self, toggle_client):
        from contextlib import ExitStack

        mocks = _PatchMocks(_agent_with_metadata({}))
        with ExitStack() as stack:
            named = mocks.start(stack)
            named["svc"].toggle_agent = AsyncMock(side_effect=RuntimeError("db down"))
            response = toggle_client.patch(
                "/agents/existing", json={"description": "saved", "is_enabled": True}
            )

        assert response.status_code == 500
        assert "fields were saved" in response.json()["detail"]
        assert "db down" not in response.text


@pytest.mark.unit
class TestBatchSubmitRefusesTopLevelNulls:
    """Batch patch items cannot express a top-level null (issue #2178)."""

    @pytest.mark.parametrize("field", ["metadata", "is_enabled"])
    def test_top_level_null_returns_422(self, client, field):
        items = [{"op": "patch", "path": "/agents/x", "card": {"description": "d", field: None}}]
        with patch("registry.api.agent_routes.agent_batch_service") as svc:
            svc.submit = AsyncMock(return_value=(_job(), False))
            response = client.post("/agents/batch", json={"items": items})

        assert response.status_code == 422
        assert f"items[0]: a batch patch item cannot send '{field}' as null" in response.text
        svc.submit.assert_not_called()

    def test_nested_metadata_null_is_accepted(self, client):
        items = [{"op": "patch", "path": "/agents/x", "card": {"metadata": {"old_key": None}}}]
        with patch("registry.api.agent_routes.agent_batch_service") as svc:
            svc.submit = AsyncMock(return_value=(_job(), False))
            response = client.post("/agents/batch", json={"items": items})

        assert response.status_code == 202
        svc.submit.assert_awaited_once()

    def test_items_without_the_fields_are_accepted(self, client):
        items = [{"op": "patch", "path": "/agents/x", "card": {"description": "d"}}]
        with patch("registry.api.agent_routes.agent_batch_service") as svc:
            svc.submit = AsyncMock(return_value=(_job(), False))
            response = client.post("/agents/batch", json={"items": items})

        assert response.status_code == 202


@pytest.mark.unit
class TestToggleRouteUnchanged:
    """POST /agents/{path}/toggle keeps its response after the refactor."""

    def test_toggle_enable_runs_side_effects(self, toggle_client):
        from contextlib import ExitStack

        mocks = _PatchMocks(_agent_with_metadata({}))
        with ExitStack() as stack:
            named = mocks.start(stack)
            response = toggle_client.post("/agents/existing/toggle?enabled=true")

        assert response.status_code == 200
        assert response.json() == {
            "message": "Agent enabled successfully",
            "path": "/existing",
            "is_enabled": True,
        }
        assert mocks.calls == ["toggle_agent:True"]
        named["health"].assert_awaited_once()
        named["search"].return_value.index_agent.assert_awaited_once()


# =============================================================================
# POST /api/agents/batch  and  GET /api/agents/batch/{job_id}
# =============================================================================


def _job(submitted_by="alice", state=AgentBatchJobState.queued):
    return AgentBatchJob(
        job_id="job-abc",
        state=state,
        submitted_by=submitted_by,
        submitted_at=datetime.now(UTC),
        updated_at=datetime.now(UTC),
        submitted_body_hash="h",
        total=1,
        items=[{"op": "delete", "path": "/agents/x"}],
    )


@pytest.mark.unit
class TestSubmitBatch:
    def test_submit_returns_202_with_status_url(self, client):
        with patch("registry.api.agent_routes.agent_batch_service") as svc:
            svc.submit = AsyncMock(return_value=(_job(), False))
            r = client.post(
                "/agents/batch",
                json={"items": [{"op": "delete", "path": "/agents/x"}]},
            )
        assert r.status_code == 202
        body = r.json()
        assert body["job_id"] == "job-abc"
        assert body["status_url"] == "/api/agents/batch/job-abc"
        assert "X-Idempotent-Replay" not in r.headers

    def test_submit_replay_sets_header(self, client):
        with patch("registry.api.agent_routes.agent_batch_service") as svc:
            svc.submit = AsyncMock(return_value=(_job(), True))
            r = client.post(
                "/agents/batch",
                json={
                    "idempotency_key": "k1",
                    "items": [{"op": "delete", "path": "/agents/x"}],
                },
            )
        assert r.status_code == 202
        assert r.headers["X-Idempotent-Replay"] == "true"

    def test_submit_empty_items_returns_422(self, client):
        r = client.post("/agents/batch", json={"items": []})
        assert r.status_code == 422

    def test_submit_too_many_items_returns_413(self, client, monkeypatch):
        from registry.api import agent_routes as mod

        monkeypatch.setattr(mod.settings, "batch_max_operations_per_job", 2)
        items = [{"op": "delete", "path": f"/agents/{i}"} for i in range(3)]
        r = client.post("/agents/batch", json={"items": items})
        assert r.status_code == 413
        assert "max 2 items" in r.json()["detail"]

    def test_submit_concurrency_limit_returns_429(self, client):
        from registry.services.agent_batch_service import ConcurrentJobLimitError

        with patch("registry.api.agent_routes.agent_batch_service") as svc:
            svc.submit = AsyncMock(side_effect=ConcurrentJobLimitError("too many"))
            r = client.post(
                "/agents/batch",
                json={"items": [{"op": "delete", "path": "/agents/x"}]},
            )
        assert r.status_code == 429
        assert "too many" in r.json()["detail"]


@pytest.mark.unit
class TestGetBatchJob:
    def test_get_job_returns_state(self, client):
        with patch("registry.api.agent_routes.agent_batch_service") as svc:
            svc.get = AsyncMock(return_value=_job(state=AgentBatchJobState.running))
            r = client.get("/agents/batch/job-abc")
        assert r.status_code == 200
        assert r.json()["state"] == "running"
        assert r.json()["job_id"] == "job-abc"

    def test_get_unknown_job_returns_404(self, client):
        with patch("registry.api.agent_routes.agent_batch_service") as svc:
            svc.get = AsyncMock(return_value=None)
            r = client.get("/agents/batch/nope")
        assert r.status_code == 404

    def test_get_other_users_job_returns_403(self, client):
        with patch("registry.api.agent_routes.agent_batch_service") as svc:
            svc.get = AsyncMock(return_value=_job(submitted_by="bob"))
            r = client.get("/agents/batch/job-abc")
        assert r.status_code == 403
        assert "only view batch jobs you submitted" in r.json()["detail"]
