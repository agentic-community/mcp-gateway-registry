"""Tests for registry.services.agent_batch_item_processor (issue #956).

Covers per-item authorization and the register/patch/replace/delete handlers,
plus the top-level process_item dispatch and its exception capture. All external
collaborators (agent_service, validator, gate, webhook) are mocked so a
single failing item is exercised in isolation without MongoDB.
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException
from pydantic import TypeAdapter

from registry.schemas.agent_models import AgentBatchItem, AgentBatchRequest, BatchItemOp
from registry.services import agent_batch_item_processor as proc
from tests.fixtures.factories import AgentCardFactory

_ADAPTER = TypeAdapter(AgentBatchItem)

REGISTER_CARD = {
    "name": "new-agent",
    "url": "https://example.com/new",
    "supported_protocol": "a2a",
    "version": "1.0",
}

# Full agent-management grant set (canonical agent scopes, not the old
# cross-asset modify_service). Named ADMIN_PERMS for historical reasons; it is
# just "holds every agent scope for all agents".
ADMIN_PERMS = {
    "publish_agent": ["all"],
    "modify_agent": ["all"],
    "delete_agent": ["all"],
}


def _item(data):
    return _ADAPTER.validate_python(data)


def _existing(registered_by="alice", sync_metadata=None):
    return AgentCardFactory(
        name="existing-agent",
        path="/agents/existing",
        registered_by=registered_by,
        sync_metadata=sync_metadata,
    )


@pytest.mark.unit
@pytest.mark.asyncio
class TestAuthorize:
    async def test_register_requires_publish_permission(self):
        item = _item({"op": "register", "card": REGISTER_CARD})
        ok, reason = await proc._authorize(item, "alice", False, {})
        assert ok is False
        assert "publish_agent" in reason

    async def test_register_allowed_with_publish_permission(self):
        item = _item({"op": "register", "card": REGISTER_CARD})
        ok, reason = await proc._authorize(item, "alice", False, {"publish_agent": ["all"]})
        assert ok is True

    async def test_patch_missing_agent_denied(self):
        item = _item({"op": "patch", "path": "/agents/x", "card": {"description": "d"}})
        with patch.object(proc.agent_service, "get_agent_info", AsyncMock(return_value=None)):
            ok, reason = await proc._authorize(item, "alice", True, ADMIN_PERMS)
        assert ok is False
        assert "not found" in reason

    async def test_federated_agent_blocked(self):
        item = _item({"op": "delete", "path": "/agents/existing"})
        existing = _existing(sync_metadata={"is_federated": True, "source_peer_id": "peer-7"})
        with patch.object(proc.agent_service, "get_agent_info", AsyncMock(return_value=existing)):
            ok, reason = await proc._authorize(item, "alice", True, ADMIN_PERMS)
        assert ok is False
        assert "peer-7" in reason

    async def test_patch_requires_modify_agent_permission(self):
        # Owner of the agent, but no modify_agent grant -> denied (scope half).
        item = _item({"op": "patch", "path": "/agents/existing", "card": {"description": "d"}})
        existing = _existing(registered_by="alice")
        with patch.object(proc.agent_service, "get_agent_info", AsyncMock(return_value=existing)):
            ok, reason = await proc._authorize(item, "alice", False, {})
        assert ok is False
        assert "modify_agent" in reason

    async def test_patch_modify_service_does_not_satisfy_agent(self):
        # The cross-asset bug: a SERVER scope must not authorize an agent patch on
        # the batch path (it previously did via user_has_ui_permission_for_service).
        item = _item({"op": "patch", "path": "/agents/existing", "card": {"description": "d"}})
        existing = _existing(registered_by="alice")
        with patch.object(proc.agent_service, "get_agent_info", AsyncMock(return_value=existing)):
            ok, reason = await proc._authorize(
                item, "alice", False, {"modify_service": ["all"], "toggle_service": ["all"]}
            )
        assert ok is False
        assert "modify_agent" in reason

    async def test_patch_allowed_with_modify_agent_and_ownership(self):
        item = _item({"op": "patch", "path": "/agents/existing", "card": {"description": "d"}})
        existing = _existing(registered_by="alice")
        with patch.object(proc.agent_service, "get_agent_info", AsyncMock(return_value=existing)):
            ok, reason = await proc._authorize(item, "alice", False, {"modify_agent": ["all"]})
        assert ok is True

    async def test_delete_requires_delete_agent_permission(self):
        # The bypass kiro found: batch delete must require delete_agent, not just
        # ownership. Owner of the agent but no delete_agent grant -> denied. This
        # is the batch analogue of the single-card owner-without-scope denial.
        item = _item({"op": "delete", "path": "/agents/existing"})
        existing = _existing(registered_by="alice")
        with patch.object(proc.agent_service, "get_agent_info", AsyncMock(return_value=existing)):
            ok, reason = await proc._authorize(item, "alice", False, {"publish_agent": ["all"]})
        assert ok is False
        assert "delete_agent" in reason

    async def test_delete_allowed_with_delete_agent_and_ownership(self):
        item = _item({"op": "delete", "path": "/agents/existing"})
        existing = _existing(registered_by="alice")
        with patch.object(proc.agent_service, "get_agent_info", AsyncMock(return_value=existing)):
            ok, reason = await proc._authorize(item, "alice", False, {"delete_agent": ["all"]})
        assert ok is True

    @pytest.mark.parametrize("grant", ["/agents/existing", "agents/existing"])
    async def test_patch_allowed_with_path_grant(self, grant):
        # A narrow modify_agent grant names the agent path in either slash form (#2180).
        item = _item({"op": "patch", "path": "/agents/existing", "card": {"description": "d"}})
        existing = _existing(registered_by="alice")
        with patch.object(proc.agent_service, "get_agent_info", AsyncMock(return_value=existing)):
            ok, reason = await proc._authorize(item, "alice", False, {"modify_agent": [grant]})
        assert ok is True

    async def test_patch_denied_with_name_grant(self):
        item = _item({"op": "patch", "path": "/agents/existing", "card": {"description": "d"}})
        existing = _existing(registered_by="alice")
        with patch.object(proc.agent_service, "get_agent_info", AsyncMock(return_value=existing)):
            ok, reason = await proc._authorize(
                item, "alice", False, {"modify_agent": ["existing-agent"]}
            )
        assert ok is False
        assert "modify_agent" in reason

    async def test_delete_allowed_with_path_grant(self):
        item = _item({"op": "delete", "path": "/agents/existing"})
        existing = _existing(registered_by="alice")
        with patch.object(proc.agent_service, "get_agent_info", AsyncMock(return_value=existing)):
            ok, reason = await proc._authorize(
                item, "alice", False, {"delete_agent": ["/agents/existing"]}
            )
        assert ok is True

    async def test_delete_scope_without_ownership_denied(self):
        # Non-owner holding delete_agent is still denied (AND-owner half).
        item = _item({"op": "delete", "path": "/agents/existing"})
        existing = _existing(registered_by="bob")
        with patch.object(proc.agent_service, "get_agent_info", AsyncMock(return_value=existing)):
            ok, reason = await proc._authorize(item, "alice", False, {"delete_agent": ["all"]})
        assert ok is False
        assert "only delete agents you registered" in reason

    async def test_non_owner_non_admin_denied(self):
        # Non-owner WITH the delete scope is denied on the ownership half.
        item = _item({"op": "delete", "path": "/agents/existing"})
        existing = _existing(registered_by="bob")
        with patch.object(proc.agent_service, "get_agent_info", AsyncMock(return_value=existing)):
            ok, reason = await proc._authorize(item, "alice", False, ADMIN_PERMS)
        assert ok is False
        assert "only delete agents you registered" in reason

    async def test_admin_can_delete_any(self):
        item = _item({"op": "delete", "path": "/agents/existing"})
        existing = _existing(registered_by="bob")
        with patch.object(proc.agent_service, "get_agent_info", AsyncMock(return_value=existing)):
            ok, reason = await proc._authorize(item, "alice", True, ADMIN_PERMS)
        assert ok is True

    async def test_admin_delete_bypasses_scope_and_ownership(self):
        # Admin with NO agent scopes at all still deletes (is_admin bypass).
        item = _item({"op": "delete", "path": "/agents/existing"})
        existing = _existing(registered_by="bob")
        with patch.object(proc.agent_service, "get_agent_info", AsyncMock(return_value=existing)):
            ok, reason = await proc._authorize(item, "alice", True, {})
        assert ok is True


@pytest.mark.unit
@pytest.mark.asyncio
class TestDoRegister:
    async def test_conflict_when_path_exists(self):
        item = _item({"op": "register", "card": REGISTER_CARD})
        with patch.object(
            proc.agent_service, "get_agent_info", AsyncMock(return_value=_existing())
        ):
            result = await proc._do_register(0, item, "alice")
        assert result.status == 409
        assert result.error["code"] == "conflict"

    async def test_validation_failure_returns_422(self):
        item = _item({"op": "register", "card": REGISTER_CARD})
        with (
            patch.object(proc.agent_service, "get_agent_info", AsyncMock(return_value=None)),
            patch.object(proc, "_validate", AsyncMock(return_value=(False, ["bad url"]))),
        ):
            result = await proc._do_register(0, item, "alice")
        assert result.status == 422
        assert result.error["code"] == "validation_error"

    async def test_invalid_interface_returns_422(self):
        # supported_interfaces is list[dict] at the request layer (unvalidated),
        # so a malformed interface parses into the item but fails when
        # _build_card_from_request constructs the AgentCard. _do_register must
        # surface that as 422, not let it escape as a 500. Here a non-GRPC
        # binding with a bare host:port (no scheme) fails interface validation.
        item = _item(
            {
                "op": "register",
                "card": {
                    **REGISTER_CARD,
                    "supported_interfaces": [
                        {
                            "url": "agent.example.net:443",
                            "protocol_binding": "JSONRPC",
                            "protocol_version": "1.0",
                        }
                    ],
                },
            }
        )
        with patch.object(proc.agent_service, "get_agent_info", AsyncMock(return_value=None)):
            result = await proc._do_register(0, item, "alice")
        assert result.status == 422
        assert result.error["code"] == "validation_error"

    async def test_gate_denied_returns_403(self):
        item = _item({"op": "register", "card": REGISTER_CARD})
        with (
            patch.object(proc.agent_service, "get_agent_info", AsyncMock(return_value=None)),
            patch.object(proc, "_validate", AsyncMock(return_value=(True, []))),
            patch.object(proc, "_run_gate", AsyncMock(return_value=(False, "policy"))),
        ):
            result = await proc._do_register(0, item, "alice")
        assert result.status == 403
        assert result.error["code"] == "gate_denied"

    async def test_success_returns_201_and_fires_webhook(self):
        item = _item({"op": "register", "card": REGISTER_CARD})
        with (
            patch.object(proc.agent_service, "get_agent_info", AsyncMock(return_value=None)),
            patch.object(proc, "_validate", AsyncMock(return_value=(True, []))),
            patch.object(proc, "_run_gate", AsyncMock(return_value=(True, ""))),
            patch.object(proc.agent_service, "register_agent", AsyncMock()),
            patch.object(proc.agent_service, "is_agent_enabled", AsyncMock(return_value=True)),
            patch.object(proc, "_fire_webhook") as fire,
        ):
            result = await proc._do_register(0, item, "alice")
        assert result.status == 201
        fire.assert_called_once()
        assert fire.call_args.args[0] == "registration"

    async def test_register_records_job_submitter_owner_fields(self):
        """A batch-registered agent carries the job's submitter account id."""
        item = _item({"op": "register", "card": REGISTER_CARD})
        register_mock = AsyncMock()
        with (
            patch.object(proc.agent_service, "get_agent_info", AsyncMock(return_value=None)),
            patch.object(proc, "_validate", AsyncMock(return_value=(True, []))),
            patch.object(proc, "_run_gate", AsyncMock(return_value=(True, ""))),
            patch.object(proc.agent_service, "register_agent", register_mock),
            patch.object(proc.agent_service, "is_agent_enabled", AsyncMock(return_value=True)),
            patch.object(proc, "_fire_webhook"),
        ):
            result = await proc._do_register(
                0,
                item,
                "alice",
                submitter_owner_id="alice-account-id",
                submitter_owner_provider="keycloak",
            )
        assert result.status == 201
        card = register_mock.call_args.args[0]
        assert card.registered_by == "alice"
        assert card.owner_id == "alice-account-id"
        assert card.owner_provider == "keycloak"

    async def test_register_without_submitter_id_stores_none(self):
        """A job with no submitter id registers agents with null owner fields."""
        item = _item({"op": "register", "card": REGISTER_CARD})
        register_mock = AsyncMock()
        with (
            patch.object(proc.agent_service, "get_agent_info", AsyncMock(return_value=None)),
            patch.object(proc, "_validate", AsyncMock(return_value=(True, []))),
            patch.object(proc, "_run_gate", AsyncMock(return_value=(True, ""))),
            patch.object(proc.agent_service, "register_agent", register_mock),
            patch.object(proc.agent_service, "is_agent_enabled", AsyncMock(return_value=True)),
            patch.object(proc, "_fire_webhook"),
        ):
            result = await proc._do_register(0, item, "alice")
        assert result.status == 201
        card = register_mock.call_args.args[0]
        assert card.owner_id is None
        assert card.owner_provider is None

    async def test_proxied_register_applies_reverse_proxy_split(self):
        """A batch-registered a2a agent must go through the same reverse-proxy
        split as the single-card path: in with-gateway mode the stored url
        becomes the gateway address and the backend is preserved in
        proxy_pass_url, so the read-time redaction (keyed on proxy_pass_url) can
        later fire. Without the split, a batch agent would persist the backend as
        its top-level url and never set proxy_pass_url."""
        from registry.api import agent_routes
        from registry.core.config import DeploymentMode

        item = _item({"op": "register", "card": REGISTER_CARD})
        register_mock = AsyncMock()
        with (
            patch.object(proc.agent_service, "get_agent_info", AsyncMock(return_value=None)),
            patch.object(proc, "_validate", AsyncMock(return_value=(True, []))),
            patch.object(proc, "_run_gate", AsyncMock(return_value=(True, ""))),
            patch.object(proc.agent_service, "register_agent", register_mock),
            patch.object(proc.agent_service, "is_agent_enabled", AsyncMock(return_value=True)),
            patch.object(proc, "_fire_webhook"),
            patch.object(agent_routes.settings, "a2a_reverse_proxy_enabled", True),
            patch.object(agent_routes.settings, "deployment_mode", DeploymentMode.WITH_GATEWAY),
            patch.object(agent_routes.settings, "registry_url", "https://gw.example.com"),
        ):
            result = await proc._do_register(0, item, "alice")
        assert result.status == 201
        stored = register_mock.call_args.args[0]
        # Advertised url rewritten to the gateway; original backend kept internal.
        assert stored.url.startswith("https://gw.example.com/agent/")
        assert stored.url.endswith("/")
        assert stored.proxy_pass_url == "https://example.com/new"

    async def test_proxied_register_rejects_unroutable_declared_interface(self):
        from registry.api import agent_routes
        from registry.core.config import DeploymentMode

        item = _item(
            {
                "op": "register",
                "card": {
                    **REGISTER_CARD,
                    "supportedInterfaces": [
                        {
                            "url": "https://example.com/grpc",
                            "protocolBinding": "GRPC",
                            "protocolVersion": "1.0",
                        }
                    ],
                },
            }
        )
        register_mock = AsyncMock()
        with (
            patch.object(proc.agent_service, "get_agent_info", AsyncMock(return_value=None)),
            patch.object(proc, "_validate", AsyncMock(return_value=(True, []))),
            patch.object(proc, "_run_gate", AsyncMock(return_value=(True, ""))),
            patch.object(proc.agent_service, "register_agent", register_mock),
            patch.object(agent_routes.settings, "a2a_reverse_proxy_enabled", True),
            patch.object(agent_routes.settings, "deployment_mode", DeploymentMode.WITH_GATEWAY),
        ):
            result = await proc._do_register(0, item, "alice")
        assert result.status == 422
        register_mock.assert_not_awaited()


@pytest.mark.unit
@pytest.mark.asyncio
class TestDoPatch:
    async def test_not_found_returns_404(self):
        item = _item({"op": "patch", "path": "/agents/x", "card": {"description": "d"}})
        with patch.object(proc.agent_service, "get_agent_info", AsyncMock(return_value=None)):
            result = await proc._do_patch(0, item, "alice")
        assert result.status == 404

    async def test_empty_patch_returns_400(self):
        item = _item({"op": "patch", "path": "/agents/existing", "card": {}})
        with patch.object(
            proc.agent_service, "get_agent_info", AsyncMock(return_value=_existing())
        ):
            result = await proc._do_patch(0, item, "alice")
        assert result.status == 400
        assert result.error["code"] == "empty_patch"

    async def test_success_returns_200(self):
        item = _item(
            {"op": "patch", "path": "/agents/existing", "card": {"description": "updated"}}
        )
        existing = _existing()
        with (
            patch.object(
                proc.agent_service,
                "get_agent_info",
                AsyncMock(side_effect=[existing, existing]),
            ),
            patch.object(proc, "_validate", AsyncMock(return_value=(True, []))),
            patch.object(proc, "_run_gate", AsyncMock(return_value=(True, ""))),
            patch.object(proc.agent_service, "update_agent", AsyncMock()),
            patch.object(proc, "_fire_webhook") as fire,
        ):
            result = await proc._do_patch(0, item, "alice")
        assert result.status == 200
        assert fire.call_args.args[0] == "update"

    async def test_reloaded_item_merges_only_supplied_fields(self):
        """A patch item round-tripped through Mongo must still merge cleanly.

        Regression for the batch-only failure where the job (and its patch
        items) is persisted to and reloaded from MongoDB before the worker
        runs. A model rebuilt from a full dict has every field marked "set",
        so exclude_unset no longer narrows the patch; the unset None defaults
        would clobber required fields on the existing card and AgentCard(**merged)
        would raise 13 validation errors. _do_patch must drop None values instead.
        """
        request = AgentBatchRequest(
            items=[{"op": "patch", "path": "/agents/existing", "card": {"description": "updated"}}]
        )
        reloaded = AgentBatchRequest(**request.model_dump(mode="json"))
        item = reloaded.items[0]
        existing = _existing()
        captured: dict = {}

        async def _capture_update(path, data):
            captured["data"] = data

        with (
            patch.object(
                proc.agent_service,
                "get_agent_info",
                AsyncMock(side_effect=[existing, existing]),
            ),
            patch.object(proc, "_validate", AsyncMock(return_value=(True, []))),
            patch.object(proc, "_run_gate", AsyncMock(return_value=(True, ""))),
            patch.object(
                proc.agent_service, "update_agent", AsyncMock(side_effect=_capture_update)
            ),
            patch.object(proc, "_fire_webhook"),
        ):
            result = await proc._do_patch(0, item, "alice")

        assert result.status == 200
        # The patched field changed; required fields were preserved, not nulled.
        assert captured["data"]["description"] == "updated"
        assert captured["data"]["name"] == existing.name
        assert captured["data"]["url"] == existing.url


@pytest.mark.unit
@pytest.mark.asyncio
class TestBatchPatchMetadataAndEnable:
    """Batch patch items merge metadata and apply is_enabled (issue #2178)."""

    async def test_enable_requires_toggle_permission(self):
        item = _item({"op": "patch", "path": "/agents/existing", "card": {"is_enabled": True}})
        with patch.object(
            proc.agent_service, "get_agent_info", AsyncMock(return_value=_existing())
        ):
            ok, reason = await proc._authorize(item, "alice", False, ADMIN_PERMS)
        assert ok is False
        assert "toggle_agent" in reason

    async def test_enable_allowed_with_toggle_permission(self):
        item = _item({"op": "patch", "path": "/agents/existing", "card": {"is_enabled": True}})
        perms = {**ADMIN_PERMS, "toggle_agent": ["all"]}
        with patch.object(
            proc.agent_service, "get_agent_info", AsyncMock(return_value=_existing())
        ):
            ok, _ = await proc._authorize(item, "alice", False, perms)
        assert ok is True

    async def test_patch_without_enabled_needs_no_toggle_permission(self):
        item = _item({"op": "patch", "path": "/agents/existing", "card": {"description": "d"}})
        with patch.object(
            proc.agent_service, "get_agent_info", AsyncMock(return_value=_existing())
        ):
            ok, _ = await proc._authorize(item, "alice", False, ADMIN_PERMS)
        assert ok is True

    async def _run_patch(self, card, stored_metadata=None):
        """Run _do_patch on a Mongo-reloaded item; return result, calls, saved data, webhook."""
        request = AgentBatchRequest(
            items=[{"op": "patch", "path": "/agents/existing", "card": card}]
        )
        item = AgentBatchRequest(**request.model_dump(mode="json")).items[0]
        existing = _existing()
        existing.metadata = stored_metadata or {}
        calls: list[str] = []
        saved: dict = {}

        async def _update(path, data):
            calls.append("update_agent")
            saved.update(data)

        async def _enable(path, enabled):
            calls.append(f"enable:{enabled}")
            return True

        with (
            patch.object(
                proc.agent_service,
                "get_agent_info",
                AsyncMock(side_effect=[existing, existing]),
            ),
            patch.object(proc, "_validate", AsyncMock(return_value=(True, []))),
            patch.object(proc, "_run_gate", AsyncMock(return_value=(True, ""))),
            patch.object(proc.agent_service, "update_agent", AsyncMock(side_effect=_update)),
            patch(
                "registry.api.agent_routes._apply_agent_enabled_state",
                AsyncMock(side_effect=_enable),
            ),
            patch.object(proc, "_fire_webhook") as fire,
        ):
            result = await proc._do_patch(0, item, "alice")
        return result, calls, saved, fire

    async def test_metadata_merges_by_key_after_reload(self):
        result, calls, saved, _ = await self._run_patch(
            {"metadata": {"owner": "batch", "legacy_id": None}},
            stored_metadata={"team": "core", "legacy_id": "A-12"},
        )
        assert result.status == 200
        assert saved["metadata"] == {"team": "core", "owner": "batch"}
        assert calls == ["update_agent"]

    async def test_fields_then_enable_in_order(self):
        result, calls, _, fire = await self._run_patch({"description": "d", "is_enabled": True})
        assert result.status == 200
        assert calls == ["update_agent", "enable:True"]
        assert fire.call_args.args[0] == "update"

    async def test_enable_only_skips_update_and_webhook(self):
        result, calls, _, fire = await self._run_patch({"is_enabled": False})
        assert result.status == 200
        assert calls == ["enable:False"]
        fire.assert_not_called()

    async def test_enable_failure_returns_500(self):
        item = _item({"op": "patch", "path": "/agents/existing", "card": {"is_enabled": True}})
        with (
            patch.object(proc.agent_service, "get_agent_info", AsyncMock(return_value=_existing())),
            patch(
                "registry.api.agent_routes._apply_agent_enabled_state",
                AsyncMock(return_value=False),
            ),
        ):
            result = await proc._do_patch(0, item, "alice")
        assert result.status == 500
        assert result.error["code"] == "enable_failed"

    async def test_merged_metadata_over_limit_is_item_error(self):
        item = _item(
            {"op": "patch", "path": "/agents/existing", "card": {"metadata": {"b": "y" * 6000}}}
        )
        existing = _existing()
        existing.metadata = {"a": "x" * 6000}
        with patch.object(proc.agent_service, "get_agent_info", AsyncMock(return_value=existing)):
            result = await proc.process_item(0, item, "alice", True, ADMIN_PERMS)
        assert result.status == 422

    async def test_disable_requires_toggle_permission(self):
        item = _item({"op": "patch", "path": "/agents/existing", "card": {"is_enabled": False}})
        with patch.object(
            proc.agent_service, "get_agent_info", AsyncMock(return_value=_existing())
        ):
            ok, reason = await proc._authorize(item, "alice", False, ADMIN_PERMS)
        assert ok is False
        assert "toggle_agent" in reason

    async def test_reloaded_disable_without_toggle_is_refused_before_any_write(self):
        request = AgentBatchRequest(
            items=[{"op": "patch", "path": "/agents/existing", "card": {"is_enabled": False}}]
        )
        item = AgentBatchRequest(**request.model_dump(mode="json")).items[0]
        with (
            patch.object(proc.agent_service, "get_agent_info", AsyncMock(return_value=_existing())),
            patch.object(proc.agent_service, "update_agent", AsyncMock()) as update,
            patch("registry.api.agent_routes._apply_agent_enabled_state", AsyncMock()) as enable,
        ):
            result = await proc.process_item(0, item, "alice", False, ADMIN_PERMS)
        assert result.status == 403
        update.assert_not_awaited()
        enable.assert_not_awaited()

    async def test_state_change_failure_still_fires_webhook_for_saved_fields(self):
        item = _item(
            {
                "op": "patch",
                "path": "/agents/existing",
                "card": {"description": "d", "is_enabled": True},
            }
        )
        existing = _existing()
        with (
            patch.object(
                proc.agent_service, "get_agent_info", AsyncMock(side_effect=[existing, existing])
            ),
            patch.object(proc, "_validate", AsyncMock(return_value=(True, []))),
            patch.object(proc, "_run_gate", AsyncMock(return_value=(True, ""))),
            patch.object(proc.agent_service, "update_agent", AsyncMock()),
            patch(
                "registry.api.agent_routes._apply_agent_enabled_state",
                AsyncMock(return_value=False),
            ),
            patch.object(proc, "_fire_webhook") as fire,
        ):
            result = await proc._do_patch(0, item, "alice")
        assert result.status == 500
        assert "fields were saved" in result.error["message"]
        fire.assert_called_once()

    async def test_enable_only_failure_says_nothing_was_saved(self):
        item = _item({"op": "patch", "path": "/agents/existing", "card": {"is_enabled": True}})
        with (
            patch.object(proc.agent_service, "get_agent_info", AsyncMock(return_value=_existing())),
            patch(
                "registry.api.agent_routes._apply_agent_enabled_state",
                AsyncMock(return_value=False),
            ),
            patch.object(proc, "_fire_webhook") as fire,
        ):
            result = await proc._do_patch(0, item, "alice")
        assert result.status == 500
        assert result.error["message"] == "agent enabled state could not be changed"
        fire.assert_not_called()


@pytest.mark.unit
@pytest.mark.asyncio
class TestBatchLifecycleStatusPermission:
    """Batch patch and replace need change_lifecycle_status to change status (#1330)."""

    async def _authorize(self, item_data, perms, status="active", is_admin=False):
        existing = _existing()
        existing.status = status
        item = _item(item_data)
        with patch.object(proc.agent_service, "get_agent_info", AsyncMock(return_value=existing)):
            return await proc._authorize(item, "alice", is_admin, perms)

    async def test_patch_status_change_without_permission_denied(self):
        ok, reason = await self._authorize(
            {"op": "patch", "path": "/agents/existing", "card": {"status": "deprecated"}},
            ADMIN_PERMS,
        )
        assert ok is False
        assert "change_lifecycle_status" in reason

    async def test_patch_status_change_with_permission_allowed(self):
        perms = {**ADMIN_PERMS, "change_lifecycle_status": ["/agents/existing"]}
        ok, _ = await self._authorize(
            {"op": "patch", "path": "/agents/existing", "card": {"status": "deprecated"}}, perms
        )
        assert ok is True

    async def test_patch_status_change_with_name_grant_denied(self):
        # Agent grants name the path; a grant naming the agent name does not match (#2180).
        perms = {**ADMIN_PERMS, "change_lifecycle_status": ["existing-agent"]}
        ok, reason = await self._authorize(
            {"op": "patch", "path": "/agents/existing", "card": {"status": "deprecated"}}, perms
        )
        assert ok is False
        assert "change_lifecycle_status" in reason

    async def test_patch_same_status_needs_no_permission(self):
        ok, _ = await self._authorize(
            {"op": "patch", "path": "/agents/existing", "card": {"status": "Active"}}, ADMIN_PERMS
        )
        assert ok is True

    async def test_patch_without_status_needs_no_permission(self):
        ok, _ = await self._authorize(
            {"op": "patch", "path": "/agents/existing", "card": {"description": "d"}}, ADMIN_PERMS
        )
        assert ok is True

    async def test_replace_without_status_resets_to_draft_and_needs_permission(self):
        ok, reason = await self._authorize(
            {"op": "replace", "path": "/agents/existing", "card": REGISTER_CARD}, ADMIN_PERMS
        )
        assert ok is False
        assert "change_lifecycle_status" in reason

    async def test_replace_keeping_status_needs_no_permission(self):
        card = {**REGISTER_CARD, "status": "draft"}
        ok, _ = await self._authorize(
            {"op": "replace", "path": "/agents/existing", "card": card}, ADMIN_PERMS, status="draft"
        )
        assert ok is True

    async def test_admin_may_change_status(self):
        ok, _ = await self._authorize(
            {"op": "patch", "path": "/agents/existing", "card": {"status": "deprecated"}},
            {},
            is_admin=True,
        )
        assert ok is True


@pytest.mark.unit
@pytest.mark.asyncio
class TestDoDelete:
    async def test_not_found_returns_404(self):
        item = _item({"op": "delete", "path": "/agents/x"})
        with patch.object(proc.agent_service, "get_agent_info", AsyncMock(return_value=None)):
            result = await proc._do_delete(0, item, "alice")
        assert result.status == 404

    async def test_remove_failure_returns_500(self):
        item = _item({"op": "delete", "path": "/agents/existing"})
        with (
            patch.object(proc.agent_service, "get_agent_info", AsyncMock(return_value=_existing())),
            patch.object(proc.agent_service, "remove_agent", AsyncMock(return_value=False)),
        ):
            result = await proc._do_delete(0, item, "alice")
        assert result.status == 500

    async def test_success_returns_204(self):
        item = _item({"op": "delete", "path": "/agents/existing"})
        with (
            patch.object(proc.agent_service, "get_agent_info", AsyncMock(return_value=_existing())),
            patch.object(proc.agent_service, "remove_agent", AsyncMock(return_value=True)),
            patch.object(proc, "_fire_webhook") as fire,
        ):
            result = await proc._do_delete(0, item, "alice")
        assert result.status == 204
        assert fire.call_args.args[0] == "deletion"


@pytest.mark.unit
@pytest.mark.asyncio
class TestProcessItemDispatch:
    async def test_unauthorized_returns_403(self):
        item = _item({"op": "register", "card": REGISTER_CARD})
        result = await proc.process_item(0, item, "alice", False, {})
        assert result.status == 403
        assert result.error["code"] == "forbidden"

    async def test_dispatches_to_register(self):
        item = _item({"op": "register", "card": REGISTER_CARD})
        with (
            patch.object(proc, "_authorize", AsyncMock(return_value=(True, ""))),
            patch.object(
                proc, "_do_register", AsyncMock(return_value=MagicMock(status=201))
            ) as do_reg,
        ):
            result = await proc.process_item(0, item, "alice", True, ADMIN_PERMS)
        do_reg.assert_awaited_once()
        assert result.status == 201

    async def test_http_exception_captured(self):
        item = _item({"op": "delete", "path": "/agents/x"})
        with (
            patch.object(proc, "_authorize", AsyncMock(return_value=(True, ""))),
            patch.object(
                proc,
                "_do_delete",
                AsyncMock(side_effect=HTTPException(status_code=409, detail="boom")),
            ),
        ):
            result = await proc.process_item(0, item, "alice", True, ADMIN_PERMS)
        assert result.status == 409
        assert result.error["code"] == "http_exception"

    async def test_unexpected_exception_captured_as_500(self):
        item = _item({"op": "delete", "path": "/agents/x"})
        with (
            patch.object(proc, "_authorize", AsyncMock(return_value=(True, ""))),
            patch.object(proc, "_do_delete", AsyncMock(side_effect=RuntimeError("kaboom"))),
        ):
            result = await proc.process_item(0, item, "alice", True, ADMIN_PERMS)
        assert result.status == 500
        assert result.error["code"] == "internal"
        assert "kaboom" in result.error["message"]


@pytest.mark.unit
@pytest.mark.asyncio
class TestDoReplace:
    async def test_not_found_returns_404(self):
        item = _item({"op": "replace", "path": "/agents/x", "card": REGISTER_CARD})
        with patch.object(proc.agent_service, "get_agent_info", AsyncMock(return_value=None)):
            result = await proc._do_replace(0, item, "alice")
        assert result.status == 404

    async def test_success_returns_200_and_preserves_owner(self):
        item = _item({"op": "replace", "path": "/agents/existing", "card": REGISTER_CARD})
        existing = _existing(registered_by="origowner")
        captured = {}
        with (
            patch.object(
                proc.agent_service,
                "get_agent_info",
                AsyncMock(side_effect=[existing, existing]),
            ),
            patch.object(proc, "_validate", AsyncMock(return_value=(True, []))),
            patch.object(proc, "_run_gate", AsyncMock(return_value=(True, ""))),
            patch.object(
                proc.agent_service,
                "update_agent",
                AsyncMock(side_effect=lambda p, d: captured.update(d)),
            ),
            patch.object(proc, "_fire_webhook"),
        ):
            result = await proc._do_replace(0, item, "alice")
        assert result.status == 200
        # Replace preserves server-managed registered_by from the existing card.
        assert captured["registered_by"] == "origowner"

    async def test_proxied_replace_preserves_backend_for_gateway_echo(self):
        from registry.api import agent_routes
        from registry.core.config import DeploymentMode
        from registry.schemas.agent_models import AgentInterface

        gateway = "https://gw.example.com/agent/agents/existing/"
        backend = "https://example.com/new"
        existing = _existing()
        existing.url = gateway
        existing.proxy_pass_url = backend
        existing.supported_interfaces = [
            AgentInterface(url=backend, protocolBinding="JSONRPC", protocolVersion="1.0")
        ]
        item = _item(
            {
                "op": "replace",
                "path": "/agents/existing",
                "card": {
                    **REGISTER_CARD,
                    "url": gateway,
                    "supportedInterfaces": [
                        iface.model_dump() for iface in existing.supported_interfaces
                    ],
                },
            }
        )
        captured = {}
        with (
            patch.object(
                proc.agent_service, "get_agent_info", AsyncMock(side_effect=[existing, existing])
            ),
            patch.object(proc, "_validate", AsyncMock(return_value=(True, []))),
            patch.object(proc, "_run_gate", AsyncMock(return_value=(True, ""))),
            patch.object(
                proc.agent_service,
                "update_agent",
                AsyncMock(side_effect=lambda p, d: captured.update(d)),
            ),
            patch.object(proc, "_fire_webhook"),
            patch.object(agent_routes.settings, "a2a_reverse_proxy_enabled", True),
            patch.object(agent_routes.settings, "deployment_mode", DeploymentMode.WITH_GATEWAY),
            patch.object(agent_routes.settings, "registry_url", "https://gw.example.com"),
        ):
            result = await proc._do_replace(0, item, "alice")

        assert result.status == 200
        assert captured["proxy_pass_url"] == backend
        assert captured["supported_interfaces"] == [
            iface.model_dump() for iface in existing.supported_interfaces
        ]


@pytest.mark.unit
class TestBuildCardFromRequest:
    def test_register_build_uses_submitter_fields(self):
        request = _item({"op": "register", "card": REGISTER_CARD}).card
        card = proc._build_card_from_request(request, "/agents/new", existing=None)
        assert card.name == "new-agent"
        assert card.path == "/agents/new"

    def test_replace_build_preserves_server_fields_from_existing(self):
        request = _item({"op": "replace", "path": "/agents/existing", "card": REGISTER_CARD}).card
        existing = _existing(registered_by="origowner")
        existing.num_stars = 4.5
        card = proc._build_card_from_request(request, "/agents/existing", existing=existing)
        assert card.registered_by == "origowner"
        assert card.num_stars == 4.5

    @pytest.mark.parametrize(
        "stored,sent,expected",
        [(None, True, True), (False, True, True), (True, False, False), (True, None, False)],
    )
    def test_build_proxy_streaming(self, stored, sent, expected):
        """Taken from the request like is_proxied; a replace that omits it resets it (#2020)."""
        data = dict(REGISTER_CARD)
        if sent is not None:
            data["proxy_streaming"] = sent
        request = _item({"op": "register", "card": data}).card
        existing = None
        if stored is not None:
            existing = _existing()
            existing.proxy_streaming = stored
        card = proc._build_card_from_request(request, "/agents/new", existing=existing)
        assert card.proxy_streaming is expected

    def test_comma_separated_tags_split(self):
        data = {**REGISTER_CARD, "tags": "a, b, c"}
        request = _item({"op": "register", "card": data}).card
        card = proc._build_card_from_request(request, "/agents/new", existing=None)
        assert card.tags == ["a", "b", "c"]


@pytest.mark.unit
@pytest.mark.asyncio
class TestSmallHelpers:
    async def test_validate_delegates_to_validator(self):
        validation = MagicMock(is_valid=True, errors=[])
        card = _existing()
        with patch("registry.utils.agent_validator.agent_validator") as v:
            v.validate_agent_card = AsyncMock(return_value=validation)
            ok, errors = await proc._validate(card)
        assert ok is True
        # PUT parity: endpoint probing is disabled for batch validation.
        v.validate_agent_card.assert_awaited_once()
        assert v.validate_agent_card.await_args.kwargs["verify_endpoint"] is False

    async def test_run_gate_returns_allowed(self):
        gate = MagicMock(allowed=True, error_message=None)
        with patch.object(proc, "check_registration_gate", AsyncMock(return_value=gate)):
            allowed, reason = await proc._run_gate("register", {}, "/api/agents/batch")
        assert allowed is True

    async def test_run_gate_denied_returns_message(self):
        gate = MagicMock(allowed=False, error_message="blocked by policy")
        with patch.object(proc, "check_registration_gate", AsyncMock(return_value=gate)):
            allowed, reason = await proc._run_gate("register", {}, "/api/agents/batch")
        assert allowed is False
        assert reason == "blocked by policy"

    async def test_fire_webhook_creates_task(self):
        with patch.object(proc, "send_registration_webhook", AsyncMock()):
            proc._fire_webhook("registration", {"name": "x"}, "alice")
            # Give the created task a chance to run so it doesn't warn on GC.
            import asyncio

            await asyncio.sleep(0)


@pytest.mark.unit
def test_result_helper_attaches_error_only_on_failure():
    ok = proc._result(0, BatchItemOp.delete, "/agents/x", 204)
    assert ok.error is None
    bad = proc._result(1, BatchItemOp.delete, "/agents/x", 404, "not_found", "gone")
    assert bad.error == {"code": "not_found", "message": "gone"}
