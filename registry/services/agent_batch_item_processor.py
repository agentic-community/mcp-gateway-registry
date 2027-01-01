"""
Per-item processor for agent batch jobs (issue #956).

Runs one batch item (register / patch / replace / delete) through the same
authorization, registration-gate, validation, persistence, search-index, and
webhook steps the single-card HTTP handlers use. Each item's outcome is
captured into an AgentBatchItemResult so one failing item never aborts a job.

The processor runs inside the batch worker, outside any HTTP request, so it
cannot rebuild a user_context from scopes. Instead it consumes the submitter's
authorization snapshot (is_admin + ui_permissions) captured on the job at
submit time.
"""

import asyncio
import logging
from typing import Any

from fastapi import HTTPException

from ..auth.ownership import (
    OWNER_ID_FIELD,
    is_external_record,
    legacy_owner_name,
    owner_matches,
)
from ..schemas.agent_models import (
    REGISTRANT_ONLY_FIELDS,
    AgentBatchItem,
    AgentBatchItemResult,
    AgentCard,
    AgentInterface,
    BatchItemOp,
    _DeleteItem,
    _PatchItem,
    _RegisterItem,
    _ReplaceItem,
)
from .agent_service import agent_service
from .lifecycle_events import user_can_change_lifecycle_status
from .registration_gate_service import check_registration_gate
from .webhook_service import send_registration_webhook

logger = logging.getLogger(__name__)


def _result(
    index: int,
    op: BatchItemOp,
    path: str | None,
    status: int,
    code: str | None = None,
    message: str | None = None,
) -> AgentBatchItemResult:
    """Build an AgentBatchItemResult, attaching an error block for failures."""
    error = None
    if status >= 400:
        error = {"code": code or "error", "message": message or ""}
    return AgentBatchItemResult(index=index, op=op, path=path, status=status, error=error)


def _submitter_owns_agent(
    existing: Any,
    submitted_by: str,
    submitter_owner_id: str | None,
) -> bool:
    """Return True when the job's submitter owns the stored agent.

    The worker has no request context, so the job's persisted submitter fields
    stand in for the caller: ``submitter_owner_id`` against the agent's
    ``owner_id``, or, for an agent with no ``owner_id``, ``submitted_by``
    against its ``registered_by`` as OWNERSHIP_ID_MATCH_MODE allows.
    """
    if is_external_record(existing):
        return False
    return owner_matches(
        getattr(existing, OWNER_ID_FIELD, None),
        legacy_owner_name(existing),
        submitter_owner_id,
        submitted_by,
        entity_type="agent",
        path=str(getattr(existing, "path", "") or ""),
        action="modify",
    )


async def _authorize(
    item: AgentBatchItem,
    submitted_by: str,
    is_admin: bool,
    ui_permissions: dict[str, list[str]],
    submitter_owner_id: str | None = None,
) -> tuple[bool, str]:
    """Re-authorize a batch item using the submitter's persisted permissions.

    Mirrors the single-card handlers EXACTLY, via the canonical asset-permission
    helper so the batch path can never diverge from them again:

    - register: publish_agent.
    - patch/replace: modify_agent scope AND (admin OR owner), plus
      change_lifecycle_status when the item changes the lifecycle status.
    - patch with is_enabled: toggle_agent scope as well.
    - delete:        delete_agent scope AND (admin OR owner).

    The scope half routes through ``user_has_asset_permission("agent", ...)`` (the
    same map the HTTP handlers use), so a sibling family's scope (e.g.
    modify_service) can never satisfy an agent op here. The previous bug where
    batch patch/replace accepted modify_service and batch delete required no
    delete_agent scope at all (owner-or-admin only, bypassing the single-card
    gate). ``user_has_asset_permission`` reads only is_admin + ui_permissions, so
    the submitter's persisted snapshot is packaged into a minimal context.
    """
    from ..auth.asset_permissions import user_has_asset_permission

    if item.op == BatchItemOp.register:
        if not ui_permissions.get("publish_agent"):
            return False, "publish_agent permission required"
        return True, ""

    existing = await agent_service.get_agent_info(item.path)
    if not existing:
        return False, f"agent not found at '{item.path}'"

    sync_metadata = existing.sync_metadata or {}
    if sync_metadata.get("is_federated") or sync_metadata.get("is_read_only"):
        source_peer = sync_metadata.get("source_peer_id", "unknown peer registry")
        return False, f"agent is synced from {source_peer} and cannot be modified locally"

    # Scope half: the canonical per-action agent scope for this specific agent.
    ctx = {"is_admin": is_admin, "ui_permissions": ui_permissions}
    action = "delete" if item.op == BatchItemOp.delete else "modify"
    if not user_has_asset_permission(
        "agent", action, existing.name, ctx, resource_path=existing.path
    ):
        return False, f"{action}_agent permission required for {existing.name}"

    # A patch that sets the enabled state also needs the toggle permission, as
    # single-card PATCH does (issue #2178). A None value means "not supplied"
    # in batch items, which are reloaded from MongoDB with every field set.
    wants_toggle = item.op == BatchItemOp.patch and item.card.is_enabled is not None
    if wants_toggle and not user_has_asset_permission(
        "agent", "toggle", existing.name, ctx, resource_path=existing.path
    ):
        return False, f"toggle_agent permission required for {existing.name}"

    # Ownership half: admins bypass; otherwise the submitter must own the agent.
    if not is_admin and not _submitter_owns_agent(existing, submitted_by, submitter_owner_id):
        verb = "delete" if item.op == BatchItemOp.delete else "modify"
        return False, f"you can only {verb} agents you registered"

    # Lifecycle status changes need change_lifecycle_status, as single-card
    # PATCH and PUT require (issue #1330). Batch skipped this check before.
    if _changes_lifecycle_status(item, existing) and not user_can_change_lifecycle_status(
        existing.name, ctx, existing.path
    ):
        return False, f"change_lifecycle_status permission required for {existing.name}"

    return True, ""


def _changes_lifecycle_status(
    item: AgentBatchItem,
    existing: AgentCard,
) -> bool:
    """Whether a patch or replace item would change the agent's lifecycle status.

    Mirrors ``_check_agent_lifecycle_status_permission`` in agent_routes: the
    comparison is case-insensitive and a missing status counts as "active". A
    patch keeps the stored status unless it sends one; a replace always sets
    the request's status, which defaults to "draft" as in PUT.
    """
    if item.op == BatchItemOp.patch:
        requested = item.card.status
        if requested is None:
            return False
    elif item.op == BatchItemOp.replace:
        requested = item.card.status
    else:
        return False
    old_status = (existing.status or "active").lower()
    new_status = (requested or "active").lower()
    return new_status != old_status


async def _validate(agent_card: AgentCard) -> tuple[bool, Any]:
    """Validate a built AgentCard without probing the endpoint (PUT parity)."""
    from ..utils.agent_validator import agent_validator

    result = await agent_validator.validate_agent_card(agent_card, verify_endpoint=False)
    return result.is_valid, result.errors


async def _run_gate(operation: str, payload: dict, source_api: str) -> tuple[bool, str]:
    """Run the registration gate for a batch item (no request headers)."""
    gate_result = await check_registration_gate(
        asset_type="agent",
        operation=operation,
        source_api=source_api,
        registration_payload=payload,
        raw_headers=[],
    )
    return gate_result.allowed, gate_result.error_message or "registration gate denied"


def _fire_webhook(event_type: str, card: dict, performed_by: str) -> None:
    """Fire a registration webhook fire-and-forget."""
    asyncio.create_task(
        send_registration_webhook(
            event_type=event_type,
            registration_type="agent",
            card_data=card,
            performed_by=performed_by,
        )
    )


def _build_card_from_request(request, path: str, existing: AgentCard | None) -> AgentCard:
    """Build an AgentCard from an AgentRegistrationRequest.

    Mirrors the construction in the register/PUT handlers. When `existing` is
    provided (replace), server-managed fields are preserved from it.
    """
    from ..schemas.agent_models import AgentProvider

    tag_list = [t.strip() for t in request.tags.split(",") if t.strip()]

    external_tag_list: list[str] = []
    if request.external_tags:
        if isinstance(request.external_tags, str):
            external_tag_list = [t.strip() for t in request.external_tags.split(",") if t.strip()]
        elif isinstance(request.external_tags, list):
            external_tag_list = [t.strip() for t in request.external_tags if t.strip()]

    provider_obj = None
    if request.provider:
        provider_obj = AgentProvider(
            organization=request.provider.get("organization", ""),
            url=request.provider.get("url", ""),
        )

    optional_kwargs: dict[str, Any] = {}
    if request.security_requirements:
        optional_kwargs["security_requirements"] = request.security_requirements
    if request.signatures:
        optional_kwargs["signatures"] = request.signatures
    if request.default_input_modes:
        optional_kwargs["default_input_modes"] = request.default_input_modes
    if request.default_output_modes:
        optional_kwargs["default_output_modes"] = request.default_output_modes
    if request.supported_interfaces:
        optional_kwargs["supported_interfaces"] = [
            AgentInterface(**iface) for iface in request.supported_interfaces
        ]

    capabilities = dict(request.capabilities) if request.capabilities else {}
    if request.streaming and "streaming" not in capabilities:
        capabilities["streaming"] = request.streaming
    if capabilities:
        optional_kwargs["capabilities"] = capabilities

    if existing is not None:
        # Replace: preserve server-managed fields from the existing card.
        optional_kwargs.update(
            registered_by=existing.registered_by,
            registered_at=existing.registered_at,
            is_enabled=existing.is_enabled,
            num_stars=existing.num_stars,
            rating_details=existing.rating_details,
            ans_metadata=existing.ans_metadata,
            health_status=existing.health_status,
            last_health_check=existing.last_health_check,
            sync_metadata=existing.sync_metadata,
            source=existing.source,
        )
        if request.metadata:
            optional_kwargs["metadata"] = request.metadata
        elif existing.metadata:
            optional_kwargs["metadata"] = existing.metadata

    return AgentCard(
        protocol_version=request.protocol_version,
        name=request.name,
        description=request.description,
        url=request.url,
        path=path,
        version=request.version,
        status=request.status,
        provider=provider_obj,
        security_schemes=request.security_schemes or {},
        skills=request.skills or [],
        tags=tag_list,
        license=request.license,
        visibility=request.visibility,
        allowed_groups=request.allowed_groups,
        trust_level=request.trust_level,
        supported_protocol=request.supported_protocol,
        external_tags=external_tag_list,
        # Gateway-proxy opt-in — forward from the request so batch register/replace
        # match the single-agent path (validated + pinned in agent_service). Without
        # these, the mixin defaults silently drop the opt-in (feature loss).
        is_proxied=request.is_proxied,
        proxy_target_url=request.proxy_target_url,
        proxy_streaming=request.proxy_streaming,
        **optional_kwargs,
    )


async def _do_register(
    index: int,
    item: _RegisterItem,
    submitted_by: str,
    submitter_owner_id: str | None = None,
    submitter_owner_provider: str | None = None,
) -> AgentBatchItemResult:
    """Register a new agent (POST /api/agents/register parity).

    The new card's owner fields are the job's submitter fields, recorded at
    submit time from the submitter's request.
    """
    from ..api.agent_routes import _apply_a2a_reverse_proxy_split, _normalize_path

    request = item.card
    path = _normalize_path(request.path, request.name)

    if await agent_service.get_agent_info(path):
        return _result(index, item.op, path, 409, "conflict", f"path '{path}' already exists")

    # _build_card_from_request can raise (e.g. a malformed supportedInterfaces
    # entry fails AgentInterface construction) on genuinely bad client input,
    # which must come back as a 422 validation error, not an unhandled
    # exception reported as a 500. Narrowed to ValueError (pydantic's
    # ValidationError is a ValueError subclass) rather than bare Exception;
    # unlike _do_replace's sibling try/except below, this one deliberately
    # does NOT catch arbitrary exceptions, so a genuine programming/
    # infrastructure failure here still surfaces as the outer handler's 500,
    # instead of being misreported as a client input error.
    try:
        card = _build_card_from_request(request, path, existing=None)
    except ValueError as e:
        return _result(index, item.op, path, 422, "validation_error", str(e))
    card.registered_by = submitted_by
    card.owner_id = submitter_owner_id
    card.owner_provider = submitter_owner_provider

    is_valid, errors = await _validate(card)
    if not is_valid:
        return _result(index, item.op, path, 422, "validation_error", str(errors))

    allowed, reason = await _run_gate(
        "register", request.model_dump(mode="json"), "/api/agents/batch"
    )
    if not allowed:
        return _result(index, item.op, path, 403, "gate_denied", reason)

    # Reverse-proxy split, same as the single-card register path: in with-gateway
    # mode advertise the gateway url and keep the backend in proxy_pass_url (no-op
    # in registry-only mode). Without this a batch-registered proxied agent would
    # persist the backend as its top-level url AND never get proxy_pass_url, so
    # the read-time backend projection (keyed on proxy_pass_url) could not fire.
    try:
        _apply_a2a_reverse_proxy_split(card, path)
    except ValueError as e:
        return _result(index, item.op, path, 422, "validation_error", str(e))

    await agent_service.register_agent(card)

    from ..repositories.factory import get_search_repository

    search_repo = get_search_repository()
    is_enabled = await agent_service.is_agent_enabled(path)
    await search_repo.index_agent(path, card, is_enabled)

    _fire_webhook("registration", card.model_dump(mode="json"), submitted_by)
    return _result(index, item.op, path, 201)


async def _do_patch(
    index: int,
    item: _PatchItem,
    submitted_by: str,
) -> AgentBatchItemResult:
    """Apply a JSON Merge Patch to an existing agent (PATCH parity).

    ``metadata`` merges per RFC 7396 and ``is_enabled`` goes through the toggle
    logic after the fields are saved, as in single-card PATCH (issue #2178).
    ``_authorize`` has already checked the toggle permission.
    """
    from ..api.agent_routes import (
        _apply_agent_enabled_state,
        _normalize_path,
        _split_agent_patch,
    )

    path = _normalize_path(item.path)
    existing = await agent_service.get_agent_info(path)
    if not existing:
        return _result(index, item.op, path, 404, "not_found", f"agent not found at '{path}'")

    # Merge only the fields the caller actually supplied. We cannot rely on
    # exclude_unset here: the job (and its patch items) is persisted to and
    # reloaded from MongoDB before the worker runs, and a model rebuilt from a
    # full dict has every field marked "set". Since AgentCardPatch cannot
    # express an explicit null (RFC 7396 null-to-delete is unsupported), a None
    # value is unambiguously "field absent", so dropping None reconstructs the
    # caller's intent whether the item is fresh or reloaded.
    patch_dict = {
        key: value
        for key, value in item.card.model_dump(by_alias=False).items()
        if value is not None
    }
    if not patch_dict:
        return _result(index, item.op, path, 400, "empty_patch", "empty patch body")

    fields, enabled = _split_agent_patch(existing, patch_dict)
    if fields:
        error = await _save_patch_fields(index, item, path, existing, fields)
        if error is not None:
            return error

    state_changed = True
    if enabled is not None:
        state_changed = await _apply_agent_enabled_state(path, enabled)

    # Fired after the state change so the payload carries the new enabled state,
    # and whenever fields were saved, even if the state change then failed.
    if fields:
        updated = await agent_service.get_agent_info(path)
        if updated:
            _fire_webhook("update", updated.model_dump(mode="json"), submitted_by)

    if not state_changed:
        if fields:
            message = "agent fields were saved but its enabled state could not be changed"
        else:
            message = "agent enabled state could not be changed"
        return _result(index, item.op, path, 500, "enable_failed", message)
    return _result(index, item.op, path, 200)


async def _save_patch_fields(
    index: int,
    item: _PatchItem,
    path: str,
    existing: AgentCard,
    fields: dict[str, Any],
) -> AgentBatchItemResult | None:
    """Validate and persist a batch patch's field changes.

    Returns an error result, or None when the fields were saved.
    """
    from ..api.agent_routes import _apply_a2a_reverse_proxy_split

    merged_dict = {**existing.model_dump(), **fields}
    try:
        merged = AgentCard(**merged_dict)
    except Exception as e:
        return _result(index, item.op, path, 422, "validation_error", str(e))

    for field in REGISTRANT_ONLY_FIELDS:
        setattr(merged, field, getattr(existing, field))

    is_valid, errors = await _validate(merged)
    if not is_valid:
        return _result(index, item.op, path, 422, "validation_error", str(errors))

    allowed, reason = await _run_gate("update", merged.model_dump(mode="json"), "/api/agents/batch")
    if not allowed:
        return _result(index, item.op, path, 403, "gate_denied", reason)

    # Re-apply the reverse-proxy split on the write path (parity with single-card
    # PATCH) so an edit that changes url cannot desync the advertised gateway url
    # from the stored backend; no-op in registry-only mode.
    try:
        _apply_a2a_reverse_proxy_split(merged, path)
        await agent_service.update_agent(path, merged.model_dump())
    except ValueError as e:
        return _result(index, item.op, path, 422, "validation_error", str(e))
    return None


async def _do_replace(
    index: int,
    item: _ReplaceItem,
    submitted_by: str,
) -> AgentBatchItemResult:
    """Fully replace an existing agent card (PUT parity)."""
    from ..api.agent_routes import (
        _apply_a2a_reverse_proxy_split,
        _normalize_path,
        _restore_proxied_agent_on_replace,
    )

    path = _normalize_path(item.path)
    existing = await agent_service.get_agent_info(path)
    if not existing:
        return _result(index, item.op, path, 404, "not_found", f"agent not found at '{path}'")

    try:
        card = _build_card_from_request(item.card, path, existing=existing)
        _restore_proxied_agent_on_replace(card, existing, path)
    except Exception as e:
        return _result(index, item.op, path, 422, "validation_error", str(e))

    is_valid, errors = await _validate(card)
    if not is_valid:
        return _result(index, item.op, path, 422, "validation_error", str(errors))

    allowed, reason = await _run_gate(
        "update", item.card.model_dump(mode="json"), "/api/agents/batch"
    )
    if not allowed:
        return _result(index, item.op, path, 403, "gate_denied", reason)

    # Reverse-proxy split, same as the single-card PUT path; no-op in
    # registry-only mode.
    try:
        _apply_a2a_reverse_proxy_split(card, path)
        await agent_service.update_agent(path, card.model_dump())
    except ValueError as e:
        return _result(index, item.op, path, 422, "validation_error", str(e))

    updated = await agent_service.get_agent_info(path)
    _fire_webhook("update", updated.model_dump(mode="json"), submitted_by)
    return _result(index, item.op, path, 200)


async def _do_delete(
    index: int,
    item: _DeleteItem,
    submitted_by: str,
) -> AgentBatchItemResult:
    """Delete an existing agent (DELETE parity)."""
    from ..api.agent_routes import _normalize_path

    path = _normalize_path(item.path)
    existing = await agent_service.get_agent_info(path)
    if not existing:
        return _result(index, item.op, path, 404, "not_found", f"agent not found at '{path}'")

    success = await agent_service.remove_agent(path)
    if not success:
        return _result(index, item.op, path, 500, "internal", "failed to delete agent")

    from ..repositories.factory import get_search_repository

    search_repo = get_search_repository()
    await search_repo.remove_entity(path)

    _fire_webhook("deletion", existing.model_dump(mode="json"), submitted_by)
    return _result(index, item.op, path, 204)


async def process_item(
    index: int,
    item: AgentBatchItem,
    submitted_by: str,
    is_admin: bool,
    ui_permissions: dict[str, list[str]],
    submitter_owner_id: str | None = None,
    submitter_owner_provider: str | None = None,
) -> AgentBatchItemResult:
    """Authorize and run a single batch item, capturing any error as a result.

    ``submitter_owner_id`` and ``submitter_owner_provider`` are the job's
    submitter fields; a registered agent records them as its owner fields.
    """
    try:
        ok, reason = await _authorize(
            item,
            submitted_by,
            is_admin,
            ui_permissions,
            submitter_owner_id=submitter_owner_id,
        )
        if not ok:
            path = getattr(item, "path", None)
            return _result(index, item.op, path, 403, "forbidden", reason)

        if item.op == BatchItemOp.register:
            return await _do_register(
                index,
                item,
                submitted_by,
                submitter_owner_id=submitter_owner_id,
                submitter_owner_provider=submitter_owner_provider,
            )
        if item.op == BatchItemOp.patch:
            return await _do_patch(index, item, submitted_by)
        if item.op == BatchItemOp.replace:
            return await _do_replace(index, item, submitted_by)
        if item.op == BatchItemOp.delete:
            return await _do_delete(index, item, submitted_by)

        path = getattr(item, "path", None)
        return _result(index, item.op, path, 400, "unknown_op", f"unsupported op: {item.op}")
    except HTTPException as e:
        path = getattr(item, "path", None)
        return _result(index, item.op, path, e.status_code, "http_exception", str(e.detail))
    except Exception as e:
        logger.exception(f"Batch item {index} failed")
        path = getattr(item, "path", None)
        return _result(index, item.op, path, 500, "internal", str(e))
