"""Admin routes that report and set who owns registry records.

Every route is admin-only, and every mutation carries the CSRF check the
sibling admin routes use. Each write is recorded in the audit log with the
account id it set, the previous one and the admin's reason. See
docs/asset-ownership.md.
"""

import logging
from typing import Annotated, Any

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Query,
    Request,
    status,
)

from ..audit.context import set_audit_action
from ..auth.csrf import verify_csrf_token_flexible
from ..auth.dependencies import nginx_proxied_auth
from ..schemas.ownership_models import (
    BulkApplyRequest,
    BulkApplyResponse,
    BulkOwnerRequest,
    BulkPreviewResponse,
    ChangeOwnerRequest,
    OwnershipReport,
    OwnershipStateValue,
    OwnerUpdateResponse,
    ReportEntityType,
    SetOwnerIdRequest,
    WritableEntityType,
)
from ..services import ownership_service
from ..services.ownership_service import OwnershipError

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/admin/ownership", tags=["Ownership Admin"])

REPORT_DEFAULT_LIMIT: int = 100
REPORT_MAX_LIMIT: int = 500


def _require_admin(
    user_context: dict,
) -> None:
    """Refuse anyone but an admin. The read-only admin grant is not enough."""
    if not user_context.get("is_admin"):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Administrator permissions are required for this operation",
        )


def _http_error(
    exc: OwnershipError,
) -> HTTPException:
    """Turn a service refusal into its HTTP response."""
    return HTTPException(status_code=exc.status_code, detail=exc.detail)


def _audit_owner_write(
    request: Request,
    entity_type: str,
    path: str,
    description: str,
    metadata: dict[str, Any],
) -> None:
    """Record one ownership write in the audit log."""
    set_audit_action(
        request,
        operation="update",
        resource_type=entity_type,
        resource_id=path,
        description=description,
        metadata=metadata,
    )


@router.get("/report", response_model=OwnershipReport)
async def ownership_report(
    user_context: Annotated[dict, Depends(nginx_proxied_auth)],
    entity_type: Annotated[ReportEntityType | None, Query()] = None,
    state: Annotated[OwnershipStateValue | None, Query()] = None,
    check_users: Annotated[bool, Query()] = False,
    limit: Annotated[int, Query(ge=1, le=REPORT_MAX_LIMIT)] = REPORT_DEFAULT_LIMIT,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> OwnershipReport:
    """Report every record's ownership state, legacy records ranked first.

    ``check_users=true`` compares legacy owner names with the identity
    provider's user list. That read never changes a record.
    """
    _require_admin(user_context)
    try:
        return await ownership_service.build_ownership_report(
            entity_type=entity_type,
            state=state,
            check_users=check_users,
            limit=limit,
            offset=offset,
        )
    except OwnershipError as exc:
        raise _http_error(exc) from exc


@router.post("/bulk/preview", response_model=BulkPreviewResponse)
async def ownership_bulk_preview(
    payload: BulkOwnerRequest,
    user_context: Annotated[dict, Depends(nginx_proxied_auth)],
    _csrf: Annotated[None, Depends(verify_csrf_token_flexible)] = None,
) -> BulkPreviewResponse:
    """List the legacy records one owner name covers. Writes nothing."""
    _require_admin(user_context)
    try:
        return await ownership_service.preview_bulk_owner(payload)
    except OwnershipError as exc:
        raise _http_error(exc) from exc


@router.post("/bulk/apply", response_model=BulkApplyResponse)
async def ownership_bulk_apply(
    payload: BulkApplyRequest,
    request: Request,
    user_context: Annotated[dict, Depends(nginx_proxied_auth)],
    _csrf: Annotated[None, Depends(verify_csrf_token_flexible)] = None,
) -> BulkApplyResponse:
    """Set the owner id on exactly the records the preview listed.

    Returns 409 and writes nothing when the set changed since the preview.
    """
    _require_admin(user_context)
    try:
        result = await ownership_service.apply_bulk_owner(
            payload,
            admin_username=str(user_context.get("username") or ""),
        )
    except OwnershipError as exc:
        raise _http_error(exc) from exc
    applied = [
        {"entity_type": item.entity_type, "path": item.path}
        for item in result.results
        if item.result == "applied"
    ]
    _audit_owner_write(
        request,
        entity_type="ownership",
        path=payload.owner_name,
        description=f"Owner set in bulk on {result.applied} records",
        metadata={
            "source": "bulk",
            "previous_owner_id": None,
            "owner_id": payload.owner_id,
            "owner_provider": payload.owner_provider,
            "owner_name": payload.owner_name,
            "reason": payload.reason,
            "applied": applied,
            "skipped_changed": result.skipped_changed,
        },
    )
    return result


@router.put(
    "/{entity_type}/{path:path}/owner-id",
    response_model=OwnerUpdateResponse,
)
async def ownership_set_owner_id(
    entity_type: WritableEntityType,
    path: str,
    payload: SetOwnerIdRequest,
    request: Request,
    user_context: Annotated[dict, Depends(nginx_proxied_auth)],
    _csrf: Annotated[None, Depends(verify_csrf_token_flexible)] = None,
) -> OwnerUpdateResponse:
    """Set the owner id of one record that has none, keeping its owner name."""
    _require_admin(user_context)
    try:
        result = await ownership_service.set_record_owner_id(
            entity_type,
            path,
            payload,
            admin_username=str(user_context.get("username") or ""),
        )
    except OwnershipError as exc:
        raise _http_error(exc) from exc
    _audit_owner_write(
        request,
        entity_type=entity_type,
        path=result.path,
        description="Owner set",
        metadata={
            "source": "record",
            "previous_owner_id": result.previous_owner_id,
            "owner_id": result.owner_id,
            "owner_provider": result.owner_provider,
            "reason": payload.reason,
        },
    )
    return result


@router.put("/{entity_type}/{path:path}", response_model=OwnerUpdateResponse)
async def ownership_change_owner(
    entity_type: WritableEntityType,
    path: str,
    payload: ChangeOwnerRequest,
    request: Request,
    user_context: Annotated[dict, Depends(nginx_proxied_auth)],
    _csrf: Annotated[None, Depends(verify_csrf_token_flexible)] = None,
) -> OwnerUpdateResponse:
    """Give one record to another account: owner id, provider and name."""
    _require_admin(user_context)
    try:
        result = await ownership_service.change_record_owner(
            entity_type,
            path,
            payload,
            admin_username=str(user_context.get("username") or ""),
        )
    except OwnershipError as exc:
        raise _http_error(exc) from exc
    _audit_owner_write(
        request,
        entity_type=entity_type,
        path=result.path,
        description="Owner changed",
        metadata={
            "source": "change",
            "previous_owner_id": result.previous_owner_id,
            "previous_owner_name": result.previous_owner_name,
            "owner_id": result.owner_id,
            "owner_provider": result.owner_provider,
            "owner_name": result.owner_name,
            "reason": payload.reason,
        },
    )
    return result
