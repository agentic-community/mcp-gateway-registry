"""
Internal API routes for virtual MCP server session management.

These endpoints are called by the nginx Lua router via ngx.location.capture
against the ``internal;``-protected ``/_internal/sessions/`` location, which
injects the shared SECRET_KEY as the ``X-Internal-Secret`` header.

IMPORTANT: the ``internal;`` nginx directive alone does NOT protect these
routes. FastAPI serves them at ``/api/internal/sessions/*``, which is matched
by the public ``/api/`` proxy location (authenticated, but reachable by any
logged-in user) and is also directly reachable on the app port. The
``validate_internal_session_secret`` dependency below is therefore the real
gate: it requires the X-Internal-Secret header that only the trusted
``/_internal/sessions/`` subrequest supplies, so requests arriving by any
other path are rejected with 403.
"""

import logging
import uuid

from fastapi import APIRouter, Depends, HTTPException

from registry.auth.internal import validate_internal_session_secret
from registry.repositories.factory import get_backend_session_repository
from registry.schemas.backend_session_models import (
    CreateClientSessionRequest,
    CreateClientSessionResponse,
    GetBackendSessionResponse,
    StoreSessionRequest,
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
)
logger = logging.getLogger(__name__)

# All session routes require the internal shared-secret header injected by the
# nginx /_internal/sessions/ location -- enforced at the router level so a newly
# added handler cannot accidentally ship without the gate.
router = APIRouter(dependencies=[Depends(validate_internal_session_secret)])


def _get_repo():
    """Get backend session repository or raise 503."""
    repo = get_backend_session_repository()
    if repo is None:
        raise HTTPException(
            status_code=503,
            detail="Backend session repository not available",
        )
    return repo


@router.get("/internal/sessions/tool-block", status_code=200)
async def get_backend_tool_block(
    server_path: str,
) -> dict[str, list[str]]:
    """Return fresh blocked tool names for a registered backing server.

    The caller groups virtual tools by their active server path. A missing
    server or unreadable overrides fail closed, including on cache hits.
    """
    from registry.repositories.factory import get_server_repository

    repo = get_server_repository()
    if not server_path.startswith("/"):
        raise HTTPException(status_code=400, detail="Invalid backend server path")
    try:
        if not await repo.get(server_path):
            raise HTTPException(status_code=404, detail="Backend server not found")
        return {"blocked_tools": sorted(await repo.get_blocked_tools(server_path))}
    except HTTPException:
        raise
    except Exception:
        logger.exception("Unable to read virtual backend tool block state")
        raise HTTPException(status_code=503, detail="Tool block state unavailable") from None


@router.post(
    "/internal/sessions/client",
    response_model=CreateClientSessionResponse,
    status_code=201,
)
async def create_client_session(
    request: CreateClientSessionRequest,
):
    """Create a new client session and return the generated session ID.

    Called by Lua router on MCP 'initialize' requests.
    Generates a vs-<uuid4> client session ID, stores it in MongoDB,
    and returns it to be set as the Mcp-Session-Id response header.
    """
    repo = _get_repo()

    client_session_id = f"vs-{uuid.uuid4().hex}"

    await repo.create_client_session(
        client_session_id=client_session_id,
        user_id=request.user_id,
        virtual_server_path=request.virtual_server_path,
    )

    logger.info(
        f"Created client session {client_session_id} "
        f"for user={request.user_id} path={request.virtual_server_path}"
    )

    return CreateClientSessionResponse(client_session_id=client_session_id)


@router.get(
    "/internal/sessions/client/{client_session_id}",
    status_code=200,
)
async def validate_client_session(
    client_session_id: str,
    user_id: str,
    virtual_server_path: str | None = None,
):
    """Validate that a client session exists and belongs to the caller.

    Returns 200 if valid, 404 if not found, expired, owned by a different user,
    or minted for a different virtual server. Also bumps last_used_at to keep
    the session alive.

    The Lua router passes the authenticated user identity via the ``user_id``
    query param and the virtual server path via ``virtual_server_path``. Binding
    validation to the owner prevents session hijacking: an authenticated client
    that presents another user's Mcp-Session-Id receives a 404 instead of
    operating on the victim's session context. Binding to the virtual server
    path stops a session minted for one virtual server being replayed against
    another.

    ``user_id`` is REQUIRED: ownership binding is the session-hijacking control,
    so a request without it must fail loudly (422) rather than silently fall
    back to existence-only validation. ``virtual_server_path`` stays optional
    (a missing path widens the match but does not drop the owner check).
    """
    repo = _get_repo()

    is_valid = await repo.validate_client_session(
        client_session_id,
        user_id=user_id,
        virtual_server_path=virtual_server_path,
    )
    if not is_valid:
        raise HTTPException(status_code=404, detail="Client session not found")

    return {"status": "valid"}


@router.get(
    "/internal/sessions/backend/{session_key:path}",
    response_model=GetBackendSessionResponse,
)
async def get_backend_session(
    session_key: str,
    user_id: str,
):
    """Look up a backend session by compound key, bound to the caller.

    The session_key is '<client_session_id>:<backend_key>'.
    Returns an initialized stateless state or backend session ID, 404 otherwise.
    Also bumps last_used_at atomically.

    The Lua router passes the authenticated user via the ``user_id`` query
    param. Binding the lookup to the owner is defense in depth (the
    client-session gate already enforces ownership upstream): a backend session
    belonging to a different user is treated as not found. ``user_id`` is
    REQUIRED so the owner check cannot be silently skipped; a request without it
    fails with 422.
    """
    repo = _get_repo()

    # Split compound key at first ':'
    parts = session_key.split(":", 1)
    if len(parts) != 2:
        raise HTTPException(
            status_code=400,
            detail="Invalid session key format. Expected '<client_session_id>:<backend_key>'",
        )

    client_session_id, backend_key = parts

    backend_session = await repo.get_backend_session(
        client_session_id=client_session_id,
        backend_key=backend_key,
        user_id=user_id,
    )

    if backend_session is None:
        raise HTTPException(status_code=404, detail="Backend session not found")

    if len(backend_session) == 3:
        backend_session_id, stateless, protocol_version = backend_session
    else:
        protocol_version = None
        backend_session_id, stateless = backend_session
    return GetBackendSessionResponse(
        backend_session_id=backend_session_id,
        stateless=stateless,
        protocol_version=protocol_version,
    )


@router.put(
    "/internal/sessions/backend/{session_key:path}",
    status_code=200,
)
async def store_backend_session(
    session_key: str,
    request: StoreSessionRequest,
):
    """Store or update a backend session.

    The session_key is '<client_session_id>:<backend_key>'.
    Upserts the session document in MongoDB.
    """
    repo = _get_repo()

    # Split compound key at first ':'
    parts = session_key.split(":", 1)
    if len(parts) != 2:
        raise HTTPException(
            status_code=400,
            detail="Invalid session key format. Expected '<client_session_id>:<backend_key>'",
        )

    client_session_id, backend_key = parts

    if request.client_session_id != client_session_id:
        raise HTTPException(status_code=400, detail="Client session ID does not match session key")

    await repo.store_backend_session(
        client_session_id=client_session_id,
        backend_key=backend_key,
        backend_session_id=request.backend_session_id,
        user_id=request.user_id,
        virtual_server_path=request.virtual_server_path,
        stateless=request.stateless,
        protocol_version=request.protocol_version,
    )

    return {"status": "stored"}


@router.delete(
    "/internal/sessions/backend/{session_key:path}",
    status_code=200,
)
async def delete_backend_session(
    session_key: str,
    user_id: str,
):
    """Delete a stale backend session.

    Called by Lua router when a backend rejects a cached session ID
    (e.g., after backend restart). The router will then re-initialize.

    The router passes the authenticated user via the ``user_id`` query param so
    the delete is scoped to the owner (defense in depth, symmetric with the GET
    lookup). ``user_id`` is REQUIRED so the scope cannot be silently dropped; a
    request without it fails with 422.
    """
    repo = _get_repo()

    # Split compound key at first ':'
    parts = session_key.split(":", 1)
    if len(parts) != 2:
        raise HTTPException(
            status_code=400,
            detail="Invalid session key format. Expected '<client_session_id>:<backend_key>'",
        )

    client_session_id, backend_key = parts

    await repo.delete_backend_session(
        client_session_id=client_session_id,
        backend_key=backend_key,
        user_id=user_id,
    )

    return {"status": "deleted"}
