import asyncio
import logging
from time import monotonic
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, WebSocket, WebSocketDisconnect, status

from ..auth.dependencies import browser_session_context, nginx_proxied_auth
from ..services.visibility import ServerListAccess, server_list_access
from .service import health_service

logger = logging.getLogger(__name__)

router = APIRouter()

WEBSOCKET_RECEIVE_TIMEOUT_SECONDS: float = 30.0
# How often an open health WebSocket checks that its session still exists and
# picks up changed grants.
WEBSOCKET_SESSION_RECHECK_SECONDS: float = 300.0


async def _connection_list_access(
    websocket: WebSocket,
) -> ServerListAccess | None:
    """Resolve the session behind a WebSocket and return what it may list.

    Reads the session cookie only, through browser_session_context, which
    refuses a duplicated cookie and a non-OAuth2 session. A failing scope
    lookup raises, so the caller refuses the connection rather than guessing.

    Args:
        websocket: The WebSocket whose handshake carried the session cookie.

    Returns:
        The connection's ServerListAccess, or None when there is no usable session.
    """
    user_context = await browser_session_context(websocket)
    if not user_context:
        return None
    logger.debug(f"Health WebSocket session for {user_context.get('username')}")
    return server_list_access(user_context, honor_view_all=True)


async def _refuse_handshake(
    websocket: WebSocket,
) -> None:
    """Close a WebSocket that was never accepted, so its handshake is refused.

    Args:
        websocket: The WebSocket to refuse.
    """
    try:
        await websocket.close(code=1011, reason="Health status unavailable")
    except RuntimeError:
        # Already closed or past the handshake; nothing more to send.
        logger.debug(f"Health WebSocket for {websocket.client} was already closed")


async def _serve_until_disconnect(
    websocket: WebSocket,
) -> None:
    """Hold the connection open and re-check its session every few minutes.

    Closes with 1008 when the session has ended. Otherwise stores the
    refreshed access, so a changed grant applies to the next broadcast.

    Args:
        websocket: The accepted health WebSocket.
    """
    last_check = monotonic()
    while True:
        # We don't expect messages from the client. The timeout keeps the
        # loop turning so the session re-check runs; Starlette manages
        # protocol-level keepalive (its WebSocket exposes no ping() method).
        try:
            await asyncio.wait_for(
                websocket.receive_text(),
                timeout=WEBSOCKET_RECEIVE_TIMEOUT_SECONDS,
            )
        except TimeoutError:
            pass
        if monotonic() - last_check < WEBSOCKET_SESSION_RECHECK_SECONDS:
            continue
        last_check = monotonic()
        list_access = await _connection_list_access(websocket)
        if list_access is None:
            logger.info(f"Closing health WebSocket for {websocket.client}: session ended")
            await websocket.close(code=1008, reason="Session ended")
            return
        health_service.update_websocket_access(websocket, list_access)


@router.websocket("/ws/health_status")
async def websocket_endpoint(
    websocket: WebSocket,
):
    """Stream health updates for the servers the connected user can list.

    Lists the same servers as GET /api/servers. Admins and view_all holders
    get every server.
    """
    connection_added = False
    try:
        # The browser sends its cookies with the same-origin WebSocket handshake.
        # Validate the session before accepting the connection; a session cookie
        # the handshake carries more than once is refused like a missing one.
        # The session cookie is the only credential read here: a session in the
        # URL would land in access logs, so the query string is never consulted.
        # Closing before accept refuses the handshake: the client gets HTTP 403,
        # and the 1008 code below never reaches it as a close frame.
        logger.info(f"WebSocket connection attempt from {websocket.client}")
        list_access = await _connection_list_access(websocket)
        if list_access is None:
            logger.warning(f"WebSocket refused without a valid session from {websocket.client}")
            await websocket.close(code=1008, reason="Authentication required")
            return

        connection_added = await health_service.add_websocket_connection(websocket, list_access)
        if not connection_added:
            return  # Connection rejected (server at capacity)

        await _serve_until_disconnect(websocket)

    except WebSocketDisconnect:
        logger.debug(f"WebSocket client disconnected: {websocket.client}")
    except Exception as e:
        logger.warning(f"WebSocket error for {websocket.client} type={type(e).__name__}")
        if not connection_added:
            # Fail closed: a session lookup that errors (a scope store outage,
            # for example) refuses the handshake instead of leaving it open.
            await _refuse_handshake(websocket)
    finally:
        if connection_added:
            await health_service.remove_websocket_connection(websocket)


@router.get("/ws/health_status")
async def health_status_http(
    user_context: Annotated[dict, Depends(nginx_proxied_auth)],
):
    """Return health status for the servers the caller can list.

    Lists the same servers as GET /api/servers. Admins and view_all holders
    get every server. Requires authentication, matching the WebSocket sibling,
    which validates the session cookie.
    """
    list_access = server_list_access(user_context, honor_view_all=True)
    all_health = await health_service.get_all_health_status()
    return list_access.filter_paths(all_health)


@router.get("/ws/stats")
async def websocket_stats(
    user_context: Annotated[dict, Depends(nginx_proxied_auth)],
):
    """Get WebSocket performance statistics for monitoring (admin only)."""
    if not user_context.get("is_admin"):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Administrator permissions are required for this operation",
        )
    return health_service.get_websocket_stats()
