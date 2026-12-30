"""Route admission for a locally scanned MCP server.

The pending id belongs to one registration or URL change. Health checks do
not clear it. A missing id means no hold, including on pre-upgrade records.
"""

from typing import Any
from uuid import uuid4

from ..core.config import settings


def hold_routes_enabled() -> bool:
    """Only wait for scans the registry will start."""
    return (
        settings.security_scan_enabled
        and settings.security_scan_on_registration
        and settings.security_scan_hold_route_enabled
    )


def new_scan_id() -> str | None:
    """Distinguish two scans even after a move from A to B and back to A."""
    return uuid4().hex if hold_routes_enabled() else None


def route_scan_pending(
    server: dict[str, Any],
) -> bool:
    """Accept either a stored document or its public projection."""
    return hold_routes_enabled() and bool(
        server.get("pending_route_scan_id") or server.get("security_scan_pending")
    )
