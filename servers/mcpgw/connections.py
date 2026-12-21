"""
Per-user OAuth connections for the Connections MCP App.

``manage_connections`` and ``disconnect_connection`` in ``server.py`` use
these helpers to turn two registry responses into one row per server:

- ``GET /api/egress-auth/available-servers``: the egress servers the caller
  can reach, with a ``connect_url`` for each ``oauth_user`` server.
- ``GET /api/egress-auth/connections``: the caller's vault entries.

Only servers whose egress mode is ``oauth_user`` are listed. PAT servers come
back from the same route but are submitted through the registry UI instead,
so they are dropped here.

The transform and validation helpers below perform no I/O, so they can be
tested without fastmcp. ``connections_app_html`` reads and caches the bundled
HTML once from disk.
"""

import re
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal, TypedDict
from urllib.parse import quote, urlsplit

CONNECTIONS_APP_URI: str = "ui://airegistry/connections"
CONNECTIONS_APP_HTML_PATH: Path = Path(__file__).resolve().parent / "apps" / "connections.html"

AVAILABLE_SERVERS_PATH: str = "/api/egress-auth/available-servers"
CONNECTIONS_PATH: str = "/api/egress-auth/connections"
PER_USER_OAUTH_MODE: str = "oauth_user"

STATUS_CONNECTED: Literal["connected"] = "connected"
STATUS_NEEDS_RECONNECT: Literal["needs_reconnect"] = "needs_reconnect"
STATUS_NOT_CONNECTED: Literal["not_connected"] = "not_connected"

ConnectionStatus = Literal["connected", "needs_reconnect", "not_connected"]
ConnectionKey = tuple[str, str]

# Vault entry status (registry EgressConnection.status) -> row status. A vault
# entry with any other status cannot serve a tool call, so it maps to
# needs_reconnect rather than connected.
VAULT_STATUS_TO_ROW_STATUS: dict[str, ConnectionStatus] = {
    "active": STATUS_CONNECTED,
    "refresh_failed": STATUS_NEEDS_RECONNECT,
}

# disconnect_connection interpolates both values into the DELETE path.
# PROVIDER_PATTERN matches the registry's provider keys. Segment validation for
# server_path admits "/name", "/team/name", "/team/service/", "/.internal", and
# "/v1..2" while refusing dot segments ("." / ".."), empty interior segments,
# percent-escapes, query/fragment delimiters, backslashes, whitespace, and
# control characters. Anchored with \Z so a trailing newline does not match.
PROVIDER_PATTERN = re.compile(r"^[a-z0-9_-]{1,64}\Z")
PATH_SEGMENT_PATTERN = re.compile(r"^[A-Za-z0-9._~-]+\Z")
MAX_SERVER_PATH_LENGTH: int = 512

LOOPBACK_HOSTS: frozenset[str] = frozenset({"localhost", "127.0.0.1", "::1"})


class OAuthServerEntry(TypedDict):
    """Validated projection of one oauth_user entry from available-servers."""

    server_path: str
    server_name: str
    provider: str
    connect_url: str


class ConnectionRow(TypedDict):
    """One per-user OAuth connection row returned by manage_connections."""

    server_path: str
    server_name: str
    provider: str
    status: ConnectionStatus
    scopes: list[str]
    expires_at: str | None
    last_refreshed_at: str | None
    connect_url: str


def _non_empty_str(
    value: Any,
) -> str | None:
    """Return ``value`` if it is a non-empty string, else None."""
    return value if isinstance(value, str) and value else None


def _string_list(
    value: Any,
) -> list[str]:
    """Return only the string items from a list, else an empty list."""
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, str) and item]


def _connection_key(
    record: dict[str, Any],
) -> ConnectionKey | None:
    """Extract the (provider, server_path) vault key from a server or connection dict."""
    provider = _non_empty_str(record.get("provider"))
    server_path = _non_empty_str(record.get("server_path"))
    if provider is None or server_path is None:
        return None
    return (provider, server_path)


def _is_expired(
    expires_at: Any,
    now: datetime,
) -> bool:
    """Return True when a non-empty expires_at timestamp is at/before ``now`` or invalid.

    A missing or empty ``expires_at`` represents a long-lived token with no
    recorded expiry and is not treated as expired. A non-empty value that
    cannot be parsed fails closed as expired so the user is offered reconnect.
    """
    if expires_at is None or expires_at == "":
        return False
    if not isinstance(expires_at, str):
        return True
    try:
        parsed = datetime.fromisoformat(expires_at)
    except ValueError:
        return True
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed <= now


def _resolve_status(
    connection: dict[str, Any] | None,
    *,
    now: datetime,
) -> ConnectionStatus:
    """Map a vault entry (or absence of one) to the row's connection status.

    Matches the registry web UI's connect dialog: a missing entry is
    ``not_connected``; an entry whose status is not ``active`` or whose
    ``expires_at`` is in the past is ``needs_reconnect``.
    """
    if connection is None:
        return STATUS_NOT_CONNECTED
    raw_status = connection.get("status")
    mapped = (
        VAULT_STATUS_TO_ROW_STATUS.get(raw_status, STATUS_NEEDS_RECONNECT)
        if isinstance(raw_status, str)
        else STATUS_NEEDS_RECONNECT
    )
    if mapped == STATUS_CONNECTED and _is_expired(connection.get("expires_at"), now):
        return STATUS_NEEDS_RECONNECT
    return mapped


def _connection_row(
    server: OAuthServerEntry,
    connection: dict[str, Any] | None,
    *,
    now: datetime,
) -> ConnectionRow:
    """Build one row from an oauth_user server and the caller's vault entry, if any."""
    status = _resolve_status(connection, now=now)
    entry = connection or {}
    connect_url = server["connect_url"]
    safe_connect_url = connect_url if is_safe_sign_in_url(connect_url) else ""
    return {
        "server_path": server["server_path"],
        "server_name": server["server_name"],
        "provider": server["provider"],
        "status": status,
        "scopes": _string_list(entry.get("scopes")),
        "expires_at": _non_empty_str(entry.get("expires_at")),
        "last_refreshed_at": _non_empty_str(entry.get("last_refreshed_at")),
        "connect_url": safe_connect_url,
    }


def is_safe_sign_in_url(
    url: Any,
) -> bool:
    """Return True only for an HTTPS URL or a loopback HTTP URL without userinfo.

    Matches the Connections App's navigation policy so non-App clients receive
    the same sign-in link guarantee in both rows and the plain-text summary.
    """
    if not isinstance(url, str) or not url:
        return False
    if any(ord(ch) <= 32 or ord(ch) == 127 for ch in url):
        return False
    try:
        parsed = urlsplit(url)
        port = parsed.port
    except ValueError:
        return False
    if port is not None and not (1 <= port <= 65535):
        return False
    if parsed.username is not None or parsed.password is not None:
        return False
    host = (parsed.hostname or "").lower()
    if not host:
        return False
    if parsed.scheme == "https":
        return True
    return parsed.scheme == "http" and host in LOOPBACK_HOSTS


def per_user_oauth_servers(
    available: Any,
) -> list[OAuthServerEntry]:
    """Keep the valid oauth_user servers from an available-servers response.

    Args:
        available: The parsed ``GET /api/egress-auth/available-servers`` body.

    Returns:
        Validated projections of entries with egress mode ``oauth_user`` and a
        connect URL. Malformed entries are skipped.

    Raises:
        ValueError: The response is not a list.
    """
    if not isinstance(available, list):
        raise ValueError("Registry returned an unexpected available-servers response")
    servers: list[OAuthServerEntry] = []
    for raw in available:
        if not isinstance(raw, dict) or raw.get("egress_auth_mode") != PER_USER_OAUTH_MODE:
            continue
        key = _connection_key(raw)
        connect_url = _non_empty_str(raw.get("connect_url"))
        if key is None or connect_url is None:
            continue
        provider, server_path = key
        server_name = _non_empty_str(raw.get("server_name")) or server_path
        servers.append(
            {
                "server_path": server_path,
                "server_name": server_name,
                "provider": provider,
                "connect_url": connect_url,
            }
        )
    return servers


def is_reachable_oauth_server(
    available: Any,
    provider: str,
    server_path: str,
) -> bool:
    """Return whether ``(provider, server_path)`` is one of the caller's oauth_user servers.

    Args:
        available: The parsed ``GET /api/egress-auth/available-servers`` body.
        provider: Target provider key.
        server_path: Target server path.

    Returns:
        True iff the pair appears in the caller's reachable ``oauth_user`` servers.

    Raises:
        ValueError: The response is not a list.
    """
    target: ConnectionKey = (provider, server_path)
    return any(
        (server["provider"], server["server_path"]) == target
        for server in per_user_oauth_servers(available)
    )


def connection_rows(
    servers: list[OAuthServerEntry],
    connections: Any,
    *,
    now: datetime | None = None,
) -> list[ConnectionRow]:
    """Join oauth_user servers with the caller's vault entries.

    A vault entry matches a server on ``(provider, server_path)``, the pair the
    vault is keyed on. Entries for any other server and malformed entries are
    ignored.

    Args:
        servers: The output of ``per_user_oauth_servers``.
        connections: The parsed ``GET /api/egress-auth/connections`` body.
        now: Optional UTC reference clock for expiry checks (defaults to now).

    Returns:
        One row per server, in the order the registry listed the servers.

    Raises:
        ValueError: The connections response is not a list.
    """
    if not isinstance(connections, list):
        raise ValueError("Registry returned an unexpected connections response")
    clock = now if now is not None else datetime.now(UTC)
    if clock.tzinfo is None:
        clock = clock.replace(tzinfo=UTC)

    by_key: dict[ConnectionKey, dict[str, Any]] = {}
    for conn in connections:
        if not isinstance(conn, dict):
            continue
        key = _connection_key(conn)
        if key is not None:
            by_key[key] = conn

    return [
        _connection_row(
            server,
            by_key.get((server["provider"], server["server_path"])),
            now=clock,
        )
        for server in servers
    ]


def connections_summary(
    rows: list[ConnectionRow],
) -> str:
    """Describe the rows in plain text for clients that cannot render the App.

    Args:
        rows: The output of ``connection_rows``.

    Returns:
        A count line, then one line per server with a validated sign-in link
        for each server that is not connected.
    """
    if not rows:
        return "None of the servers you can reach use per-user OAuth sign-in."
    connected = sum(1 for row in rows if row["status"] == STATUS_CONNECTED)
    lines = [f"{connected} of {len(rows)} per-user OAuth connections are active."]
    for row in rows:
        line = f"- {row['server_name']} ({row['server_path']}): {row['status']}"
        if row["status"] != STATUS_CONNECTED:
            connect_url = row["connect_url"]
            if is_safe_sign_in_url(connect_url):
                line += f". Sign in: {connect_url}"
            else:
                line += ". Sign-in link unavailable"
        lines.append(line)
    return "\n".join(lines)


def _validate_server_path(
    server_path: Any,
) -> str:
    """Validate a server path before interpolating it into the DELETE route.

    Preserves a single trailing slash when present so servers stored with a
    trailing slash map to their exact vault key. Rejects dot segments, empty
    interior segments, percent-escapes, query/fragment delimiters, backslashes,
    whitespace, and control characters.
    """
    if (
        not isinstance(server_path, str)
        or not server_path.startswith("/")
        or len(server_path) <= 1
        or len(server_path) > MAX_SERVER_PATH_LENGTH
    ):
        raise ValueError("server_path must be a server path such as '/atlassian'")

    body = server_path[1:]
    trailing_slash = body.endswith("/")
    stem = body[:-1] if trailing_slash else body
    if not stem:
        raise ValueError("server_path must be a server path such as '/atlassian'")

    segments = stem.split("/")
    for segment in segments:
        if not segment or segment in {".", ".."} or not PATH_SEGMENT_PATTERN.match(segment):
            raise ValueError("server_path must be a server path such as '/atlassian'")

    return body


def disconnect_path(
    provider: str,
    server_path: str,
) -> str:
    """Build the registry DELETE path for one vault entry.

    Args:
        provider: The server's egress provider, for example ``atlassian``.
        server_path: The server path, for example ``/atlassian``.

    Returns:
        ``/api/egress-auth/connections/{provider}/{server_path}``.

    Raises:
        ValueError: Either value does not match its allowed shape.
    """
    if not isinstance(provider, str) or not PROVIDER_PATTERN.match(provider):
        raise ValueError("provider must be a registry provider key such as 'atlassian'")
    body = _validate_server_path(server_path)
    encoded_path = quote(body, safe="/")
    return f"{CONNECTIONS_PATH}/{quote(provider, safe='')}/{encoded_path}"


@lru_cache(maxsize=1)
def connections_app_html() -> str:
    """Return the Connections App HTML, read once from the image.

    Raises:
        OSError: The HTML file is missing from the image.
    """
    return CONNECTIONS_APP_HTML_PATH.read_text(encoding="utf-8")
