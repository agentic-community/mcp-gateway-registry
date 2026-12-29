"""Shared visibility helpers used by the search route and the
duplicate-check service.

These helpers were previously defined as private functions inside
``registry/api/search_routes.py``. Moving them here lets services
import them without crossing back into the API layer (which would
create a circular import — search_routes imports services).

Each helper returns True iff the caller is allowed to *view* the
entity, given the visibility metadata of that entity and the
caller's auth context (``is_admin``, ``accessible_*`` scope lists,
``username``, ``groups``).
"""

import logging
from collections.abc import Mapping, Sequence
from typing import Any
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field

from ..auth.asset_permissions import can_view_all
from ..auth.ownership import (
    is_owner,
    is_owner_or_admin,
    owner_fields_match,
)
from ..core.config import DeploymentMode, settings
from ..exceptions import UrlValidationError
from ..schemas.agent_models import AgentInterface
from ..utils.url_guard import normalize_url_identity

logger = logging.getLogger(__name__)

# Internal backend-connection fields that must never reach a non-admin caller in
# with-gateway mode: the raw upstream URL and any explicit endpoint override the
# registry proxies on the user's behalf. Non-admins reach servers through the
# gateway, so exposing these maps the internal network. In registry-only mode
# there is no gateway, so users legitimately need the URL to connect directly
# and these are NOT stripped.
_BACKEND_URL_FIELDS: tuple[str, ...] = (
    "proxy_pass_url",
    "mcp_endpoint",
    "sse_endpoint",
)


def _string_grants(
    value: object,
) -> list[str]:
    """Return the string entries of a grant list.

    A value that is not a list counts as no grant, and a non-string entry is
    dropped, so a malformed context lists less, never more.

    Args:
        value: A grant list from a user context, or anything else.

    Returns:
        The string entries, in order.
    """
    if not isinstance(value, list):
        return []
    return [entry for entry in value if isinstance(entry, str)]


def should_redact_backend_urls(
    user_context: dict | None,
) -> bool:
    """Return True when internal backend URLs must be stripped for this caller.

    Single source of truth for the redaction decision enforced by the server
    read endpoints (``GET /servers``, ``GET /servers/{path}``,
    ``GET /servers/{path}/versions``, ``server.json``) and semantic search.

    Fails closed: an admin sees the raw URLs, and in registry-only mode every
    caller needs the URL to connect directly (no gateway to proxy through). In
    every other case — including a missing/empty ``user_context`` — the backend
    URLs are redacted.

    Args:
        user_context: Authenticated user context, or None if auth is absent.

    Returns:
        True if backend URL fields should be removed before returning the
        response; False only for admins or when running in registry-only mode.
    """
    if user_context and user_context.get("is_admin"):
        return False
    if settings.deployment_mode == DeploymentMode.REGISTRY_ONLY:
        return False
    return True


def redact_server_backend_fields(
    server_dict: dict,
) -> dict:
    """Strip internal backend URL fields from a flat server/version dict in place.

    Removes ``proxy_pass_url``, ``mcp_endpoint`` and ``sse_endpoint`` from the
    top-level dict and, if present, from each entry of an embedded ``versions``
    list. Mutates and returns the same dict so callers can chain. This mirrors
    the ``proxy_pass_url`` stripping in ``GET /servers/{path}`` but also covers
    the endpoint-override fields and per-version URLs that other read surfaces
    expose.

    Callers MUST gate this behind :func:`should_redact_backend_urls`; this
    function performs no authorization decision of its own.

    Args:
        server_dict: A server or version dict to redact in place.

    Returns:
        The same dict, with backend URL fields removed.
    """
    for field in _BACKEND_URL_FIELDS:
        server_dict.pop(field, None)

    versions = server_dict.get("versions")
    if isinstance(versions, list):
        for version in versions:
            if isinstance(version, dict):
                for field in _BACKEND_URL_FIELDS:
                    version.pop(field, None)

    return server_dict


def redact_oauth_config_for_non_owner(
    server_dict: dict,
    user_context: dict | None,
) -> dict:
    """Strip the backend-OAuth and discovery-identity config blocks in place unless
    the caller owns the server (or is an admin).

    ``backend_oauth`` and ``oauth_discovery`` describe the credentials the REGISTRY
    uses for its own headless calls. Their dedicated endpoints
    (``GET /servers/{path}/oauth-config``, ``GET /servers/{path}/oauth-discovery``)
    are owner-or-admin, because an operator can delegate a ``modify_service`` grant
    to users who do not own the server. ``GET /server_details`` gates only on
    ``user_can_access_server_path``, which is weaker still, so without this it is a
    read-side bypass of those guards.

    Secret ciphertext is already removed everywhere by the recursive projection in
    ``utils.credential_encryption``; what leaks here is the non-secret-but-sensitive
    remainder: ``token_url``, ``client_id``, the custom authorize/token endpoints, and
    the designated principal's OIDC ``user_id``.

    The blocks are dropped wholesale rather than field-filtered: no non-owner UI reads
    them, and an allowlist here would silently start leaking any field added later.

    Args:
        server_dict: A server dict to redact in place.
        user_context: Authenticated user context, or None if auth is absent.

    Returns:
        The same dict, with the OAuth config blocks removed for non-owners.
    """
    # Fails closed: a record or caller that cannot establish ownership is redacted.
    if is_owner_or_admin(server_dict, user_context, entity_type="server", action="read"):
        return server_dict
    for field in ("backend_oauth", "oauth_discovery"):
        server_dict.pop(field, None)
    return server_dict


# Agent card backend-URL fields to strip for non-admins in with-gateway mode.
# In A2A reverse-proxy mode the registrant's real backend is stored in
# proxy_pass_url (the advertised ``url`` is the gateway address), so proxy_pass_url
# is the internal field to hide -- mirroring the MCP-server redaction. Both the
# snake_case and camelCase (by_alias dump) spellings are covered.
_AGENT_BACKEND_URL_FIELDS: tuple[str, ...] = (
    "proxy_pass_url",
    "proxyPassUrl",
)


# The agent nginx location forwards one HTTP backend path. It cannot translate
# protocols or send a second binding to another path.
_GATEWAY_AGENT_BINDINGS = frozenset({"JSONRPC", "HTTP+JSON"})


def _gateway_backend_identity(url: str) -> tuple[str, str, str] | None:
    """Compare HTTP targets, ignoring only a trailing path slash."""
    try:
        parsed = urlsplit(normalize_url_identity(url))
    except UrlValidationError:
        return None
    if parsed.query:
        return None
    return parsed.scheme, parsed.netloc, parsed.path.rstrip("/") or "/"


def gateway_routable_agent_interfaces(
    interfaces: Sequence[AgentInterface | dict[str, Any]],
    backend_url: str,
) -> list[AgentInterface | dict[str, Any]]:
    """Return declared HTTP bindings routed to this exact agent backend path."""
    backend = _gateway_backend_identity(backend_url)
    if backend is None:
        return []
    routable: list[AgentInterface | dict[str, Any]] = []
    seen: set[str] = set()
    for entry in interfaces:
        if isinstance(entry, dict):
            binding = entry.get("protocol_binding") or entry.get("protocolBinding")
            url = entry.get("url")
            version = entry.get("protocol_version") or entry.get("protocolVersion")
        else:
            binding, url, version = entry.protocol_binding, entry.url, entry.protocol_version
        if (
            binding in _GATEWAY_AGENT_BINDINGS
            and binding not in seen
            and isinstance(url, str)
            and version
            and _gateway_backend_identity(url) == backend
        ):
            routable.append(entry)
            seen.add(binding)
    return routable


def _project_proxied_supported_interfaces(
    agent_dict: dict,
) -> None:
    """Replace backend interfaces with the HTTP bindings this gateway routes.

    A reverse-proxied card stores the backend in ``proxy_pass_url`` and its
    gateway address in ``url``. Project only declared JSONRPC/HTTP+JSON entries
    bound to that same backend path; neither a different path nor another
    transport can be served by this agent's single nginx location.

    Args:
        agent_dict: An agent card dict, mutated in place.
    """
    if not (agent_dict.get("proxy_pass_url") or agent_dict.get("proxyPassUrl")):
        return

    camel = "supportedInterfaces" in agent_dict
    key = "supportedInterfaces" if camel else "supported_interfaces"
    interfaces = agent_dict.get(key)
    if not isinstance(interfaces, list):
        return

    gateway_url = agent_dict.get("url")
    if not gateway_url:
        return

    binding_key = "protocolBinding" if camel else "protocol_binding"
    version_key = "protocolVersion" if camel else "protocol_version"

    projected: list[dict] = []
    for entry in gateway_routable_agent_interfaces(
        interfaces,
        agent_dict.get("proxy_pass_url") or agent_dict["proxyPassUrl"],
    ):
        if not isinstance(entry, dict):
            continue
        binding = entry.get("protocol_binding") or entry.get("protocolBinding")
        version = entry.get("protocol_version") or entry.get("protocolVersion")
        if not version:
            continue
        projected_entry = {"url": gateway_url, binding_key: binding, version_key: version}
        if entry.get("tenant") is not None:
            projected_entry["tenant"] = entry["tenant"]
        projected.append(projected_entry)
    agent_dict[key] = projected
    # Drop the other-cased spelling if both somehow coexist, so the backend
    # interfaces cannot survive under the alternate key.
    agent_dict.pop("supported_interfaces" if camel else "supportedInterfaces", None)


def redact_agent_backend_fields(
    agent_dict: dict,
) -> dict:
    """Strip internal backend URL fields from an agent card dict in place.

    Removes ``proxy_pass_url`` (both snake_case and camelCase spellings) so a
    non-admin caller sees only the gateway-facing ``url``, and projects a
    reverse-proxied agent's ``supported_interfaces`` onto the gateway (whose
    per-entry urls would otherwise be backend addresses the top-level rewrite
    does not reach). Callers MUST gate this behind
    :func:`should_redact_backend_urls`; this function performs no authorization
    decision of its own. Mirrors :func:`redact_server_backend_fields`.

    Args:
        agent_dict: An agent card dict to redact in place.

    Returns:
        The same dict, with backend URL fields removed.
    """
    # Before stripping proxy_pass_url, since that field is the signal for it.
    _project_proxied_supported_interfaces(agent_dict)
    for field in _AGENT_BACKEND_URL_FIELDS:
        agent_dict.pop(field, None)
    return agent_dict


# Generic gateway-proxy backend origin, present on any ProxyableMixin entity
# (skill / agent / custom entity). This is the internal URL the gateway forwards
# to, distinct from the client-facing ``proxy_client_url``. Only admins (or
# registry-only mode) may see it; the client path and ``is_proxied`` stay visible.
_PROXY_BACKEND_URL_FIELDS: tuple[str, ...] = ("proxy_target_url",)


def redact_proxy_backend_url(
    item: Any,
    user_context: dict | None,
) -> Any:
    """Strip the internal gateway proxy target for callers who must not see it.

    Accepts either a Pydantic model (the attribute is set to None) or a dict
    (the key is removed), so the same helper covers both the list-info models and
    the dumped-dict read paths across skills, agents, and custom entities. The
    derived ``proxy_client_url`` and ``is_proxied`` are left visible.

    Self-gating: runs the :func:`should_redact_backend_urls` check itself and is a
    no-op for admins and registry-only mode, so callers can apply it
    unconditionally at the response boundary.

    Args:
        item: A Pydantic model instance or a dict, redacted in place.
        user_context: Authenticated user context, or None if auth is absent.

    Returns:
        The same object, with ``proxy_target_url`` cleared/removed when redaction
        applies.
    """
    if not should_redact_backend_urls(user_context):
        return item
    if isinstance(item, dict):
        for field in _PROXY_BACKEND_URL_FIELDS:
            item.pop(field, None)
        return item
    for field in _PROXY_BACKEND_URL_FIELDS:
        if hasattr(item, field):
            try:
                setattr(item, field, None)
            except (AttributeError, ValueError):
                pass
    return item


# Scan-result fields only an admin may see: the scanned backend URL and the
# registry-local path of the scanner's output file. raw_output stays, because the
# scan dialog renders its per-analyzer findings for every user who may see the
# asset, and it holds analyzer results, not the backend URL.
SCAN_RESULT_ADMIN_ONLY_FIELDS: tuple[str, ...] = (
    "server_url",
    "agent_url",
    "output_file",
)


def redact_scan_result_for_non_admin(
    scan_result: Any,
    user_context: dict | None,
) -> Any:
    """Return a scan result with admin-only fields removed for non-admins.

    Shared by the server, agent and skill security-scan routes so redaction is
    uniform across the family. Keys on ``is_admin`` only, never on view_all
    (issue #2099): a read-only admin gets the same redaction as any non-admin.

    Args:
        scan_result: The stored scan result, as a dict or a pydantic model.
        user_context: Authenticated user context.

    Returns:
        The result unchanged for admins; otherwise a dict without the fields in
        SCAN_RESULT_ADMIN_ONLY_FIELDS.
    """
    if user_context and user_context.get("is_admin"):
        return scan_result
    if hasattr(scan_result, "model_dump"):
        scan_result = scan_result.model_dump(mode="json")
    if not isinstance(scan_result, dict):
        return scan_result
    return {k: v for k, v in scan_result.items() if k not in SCAN_RESULT_ADMIN_ONLY_FIELDS}


def can_skip_read_visibility(
    user_context: dict | None,
) -> bool:
    """Return True if this caller may see an asset whatever its visibility.

    Admins, and holders of the read-only ``view_all`` permission (issue #2099).
    Use this on READ paths only: writes, ratings, health checks and token
    binding keep their own ``is_admin`` check, and redaction
    (``should_redact_backend_urls``) never consults ``view_all``.

    Args:
        user_context: Authenticated user context, or None.

    Returns:
        True if per-asset visibility checks may be skipped for this read.
    """
    if not user_context:
        return False
    if user_context.get("is_admin"):
        return True
    return can_view_all(user_context)


class ServerListAccess(BaseModel):
    """Which servers one caller may see listed, by the GET /api/servers rule.

    Build it with server_list_access(). Use it on read paths only: it answers
    "may this caller see this server in a list", never "may this caller call,
    edit, toggle or run a health check on it". Frozen, so two connections with
    the same grants hold equal, hashable values.
    """

    model_config = ConfigDict(frozen=True)

    sees_every_server: bool = Field(
        default=False,
        description=(
            "True for admins, for view_all holders when the read site opted in, "
            "and for callers whose server or list_service grant is ['all']."
        ),
    )
    server_grants: frozenset[str] = Field(
        default_factory=frozenset,
        description="The caller's accessible_servers entries. '*' grants every path.",
    )
    list_grants: frozenset[str] = Field(
        default_factory=frozenset,
        description="The caller's list_service names, with slashes stripped.",
    )

    def allows(
        self,
        path: str,
    ) -> bool:
        """Return True if GET /api/servers would list the server at this path.

        Args:
            path: The server's registry path, for example "/currenttime".

        Returns:
            True when the caller sees every server, or when both a server grant
            and a list_service grant name the path.
        """
        # Local import: server_service imports the repository factory, which
        # this module must not pull in at load time.
        from .server_service import path_in_accessible_servers

        if self.sees_every_server:
            return True
        if not path_in_accessible_servers(path, list(self.server_grants)):
            return False
        return path.strip("/") in self.list_grants

    def filter_paths(
        self,
        entries: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Return a new dict with only the entries whose path this caller may list.

        Args:
            entries: A map keyed by server path, such as the health map.

        Returns:
            A new dict. The input is not modified.
        """
        return {path: value for path, value in entries.items() if self.allows(path)}


def server_list_access(
    user_context: dict | None,
    *,
    honor_view_all: bool = False,
) -> ServerListAccess:
    """Work out which servers the default GET /api/servers listing shows this caller.

    The rule, in order:
    - an admin sees every server;
    - a view_all holder sees every server, only when the read site passes
      honor_view_all=True;
    - a caller whose accessible_servers or list_service grant is ["all"] sees
      every server;
    - anyone else sees a server only when accessible_servers grants its path
      ("*" grants every path) and list_service names it.

    Read paths only. Reading cached health status counts as a read; running a
    health check does not, and keeps its own permission check.

    Args:
        user_context: The authenticated user context, or None.
        honor_view_all: True only at named read sites (issue #2099).

    Returns:
        The caller's ServerListAccess. A missing context lists nothing.

    Example:
        >>> access = server_list_access({"accessible_servers": ["nasa"],
        ...                              "accessible_services": ["nasa"]})
        >>> access.allows("/nasa"), access.allows("/weather")
        (True, False)
    """
    if not user_context:
        return ServerListAccess()
    if user_context.get("is_admin"):
        return ServerListAccess(sees_every_server=True)
    if honor_view_all and can_view_all(user_context):
        return ServerListAccess(sees_every_server=True)

    accessible_servers = _string_grants(user_context.get("accessible_servers"))
    accessible_services = _string_grants(user_context.get("accessible_services"))
    if "all" in accessible_servers or "all" in accessible_services:
        return ServerListAccess(sees_every_server=True)

    return ServerListAccess(
        server_grants=frozenset(accessible_servers),
        list_grants=frozenset(name.strip("/") for name in accessible_services),
    )


async def user_can_access_server(
    path: str,
    server_name: str,
    user_context: dict,
    *,
    honor_view_all: bool = False,
) -> bool:
    """Visibility check for an MCP server.

    Mirrors the legacy ``_user_can_access_server`` from
    ``search_routes.py``. Calls into ``server_service`` for the
    accessible-servers comparison; falls back to string checks if
    that lookup raises.
    """
    # Local import to avoid pulling server_service at module load
    # (server_service imports the repository factory which imports
    # config which imports settings which... etc.).
    from .server_service import server_service

    if user_context.get("is_admin"):
        return True
    # view_all (issue #2099) applies only when a READ caller opts in.
    if honor_view_all and can_view_all(user_context):
        return True

    accessible_servers = user_context.get("accessible_servers") or []
    if "all" in accessible_servers:
        return True
    if not accessible_servers:
        return False

    try:
        if await server_service.user_can_access_server_path(path, accessible_servers):
            return True
    except Exception:
        logger.debug("Unable to validate server path via service for %s", path, exc_info=True)

    technical_name = path.strip("/")
    return any(
        isinstance(grant, str) and grant.strip("/") == technical_name
        for grant in accessible_servers
    ) or (bool(server_name) and server_name in accessible_servers)


def user_can_list_virtual_server(
    user_context: dict,
    virtual_path: str,
    *,
    honor_view_all: bool = False,
) -> bool:
    """Return True when the user may see a virtual server in a read.

    Admins and ``list_virtual_server: ["all"]`` holders see every virtual
    server; otherwise its path must be in the user's ``list_virtual_server``
    grants. ``honor_view_all`` lets a READ caller admit view_all holders
    (issue #2099); it defaults to False so a write never gets the bypass.

    Args:
        user_context: Authenticated user context.
        virtual_path: Virtual server path (``/virtual/<slug>``).
        honor_view_all: True only at read sites.

    Returns:
        True if the user may read the virtual server.
    """
    if honor_view_all and can_view_all(user_context):
        return True
    ui_permissions = user_context.get("ui_permissions", {})
    list_virtual_perms = ui_permissions.get("list_virtual_server", [])
    if user_context.get("is_admin") or "all" in list_virtual_perms:
        return True
    normalized_perms = {p.strip("/") for p in list_virtual_perms}
    return virtual_path.strip("/") in normalized_perms


def user_can_access_server_from_doc(
    path: str,
    server_name: str,
    user_context: dict,
    *,
    honor_view_all: bool = False,
) -> bool:
    """Visibility check for an MCP server whose existence is already confirmed.

    Same access rules as :func:`user_can_access_server` but for callers that
    have already fetched the server (e.g. the ANS status endpoints), so it
    performs the ``accessible_servers`` comparison purely in memory instead of
    re-fetching the server through ``server_service`` just to re-confirm it
    exists. The ``"*"`` wildcard grants access here because the caller has
    proven the server exists by holding its document.
    """
    if user_context.get("is_admin"):
        return True
    # view_all (issue #2099) applies only when a READ caller opts in.
    if honor_view_all and can_view_all(user_context):
        return True

    accessible_servers = user_context.get("accessible_servers") or []
    if "all" in accessible_servers or "*" in accessible_servers:
        return True
    if not accessible_servers:
        return False

    technical_name = path.strip("/")
    return any(
        isinstance(grant, str) and grant.strip("/") == technical_name
        for grant in accessible_servers
    ) or (bool(server_name) and server_name in accessible_servers)


async def user_can_access_agent(
    agent_path: str,
    user_context: dict,
    *,
    honor_view_all: bool = False,
) -> bool:
    """Visibility check for an A2A agent (path-based).

    Fetches the agent card from ``agent_service`` to read visibility
    metadata. For callers that already have the agent dict in hand
    (e.g. dedup advisory results), prefer
    :func:`user_can_access_agent_from_doc` to avoid the per-call
    fetch.
    """
    from .agent_service import agent_service

    if user_context.get("is_admin"):
        return True
    # view_all (issue #2099) applies only when a READ caller opts in.
    if honor_view_all and can_view_all(user_context):
        return True

    accessible_agents = user_context.get("accessible_agents") or []
    if "all" not in accessible_agents and agent_path not in accessible_agents:
        return False

    agent_card = await agent_service.get_agent_info(agent_path)
    if not agent_card:
        return False

    if agent_card.visibility == "public":
        return True
    if agent_card.visibility == "private":
        return is_owner(agent_card, user_context, entity_type="agent", action="read")
    if agent_card.visibility == "group-restricted":
        allowed_groups = set(agent_card.allowed_groups)
        user_groups = set(user_context.get("groups", []))
        return bool(allowed_groups & user_groups)
    return False


def user_can_access_agent_from_doc(
    document: dict,
    user_context: dict,
    *,
    honor_view_all: bool = False,
) -> bool:
    """Visibility check for an agent using fields already in hand.

    Same logic as :func:`user_can_access_agent` but reads visibility
    / owner fields / allowed_groups from the supplied document
    instead of re-fetching the agent card. Handles both shapes:

    - Repo dump: fields live at the top level.
    - Search hit: fields live nested under ``agent_card``.

    Used by ``DuplicateCheckService`` to avoid an N+1 fetch when
    iterating over advisory candidates.
    """
    if user_context.get("is_admin"):
        return True
    # view_all (issue #2099) applies only when a READ caller opts in.
    if honor_view_all and can_view_all(user_context):
        return True

    path = str(document.get("path") or "")
    accessible_agents = user_context.get("accessible_agents") or []
    if "all" not in accessible_agents and path not in accessible_agents:
        return False

    agent_card = document.get("agent_card")
    card = agent_card if isinstance(agent_card, dict) else document
    visibility = str(card.get("visibility") or "")
    allowed_groups = list(card.get("allowed_groups") or [])

    if visibility == "public":
        return True
    if visibility == "private":
        return is_owner(card, user_context, entity_type="agent", action="read")
    if visibility == "group-restricted":
        user_groups = set(user_context.get("groups", []))
        return bool(set(allowed_groups) & user_groups)
    return False


async def user_can_access_skill(
    skill_path: str,
    visibility: str,
    owner: str,
    allowed_groups: list[Any],
    user_context: dict,
    *,
    owner_id: str | None,
    honor_view_all: bool = False,
) -> bool:
    """Visibility check for a skill.

    Takes visibility / owner / owner_id / allowed_groups as arguments
    rather than looking them up: every caller already has these fields
    from the search hit or repo dump. ``owner_id`` is required so no caller
    can leave it out and fall back to the owner name by accident.
    """
    if user_context.get("is_admin"):
        return True
    # view_all (issue #2099) applies only when a READ caller opts in.
    if honor_view_all and can_view_all(user_context):
        return True
    if visibility == "public":
        return True
    if visibility == "private":
        return owner_fields_match(
            owner_id,
            owner,
            user_context,
            entity_type="skill",
            path=skill_path,
            action="read",
        )
    if visibility == "group":
        user_groups = set(user_context.get("groups", []))
        skill_groups = set(allowed_groups or [])
        return bool(user_groups & skill_groups)
    return False


async def user_can_access_custom_entity(
    visibility: str,
    owner: str,
    allowed_groups: list[Any],
    user_context: dict,
    *,
    owner_id: str | None,
    path: str = "",
    honor_view_all: bool = False,
) -> bool:
    """Visibility check for a custom entity record.

    Mirrors :func:`user_can_access_agent`'s value set (``group-restricted``,
    not skills' legacy ``group``) so it stays in lockstep with the custom
    entity list/single-record paths (``custom_entity_visibility._user_can_view``).
    Branch order MUST match those so a record can't be visible in one surface
    and 404 in another. ``owner_id`` is required so no caller can leave it out
    and fall back to the owner name by accident; ``path`` is for the warn log.
    """
    if user_context.get("is_admin"):
        return True
    # view_all (issue #2099) applies only when a READ caller opts in.
    if honor_view_all and can_view_all(user_context):
        return True
    if visibility == "public":
        return True
    if visibility == "private":
        return owner_fields_match(
            owner_id,
            owner,
            user_context,
            entity_type="custom_entity",
            path=path,
            action="read",
        )
    if visibility == "group-restricted":
        user_groups = set(user_context.get("groups", []) or [])
        return bool(user_groups & set(allowed_groups or []))
    return False  # deny-by-default for any unknown visibility
