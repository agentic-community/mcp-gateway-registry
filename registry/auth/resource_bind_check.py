"""Pre-mint authorization for resource-bound tokens.

The claim vocabulary, the request-URL classifier and the deny-list live in
``common/auth/resource_binding.py`` because the auth-server's edge guard and
this module must agree on them exactly. This module holds the half that is
registry-domain logic: deciding whether a user may mint a token bound to a
given (resource_type, resource_id) at all, which requires the registry's own
agent/skill visibility rules.

Design note -- access revocation / TOCTOU:
    Access is verified once at mint time. At runtime the edge guard only
    checks that the token's claims match the requested URL; it does not
    re-authorize against the user's current scopes. This mirrors how regular
    user JWTs behave -- revoking a scope does not invalidate already-issued
    tokens until they expire. The mitigation is the default short TTL
    (8 hours). A future revocation list (jti deny-list) could close this
    window if stronger guarantees are required.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Final

from common.auth.resource_binding import ResourceType, normalize_resource_id

logger = logging.getLogger(__name__)

# Maximum time we will wait for the repository lookups that the pre-mint
# authorization check performs (agent visibility, skill visibility). These
# queries hit MongoDB; without a bound a slow/frozen DB would hang the
# /api/tokens/generate request indefinitely because the request is not
# covered by an outer HTTP timeout. 5 seconds is long enough for a warm
# query and short enough to fail the mint rather than starve the client.
_BIND_CHECK_LOOKUP_TIMEOUT_SECONDS: float = 5.0

# Sentinel values that different scope/permission stores use to mean
# "no restriction". Checked across all three accessible-list types; a future
# config format that introduces a new wildcard only needs to be added here.
_WILDCARD_ACCESS: Final[frozenset[str]] = frozenset({"all", "*"})


async def validate_user_can_bind_resource(
    resource_type: ResourceType | str,
    resource_id: str,
    user_context: dict[str, Any],
) -> bool:
    """Validate that ``user_context`` is permitted to mint a token bound to
    (resource_type, resource_id).

    This is a pre-mint authorization check: we refuse to issue a
    resource-bound token for a resource the user cannot reach today, so the
    bound token can never grant more than the user already had.

    Semantics per type:
        SERVER         -> user_context['accessible_servers'] must contain
                          the server name, or the user is admin / has "all".
        VIRTUAL_SERVER -> must appear in user's list_virtual_server UI
                          permission (or admin / "all").
        AGENT          -> accessible_agents contains the agent path, or
                          user is admin / has "all".
        SKILL          -> skill visibility check (public, owner, group).

    Accepts either a ``ResourceType`` enum member or its string value so
    callers that received the type from an HTTP request can pass it through
    without an explicit conversion.

    Service imports stay function-local so importing this module does not
    drag the agent/skill service graph into every registry entrypoint.
    """
    try:
        rtype = ResourceType(resource_type)
    except ValueError:
        logger.warning(f"Unknown resource type '{resource_type}' during binding check")
        return False

    normalized_id = normalize_resource_id(resource_id)

    if user_context.get("is_admin"):
        return True

    if rtype is ResourceType.SERVER:
        accessible = user_context.get("accessible_servers") or []
        if _WILDCARD_ACCESS & set(accessible):
            return True
        return any(
            isinstance(grant, str) and normalize_resource_id(grant) == normalized_id
            for grant in accessible
        )

    if rtype is ResourceType.VIRTUAL_SERVER:
        ui_permissions = user_context.get("ui_permissions") or {}
        list_virtual_perms = ui_permissions.get("list_virtual_server") or []
        if _WILDCARD_ACCESS & set(list_virtual_perms):
            return True
        # UI permission values are stored as "/virtual/foo"; normalize the
        # right-hand side the same way as the claim.
        normalized_perms = {normalize_resource_id(p) for p in list_virtual_perms}
        return normalized_id in normalized_perms

    if rtype is ResourceType.AGENT:
        accessible_agents = user_context.get("accessible_agents") or []
        if _WILDCARD_ACCESS & set(accessible_agents):
            return True
        normalized_agents = {normalize_resource_id(a) for a in accessible_agents}
        if normalized_id not in normalized_agents:
            return False
        # Defer to the visibility check so the binding can never exceed what
        # the user can actually see. Bound the lookup with a timeout so a
        # frozen DB cannot hang the mint request.
        try:
            from registry.services.agent_service import agent_service

            agent_card = await asyncio.wait_for(
                agent_service.get_agent_info(f"/{normalized_id}"),
                timeout=_BIND_CHECK_LOOKUP_TIMEOUT_SECONDS,
            )
        except TimeoutError:
            logger.warning(
                "Timed out looking up agent %s during resource-binding check; denying bind request",
                normalized_id,
            )
            return False
        except Exception:
            logger.exception(
                "Failed to look up agent %s during resource-binding check", normalized_id
            )
            return False
        if not agent_card:
            return False
        if agent_card.visibility == "public":
            return True
        if agent_card.visibility == "private":
            return agent_card.registered_by == user_context.get("username")
        if agent_card.visibility == "group-restricted":
            user_groups = set(user_context.get("groups") or [])
            return bool(set(agent_card.allowed_groups) & user_groups)
        return False

    if rtype is ResourceType.SKILL:
        # Bound the lookup with a timeout so a frozen DB cannot hang the
        # mint request.
        try:
            from registry.services.skill_service import get_skill_service

            skill = await asyncio.wait_for(
                get_skill_service().get_skill(f"/{normalized_id}"),
                timeout=_BIND_CHECK_LOOKUP_TIMEOUT_SECONDS,
            )
        except TimeoutError:
            logger.warning(
                "Timed out looking up skill %s during resource-binding check; denying bind request",
                normalized_id,
            )
            return False
        except Exception:
            logger.exception(
                "Failed to look up skill %s during resource-binding check", normalized_id
            )
            return False
        if not skill:
            return False

        from registry.schemas.skill_models import VisibilityEnum

        visibility = getattr(skill, "visibility", None)
        if visibility == VisibilityEnum.PUBLIC:
            return True
        if visibility == VisibilityEnum.PRIVATE:
            return skill.owner == user_context.get("username")
        if visibility == VisibilityEnum.GROUP:
            user_groups = set(user_context.get("groups") or [])
            return bool(user_groups & set(getattr(skill, "allowed_groups", []) or []))
        return False

    # All ResourceType members handled above. Unreachable under normal
    # operation but preserved as a safety net in case new enum members are
    # added without updating this function.
    logger.error(f"Unhandled ResourceType {rtype!r} in validate_user_can_bind_resource")
    return False
