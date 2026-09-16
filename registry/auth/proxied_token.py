"""Registry-side verifiers for the /validate-minted nginx-hop internal tokens.

The auth-server ``/validate`` endpoint mints short-lived HS256 JWTs signed with the
shared ``SECRET_KEY`` and nginx forwards them to the registry on per-hop
``X-Internal-Token-*`` headers. The registry verifies them here and treats the
verified claims as the source of truth for identity, ignoring the forgeable inbound
``X-User`` / ``X-Scopes`` / ``X-Groups`` headers.

The contract -- issuer, per-hop audience/``token_use``, required bindings, leeway --
is defined once in ``common/auth/hop_tokens.py`` and read by both processes. This
module preserves the stricter MCP route/version binding required by the registry in
addition to that shared token contract.

Three hops land here:
- ``mcp-registry-ui`` (``X-Internal-Token-Registry``) on registry ``/api/`` requests.
  A *thin identity assertion*: it binds who the caller is
  (``sub``/``session_id``/``groups``/``auth_method``/``client_id``), NOT their
  resolved entitlements. ``nginx_proxied_auth`` derives groups->scopes->permissions
  server-side (mirroring the cookie path). Session-backed tokens carry no groups;
  bearer-backed tokens carry their verified groups, bounded by the mint limit.
- ``mcp-proxy`` and ``generic-proxy``, presented by the auth-server proxy hops to the
  registry's internal egress / upstream-header vend endpoints, so those endpoints
  re-derive identity and destination from the signed claims rather than trusting an
  asserted body field.

``NGINX_DISABLE_API_AUTH_REQUEST`` is a soft deployment-mode gate, NOT a security
boundary: in disable mode the registry receives no token and falls back to the session
cookie / real bearer path -- the forgeable inbound identity headers are ignored either
way. See ``_api_auth_request_enabled``.
"""

import logging
import os

import jwt as pyjwt
from fastapi import HTTPException, status

from common.auth.hop_tokens import (
    GENERIC_PROXY,
    MCP_PROXY,
    REGISTRY_UI,
    HopToken,
    InvalidHopClaim,
    decode,
)
from common.auth.resource_binding import mcp_proxy_route_binding

logger = logging.getLogger(__name__)


def _api_auth_request_enabled() -> bool:
    """Whether nginx fronts ``/api/`` with ``auth_request /validate`` (and therefore
    mints/forwards the registry-UI token).

    Reads the SAME ``NGINX_DISABLE_API_AUTH_REQUEST`` flag that
    ``registry/core/nginx_service.py`` reads when generating the nginx config, so the
    registry's "reject missing token" vs "fall back to cookie" decision can never drift
    from what nginx actually emitted.

    This is a soft deployment-mode gate, not a security boundary: an attacker who can
    set this env already owns the container, and in disable mode the inbound identity
    headers are still ignored (the only fallback is the session cookie).
    """
    return os.environ.get("NGINX_DISABLE_API_AUTH_REQUEST", "false").lower() not in (
        "1",
        "true",
        "yes",
        "on",
    )


def _verify(token: str, hop: HopToken) -> dict:
    """Verify a hop token against the shared contract, or raise the registry's error.

    Args:
        token: The raw JWT from the hop's ``X-Internal-Token-*`` header.
        hop: The hop descriptor from ``common.auth.hop_tokens``; also names the hop
            in the log lines.

    Returns:
        The verified claims.

    Raises:
        HTTPException: 500 if ``SECRET_KEY`` is unset (configuration error); 401 on
            any token failure (garbage/expired/future-iat/wrong-audience/
            wrong-issuer/wrong-token_use/tampered/missing required binding).
    """
    try:
        return decode(token, hop)
    except ValueError:
        # SECRET_KEY unset: a configuration error, not an untrusted token.
        logger.error(f"SECRET_KEY not set, cannot verify {hop.label} token")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal server configuration error",
        )
    except pyjwt.ExpiredSignatureError:
        logger.warning(f"{hop.label} token expired")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Internal token expired",
        )
    except InvalidHopClaim as exc:
        # Subclasses InvalidTokenError, so it must be caught first. The bindings the
        # descriptor requires are what the vend endpoints cross-check; fail closed.
        logger.warning(f"{hop.label} token has missing or invalid {exc.claim}")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid internal token",
        )
    except pyjwt.InvalidTokenError as exc:
        logger.warning(f"{hop.label} token invalid: {exc}")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid internal token",
        )


def verify_registry_ui_token(token: str) -> dict:
    """Verify the registry-UI internal token from ``X-Internal-Token-Registry``.

    Returns the verified claims: ``sub``, ``session_id``, ``groups``, ``auth_method``,
    ``client_id`` (plus standard JWT claims).
    """
    return _verify(token, REGISTRY_UI)


def verify_mcp_proxy_token(token: str) -> dict:
    """Verify the /mcp-proxy internal token presented to the egress vend endpoint.

    Returns the verified claims: ``sub``, ``auth_method``, ``scopes``, ``server``,
    ``upstream_url`` (plus standard JWT claims). ``upstream_url`` is required by the
    contract -- without it the vend endpoint cannot run its upstream cross-check.
    """
    claims = _verify(token, MCP_PROXY)
    if (
        not isinstance(claims.get("server"), str)
        or not claims["server"]
        or mcp_proxy_route_binding(claims) is None
    ):
        logger.warning("mcp-proxy token missing registered version binding")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid internal token",
        )
    return claims


def verify_generic_proxy_token(token: str) -> dict:
    """Verify the generic-proxy token presented to the upstream-headers vend endpoint.

    Returns the verified claims: ``sub``, ``scopes``, ``entity_type``, ``server``
    (FULL registered path), ``upstream_url``, ``streaming``, ``has_upstream_auth``
    (plus standard JWT claims). ``entity_type``/``server``/``upstream_url`` are all
    required by the contract -- the vend endpoint needs them for entity resolution
    and the upstream cross-check.
    """
    return _verify(token, GENERIC_PROXY)
