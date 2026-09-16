"""The nginx-hop internal token contract, owned in exactly one place.

nginx fronts three backend hops with ``auth_request /validate``. The auth-server
``/validate`` endpoint is the only component that holds both the validated caller
identity/scopes and (once nginx forwards the resolved ``$backend_url``) the
upstream destination, so it mints a short-lived HS256 JWT over those fields,
signed with the shared ``SECRET_KEY``, and nginx forwards it to the backend on a
per-hop header. The backend treats the verified claims as the source of truth for
identity/scopes/destination and ignores the forgeable inbound ``X-User`` /
``X-Scopes`` / ``X-Upstream-Url`` / ``X-Groups`` headers entirely.

Mint happens in the auth-server process; verification happens in *both* the
auth-server process (the ``/mcp-proxy`` and ``/proxy/...`` route dependencies)
and the registry process (the ``/api/`` identity hop and the internal egress /
upstream-header vend endpoints). The two processes share only ``SECRET_KEY`` and
this contract -- they must never import each other -- so the audience/token_use
pairs, the issuer, the clock-skew leeway and the TTL clamp live here and are
read by both sides.

Each hop is one :class:`HopToken` descriptor carrying its audience, its
``token_use`` discriminator, and the bindings a verifier must find non-empty.
Callers name a descriptor, never a bare string, so an audience can never be
paired with the wrong ``token_use`` and a hop's required bindings can never be
verified on one side but not the other.

This module imports nothing from ``registry`` or ``auth_server``.
"""

import logging
import os
import time
from dataclasses import dataclass

import jwt as pyjwt

logger = logging.getLogger(__name__)

# The minting service. Deliberately the same issuer string that
# common/auth/internal.py stamps on service-to-service tokens: the same auth
# server issues both families. The families stay separated by audience, not by
# issuer, so the two modules keep their own constants and can move apart.
ISSUER: str = "mcp-auth-server"


@dataclass(frozen=True, slots=True)
class HopToken:
    """One nginx-hop token kind.

    Attributes:
        label: The hop's name in log lines, so both processes name the same hop
            the same way.
        audience: The ``aud`` claim; PyJWT's ``verify_aud`` rejects a mismatch, so
            distinct audiences are what stop one hop's token from being replayed
            at another (or as an ``mcp-internal`` service token).
        token_use: The ``token_use`` claim, checked in addition to ``aud`` so a
            token remains pinned to its purpose even if a future signer reuses an
            audience.
        required_claims: Bindings a verifier must find present and non-empty.
            Order matters only for which claim a caller's error message names
            first.
    """

    label: str
    audience: str
    token_use: str
    required_claims: tuple[str, ...] = ()


# The registry ``/api/`` hop: a thin identity assertion (who the caller is, not
# their resolved entitlements -- the registry derives groups->scopes->permissions
# server-side, so the token stays a constant size regardless of group count).
REGISTRY_UI: HopToken = HopToken(
    label="registry-ui",
    audience="mcp-registry-ui",
    token_use="mcp-registry-ui",  # nosec B106 - OAuth token_use label, not a password
)

# The ``/mcp-proxy`` hop. ``upstream_url`` is the cryptographically pinned
# destination; without it the hop cannot run its upstream cross-check, so it is
# required rather than defaulted.
MCP_PROXY: HopToken = HopToken(
    label="mcp-proxy",
    audience="mcp-proxy",
    token_use="mcp-proxy",  # nosec B106 - OAuth token_use label, not a password
    required_claims=("upstream_url",),
)

# The generic reverse-proxy hop (``/proxy/{entity_type}/{path}``) for non-MCP
# proxied entities (skills, agents, custom). Binds the entity_type AND the FULL
# registered path as two distinct claims -- registered paths are multi-segment,
# so binding only the first segment would let one entity's token be replayed
# against a sibling.
GENERIC_PROXY: HopToken = HopToken(
    label="generic-proxy",
    audience="generic-proxy",
    token_use="generic-proxy",  # nosec B106 - OAuth token_use label, not a password
    required_claims=("upstream_url", "entity_type", "server"),
)

# TTL is clamped to this floor so a misconfigured TTL of 0/negative cannot
# combine with the leeway into a confusing always-valid window.
_MIN_TTL_SECONDS: int = 5


class InvalidHopClaim(pyjwt.InvalidTokenError):
    """A hop token's signature/audience/expiry are fine but a claim is not.

    Raised for a ``token_use`` mismatch or a missing/empty required binding.
    Subclasses ``pyjwt.InvalidTokenError`` so a verifier that only distinguishes
    expired-from-invalid needs no extra branch, while ``claim`` lets a verifier
    that has a claim-specific rejection message (the auth server's "missing
    upstream") pick it.
    """

    def __init__(self, claim: str) -> None:
        super().__init__(f"hop token claim {claim!r} is missing or invalid")
        self.claim = claim


def ttl_seconds() -> int:
    """Shared hop-token lifetime (``INTERNAL_TOKEN_TTL_SECONDS``, default 30)."""
    raw = os.environ.get("INTERNAL_TOKEN_TTL_SECONDS", "30")
    try:
        candidate = int(raw)
    except ValueError:
        logger.warning(f"Invalid INTERNAL_TOKEN_TTL_SECONDS={raw!r}; using default 30")
        return 30
    if candidate < _MIN_TTL_SECONDS:
        logger.warning(
            f"INTERNAL_TOKEN_TTL_SECONDS={candidate} below floor; clamping to {_MIN_TTL_SECONDS}"
        )
        return _MIN_TTL_SECONDS
    return candidate


def generic_ttl_seconds() -> int:
    """TTL for the generic-proxy token (``GENERIC_PROXY_TOKEN_TTL_SECONDS``).

    Falls back to the shared :func:`ttl_seconds` when unset, so a single knob
    covers both hops unless an operator tunes the generic hop separately. Clamped
    to the same floor as the mcp-proxy TTL.
    """
    raw = os.environ.get("GENERIC_PROXY_TOKEN_TTL_SECONDS")
    if raw is None:
        return ttl_seconds()
    try:
        candidate = int(raw)
    except ValueError:
        logger.warning(f"Invalid GENERIC_PROXY_TOKEN_TTL_SECONDS={raw!r}; using default 30")
        return 30
    if candidate < _MIN_TTL_SECONDS:
        logger.warning(
            f"GENERIC_PROXY_TOKEN_TTL_SECONDS={candidate} below floor; "
            f"clamping to {_MIN_TTL_SECONDS}"
        )
        return _MIN_TTL_SECONDS
    return candidate


def leeway_seconds() -> int:
    """Clock-skew leeway on exp/iat checks (``INTERNAL_TOKEN_LEEWAY_SECONDS``).

    Read on the mint side too so both processes agree on the tolerance no matter
    which one the operator tuned.
    """
    raw = os.environ.get("INTERNAL_TOKEN_LEEWAY_SECONDS", "5")
    try:
        return max(0, int(raw))
    except ValueError:
        logger.warning(f"Invalid INTERNAL_TOKEN_LEEWAY_SECONDS={raw!r}; using default 5")
        return 5


def require_secret_key() -> str:
    """Return the shared ``SECRET_KEY`` or raise ``ValueError``.

    Fail-closed: with no key nothing can be minted or verified, and each caller
    turns the ``ValueError`` into its own surface (the auth-server /validate path
    attaches no token; a verifier returns 500).
    """
    secret_key = os.environ.get("SECRET_KEY")
    if not secret_key:
        raise ValueError("SECRET_KEY environment variable not set")
    return secret_key


def mint(
    hop: HopToken,
    subject: str,
    scopes: list[str],
    extra_claims: dict | None = None,
    ttl: int | None = None,
) -> str:
    """Mint a short-lived HS256 hop token signed with ``SECRET_KEY``.

    Args:
        hop: The hop this token is for; supplies ``aud`` and ``token_use``.
        subject: The validated caller identity (becomes ``sub``).
        scopes: The validated entitlements (becomes ``scopes``, a JSON array).
        extra_claims: Hop-specific bindings (e.g. ``server``/``upstream_url``).
        ttl: Explicit lifetime; defaults to :func:`ttl_seconds`.

    Returns:
        Encoded JWT string.

    Raises:
        ValueError: If ``SECRET_KEY`` is unset or ``subject`` is empty.
    """
    if not subject:
        # An empty subject would mint an anonymous-but-valid token. Refuse, so
        # /validate returns 200 without a token, nginx forwards none, and the
        # backend route rejects (fail-closed) rather than trusting "".
        raise ValueError("Cannot mint internal token with empty subject")
    secret_key = require_secret_key()
    now = int(time.time())
    base_claims: dict = {
        "iss": ISSUER,
        "aud": hop.audience,
        "token_use": hop.token_use,
        "sub": subject,
        "scopes": list(scopes or []),
        "iat": now,
        "exp": now + (ttl if ttl is not None else ttl_seconds()),
    }
    # Merge extra first, THEN base -- so a caller's extra_claims can never
    # override a reserved base claim (aud/token_use/exp/iss/sub/...). Callers pass
    # server-derived constants today, but this makes the invariant structural,
    # not a convention.
    claims: dict = {**(extra_claims or {}), **base_claims}
    return pyjwt.encode(claims, secret_key, algorithm="HS256")


def decode(token: str, hop: HopToken) -> dict:
    """Decode and fully validate a hop token.

    Verifies signature, expiry, issued-at, issuer and audience (with
    :func:`leeway_seconds` of clock skew), then the hop's ``token_use``
    discriminator and every binding in ``hop.required_claims``.

    Args:
        token: The raw JWT from the hop's ``X-Internal-Token*`` header.
        hop: The hop whose contract the token must satisfy.

    Returns:
        The verified claims.

    Raises:
        ValueError: If ``SECRET_KEY`` is unset (configuration error, not a token
            failure -- callers surface it as 500, never 401).
        pyjwt.ExpiredSignatureError: If ``exp`` has passed.
        InvalidHopClaim: If ``token_use`` is wrong or a required binding is
            missing/empty. Carries the offending claim name.
        pyjwt.InvalidTokenError: Any other token failure (bad signature, wrong
            audience/issuer, future ``iat``, malformed).
    """
    secret_key = require_secret_key()
    claims = pyjwt.decode(
        token,
        secret_key,
        algorithms=["HS256"],
        issuer=ISSUER,
        audience=hop.audience,
        leeway=leeway_seconds(),
        options={
            "verify_signature": True,
            "verify_exp": True,
            "verify_iat": True,
            "verify_iss": True,
            "verify_aud": True,
        },
    )
    if claims.get("token_use") != hop.token_use:
        raise InvalidHopClaim("token_use")
    for name in hop.required_claims:
        if not claims.get(name):
            raise InvalidHopClaim(name)
    return claims
