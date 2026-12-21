"""Keycloak authentication provider implementation."""

import logging
import os
import time
from typing import Any
from urllib.parse import urlencode

import jwt

from .base import (
    PROVIDER_HTTP_ERRORS,
    AuthProvider,
    IdTokenVerificationError,
    normalize_groups_claim,
)

# Constants for self-signed token validation
JWT_ISSUER = os.environ.get("JWT_ISSUER", "mcp-auth-server")
JWT_AUDIENCE = os.environ.get("JWT_AUDIENCE", "mcp-registry")
# SECRET_KEY is enforced at process startup by auth_server/server.py and
# registry/core/config.py; we read it at import time but do not provide a
# fallback. Self-signed token validation (which consumes this constant)
# raises if it is missing rather than silently using a known-bad value.
SECRET_KEY = os.environ.get("SECRET_KEY")

# Only this dedicated claim identifies Keycloak full paths. Legacy ``groups``
# may contain literal leading slashes and must never be interpreted as paths.
KEYCLOAK_GROUP_PATHS_CLAIM = "mcpgw_group_paths"

# Characters that can legally follow an origin in a URL. Used to anchor the
# internal-URL rewrite at a boundary so an internal base of
# "http://keycloak:8080" cannot also match "http://keycloak:80801".
_URL_BOUNDARY_CHARS: frozenset[str] = frozenset({"/", "?", "#"})

# Clock-skew tolerance when verifying a token Keycloak minted a moment ago (the
# result of an OBO token exchange): the IdP's clock may run slightly ahead of
# this process, which would otherwise fail the iat check. Same value as the
# leeway on the internal hop token (registry/auth/internal.py).
_EXCHANGED_TOKEN_LEEWAY_SECONDS: int = 5


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
)

logger = logging.getLogger(__name__)

# Timeout for the Keycloak readiness probe.
_HEALTH_CHECK_TIMEOUT_SECONDS: float = 5.0


def _unverified_subject(token: str) -> str:
    """Return the ``sub`` claim of a JWT without verifying its signature.

    Used only to compare the subject of two tokens the realm itself issued,
    where the token read here has already been verified upstream.

    Args:
        token: The JWT to read.

    Returns:
        The ``sub`` claim as a string.

    Raises:
        IdTokenVerificationError: The token cannot be decoded or has no ``sub``.
    """
    try:
        claims = jwt.decode(token, options={"verify_signature": False})
    except jwt.InvalidTokenError as exc:
        raise IdTokenVerificationError("subject token is not a decodable JWT") from exc
    subject = claims.get("sub")
    if not isinstance(subject, str) or not subject:
        raise IdTokenVerificationError("subject token carries no 'sub' claim")
    return subject


def _normalize_keycloak_groups(
    value: Any,
    *,
    source: str,
) -> list[str]:
    """Validate the dedicated full-path claim and remove exactly one prefix.

    Top-level ``/registry-admins`` maps to ``registry-admins``; the subgroup
    ``/team/registry-admins`` keeps its namespace. Empty names are omitted.

    Raises:
        ValueError: The claim is not an array of strings.
    """
    groups = normalize_groups_claim(value, source=source)
    normalized: list[str] = []
    for group in groups:
        name = group[1:] if group.startswith("/") else group
        if name:
            normalized.append(name)
    return normalized


def _extract_keycloak_groups(claims: dict[str, Any], *, source: str) -> list[str]:
    """Prefer the dedicated path claim by presence; never merge or downgrade."""
    if KEYCLOAK_GROUP_PATHS_CLAIM in claims:
        value = claims[KEYCLOAK_GROUP_PATHS_CLAIM]
        if value is None:
            raise ValueError(f"{source}: {KEYCLOAK_GROUP_PATHS_CLAIM} must be an array of strings")
        return _normalize_keycloak_groups(value, source=source)
    return normalize_groups_claim(claims.get("groups"), source=source)


class KeycloakProvider(AuthProvider):
    """Keycloak authentication provider implementation."""

    def __init__(
        self,
        keycloak_url: str,
        realm: str,
        client_id: str,
        client_secret: str,
        keycloak_external_url: str | None = None,
        m2m_client_id: str | None = None,
        m2m_client_secret: str | None = None,
    ):
        """Initialize Keycloak provider.

        Args:
            keycloak_url: Base URL of the Keycloak instance for server-to-server communication
            realm: Keycloak realm name
            client_id: OAuth2 client ID for web authentication
            client_secret: OAuth2 client secret for web authentication
            keycloak_external_url: External URL for browser redirects (defaults to keycloak_url)
            m2m_client_id: Optional M2M client ID (defaults to client_id)
            m2m_client_secret: Optional M2M client secret (defaults to client_secret)
        """
        self.keycloak_url = keycloak_url.rstrip("/")
        self.keycloak_external_url = (keycloak_external_url or keycloak_url).rstrip("/")
        self.realm = realm
        self.client_id = client_id
        self.client_secret = client_secret
        self.m2m_client_id = m2m_client_id or client_id
        self.m2m_client_secret = m2m_client_secret or client_secret

        # JWKS cache TTL. The cache itself is shared per jwks_url on AuthProvider.
        self._jwks_cache_ttl: int = 3600  # 1 hour

        # Keycloak endpoints - use internal URL for server-to-server, external for browser redirects
        self.realm_url = f"{self.keycloak_url}/realms/{realm}"
        self.external_realm_url = f"{self.keycloak_external_url}/realms/{realm}"
        self.token_url = f"{self.realm_url}/protocol/openid-connect/token"
        self.auth_url = f"{self.external_realm_url}/protocol/openid-connect/auth"
        self.userinfo_url = f"{self.realm_url}/protocol/openid-connect/userinfo"
        self.jwks_url = f"{self.realm_url}/protocol/openid-connect/certs"
        self.logout_url = f"{self.external_realm_url}/protocol/openid-connect/logout"
        # Keycloak 25+ serves the spec-correct hyphenated form; the older
        # underscore form is no longer routed.
        self.config_url = f"{self.realm_url}/.well-known/openid-configuration"

        logger.debug(
            f"Initialized Keycloak provider for realm '{realm}' at {keycloak_url} (external: {self.keycloak_external_url})"
        )

    def validate_token(self, token: str, **kwargs: Any) -> dict[str, Any]:
        """Validate Keycloak JWT token."""
        try:
            logger.debug("Validating Keycloak JWT token")

            # First check if this is a self-signed token from our auth server
            try:
                unverified_claims = jwt.decode(token, options={"verify_signature": False})
                if unverified_claims.get("iss") == JWT_ISSUER:
                    logger.debug("Token appears to be self-signed, validating...")
                    return self._validate_self_signed_token(token)
            except Exception as e:
                logger.debug(f"Not a self-signed token: {e}")

            # Decode token header to get key ID
            unverified_header = jwt.get_unverified_header(token)
            kid = unverified_header.get("kid")

            if not kid:
                raise ValueError("Token missing 'kid' in header")

            # Find the matching key; refetches the JWKS once if the IdP rotated keys
            signing_key = self._find_jwks_signing_key(kid)
            if not signing_key:
                raise ValueError(f"No matching key found for kid: {kid}")

            # Validate and decode token - accept multiple valid issuers, and only
            # audiences that identify THIS gateway (see accepted_audiences).
            valid_issuers = self._valid_issuers()
            accepted_audiences = self.accepted_audiences()

            claims = None
            last_error = None
            for issuer in valid_issuers:
                try:
                    claims = jwt.decode(
                        token,
                        signing_key,
                        algorithms=["RS256"],
                        issuer=issuer,
                        audience=accepted_audiences,
                        options={"verify_exp": True, "verify_iat": True, "verify_aud": True},
                    )
                    logger.debug(f"Token validation successful with issuer: {issuer}")
                    break
                except jwt.InvalidIssuerError as e:
                    last_error = e
                    continue

            if claims is None:
                raise last_error or ValueError("Token validation failed with all valid issuers")

            logger.debug(
                f"Token validation successful for user: {claims.get('preferred_username', 'unknown')}"
            )

            # Keep subgroup names distinct from top-level authorization groups.
            groups = _extract_keycloak_groups(claims, source="keycloak groups")
            return {
                "valid": True,
                "username": claims.get("preferred_username", claims.get("sub")),
                "email": claims.get("email"),
                "groups": groups,
                "scopes": claims.get("scope", "").split() if claims.get("scope") else [],
                "client_id": claims.get("azp", claims.get("aud", self.client_id)),
                "method": "keycloak",
                "data": claims,
            }

        except jwt.ExpiredSignatureError:
            logger.warning("Token validation failed: Token has expired")
            raise ValueError("Token has expired")
        except jwt.InvalidTokenError as e:
            logger.warning(f"Token validation failed: Invalid token - {e}")
            raise ValueError(f"Invalid token: {e}")
        except Exception as e:
            logger.error(f"Keycloak token validation error: {e}")
            raise ValueError(f"Token validation failed: {e}")

    def validate_id_token(
        self,
        id_token: str,
        expected_nonce: str | None = None,
    ) -> dict[str, Any]:
        """Verify a Keycloak OIDC id_token and return its verified claims.

        Verifies the RS256 signature against the realm JWKS and enforces
        issuer (one of the realm's internal/external/localhost URLs),
        audience (the gateway's web client_id, which is the id_token ``aud``),
        and expiry before any claim is trusted. When ``expected_nonce`` is
        supplied, the token's ``nonce`` claim must match it. Fails closed.

        Args:
            id_token: The raw id_token string from the token endpoint.
            expected_nonce: The nonce bound to this login (replay protection).

        Returns:
            The verified id_token claim set.

        Raises:
            IdTokenVerificationError: If verification fails.
        """
        valid_issuers = self._valid_issuers()
        # Keycloak sets the id_token 'aud' to the client that requested it.
        accepted_audiences = [self.client_id, self.m2m_client_id]
        return self._verify_id_token_with_jwks(
            id_token, valid_issuers, accepted_audiences, expected_nonce=expected_nonce
        )

    def exchanged_token_gateway_audiences(
        self,
        token: str,
        target_audience: str,
        subject_token: str,
    ) -> list[str]:
        """Verify an OBO-exchanged token and return the gateway audiences it carries.

        The token minted by an OBO token exchange is forwarded to the upstream
        MCP server, so it must be audienced to that server, must belong to the
        same user as the token that was exchanged, and must NOT also be a
        credential for this gateway. Keycloak's legacy token exchange (V1)
        mints it with the audience client's default client scopes and only
        adds the requested audience; with the realm's ``mcp-gateway`` audience
        mapper on the ``basic`` scope, the result would also pass
        ``validate_token``, and the upstream could replay it against the
        gateway as the user. Standard exchange (V2, 26.2+) filters ``aud`` down
        to the requested audience.

        The token is verified like an id_token (realm JWKS signature, RS256,
        issuer allowlist, expiry and issued-at with a small clock-skew leeway)
        with ``target_audience`` as the required audience. Its ``sub`` must
        equal the subject token's ``sub``, so an IdP policy that mints a token
        for a different user (impersonation) is refused. The subject token is
        read without verifying its signature here. /validate verifies a bearer
        token's signature only when no session cookie authenticated the
        request, so this method does not rely on it. The caller has already
        bound the subject token's ``sub`` to the authorized principal
        (``_obo_subject_matches_principal``), and Keycloak verified its
        signature during the exchange, so a forged subject token never
        produces a token to verify.

        Args:
            token: The access token returned by the token-exchange grant.
            target_audience: The audience the exchange was requested for.
            subject_token: The ingress token that was exchanged.

        Returns:
            The audiences in the token that this gateway accepts, sorted; empty
            when the token is safe to forward.

        Raises:
            IdTokenVerificationError: If the token fails verification, does not
                carry ``target_audience``, has no ``sub``, or its ``sub`` differs
                from the subject token's. A malformed JWKS entry can surface as
                a PyJWT error instead; callers must treat any exception as a
                failed verification.
        """
        claims = self._verify_id_token_with_jwks(
            token,
            self._valid_issuers(),
            [target_audience],
            leeway_seconds=_EXCHANGED_TOKEN_LEEWAY_SECONDS,
        )
        exchanged_subject = claims.get("sub")
        if not exchanged_subject:
            # A token without the user's subject is not a delegated token. With
            # legacy exchange this happens when the target client's default
            # scopes lack the `sub` mapper (Keycloak's built-in `basic` scope carries it).
            raise IdTokenVerificationError("exchanged token carries no 'sub' claim")
        if exchanged_subject != _unverified_subject(subject_token):
            raise IdTokenVerificationError("exchanged token 'sub' does not match the subject token")
        aud = claims.get("aud")
        audiences = {aud} if isinstance(aud, str) else set(aud or [])
        return sorted(audiences.intersection(self.accepted_audiences()))

    def _valid_issuers(self) -> list[str]:
        """Issuers a token from this realm may carry.

        The external URL (e.g. https://mcpgateway.ddns.net/realms/mcp-gateway),
        the internal URL (e.g. http://keycloak:8080/realms/mcp-gateway) and the
        localhost URL used in development.
        """
        return [
            self.external_realm_url,
            self.realm_url,
            f"http://localhost:8080/realms/{self.realm}",
        ]

    def accepted_audiences(self) -> list[str]:
        """Audiences that make an access token valid AT THIS GATEWAY.

        - ``self.client_id``: the gateway's own pre-defined web client.
        - ``self.m2m_client_id``: the gateway's M2M client.
        - ``"mcp-gateway"``: custom audience added by the realm's audience
          mapper on the ``basic`` scope, which is reliably attached to every
          DCR'd client as well as the web and M2M clients (see
          keycloak/setup/init-keycloak.sh::setup_dcr_audience_mapper).

        ``"account"`` is deliberately NOT accepted. It is Keycloak's default
        audience present on EVERY realm user token regardless of which client
        requested it, so accepting it would let a token minted for a different
        client in the same realm be replayed against the gateway (a same-realm
        cross-client confused-deputy). Fail closed: a token must carry an
        audience that names this gateway.

        The OBO exchanged-token check (``exchanged_token_gateway_audiences``)
        refuses tokens carrying any of these, so a new way for the gateway to
        accept a token (for example per-server extra audiences) must be
        reflected here too. ``test_validate_token_ignores_per_server_extra_audiences``
        fails if ``validate_token`` starts honoring ``extra_audiences`` first.
        """
        return [self.client_id, self.m2m_client_id, "mcp-gateway"]

    def _validate_self_signed_token(self, token: str) -> dict[str, Any]:
        """Validate a self-signed JWT token generated by our auth server.

        Self-signed tokens are generated for OAuth users to use for programmatic
        API access. They contain the user's identity, groups, and scopes.

        Args:
            token: The self-signed JWT token to validate

        Returns:
            Dictionary containing validation results

        Raises:
            ValueError: If token validation fails
        """
        try:
            if not SECRET_KEY:
                raise ValueError("SECRET_KEY is required for self-signed token validation")
            claims = jwt.decode(
                token,
                SECRET_KEY,
                algorithms=["HS256"],
                audience=JWT_AUDIENCE,
                issuer=JWT_ISSUER,
                options={"verify_exp": True, "verify_iat": True, "verify_aud": True},
            )

            # Check token_use claim
            token_use = claims.get("token_use")
            if token_use != "access":  # nosec B105 - OAuth2 token type validation per RFC 6749, not a password
                raise ValueError(f"Invalid token_use: {token_use}")

            # Extract scopes from claims
            scopes = []
            if "scope" in claims:
                scope_value = claims["scope"]
                if isinstance(scope_value, str):
                    scopes = scope_value.split() if scope_value else []
                elif isinstance(scope_value, list):
                    scopes = scope_value

            # Extract groups from claims
            groups = normalize_groups_claim(
                claims.get("groups"), source="keycloak self-signed groups"
            )

            # Counts only: group names are organizational PII and the scope list
            # reveals the authz model. The subject is masked (may be an email).
            _sub = str(claims.get("sub") or "")
            _masked_sub = f"{_sub[:4]}***" if _sub else "unknown"
            logger.info(
                "Successfully validated self-signed token for user %s (groups=%d, scopes=%d)",
                _masked_sub,
                len(groups),
                len(scopes),
            )

            return {
                "valid": True,
                "method": "self_signed",
                "data": claims,
                "client_id": claims.get("client_id", "user-generated"),
                "username": claims.get("sub", ""),
                "email": claims.get("email", ""),
                "expires_at": claims.get("exp"),
                "scopes": scopes,
                "groups": groups,
                "token_type": "user_generated",
            }

        except jwt.ExpiredSignatureError:
            logger.warning("Self-signed token validation failed: Token has expired")
            raise ValueError("Token has expired")
        except jwt.InvalidTokenError as e:
            logger.warning(f"Self-signed token validation failed: {e}")
            raise ValueError(f"Invalid self-signed token: {e}")
        except Exception as e:
            logger.error(f"Self-signed token validation error: {e}")
            raise ValueError(f"Self-signed token validation failed: {e}")

    def get_jwks(self) -> dict[str, Any]:
        """Get JSON Web Key Set from Keycloak with caching."""
        current_time = time.time()

        # Check if cache is still valid
        if self._jwks_cache and (current_time - self._jwks_cache_time) < self._jwks_cache_ttl:
            logger.debug("Using cached JWKS")
            return self._jwks_cache

        try:
            logger.debug(f"Fetching JWKS from {self.jwks_url}")
            response = self._http_get(self.jwks_url)
            response.raise_for_status()

            self._jwks_cache = response.json()
            self._jwks_cache_time = current_time

            logger.debug("JWKS fetched and cached successfully")
            return self._jwks_cache

        except Exception as e:
            logger.error(f"Failed to retrieve JWKS from Keycloak: {e}")
            raise ValueError(f"Cannot retrieve JWKS: {e}")

    def exchange_code_for_token(self, code: str, redirect_uri: str) -> dict[str, Any]:
        """Exchange authorization code for access token."""
        try:
            logger.debug("Exchanging authorization code for token")

            data = {
                "grant_type": "authorization_code",
                "code": code,
                "client_id": self.client_id,
                "client_secret": self.client_secret,
                "redirect_uri": redirect_uri,
            }

            response = self._http_post(self.token_url, data=data)
            response.raise_for_status()

            token_data = response.json()
            logger.debug("Token exchange successful")

            return token_data

        except PROVIDER_HTTP_ERRORS as e:
            logger.error(f"Failed to exchange code for token: {e}")
            raise ValueError(f"Token exchange failed: {e}")

    def get_user_info(self, access_token: str) -> dict[str, Any]:
        """Get user information from Keycloak."""
        try:
            logger.debug("Fetching user info from Keycloak")

            headers = {"Authorization": f"Bearer {access_token}"}
            response = self._http_get(self.userinfo_url, headers=headers)
            response.raise_for_status()

            user_info = response.json()
            logger.debug(
                f"User info retrieved for: {user_info.get('preferred_username', 'unknown')}"
            )

            return user_info

        except PROVIDER_HTTP_ERRORS as e:
            logger.error(f"Failed to get user info: {e}")
            raise ValueError(f"User info retrieval failed: {e}")

    def get_auth_url(self, redirect_uri: str, state: str, scope: str | None = None) -> str:
        """Get Keycloak authorization URL."""
        logger.debug(f"Generating auth URL with redirect_uri: {redirect_uri}")

        params = {
            "client_id": self.client_id,
            "response_type": "code",
            "scope": scope or "openid email profile",
            "redirect_uri": redirect_uri,
            "state": state,
        }

        auth_url = f"{self.auth_url}?{urlencode(params)}"
        logger.debug(f"Generated auth URL: {auth_url}")

        return auth_url

    def get_logout_url(self, redirect_uri: str) -> str:
        """Get Keycloak logout URL."""
        logger.debug(f"Generating logout URL with redirect_uri: {redirect_uri}")

        params = {"client_id": self.client_id, "post_logout_redirect_uri": redirect_uri}

        logout_url = f"{self.logout_url}?{urlencode(params)}"
        logger.debug(f"Generated logout URL: {logout_url}")

        return logout_url

    def refresh_token(self, refresh_token: str) -> dict[str, Any]:
        """Refresh an access token using a refresh token."""
        try:
            logger.debug("Refreshing access token")

            data = {
                "grant_type": "refresh_token",
                "refresh_token": refresh_token,
                "client_id": self.client_id,
                "client_secret": self.client_secret,
            }

            response = self._http_post(self.token_url, data=data)
            response.raise_for_status()

            token_data = response.json()
            logger.debug("Token refresh successful")

            return token_data

        except PROVIDER_HTTP_ERRORS as e:
            logger.error(f"Failed to refresh token: {e}")
            raise ValueError(f"Token refresh failed: {e}")

    def validate_m2m_token(self, token: str) -> dict[str, Any]:
        """Validate a machine-to-machine token."""
        # M2M tokens use the same validation as regular tokens
        return self.validate_token(token)

    def get_m2m_token(
        self,
        client_id: str | None = None,
        client_secret: str | None = None,
        scope: str | None = None,
    ) -> dict[str, Any]:
        """Get machine-to-machine token using client credentials."""
        try:
            logger.debug("Requesting M2M token using client credentials")

            data = {
                "grant_type": "client_credentials",
                "client_id": client_id or self.m2m_client_id,
                "client_secret": client_secret or self.m2m_client_secret,
                "scope": scope or "openid",
            }

            response = self._http_post(self.token_url, data=data)
            response.raise_for_status()

            token_data = response.json()
            logger.debug("M2M token generation successful")

            return token_data

        except PROVIDER_HTTP_ERRORS as e:
            logger.error(f"Failed to get M2M token: {e}")
            raise ValueError(f"M2M token generation failed: {e}")

    def _rewrite_internal_url(self, value: str) -> str:
        """Rewrite one string onto the external host if it is an internal URL.

        The internal URL is only replaced at a real URL boundary. A bare
        ``startswith`` would let an internal base of ``http://keycloak:8080``
        also match ``http://keycloak:80801``, i.e. a different port on the same
        host, and silently rewrite it.

        Args:
            value: Any string from the discovery document.

        Returns:
            The rewritten URL, or the input unchanged when it is not an internal
            Keycloak URL.
        """
        if not value.startswith(self.keycloak_url):
            return value
        tail = value[len(self.keycloak_url) :]
        if tail and tail[0] not in _URL_BOUNDARY_CHARS:
            return value
        return f"{self.keycloak_external_url}{tail}"

    def _rewrite_internal_urls(self, node: Any) -> Any:
        """Recursively rewrite every internal Keycloak URL in a JSON structure.

        Returns new containers rather than mutating in place. The discovery
        cache already hands each caller its own copy; not mutating keeps this
        safe without relying on that.

        Args:
            node: Any JSON value from the discovery document.

        Returns:
            A structurally equal value with internal URLs rewritten.
        """
        if isinstance(node, str):
            return self._rewrite_internal_url(node)
        if isinstance(node, dict):
            return {key: self._rewrite_internal_urls(value) for key, value in node.items()}
        if isinstance(node, list):
            return [self._rewrite_internal_urls(value) for value in node]
        return node

    def authorization_server_metadata(self) -> dict[str, Any]:
        """Return Keycloak's RFC 8414 metadata, with internal hostnames rewritten.

        Keycloak's OpenID configuration is RFC 8414-shaped already. We fetch it
        from the internal cluster URL but rewrite every endpoint onto the
        external URL so a discovery client lands on the correct host.

        The rewrite walks the whole document rather than a list of known field
        names. An allowlist silently left behind every field it did not
        enumerate -- ``check_session_iframe``, ``pushed_authorization_request_
        endpoint``, ``backchannel_authentication_endpoint`` and the entire
        nested ``mtls_endpoint_aliases`` object -- so a client using PAR, CIBA,
        mTLS client auth or OIDC session management was handed an unreachable
        internal URL while the primary endpoints looked correct (issue #1649).
        It also meant every field Keycloak adds in a future release starts out
        broken by default. Walking the document inverts that: a field is
        rewritten because it points at the internal host, not because someone
        remembered to list it.
        """
        config = self._get_openid_configuration()
        if self.keycloak_url == self.keycloak_external_url:
            return dict(config)

        rewritten = self._rewrite_internal_urls(config)
        # _rewrite_internal_urls returns a dict for a dict input; assert the
        # shape for mypy and for a malformed upstream document.
        return rewritten if isinstance(rewritten, dict) else dict(config)

    def _get_openid_configuration(self) -> dict[str, Any]:
        """Return Keycloak's discovery document, shared across instances by ``config_url``.

        Raises:
            ValueError: If the discovery document cannot be retrieved.
        """
        return self._fetch_shared_openid_configuration(self.config_url)

    def _check_keycloak_health(self) -> bool:
        """Check if Keycloak is healthy and accessible."""
        try:
            health_url = f"{self.keycloak_url}/health/ready"
            response = self._http_get(health_url, timeout=_HEALTH_CHECK_TIMEOUT_SECONDS)
            return response.status_code == 200
        except Exception:
            return False

    def get_provider_info(self) -> dict[str, Any]:
        """Get provider-specific information."""
        return {
            "provider_type": "keycloak",
            "keycloak_url": self.keycloak_url,
            "realm": self.realm,
            "client_id": self.client_id,
            "endpoints": {
                "auth": self.auth_url,
                "token": self.token_url,
                "userinfo": self.userinfo_url,
                "jwks": self.jwks_url,
                "logout": self.logout_url,
                "config": self.config_url,
            },
            "healthy": self._check_keycloak_health(),
        }
