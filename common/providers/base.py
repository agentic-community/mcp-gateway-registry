"""Base authentication provider interface."""

import copy
import logging
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, ClassVar
from urllib.parse import urlencode

import httpx
import jwt
import requests

from common.exceptions import UrlValidationError
from common.url_guard import (
    CREDENTIALED_OAUTH_PROFILE,
    guarded_client,
    validate_url,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
)

logger = logging.getLogger(__name__)

# A token whose `kid` is not in the cached JWKS triggers at most one refetch per
# JWKS URL in this window. That picks up an IdP key rotation within seconds
# while stopping a stream of tokens with made-up `kid` values from turning every
# request into an outbound fetch.
JWKS_KID_MISS_REFRESH_INTERVAL_SECONDS: int = 60


@dataclass
class _SharedJwksEntry:
    """JWKS state for one JWKS URL, shared by every provider instance using it."""

    jwks: dict[str, Any] | None = None
    fetched_at: float = 0.0
    last_kid_miss_refresh: float = 0.0


def _match_jwks_key(
    jwks: dict[str, Any],
    kid: str,
) -> Any | None:
    """Return the public key for `kid` from a JWKS document, or None."""
    for key in jwks.get("keys", []):
        if key.get("kid") == kid:
            return jwt.PyJWK(key).key
    return None


class IdTokenVerificationError(Exception):
    """Raised when an OIDC id_token cannot be cryptographically verified.

    Signals that a present id_token failed signature, issuer, audience, or
    expiry verification. Callers MUST fail closed on this error (deny the
    login) rather than fall back to an unverified claim source, because a
    verification failure indicates the token may have been forged or tampered.
    """


def normalize_groups_claim(value: Any, *, source: str) -> list[str]:
    """Validate a token's ``groups`` claim as a JSON array of strings.

    Fail closed: accept ONLY a list whose every element is a string. An
    absent or null claim is the normal machine-to-machine case and maps to an
    empty list.

    Args:
        value: The raw claim value decoded from the already signature-verified
            JWT (or an equivalent verified userinfo/id-token field).
        source: Short label naming the claim/provider for the rejection log.

    Returns:
        The validated list of group names (possibly empty).

    Raises:
        ValueError: When the claim is present but is not a JSON array of
            strings.
    """
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(group, str) for group in value):
        logger.warning(
            "Rejecting token: %s claim is not a JSON array of strings (got %s)",
            source,
            type(value).__name__,
        )
        raise ValueError(f"Invalid {source} claim: expected a JSON array of strings")
    return value


class AuthProvider(ABC):
    """Shared OIDC behavior and process-wide provider metadata caches.

    JWKS and discovery entries are keyed by endpoint rather than provider
    instance because the factory creates a new adapter for each request.
    Providers publish their endpoints through properties so discovery-backed
    adapters can resolve the current endpoint on every call.
    """

    _shared_jwks: ClassVar[dict[str, _SharedJwksEntry]] = {}
    _shared_jwks_lock: ClassVar[threading.Lock] = threading.Lock()
    _shared_discovery: ClassVar[dict[str, dict[str, Any]]] = {}
    _shared_discovery_lock: ClassVar[threading.Lock] = threading.Lock()

    _token_url: str
    _userinfo_url: str
    _auth_url: str
    _logout_url: str
    _jwks_url: str
    client_id: str
    client_secret: str

    _OIDC_HTTP_TIMEOUT_SECONDS: int = 10
    _TOKEN_REQUEST_HEADERS: ClassVar[dict[str, str]] = {
        "Content-Type": "application/x-www-form-urlencoded",
        "Accept": "application/json",
    }

    @property
    def token_url(self) -> str:
        """Return the token endpoint."""
        return self._token_url

    @property
    def userinfo_url(self) -> str:
        """Return the userinfo endpoint."""
        return self._userinfo_url

    @property
    def auth_url(self) -> str:
        """Return the authorization endpoint."""
        return self._auth_url

    @property
    def logout_url(self) -> str:
        """Return the end-session endpoint."""
        return self._logout_url

    @property
    def jwks_url(self) -> str:
        """URL the shared JWKS fetch reads."""
        return self._jwks_url

    #: Provider name used in the JWKS failure log line.
    _jwks_provider_name: str = "the identity provider"
    #: Seconds a fetched key set stays fresh.
    _jwks_cache_ttl: int = 3600
    #: Fetch attempts before giving up, with a 1s pause between tries.
    _jwks_fetch_attempts: int = 1
    #: Whether an EXPIRED cached key set may be served when every fetch attempt
    #: fails. Off by default: serving keys past their TTL outlives the IdP's key
    #: rotation, so only providers that must tolerate a flaky JWKS endpoint opt
    #: in. It never widens which keys are accepted — only how long a key set
    #: this provider already published stays usable.
    _jwks_serve_stale_on_failure: bool = False
    #: Cache state, class-level so a provider need not initialize it.

    def _fetch_jwks_cached(self) -> dict[str, Any]:
        """Return this provider's JWKS, fetching it only when the cache is cold.

        The shared implementation behind every provider's ``get_jwks()``: it
        serves a cached key set while it is within ``_jwks_cache_ttl``, and
        otherwise fetches ``jwks_url`` up to ``_jwks_fetch_attempts`` times.
        When every attempt fails it either serves the expired cache (providers
        that opted into ``_jwks_serve_stale_on_failure``) or fails closed.

        Returns:
            The JWKS document as a dict.

        Raises:
            ValueError: If the key set cannot be retrieved and no usable cache
                is available, so no token can be verified.
        """
        current_time = time.time()

        cached = self._jwks_cache
        if cached and (current_time - self._jwks_cache_time) < self._jwks_cache_ttl:
            logger.debug("Using cached JWKS")
            return cached

        attempts = max(1, self._jwks_fetch_attempts)
        last_error: Exception | None = None
        for attempt in range(1, attempts + 1):
            try:
                # ``jwks_url`` is read inside the try because a discovery-driven
                # provider resolves it over the network, and that failure has to
                # be retried and reported as a JWKS failure like any other.
                logger.debug(f"Fetching JWKS (attempt {attempt}/{attempts}) from {self.jwks_url}")
                response = requests.get(self.jwks_url, timeout=10)
                response.raise_for_status()

                document: dict[str, Any] = response.json()
                self._jwks_cache = document
                self._jwks_cache_time = current_time

                logger.debug("JWKS fetched and cached successfully")
                return document

            except Exception as e:
                last_error = e
                if attempts > 1:
                    logger.warning(f"JWKS fetch attempt {attempt} failed: {e}")
                if attempt < attempts:
                    time.sleep(1)  # Brief delay before retry

        if self._jwks_serve_stale_on_failure and cached:
            logger.warning(
                f"JWKS fetch failed after {attempts} attempts, using stale cache "
                f"(age: {current_time - self._jwks_cache_time:.0f}s): {last_error}"
            )
            return cached

        logger.error(f"Failed to retrieve JWKS from {self._jwks_provider_name}: {last_error}")
        raise ValueError(f"Cannot retrieve JWKS: {last_error}")

    @classmethod
    def _clear_shared_discovery_cache(cls) -> None:
        """Drop every cached discovery document (test helper and operational reset)."""
        with cls._shared_discovery_lock:
            AuthProvider._shared_discovery.clear()

    def _fetch_shared_openid_configuration(
        self,
        config_url: str,
    ) -> dict[str, Any]:
        """Fetch an OpenID Connect discovery document, cached for the process.

        The cache is on the class, keyed by `config_url`. ``get_auth_provider()``
        builds a new provider per request, so a cache on the instance (an
        ``@lru_cache`` on a method, keyed on ``self``) refetched discovery on
        every request. A failed fetch is not cached. Each caller gets its own
        deep copy, so a caller that edits the result cannot change it for
        later requests.

        Args:
            config_url: The provider's ``/.well-known/openid-configuration`` URL.

        Returns:
            A private copy of the discovery document.

        Raises:
            ValueError: If the discovery document cannot be retrieved.
        """
        with self._shared_discovery_lock:
            cached = AuthProvider._shared_discovery.get(config_url)
        if cached is not None:
            return copy.deepcopy(cached)

        try:
            logger.debug(f"Fetching OpenID configuration from {config_url}")
            response = requests.get(config_url, timeout=10)
            response.raise_for_status()
            config: dict[str, Any] = response.json()
        except requests.RequestException as e:
            logger.error(f"Failed to get OpenID configuration: {e}")
            raise ValueError(f"OpenID configuration retrieval failed: {e}") from e

        logger.debug("OpenID configuration retrieved successfully")
        with self._shared_discovery_lock:
            AuthProvider._shared_discovery[config_url] = config
        return copy.deepcopy(config)

    @classmethod
    def _clear_shared_jwks_cache(cls) -> None:
        """Drop every shared JWKS entry (test helper and operational reset)."""
        with cls._shared_jwks_lock:
            AuthProvider._shared_jwks.clear()

    def _jwks_cache_key(self) -> str:
        """Key for this provider's shared JWKS entry; the JWKS URL by default.

        Override when reading ``jwks_url`` is itself expensive (for example,
        when it comes from an OIDC discovery fetch).
        """
        return str(self.jwks_url)  # type: ignore[attr-defined]

    def _shared_jwks_entry(self) -> _SharedJwksEntry:
        """Return the shared JWKS entry for this provider's cache key."""
        key = self._jwks_cache_key()
        with self._shared_jwks_lock:
            entry = AuthProvider._shared_jwks.get(key)
            if entry is None:
                entry = _SharedJwksEntry()
                AuthProvider._shared_jwks[key] = entry
            return entry

    @property
    def _jwks_cache(self) -> dict[str, Any] | None:
        return self._shared_jwks_entry().jwks

    @_jwks_cache.setter
    def _jwks_cache(self, value: dict[str, Any] | None) -> None:
        self._shared_jwks_entry().jwks = value

    @property
    def _jwks_cache_time(self) -> float:
        return self._shared_jwks_entry().fetched_at

    @_jwks_cache_time.setter
    def _jwks_cache_time(self, value: float) -> None:
        self._shared_jwks_entry().fetched_at = value

    def _claim_kid_miss_refresh(self) -> bool:
        """Reserve this URL's kid-miss refresh slot; False if used within the window."""
        entry = self._shared_jwks_entry()
        now = time.time()
        with self._shared_jwks_lock:
            if now - entry.last_kid_miss_refresh < JWKS_KID_MISS_REFRESH_INTERVAL_SECONDS:
                return False
            entry.last_kid_miss_refresh = now
            return True

    def _refetch_jwks_for_kid(
        self,
        kid: str,
    ) -> Any | None:
        """Force one JWKS refetch and look up `kid` again.

        Expires the shared entry so ``get_jwks()`` fetches, then restores the
        previous fetch time if the fetch did not store a new document. Without
        that restore, a failed refetch would leave the entry expired and every
        later request would hit the IdP.
        """
        previous_fetch_time = self._jwks_cache_time
        self._jwks_cache_time = 0.0
        try:
            jwks = self.get_jwks()
        except ValueError as e:
            logger.warning(f"JWKS refetch for unknown kid failed: {e}")
            return None
        finally:
            if self._jwks_cache_time == 0.0:
                self._jwks_cache_time = previous_fetch_time
        return _match_jwks_key(jwks, kid)

    def _find_jwks_signing_key(
        self,
        kid: str,
    ) -> Any | None:
        """Return the JWKS public key for `kid`, refetching once on a miss.

        A miss usually means the IdP rotated its signing keys since the JWKS was
        cached. The refetch is rate-limited per JWKS URL by
        ``JWKS_KID_MISS_REFRESH_INTERVAL_SECONDS``. A key that is still absent
        returns None, and the caller rejects the token.

        Args:
            kid: The ``kid`` from the token's (unverified) header.

        Returns:
            The public key object for PyJWT, or None when no key matches.

        Raises:
            ValueError: If the initial JWKS retrieval fails.
        """
        signing_key = _match_jwks_key(self.get_jwks(), kid)
        if signing_key is not None:
            return signing_key

        if not self._claim_kid_miss_refresh():
            logger.warning(f"No JWKS key for kid {kid!r}; refetch is rate-limited, rejecting")
            return None

        logger.info(f"No JWKS key for kid {kid!r}; refetching JWKS once")
        return self._refetch_jwks_for_kid(kid)

    def _signing_key_for_token(self, token: str) -> Any:
        """Resolve a token's signing key through the shared, rate-limited JWKS cache."""
        unverified_header = jwt.get_unverified_header(token)
        kid = unverified_header.get("kid")
        if not kid:
            raise ValueError("Token missing 'kid' in header")
        signing_key = self._find_jwks_signing_key(kid)
        if signing_key is None:
            raise ValueError(f"No matching key found for kid: {kid}")
        return signing_key

    def _validate_self_signed_hs256_token(
        self,
        token: str,
        secret_key: str | None,
        issuer: str,
        audience: str,
    ) -> dict[str, Any]:
        """Validate a gateway-minted HS256 access token with strict group typing."""
        try:
            if not secret_key:
                raise ValueError("SECRET_KEY is required for self-signed token validation")
            claims = jwt.decode(
                token,
                secret_key,
                algorithms=["HS256"],
                audience=audience,
                issuer=issuer,
                options={"verify_exp": True, "verify_iat": True, "verify_aud": True},
            )
            token_use = claims.get("token_use")
            if token_use != "access":  # nosec B105 - OAuth token-use label
                raise ValueError(f"Invalid token_use: {token_use}")
            scope_value = claims.get("scope")
            scopes = (
                scope_value.split()
                if isinstance(scope_value, str)
                else scope_value
                if isinstance(scope_value, list)
                else []
            )
            groups = normalize_groups_claim(
                claims.get("groups"),
                source="self-signed groups",
            )
            subject = str(claims.get("sub") or "")
            masked_subject = f"{subject[:4]}***" if subject else "unknown"
            logger.info(
                "Successfully validated self-signed token for user %s (groups=%d, scopes=%d)",
                masked_subject,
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
                "token_type": "user_generated",  # nosec B105 - token type label
            }
        except jwt.ExpiredSignatureError as exc:
            logger.warning("Self-signed token validation failed: Token has expired")
            raise ValueError("Token has expired") from exc
        except jwt.InvalidTokenError as exc:
            logger.warning("Self-signed token validation failed: %s", type(exc).__name__)
            raise ValueError("Invalid self-signed token") from exc
        except Exception as exc:
            logger.error("Self-signed token validation failed: %s", type(exc).__name__)
            raise ValueError("Self-signed token validation failed") from exc

    def _verify_id_token_with_jwks(
        self,
        id_token: str,
        valid_issuers: list[str],
        accepted_audiences: list[str],
        leeway_seconds: int = 0,
        expected_nonce: str | None = None,
    ) -> dict[str, Any]:
        """Cryptographically verify an OIDC id_token against the provider JWKS.

        This is the single shared verification path for id_tokens received from
        an OAuth2 token endpoint. It verifies the RS256 signature against the
        provider's published JWKS, and enforces issuer, audience, and expiry
        BEFORE any claim is returned. It fails closed: any missing key,
        unknown issuer, bad audience, expired token, or malformed input raises
        ``IdTokenVerificationError`` and no claims are returned.

        When ``expected_nonce`` is supplied, the token's ``nonce`` claim is
        enforced AFTER signature verification: the claim must be present and
        equal the value bound to this login. This binds a (validly signed)
        id_token to the specific authorization request it was issued for,
        defeating replay/injection of a token minted for a different login.

        Args:
            id_token: The raw compact-serialized JWT id_token string.
            valid_issuers: Issuers the token's ``iss`` claim may match. The
                token issuer is matched against this allowlist before signature
                verification so PyJWT validates against the exact expected value.
            accepted_audiences: Audiences the token's ``aud`` claim may match.
                For id_tokens this is normally the OAuth2 client_id only.
            leeway_seconds: Optional clock-skew leeway for expiry checks.
            expected_nonce: The nonce bound to this login (persisted in the
                OAuth2 flow cookie). When not ``None`` the verified token's
                ``nonce`` claim MUST match it exactly; a missing or mismatched
                nonce fails closed. ``None`` skips the nonce check (used only
                where no nonce was issued, e.g. a legacy in-flight login).

        Returns:
            The verified claim set as a dict. Safe to trust for identity and
            authorization decisions.

        Raises:
            IdTokenVerificationError: If the token is absent, malformed, signed
                by an unknown key, from an unexpected issuer/audience, expired,
                nonce-mismatched, or otherwise fails verification.
        """
        if not id_token or not isinstance(id_token, str):
            raise IdTokenVerificationError("id_token is missing or not a string")

        if not valid_issuers:
            raise IdTokenVerificationError("No valid issuers configured for id_token verification")

        if not accepted_audiences:
            raise IdTokenVerificationError(
                "No accepted audiences configured for id_token verification"
            )

        try:
            unverified_header = jwt.get_unverified_header(id_token)
        except jwt.InvalidTokenError as e:
            raise IdTokenVerificationError(f"Malformed id_token header: {e}") from e

        kid = unverified_header.get("kid")
        if not kid:
            raise IdTokenVerificationError("id_token header missing 'kid'")

        alg = unverified_header.get("alg")
        if alg != "RS256":
            # OIDC id_tokens from the supported IdPs are RS256. Reject anything
            # else (notably 'none' and HS256, which would let an attacker sign
            # with a public value) instead of trusting the header's algorithm.
            raise IdTokenVerificationError(f"Unsupported id_token signing algorithm: {alg}")

        # Determine the expected issuer without trusting a signature yet: read
        # the unverified 'iss' only to pick which allowlisted issuer PyJWT will
        # enforce. The subsequent jwt.decode still verifies the signature and
        # re-checks iss against this exact value, so a spoofed iss cannot pass.
        try:
            unverified_claims = jwt.decode(id_token, options={"verify_signature": False})
        except jwt.InvalidTokenError as e:
            raise IdTokenVerificationError(f"Malformed id_token payload: {e}") from e

        token_issuer = unverified_claims.get("iss")
        if token_issuer not in valid_issuers:
            raise IdTokenVerificationError(
                f"id_token issuer '{token_issuer}' is not in the expected issuer allowlist"
            )

        try:
            signing_key = self._find_jwks_signing_key(kid)
        except Exception as e:
            # Fail closed: if we cannot reach the JWKS, we cannot verify.
            raise IdTokenVerificationError(f"Unable to retrieve JWKS for verification: {e}") from e

        if signing_key is None:
            raise IdTokenVerificationError(f"No JWKS key matches id_token 'kid': {kid}")

        try:
            claims: dict[str, Any] = jwt.decode(
                id_token,
                signing_key,
                algorithms=["RS256"],
                issuer=token_issuer,
                audience=accepted_audiences,
                leeway=leeway_seconds,
                options={
                    "verify_signature": True,
                    "verify_exp": True,
                    "verify_iat": True,
                    "verify_aud": True,
                    "require": ["exp", "iss", "aud"],
                },
            )
        except jwt.InvalidTokenError as e:
            raise IdTokenVerificationError(f"id_token verification failed: {e}") from e

        # Bind the (now cryptographically verified) token to THIS login. Done
        # after signature verification so a forged nonce on an unsigned token
        # can never reach this check. A signed token whose nonce does not match
        # the one bound to this authorization request is a replay/injection.
        if expected_nonce is not None:
            token_nonce = claims.get("nonce")
            if not token_nonce or token_nonce != expected_nonce:
                raise IdTokenVerificationError(
                    "id_token nonce does not match the value bound to this login"
                )

        return claims

    def validate_id_token(
        self,
        id_token: str,
        expected_nonce: str | None = None,
    ) -> dict[str, Any]:
        """Verify an OIDC id_token and return its verified claims.

        Providers that issue an id_token during the authorization-code flow MUST
        override this to verify the token's signature (against their JWKS),
        issuer, audience (the gateway's client_id), and expiry before returning
        any claim. The default implementation refuses to trust an id_token,
        failing closed for providers that have not opted in.

        Args:
            id_token: The raw id_token string from the token endpoint.
            expected_nonce: The nonce bound to this login. When not ``None`` the
                verified token's ``nonce`` claim must match it exactly (replay
                protection). Overriding implementations MUST forward this to
                ``_verify_id_token_with_jwks``.

        Returns:
            The verified claim set.

        Raises:
            IdTokenVerificationError: Always, unless a subclass overrides this
                with a real JWKS-backed verification.
        """
        raise IdTokenVerificationError(
            f"{type(self).__name__} does not support verified id_token extraction"
        )

    async def recover_bearer_groups(
        self,
        validation_result: dict[str, Any],
        access_token: str,
    ) -> list[str] | None:
        """Return recovered groups, or None when this provider uses inline claims.

        A confirmed empty membership is [], not None. Providers that need an
        external lookup override this method and raise on lookup failure.

        Args:
            validation_result: The provider's verified token result.
            access_token: The bearer token presented to the gateway.

        Returns:
            Recovered memberships, or None to leave the claims unchanged.
        """
        return None

    def is_delegated_user(self, validation_result: dict[str, Any]) -> bool:
        """Whether the verified result is a user token, not an M2M client.

        Args:
            validation_result: The provider's verified token result.

        Returns:
            False unless a provider implements delegated-user classification.
        """
        return False

    @abstractmethod
    def validate_token(self, token: str, **kwargs: Any) -> dict[str, Any]:
        """Validate an access token and return user info.

        Args:
            token: The access token to validate
            **kwargs: Additional provider-specific arguments

        Returns:
            Dictionary containing:
                - valid: Boolean indicating if token is valid
                - username: User's username
                - email: User's email address
                - groups: List of group memberships
                - scopes: List of token scopes
                - client_id: Client ID that issued the token
                - method: Authentication method used
                - data: Raw token claims/data

        Raises:
            ValueError: If token validation fails
        """
        pass

    @abstractmethod
    def get_jwks(self) -> dict[str, Any]:
        """Get JSON Web Key Set for token validation.

        Returns:
            Dictionary containing the JWKS data

        Raises:
            ValueError: If JWKS cannot be retrieved
        """
        pass

    # ----------------------------------------------------------- OIDC flows --
    # The authorization-code exchange, refresh grant, userinfo fetch, and the
    # two URL builders are the same OAuth2/OIDC dance at every IdP we support,
    # so they live here once. A provider supplies its four endpoint URLs and,
    # where its IdP genuinely deviates, overrides one knob:
    #
    #   _default_login_scope   -- Okta/PingFederate must request ``groups``,
    #                             because their group claim drives authorization.
    #   _logout_redirect_param -- the query parameter the IdP actually honors:
    #                             ``post_logout_redirect_uri`` (OIDC RP-initiated
    #                             logout), ``logout_uri`` (Cognito), ``returnTo``
    #                             (Auth0). Using the wrong name does not error --
    #                             the user simply never comes back to the app.
    #   _extra_auth_params()   -- Auth0 needs ``audience`` or it mints an opaque
    #                             token the gateway cannot validate.

    #: Default scope requested at the authorization endpoint. MUST include
    #: ``openid`` or the IdP returns no id_token and login cannot establish an
    #: identity.
    _default_login_scope: str = "openid email profile"

    #: Query parameter carrying the post-logout return URL.
    _logout_redirect_param: str = "post_logout_redirect_uri"

    #: Claim used only to name the principal in a debug log line.
    _userinfo_log_claim: str = "sub"

    def _extra_auth_params(self) -> dict[str, str]:
        """Provider-specific extras for the authorization URL."""
        return {}

    def _post_to_token_endpoint(self, data: dict[str, str], operation: str) -> dict[str, Any]:
        """POST a grant to the IdP's token endpoint and return the token response.

        Credentials travel in the form body, never the query string, so they stay
        out of proxy logs and browser history. Any transport or non-2xx response
        raises: a caller must never mistake a failed grant for a successful one.

        Args:
            data: Form fields for the grant (already includes client credentials).
            operation: Human-readable operation name for the error message.

        Returns:
            The IdP's token response.

        Raises:
            ValueError: On any transport error or non-2xx response.
        """
        try:
            logger.debug("%s: posting to token endpoint", operation)
            validate_url(
                self.token_url,
                profile=CREDENTIALED_OAUTH_PROFILE,
                resolve=False,
            )
            with guarded_client(
                profile=CREDENTIALED_OAUTH_PROFILE,
                timeout=self._OIDC_HTTP_TIMEOUT_SECONDS,
                follow_redirects=False,
            ) as client:
                response = client.post(
                    self.token_url,
                    data=data,
                    headers=self._TOKEN_REQUEST_HEADERS,
                )
                response.raise_for_status()
                token_data = response.json()
            if not isinstance(token_data, dict):
                raise ValueError("token endpoint returned a non-object response")
            logger.debug("%s: successful", operation)
            return token_data
        except (
            httpx.HTTPError,
            requests.RequestException,
            UrlValidationError,
            ValueError,
            TypeError,
        ) as exc:
            logger.warning("%s failed; type=%s", operation, type(exc).__name__)
            raise ValueError(f"{operation} failed") from exc

    def _client_credentials_fields(self) -> dict[str, str]:
        """Client authentication fields sent with every grant.

        These IdPs are configured as confidential clients, so a grant without the
        secret is rejected with 401.
        """
        return {"client_id": self.client_id, "client_secret": self.client_secret}

    def exchange_code_for_token(self, code: str, redirect_uri: str) -> dict[str, Any]:
        """Exchange an authorization code for tokens.

        Args:
            code: Authorization code from the IdP callback.
            redirect_uri: The redirect URI used in the authorization request. The
                IdP re-checks it, so it must match byte for byte.

        Returns:
            The IdP's token response (access_token, id_token, refresh_token, ...).

        Raises:
            ValueError: If the exchange fails.
        """
        return self._post_to_token_endpoint(
            {
                "grant_type": "authorization_code",
                "code": code,
                "redirect_uri": redirect_uri,
                **self._client_credentials_fields(),
            },
            operation="Token exchange",
        )

    def refresh_token(self, refresh_token: str) -> dict[str, Any]:
        """Trade a refresh token for a fresh access token.

        Args:
            refresh_token: Refresh token from an earlier token response.

        Returns:
            The IdP's token response.

        Raises:
            ValueError: If the refresh fails.
        """
        return self._post_to_token_endpoint(
            {
                "grant_type": "refresh_token",
                "refresh_token": refresh_token,
                **self._client_credentials_fields(),
            },
            operation="Token refresh",
        )

    def get_user_info(self, access_token: str) -> dict[str, Any]:
        """Read the principal's claims from the IdP's userinfo endpoint.

        Args:
            access_token: Access token to present as a Bearer credential.

        Returns:
            The claims the IdP publishes for this principal.

        Raises:
            ValueError: On any transport error or non-2xx response. Fails closed:
                a partial or empty identity must never reach the caller.
        """
        try:
            logger.debug("Fetching user info")
            validate_url(
                self.userinfo_url,
                profile=CREDENTIALED_OAUTH_PROFILE,
                resolve=False,
            )
            with guarded_client(
                profile=CREDENTIALED_OAUTH_PROFILE,
                timeout=self._OIDC_HTTP_TIMEOUT_SECONDS,
                follow_redirects=False,
            ) as client:
                response = client.get(
                    self.userinfo_url,
                    headers={"Authorization": f"Bearer {access_token}"},
                )
                response.raise_for_status()
                user_info = response.json()
            if not isinstance(user_info, dict):
                raise ValueError("userinfo endpoint returned a non-object response")
            logger.debug(
                "User info retrieved for: %s",
                user_info.get(self._userinfo_log_claim, "unknown"),
            )
            return user_info
        except (
            httpx.HTTPError,
            requests.RequestException,
            UrlValidationError,
            ValueError,
            TypeError,
        ) as exc:
            logger.warning("User info retrieval failed; type=%s", type(exc).__name__)
            raise ValueError("User info retrieval failed") from exc

    def get_auth_url(self, redirect_uri: str, state: str, scope: str | None = None) -> str:
        """Build the authorization-endpoint URL that starts an interactive login.

        Args:
            redirect_uri: Where the IdP sends the user back with the code.
            state: Opaque CSRF value the callback must echo.
            scope: Overrides the provider's default login scope.

        Returns:
            Full authorization URL. Carries no client secret -- this URL is handed
            to the user's browser.
        """
        params = {
            "client_id": self.client_id,
            "response_type": "code",
            "scope": scope or self._default_login_scope,
            "redirect_uri": redirect_uri,
            "state": state,
            **self._extra_auth_params(),
        }
        logger.debug(f"Generated auth URL for endpoint: {self.auth_url}")
        return f"{self.auth_url}?{urlencode(params)}"

    def get_logout_url(self, redirect_uri: str) -> str:
        """Build the IdP logout URL that ends the upstream session.

        Args:
            redirect_uri: Where the IdP should return the user after logout.

        Returns:
            Full logout URL, using the return-URL parameter this IdP honors
            (see ``_logout_redirect_param``).
        """
        params = {
            "client_id": self.client_id,
            self._logout_redirect_param: redirect_uri,
        }
        logger.debug(f"Generated logout URL for endpoint: {self.logout_url}")
        return f"{self.logout_url}?{urlencode(params)}"

    def extract_user_from_tokens(
        self,
        token_data: dict[str, Any],
        expected_nonce: str | None = None,
    ) -> dict[str, Any]:
        """Map a provider token response to the login-session identity."""
        raise NotImplementedError(
            f"{self.__class__.__name__} does not extract login identity from tokens"
        )

    @abstractmethod
    async def map_session_user(
        self,
        claims: dict[str, Any],
        *,
        access_token: str | None = None,
    ) -> dict[str, Any]:
        """Map this IdP's VERIFIED claims onto the gateway's session identity.

        Every IdP answers the same five questions with different claims: who is
        this, what is their email, what do we display, what stable subject do we
        key on, and which groups do they carry. That mapping is the one piece of
        the login flow that genuinely cannot be shared -- Entra may put groups in
        ``roles``, PingFederate in a deployment-configured claim, Cognito in the
        access token -- so it belongs to the adapter that knows the IdP, not to
        the callback route.

        SECURITY: ``claims`` MUST already be cryptographically verified. The
        caller verifies (signature, issuer, audience, expiry, nonce) at a single
        fail-closed chokepoint and passes the result here; an implementation must
        never re-derive identity from an unverified token.

        Args:
            claims: Verified id_token claims (or, for Cognito, the verified
                access-token validation result).
            access_token: The access token, for the rare provider that must call
                the IdP again to complete the mapping -- Entra resolves group
                overage through Microsoft Graph. Never used as a claim source.

        Returns:
            Dictionary with ``username``, ``email``, ``name``, ``subject`` and
            ``groups``. ``groups`` is always a list, never None: an absent claim
            means "no groups", and a caller must not have to distinguish that
            from a mapping failure.
        """
        pass

    def get_provider_info(self) -> dict[str, Any]:
        """Return non-secret provider metadata used by auth-server routes."""
        raise NotImplementedError(f"{type(self).__name__} does not implement get_provider_info()")

    @abstractmethod
    def get_m2m_token(
        self,
        client_id: str | None = None,
        client_secret: str | None = None,
        scope: str | None = None,
    ) -> dict[str, Any]:
        """Get a machine-to-machine token using client credentials.

        Args:
            client_id: Optional client ID (uses default if not provided)
            client_secret: Optional client secret (uses default if not provided)
            scope: Optional scope for the token

        Returns:
            Dictionary containing token response

        Raises:
            ValueError: If token generation fails
        """
        pass

    @abstractmethod
    def authorization_server_metadata(self) -> dict[str, Any]:
        """Return the IdP's RFC 8414 Authorization Server Metadata document.

        Implementations should fetch the upstream OIDC/OAuth metadata, normalize
        any provider-specific quirks (e.g. rehoming Cognito's split endpoints onto
        the cognito-domain host), and return a stable RFC 8414-shaped dict.

        Returns:
            Dictionary conforming to RFC 8414 (issuer, authorization_endpoint,
            token_endpoint, jwks_uri, response_types_supported, ...).

        Raises:
            ValueError: If upstream metadata cannot be fetched or normalized.
        """
        pass

    def authorization_server_issuer(self) -> str:
        """Return the canonical issuer URL of the configured authorization server.

        Used as the `authorization_servers` entry in the gateway's RFC 9728
        Protected Resource Metadata document. Default implementation reads the
        `issuer` field from authorization_server_metadata(); providers can
        override for cheaper lookups.
        """
        metadata = self.authorization_server_metadata()
        issuer = metadata.get("issuer")
        if not issuer:
            raise ValueError("Authorization server metadata missing 'issuer' field")
        return issuer

    def protected_resource_metadata(
        self,
        resource: str,
        scopes_supported: list[str],
        resource_documentation: str | None = None,
    ) -> dict[str, Any]:
        """Build an RFC 9728 Protected Resource Metadata document for this gateway.

        The shape is identical across IdPs; the only per-provider input is the
        authorization server issuer (filled in via authorization_server_issuer()).
        Subclasses generally do not need to override this.

        Args:
            resource: Canonical URL of the MCP resource server (gateway).
                Must be HTTPS in non-local environments and have no trailing slash.
            scopes_supported: List of scope strings the gateway recognizes.
                Caller is responsible for sorting/dedup; this method preserves order.
            resource_documentation: Optional URL to operator-facing OAuth docs.

        Returns:
            Dictionary conforming to RFC 9728 §3.
        """
        document: dict[str, Any] = {
            "resource": resource,
            "authorization_servers": [self.authorization_server_issuer()],
            "scopes_supported": list(scopes_supported),
            "bearer_methods_supported": ["header"],
        }
        if resource_documentation:
            document["resource_documentation"] = resource_documentation
        return document
