"""Generic OpenID Connect authentication provider.

For an identity provider that has no dedicated provider class but follows
OpenID Connect Discovery 1.0: it publishes ``/.well-known/openid-configuration``,
signs tokens with a key from its ``jwks_uri``, and issues id_tokens on the
authorization code flow. Every endpoint comes from discovery, so the only
required settings are the issuer and the gateway's client credentials.

The provider does not manage users or groups. Group memberships arrive in a
token claim (``OIDC_GROUPS_CLAIM``) and are mapped to scopes by the registry's
group mappings, the same as for every other provider.

Security properties:
- The signature is verified before any claim is read. Only the algorithms in
  ``OIDC_ALLOWED_ALGS`` are accepted, and ``none`` and HMAC algorithms are
  refused even if configured, because the key comes from a public JWKS.
- ``iss`` must equal ``OIDC_ISSUER`` exactly. The discovery document's own
  ``issuer`` must match it too (OpenID Connect Discovery 1.0, section 4.3).
- An access token is accepted only when its ``aud`` names this gateway
  (``OIDC_ALLOWED_AUDIENCES``, by default the gateway's canonical resource URL
  from its RFC 9728 metadata). A token minted for another API at the same IdP
  is refused.
- No secret, token or group name is logged.
"""

import base64
import logging
import os
import time
from typing import Any
from urllib.parse import quote, urlencode

import jwt
import requests

from .base import AuthProvider, IdTokenVerificationError, normalize_groups_claim

JWT_ISSUER = os.environ.get("JWT_ISSUER", "mcp-auth-server")
JWT_AUDIENCE = os.environ.get("JWT_AUDIENCE", "mcp-registry")
# SECRET_KEY is enforced at process startup by auth_server/server.py and
# registry/core/config.py; it is read here without a fallback, so self-signed
# token validation fails if it is missing.
SECRET_KEY = os.environ.get("SECRET_KEY")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
)

logger = logging.getLogger(__name__)

# The validator ``method`` reported for a token this provider verified.
OIDC_METHOD: str = "oidc"

DEFAULT_ALLOWED_ALGORITHMS: tuple[str, ...] = ("RS256", "ES256", "PS256")
DEFAULT_SCOPES: tuple[str, ...] = ("openid", "profile", "email")

# Token endpoint client authentication methods this provider can use, in the
# order it prefers them. client_secret_basic is the OAuth 2.0 default when a
# discovery document does not list any method (RFC 8414, section 2).
CLIENT_SECRET_BASIC: str = "client_secret_basic"  # nosec B105 - auth method name, not a secret
CLIENT_SECRET_POST: str = "client_secret_post"  # nosec B105 - auth method name, not a secret
_SUPPORTED_CLIENT_AUTH_METHODS: tuple[str, ...] = (CLIENT_SECRET_BASIC, CLIENT_SECRET_POST)

# Clock-skew leeway for verifying a token minted by an OBO exchange.
_EXCHANGED_TOKEN_LEEWAY_SECONDS: int = 5

_HTTP_TIMEOUT_SECONDS: int = 10


def normalize_oidc_groups(value: Any, *, source: str) -> list[str]:
    """Read a generic OIDC groups claim, allowing a lone string for one group.

    Many OIDC issuers serialise a claim with one value as a plain string and
    only use an array when there are several. A user in exactly one group would
    otherwise be denied outright. The string is taken as that one group name,
    never split on spaces or commas, so it cannot become more groups than the
    issuer sent. Everything else goes through the shared fail-closed rule: a
    JSON array of strings, or absent.

    Raises:
        ValueError: The claim is present but is neither a string nor a JSON
            array of strings.
    """
    if isinstance(value, str):
        value = [value]
    return normalize_groups_claim(value, source=source)


def parse_allowed_algorithms(raw: str | None) -> tuple[str, ...]:
    """Parse ``OIDC_ALLOWED_ALGS`` into an algorithm allowlist.

    Args:
        raw: Comma or space separated algorithm names; empty or None means the
            default (RS256, ES256, PS256).

    Returns:
        The allowlist, in the configured order.

    Raises:
        ValueError: The list names ``none`` or an HMAC algorithm, or is empty
            after parsing. Both would let a token be signed without the IdP's
            private key.
    """
    if not raw or not raw.strip():
        return DEFAULT_ALLOWED_ALGORITHMS
    algorithms: list[str] = []
    for token in raw.replace(",", " ").split():
        name = token.strip()
        if name.lower() == "none" or name.upper().startswith("HS"):
            raise ValueError(
                f"OIDC_ALLOWED_ALGS must not contain '{name}': only asymmetric "
                "algorithms verified against the IdP's JWKS are allowed"
            )
        if name not in algorithms:
            algorithms.append(name)
    if not algorithms:
        raise ValueError("OIDC_ALLOWED_ALGS is empty")
    return tuple(algorithms)


def select_client_auth_method(discovery: dict[str, Any]) -> str:
    """Pick the token endpoint client authentication method from discovery.

    Args:
        discovery: The IdP's discovery document.

    Returns:
        ``client_secret_basic`` or ``client_secret_post``.

    Raises:
        ValueError: The IdP lists neither method (for example it accepts only
            ``private_key_jwt``), so this provider cannot authenticate to it.
    """
    advertised = discovery.get("token_endpoint_auth_methods_supported")
    if not advertised:
        return CLIENT_SECRET_BASIC
    if not isinstance(advertised, list):
        raise ValueError("token_endpoint_auth_methods_supported is not a list")
    for method in _SUPPORTED_CLIENT_AUTH_METHODS:
        if method in advertised:
            return method
    raise ValueError(
        "The IdP supports neither client_secret_basic nor client_secret_post "
        "for token endpoint client authentication"
    )


def client_auth_request_parts(
    client_id: str,
    client_secret: str,
    method: str,
) -> tuple[dict[str, str], dict[str, str]]:
    """Return the form fields and headers that authenticate a token request.

    For ``client_secret_basic`` the id and secret are form-urlencoded before
    they are joined and base64-encoded, as RFC 6749 section 2.3.1 requires, so
    a secret containing ``:`` or ``%`` still authenticates. Only one method is
    used per request.

    Args:
        client_id: The client id.
        client_secret: The client secret.
        method: ``client_secret_basic`` or ``client_secret_post``.

    Returns:
        ``(form_fields, headers)`` to merge into the request.

    Raises:
        ValueError: The method is not supported.
    """
    if method == CLIENT_SECRET_POST:
        return {"client_id": client_id, "client_secret": client_secret}, {}
    if method == CLIENT_SECRET_BASIC:
        pair = f"{quote(client_id, safe='')}:{quote(client_secret, safe='')}"
        encoded = base64.b64encode(pair.encode("utf-8")).decode("ascii")
        return {}, {"Authorization": f"Basic {encoded}"}
    raise ValueError(f"Unsupported client authentication method: {method}")


def _unverified_subject(token: str) -> str:
    """Return the ``sub`` claim of a JWT without verifying its signature.

    Used only to compare the subject of the exchanged token with the subject
    token it came from. The caller has already bound the subject token's
    ``sub`` to the authorized principal, and the IdP verified it during the
    exchange.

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


def _scopes_from_claims(claims: dict[str, Any]) -> list[str]:
    """Read the token's scopes from ``scope`` (string or list) or ``scp``."""
    value = claims.get("scope", claims.get("scp", ""))
    if isinstance(value, list):
        return [item for item in value if isinstance(item, str)]
    if isinstance(value, str):
        return value.split()
    return []


class OidcProvider(AuthProvider):
    """Authentication provider for any OpenID Connect compliant IdP.

    Endpoint URLs are resolved lazily from the issuer's discovery document,
    cached for the process lifetime and shared across instances by
    ``config_url``.
    """

    def __init__(
        self,
        issuer: str,
        client_id: str,
        client_secret: str,
        allowed_audiences: list[str],
        groups_claim: str = "groups",
        username_claim: str = "preferred_username",
        email_claim: str = "email",
        scopes: list[str] | None = None,
        allowed_algorithms: tuple[str, ...] = DEFAULT_ALLOWED_ALGORITHMS,
        m2m_client_id: str | None = None,
        m2m_client_secret: str | None = None,
    ):
        """Initialize the provider.

        Args:
            issuer: The IdP's issuer identifier, exactly as it appears in ``iss``.
            client_id: The gateway's OAuth client id.
            client_secret: The gateway's OAuth client secret.
            allowed_audiences: ``aud`` values that make an access token valid at
                this gateway. Must not be empty.
            groups_claim: Claim holding the user's groups (a JSON array of strings, or one string for a single group).
            username_claim: Claim used as the username; ``sub`` when absent.
            email_claim: Claim holding the email address.
            scopes: Scopes requested on browser login.
            allowed_algorithms: Signing algorithms accepted on tokens.
            m2m_client_id: Client id for client-credentials tokens. There is no
                fallback to the web client: M2M is off when this is unset.
            m2m_client_secret: Secret for ``m2m_client_id``.

        Raises:
            ValueError: No allowed audience is configured.
        """
        audiences = [aud for aud in allowed_audiences if aud]
        if not audiences:
            raise ValueError("OidcProvider needs at least one allowed audience")
        self.issuer_url = issuer
        self.client_id = client_id
        self.client_secret = client_secret
        self.allowed_audiences = audiences
        self.groups_claim = groups_claim
        self.username_claim = username_claim
        self.email_claim = email_claim
        self.scopes = list(scopes or DEFAULT_SCOPES)
        self.allowed_algorithms = tuple(allowed_algorithms)
        self.m2m_client_id = m2m_client_id or ""
        self.m2m_client_secret = m2m_client_secret or ""
        self.config_url = f"{issuer.rstrip('/')}/.well-known/openid-configuration"
        self._jwks_cache_ttl: int = 3600

    # ------------------------------------------------------------------
    # Discovery
    # ------------------------------------------------------------------

    def _get_openid_configuration(self) -> dict[str, Any]:
        """Return the discovery document after checking its issuer.

        Raises:
            ValueError: Discovery failed, or its ``issuer`` differs from the
                configured issuer.
        """
        config = self._fetch_shared_openid_configuration(self.config_url)
        if config.get("issuer") != self.issuer_url:
            raise ValueError("OIDC discovery issuer does not match OIDC_ISSUER; refusing to use it")
        return config

    def _jwks_cache_key(self) -> str:
        """Key the shared JWKS cache by the discovery URL (one issuer, one JWKS)."""
        return self.config_url

    def _required_endpoint(self, field: str) -> str:
        """Return a discovery endpoint, or raise if the IdP does not publish it."""
        value = self._get_openid_configuration().get(field)
        if not isinstance(value, str) or not value:
            raise ValueError(f"OIDC discovery document does not advertise {field}")
        return value

    @property
    def issuer(self) -> str:
        """The configured issuer (the discovery issuer is checked to equal it)."""
        return self.issuer_url

    @property
    def token_url(self) -> str:
        """Token endpoint from discovery."""
        return self._required_endpoint("token_endpoint")

    @property
    def jwks_url(self) -> str:
        """JWKS endpoint from discovery."""
        return self._required_endpoint("jwks_uri")

    @property
    def auth_url(self) -> str:
        """Authorization endpoint from discovery."""
        return self._required_endpoint("authorization_endpoint")

    @property
    def userinfo_url(self) -> str:
        """UserInfo endpoint from discovery."""
        return self._required_endpoint("userinfo_endpoint")

    @property
    def logout_url(self) -> str:
        """End-session endpoint from discovery."""
        return self._required_endpoint("end_session_endpoint")

    def token_endpoint_auth_method(self) -> str:
        """Client authentication method for the token endpoint, from discovery."""
        return select_client_auth_method(self._get_openid_configuration())

    def _post_token_endpoint(
        self,
        form: dict[str, str],
        client_id: str,
        client_secret: str,
    ) -> dict[str, Any]:
        """POST a grant to the token endpoint with discovery's client auth method."""
        auth_fields, auth_headers = client_auth_request_parts(
            client_id, client_secret, self.token_endpoint_auth_method()
        )
        headers = {
            "Content-Type": "application/x-www-form-urlencoded",
            "Accept": "application/json",
            **auth_headers,
        }
        response = requests.post(
            self.token_url,
            data={**form, **auth_fields},
            headers=headers,
            timeout=_HTTP_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        return response.json()

    # ------------------------------------------------------------------
    # Token validation
    # ------------------------------------------------------------------

    def accepted_audiences(self) -> list[str]:
        """Audiences that make an access token valid AT THIS GATEWAY.

        The OBO exchanged-token check refuses a token carrying any of these, so
        any new way for this provider to accept a token must be added here too.
        """
        return list(self.allowed_audiences)

    def _validate_self_signed_token(self, token: str) -> dict[str, Any]:
        """Validate a token this auth server signed for programmatic access.

        Raises:
            ValueError: The token fails verification.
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
            token_use = claims.get("token_use")
            if token_use != "access":  # nosec B105 - OAuth2 token type validation per RFC 6749
                raise ValueError(f"Invalid token_use: {token_use}")
            groups = normalize_groups_claim(claims.get("groups"), source="oidc self-signed groups")
            return {
                "valid": True,
                "method": "self_signed",
                "data": claims,
                "client_id": claims.get("client_id", "user-generated"),
                "username": claims.get("sub", ""),
                "email": claims.get("email", ""),
                "expires_at": claims.get("exp"),
                "scopes": _scopes_from_claims(claims),
                "groups": groups,
                "token_type": "user_generated",
            }
        except jwt.ExpiredSignatureError as exc:
            raise ValueError("Token has expired") from exc
        except jwt.InvalidTokenError as exc:
            raise ValueError(f"Invalid self-signed token: {exc}") from exc

    def _signing_key_for(self, token: str) -> tuple[Any, str]:
        """Return the JWKS key and the allowlisted algorithm for a token header.

        Raises:
            ValueError: The header is malformed, names a disallowed algorithm,
                has no ``kid``, or no JWKS key matches.
        """
        try:
            header = jwt.get_unverified_header(token)
        except jwt.InvalidTokenError as exc:
            raise ValueError(f"Malformed token header: {exc}") from exc
        alg = header.get("alg")
        if alg not in self.allowed_algorithms:
            raise ValueError(f"Token signing algorithm {alg!r} is not allowed")
        kid = header.get("kid")
        if not kid:
            raise ValueError("Token missing 'kid' in header")
        signing_key = self._find_jwks_signing_key(kid)
        if signing_key is None:
            raise ValueError("No JWKS key matches the token's 'kid'")
        return signing_key, alg

    def validate_token(self, token: str, **kwargs: Any) -> dict[str, Any]:
        """Validate an access token issued by the IdP (or a self-signed one).

        Per-server ``extra_audiences`` are deliberately ignored: the gateway
        accepts only ``accepted_audiences()``, which the OBO check relies on.

        Raises:
            ValueError: The token fails verification.
        """
        try:
            unverified = jwt.decode(token, options={"verify_signature": False})
        except jwt.InvalidTokenError as exc:
            raise ValueError(f"Invalid token: {exc}") from exc
        if unverified.get("iss") == JWT_ISSUER:
            return self._validate_self_signed_token(token)

        try:
            signing_key, alg = self._signing_key_for(token)
            claims = jwt.decode(
                token,
                signing_key,
                algorithms=[alg],
                issuer=self.issuer_url,
                audience=self.allowed_audiences,
                options={
                    "verify_signature": True,
                    "verify_exp": True,
                    "verify_iat": True,
                    "verify_aud": True,
                    "require": ["exp", "iss", "aud", "sub"],
                },
            )
        except jwt.ExpiredSignatureError as exc:
            logger.warning("OIDC token validation failed: token has expired")
            raise ValueError("Token has expired") from exc
        except jwt.InvalidTokenError as exc:
            logger.warning("OIDC token validation failed: %s", type(exc).__name__)
            raise ValueError(f"Invalid token: {exc}") from exc

        groups = normalize_oidc_groups(claims.get(self.groups_claim), source="oidc groups")
        logger.debug("OIDC token verified with %d group(s)", len(groups))
        username = claims.get(self.username_claim)
        if not isinstance(username, str) or not username:
            username = claims["sub"]
        return {
            "valid": True,
            "username": username,
            "email": claims.get(self.email_claim, "") or "",
            "groups": groups,
            "scopes": _scopes_from_claims(claims),
            "client_id": claims.get("client_id") or claims.get("azp") or "",
            "method": OIDC_METHOD,
            "data": claims,
        }

    def validate_id_token(
        self,
        id_token: str,
        expected_nonce: str | None = None,
    ) -> dict[str, Any]:
        """Verify an id_token from the login flow and return its claims.

        Signature (allowlisted algorithms only), issuer, audience (the gateway's
        client id), expiry and, when supplied, the nonce. An id_token with more
        than one audience must name this client in ``azp`` (OpenID Connect
        Core 1.0, section 3.1.3.7).

        Raises:
            IdTokenVerificationError: Verification failed.
        """
        claims = self._verify_id_token_with_jwks(
            id_token,
            [self.issuer_url],
            [self.client_id],
            expected_nonce=expected_nonce,
            algorithms=self.allowed_algorithms,
        )
        aud = claims.get("aud")
        if isinstance(aud, list) and len(aud) > 1 and claims.get("azp") != self.client_id:
            raise IdTokenVerificationError("id_token has several audiences but azp is not ours")
        if not isinstance(claims.get("sub"), str) or not claims.get("sub"):
            raise IdTokenVerificationError("id_token carries no 'sub' claim")
        return claims

    def exchanged_token_gateway_audiences(
        self,
        token: str,
        target_audience: str,
        subject_token: str,
    ) -> list[str]:
        """Verify an OBO-exchanged token and return the gateway audiences it carries.

        The exchanged token is forwarded to the upstream MCP server, so it must
        be signed by this IdP, carry ``target_audience``, belong to the same
        user as the subject token, and must NOT also be valid at this gateway.

        Args:
            token: The access token returned by the token exchange.
            target_audience: The audience (or resource) the exchange asked for.
            subject_token: The ingress token that was exchanged.

        Returns:
            The audiences in the token that this gateway accepts, sorted; empty
            when the token is safe to forward.

        Raises:
            IdTokenVerificationError: The token fails verification, lacks the
                target audience, or names a different subject.
        """
        claims = self._verify_id_token_with_jwks(
            token,
            [self.issuer_url],
            [target_audience],
            leeway_seconds=_EXCHANGED_TOKEN_LEEWAY_SECONDS,
            algorithms=self.allowed_algorithms,
        )
        exchanged_subject = claims.get("sub")
        if not exchanged_subject:
            raise IdTokenVerificationError("exchanged token carries no 'sub' claim")
        if exchanged_subject != _unverified_subject(subject_token):
            raise IdTokenVerificationError("exchanged token 'sub' does not match the subject token")
        aud = claims.get("aud")
        audiences = {aud} if isinstance(aud, str) else set(aud or [])
        return sorted(audiences.intersection(self.accepted_audiences()))

    def validate_m2m_token(self, token: str) -> dict[str, Any]:
        """Validate a client-credentials token (same rules as user tokens)."""
        return self.validate_token(token)

    def get_jwks(self) -> dict[str, Any]:
        """Return the IdP's JWKS, cached for an hour and shared by issuer.

        Falls back to a stale copy if a refetch fails.

        Raises:
            ValueError: The JWKS cannot be fetched and nothing is cached.
        """
        now = time.time()
        if self._jwks_cache and (now - self._jwks_cache_time) < self._jwks_cache_ttl:
            return self._jwks_cache
        try:
            response = requests.get(self.jwks_url, timeout=_HTTP_TIMEOUT_SECONDS)
            response.raise_for_status()
            jwks = response.json()
        except (requests.RequestException, ValueError) as exc:
            if self._jwks_cache:
                logger.warning("OIDC JWKS refresh failed, using the cached copy: %s", exc)
                return self._jwks_cache
            raise ValueError(f"Cannot retrieve JWKS: {exc}") from exc
        if not isinstance(jwks, dict) or not isinstance(jwks.get("keys"), list):
            raise ValueError("JWKS document has no 'keys' list")
        self._jwks_cache = jwks
        self._jwks_cache_time = now
        return jwks

    # ------------------------------------------------------------------
    # OAuth flows
    # ------------------------------------------------------------------

    def exchange_code_for_token(self, code: str, redirect_uri: str) -> dict[str, Any]:
        """Exchange an authorization code for tokens.

        Raises:
            ValueError: The token request failed.
        """
        try:
            return self._post_token_endpoint(
                {"grant_type": "authorization_code", "code": code, "redirect_uri": redirect_uri},
                self.client_id,
                self.client_secret,
            )
        except requests.RequestException as exc:
            logger.error("OIDC code exchange failed: %s", type(exc).__name__)
            raise ValueError(f"Token exchange failed: {exc}") from exc

    def get_user_info(self, access_token: str) -> dict[str, Any]:
        """Fetch the UserInfo response for an access token.

        Raises:
            ValueError: The request failed.
        """
        try:
            response = requests.get(
                self.userinfo_url,
                headers={"Authorization": f"Bearer {access_token}"},
                timeout=_HTTP_TIMEOUT_SECONDS,
            )
            response.raise_for_status()
            return response.json()
        except requests.RequestException as exc:
            logger.error("OIDC userinfo request failed: %s", type(exc).__name__)
            raise ValueError(f"User info retrieval failed: {exc}") from exc

    def get_auth_url(self, redirect_uri: str, state: str, scope: str | None = None) -> str:
        """Build the authorization URL for the browser login."""
        params = {
            "client_id": self.client_id,
            "response_type": "code",
            "scope": scope or " ".join(self.scopes),
            "redirect_uri": redirect_uri,
            "state": state,
        }
        return f"{self.auth_url}?{urlencode(params)}"

    def get_logout_url(self, redirect_uri: str) -> str:
        """Build the RP-initiated logout URL.

        Raises:
            ValueError: The IdP publishes no ``end_session_endpoint``.
        """
        params = {"client_id": self.client_id, "post_logout_redirect_uri": redirect_uri}
        return f"{self.logout_url}?{urlencode(params)}"

    def refresh_token(self, refresh_token: str) -> dict[str, Any]:
        """Refresh an access token.

        Raises:
            ValueError: The refresh failed.
        """
        try:
            return self._post_token_endpoint(
                {"grant_type": "refresh_token", "refresh_token": refresh_token},
                self.client_id,
                self.client_secret,
            )
        except requests.RequestException as exc:
            logger.error("OIDC token refresh failed: %s", type(exc).__name__)
            raise ValueError(f"Token refresh failed: {exc}") from exc

    def get_m2m_token(
        self,
        client_id: str | None = None,
        client_secret: str | None = None,
        scope: str | None = None,
    ) -> dict[str, Any]:
        """Get a client-credentials token.

        Uses the explicit arguments, or ``OIDC_M2M_CLIENT_ID`` and
        ``OIDC_M2M_CLIENT_SECRET``. Never falls back to the web client.

        Raises:
            ValueError: No M2M credentials are configured, or the request failed.
        """
        m2m_id = client_id or self.m2m_client_id
        m2m_secret = client_secret or self.m2m_client_secret
        if not m2m_id or not m2m_secret:
            raise ValueError(
                "OIDC M2M credentials are not configured; set OIDC_M2M_CLIENT_ID "
                "and OIDC_M2M_CLIENT_SECRET"
            )
        form = {"grant_type": "client_credentials"}
        if scope:
            form["scope"] = scope
        try:
            return self._post_token_endpoint(form, m2m_id, m2m_secret)
        except requests.RequestException as exc:
            logger.error("OIDC M2M token request failed: %s", type(exc).__name__)
            raise ValueError(f"M2M token generation failed: {exc}") from exc

    def authorization_server_metadata(self) -> dict[str, Any]:
        """Return the IdP's discovery document as RFC 8414 metadata."""
        return self._get_openid_configuration()

    def get_provider_info(self) -> dict[str, Any]:
        """Describe the provider for health checks. Never includes secrets."""
        info: dict[str, Any] = {
            "provider_type": OIDC_METHOD,
            "issuer": self.issuer_url,
            "client_id": self.client_id,
        }
        try:
            config = self._get_openid_configuration()
        except ValueError:
            info["status"] = "discovery_unavailable"
            return info
        info["endpoints"] = {
            "auth": config.get("authorization_endpoint"),
            "token": config.get("token_endpoint"),
            "userinfo": config.get("userinfo_endpoint"),
            "jwks": config.get("jwks_uri"),
            "logout": config.get("end_session_endpoint"),
            "config": self.config_url,
        }
        return info
