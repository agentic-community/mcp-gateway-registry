"""Okta authentication provider implementation."""

import logging
import os
import re
from typing import Any
from urllib.parse import urlencode

import jwt
import requests

from .base import AuthProvider, normalize_groups_claim

# Constants for self-signed token validation
JWT_ISSUER = os.environ.get("JWT_ISSUER", "mcp-auth-server")
JWT_AUDIENCE = os.environ.get("JWT_AUDIENCE", "mcp-registry")
# SECRET_KEY is enforced at process startup by auth_server/server.py and
# common/config.py; we read it at import time but do not provide a
# fallback. Self-signed token validation (which consumes this constant)
# raises if it is missing rather than silently using a known-bad value.
SECRET_KEY = os.environ.get("SECRET_KEY")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
)

logger = logging.getLogger(__name__)


def okta_oauth2_base_url(
    okta_domain: str,
    auth_server_id: str,
) -> str:
    """Return the base URL of the Okta authorization server's OAuth2 endpoints.

    The org authorization server serves ``/oauth2/v1/*``; a custom one serves
    ``/oauth2/<auth_server_id>/v1/*``. The browser login (``oauth2_providers.yml``)
    and ``OktaProvider`` both build their endpoints from this, so the login gets
    its id_token from the same server whose issuer and keys the provider checks.

    Args:
        okta_domain: Okta org domain, with or without ``https://``.
        auth_server_id: ``OKTA_AUTH_SERVER_ID``, or ``""`` for the org server.

    Returns:
        The base URL, without a trailing slash, for example
        ``https://dev-123456.okta.com/oauth2/default/v1``.
    """
    domain = okta_domain.replace("https://", "").rstrip("/")
    if auth_server_id:
        return f"https://{domain}/oauth2/{auth_server_id}/v1"
    return f"https://{domain}/oauth2/v1"


class OktaProvider(AuthProvider):
    """Okta authentication provider implementation.

    This provider implements OAuth2/OIDC authentication using Okta.
    It supports:
    - User authentication via OAuth2 authorization code flow
    - Machine-to-machine authentication via client credentials flow
    - JWT token validation using Okta JWKS
    - Group-based authorization with Okta groups
    """

    # JWKS fetch/cache knobs consumed by AuthProvider._fetch_jwks_cached().
    # Okta's key endpoint is fronted by a CDN that occasionally 5xx's, so a
    # single failure retries once and an expired key set stays usable rather
    # than failing every in-flight request.
    _jwks_provider_name = "Okta"
    _jwks_fetch_attempts = 2
    _jwks_serve_stale_on_failure = True

    def __init__(
        self,
        okta_domain: str,
        client_id: str,
        client_secret: str,
        m2m_client_id: str | None = None,
        m2m_client_secret: str | None = None,
        m2m_allowed_audiences: list[str] | None = None,
    ):
        """Initialize Okta provider.

        Args:
            okta_domain: Okta org domain (e.g., dev-123456.okta.com)
            client_id: OAuth2 client ID for web authentication
            client_secret: OAuth2 client secret
            m2m_client_id: Optional separate M2M client ID
            m2m_client_secret: Optional separate M2M client secret
            m2m_allowed_audiences: Explicit allowlist of ``aud`` values accepted
                on M2M (client-credentials) access tokens. Custom Okta
                authorization servers mint M2M tokens whose ``aud`` is the API
                identifier (e.g. ``api://ai-registry``) rather than a client_id;
                each such identifier that this gateway should accept must be
                listed here. Audience validation is ALWAYS enforced against the
                union of the client ids and this allowlist — an ``aud`` not
                present is rejected. If empty, only the configured client ids are
                accepted, so a token minted for a different resource in the same
                Okta tenant fails closed.
        """
        # Normalize domain (remove https:// if present)
        self.okta_domain = okta_domain.replace("https://", "").rstrip("/")
        self.client_id = client_id
        self.client_secret = client_secret
        self.m2m_client_id = m2m_client_id or client_id
        self.m2m_client_secret = m2m_client_secret or client_secret
        # Explicit, config-driven allowlist of accepted M2M audiences. Never
        # derived from token claims. Empty (unset) means no custom-audience M2M
        # token is accepted — only the client ids below.
        self.m2m_allowed_audiences = list(m2m_allowed_audiences or [])

        # Validate Okta domain format (security: warn on non-standard domains)
        standard_okta_pattern = r"^[a-zA-Z0-9-]+\.(okta\.com|oktapreview\.com|okta-emea\.com)$"
        if not re.match(standard_okta_pattern, self.okta_domain):
            logger.warning(
                f"Non-standard Okta domain: {self.okta_domain}. "
                f"Expected format: *.okta.com, *.oktapreview.com, or *.okta-emea.com"
            )

        # Check for custom authorization server
        auth_server_id = os.environ.get("OKTA_AUTH_SERVER_ID", "")

        # Okta endpoints (org or custom authorization server)
        base_url = f"https://{self.okta_domain}"
        oauth2_base = okta_oauth2_base_url(self.okta_domain, auth_server_id)
        self.auth_url = f"{oauth2_base}/authorize"
        self.token_url = f"{oauth2_base}/token"
        self.userinfo_url = f"{oauth2_base}/userinfo"
        self._jwks_url = f"{oauth2_base}/keys"
        self.logout_url = f"{oauth2_base}/logout"
        if auth_server_id:
            self.issuer = f"{base_url}/oauth2/{auth_server_id}"
            logger.info(
                f"Initialized Okta provider with custom authorization server '{auth_server_id}'"
            )
        else:
            self.issuer = base_url
            logger.info(f"Initialized Okta provider for domain '{self.okta_domain}'")

    def validate_token(self, token: str, **kwargs: Any) -> dict[str, Any]:
        """Validate Okta JWT token.

        Checks for self-signed tokens first (iss == mcp-auth-server), then
        validates against Okta JWKS using RS256.

        Args:
            token: The JWT access token to validate
            **kwargs: Additional provider-specific arguments

        Returns:
            Dictionary containing validation results with valid=True,
            username, email, groups, scopes, client_id, method, and data.

        Raises:
            ValueError: If token validation fails
        """
        try:
            logger.debug("Validating Okta JWT token")

            # First check if this is a self-signed token from our auth server
            try:
                unverified_claims = jwt.decode(token, options={"verify_signature": False})
                if unverified_claims.get("iss") == JWT_ISSUER:
                    logger.debug("Token appears to be self-signed, validating...")
                    return self._validate_self_signed_token(token)
            except Exception as e:
                logger.debug(f"Not a self-signed token: {e}")

            # Resolve the key that signed this token from the provider JWKS.
            signing_key = self._signing_key_for_token(token)

            # Build the explicit set of accepted audiences: the web/M2M client
            # ids PLUS any operator-configured M2M audiences (custom Okta
            # authorization servers mint M2M tokens whose "aud" is the API
            # identifier, e.g. "api://ai-registry", not a client_id). Audience
            # verification is ALWAYS enforced against this allowlist. We never
            # derive verify_aud from unverified claims — a token whose "aud" is
            # not in the allowlist (e.g. one minted for a different resource in
            # the same Okta tenant) is rejected even though its signature and
            # issuer are genuine.
            valid_audiences = [self.client_id]
            if self.m2m_client_id and self.m2m_client_id != self.client_id:
                valid_audiences.append(self.m2m_client_id)
            for aud in self.m2m_allowed_audiences:
                if aud and aud not in valid_audiences:
                    valid_audiences.append(aud)

            # Validate and decode token — audience is always verified against
            # the allowlist above (fail closed).
            claims = jwt.decode(
                token,
                signing_key,
                algorithms=["RS256"],
                issuer=self.issuer,
                audience=valid_audiences,
                options={
                    "verify_exp": True,
                    "verify_iat": True,
                    "verify_aud": True,
                },
            )

            logger.debug(f"Token validation successful for user: {claims.get('sub', 'unknown')}")

            # Extract and strictly validate the groups claim: it must be a JSON
            # array of strings
            groups = normalize_groups_claim(claims.get("groups"), source="okta groups")

            # Extract scopes - Okta uses 'scp' for scopes in access tokens
            scope_claim = claims.get("scp") or claims.get("scope", "")
            if isinstance(scope_claim, list):
                scopes = scope_claim
            else:
                scopes = scope_claim.split() if scope_claim else []

            return {
                "valid": True,
                "username": claims.get("sub", claims.get("preferred_username", "")),
                "email": claims.get("email", ""),
                "groups": groups,
                "scopes": scopes,
                "client_id": claims.get("cid", self.client_id),
                "method": "okta",
                "data": claims,
            }

        except jwt.ExpiredSignatureError:
            logger.warning("Token validation failed: Token has expired")
            raise ValueError("Token has expired")
        except jwt.InvalidTokenError as e:
            logger.warning(f"Token validation failed: Invalid token - {e}")
            raise ValueError(f"Invalid token: {e}")
        except Exception as e:
            logger.error(f"Okta token validation error: {e}")
            raise ValueError(f"Token validation failed: {e}")

    def validate_id_token(
        self,
        id_token: str,
        expected_nonce: str | None = None,
    ) -> dict[str, Any]:
        """Verify an Okta OIDC id_token and return its verified claims.

        Verifies the RS256 signature against the Okta JWKS and enforces issuer
        (the configured Okta authorization server issuer), audience (the
        gateway's client_id — the id_token ``aud`` for Okta), and expiry before
        any claim is trusted. When ``expected_nonce`` is supplied, the token's
        ``nonce`` claim must match it. Fails closed.

        Args:
            id_token: The raw id_token string from the token endpoint.
            expected_nonce: The nonce bound to this login (replay protection).

        Returns:
            The verified id_token claim set.

        Raises:
            IdTokenVerificationError: If verification fails.
        """
        accepted_audiences = [self.client_id]
        if self.m2m_client_id and self.m2m_client_id != self.client_id:
            accepted_audiences.append(self.m2m_client_id)
        return self._verify_id_token_with_jwks(
            id_token, [self.issuer], accepted_audiences, expected_nonce=expected_nonce
        )

    def _validate_self_signed_token(self, token: str) -> dict[str, Any]:
        """Validate a self-signed JWT minted by this gateway's auth server.

        Delegates to the shared HS256 validator with this module's configuration.
        """
        return self._validate_self_signed_hs256_token(token, SECRET_KEY, JWT_ISSUER, JWT_AUDIENCE)

    def get_jwks(self) -> dict[str, Any]:
        """Get JSON Web Key Set from Okta with caching.

        Returns cached JWKS if still valid (within TTL), otherwise fetches
        fresh data from Okta. Retries once on failure and falls back to
        stale cache if available.

        Returns:
            JWKS dictionary containing keys for token verification

        Raises:
            ValueError: If JWKS cannot be retrieved and no cache exists
        """
        return self._fetch_jwks_cached()

    def exchange_code_for_token(self, code: str, redirect_uri: str) -> dict[str, Any]:
        """Exchange authorization code for access token.

        Args:
            code: Authorization code from Okta callback
            redirect_uri: The redirect URI used in the authorization request

        Returns:
            Token response dictionary containing access_token, id_token, etc.

        Raises:
            ValueError: If the token exchange request fails
        """
        try:
            logger.debug("Exchanging authorization code for token")
            data = {
                "grant_type": "authorization_code",
                "code": code,
                "client_id": self.client_id,
                "client_secret": self.client_secret,
                "redirect_uri": redirect_uri,
            }
            headers = {
                "Content-Type": "application/x-www-form-urlencoded",
                "Accept": "application/json",
            }
            response = requests.post(self.token_url, data=data, headers=headers, timeout=10)
            response.raise_for_status()
            token_data = response.json()
            logger.debug("Token exchange successful")
            return token_data
        except requests.RequestException as e:
            logger.error(f"Failed to exchange code for token: {e}")
            raise ValueError(f"Token exchange failed: {e}")

    def get_user_info(self, access_token: str) -> dict[str, Any]:
        """Get user information from Okta.

        Args:
            access_token: Valid Okta access token

        Returns:
            User info dictionary from Okta userinfo endpoint

        Raises:
            ValueError: If the userinfo request fails
        """
        try:
            logger.debug("Fetching user info from Okta")
            headers = {"Authorization": f"Bearer {access_token}"}
            response = requests.get(self.userinfo_url, headers=headers, timeout=10)
            response.raise_for_status()
            user_info = response.json()
            logger.debug(f"User info retrieved for: {user_info.get('sub', 'unknown')}")
            return user_info
        except requests.RequestException as e:
            logger.error(f"Failed to get user info: {e}")
            raise ValueError(f"User info retrieval failed: {e}")

    def get_auth_url(self, redirect_uri: str, state: str, scope: str | None = None) -> str:
        """Get Okta authorization URL.

        Args:
            redirect_uri: The redirect URI after authentication
            state: CSRF protection state parameter
            scope: OAuth2 scopes (defaults to 'openid email profile groups')

        Returns:
            Authorization URL string
        """
        logger.debug(f"Generating auth URL with redirect_uri: {redirect_uri}")
        params = {
            "client_id": self.client_id,
            "response_type": "code",
            "scope": scope or "openid email profile groups",
            "redirect_uri": redirect_uri,
            "state": state,
        }
        auth_url = f"{self.auth_url}?{urlencode(params)}"
        logger.debug(f"Generated auth URL for endpoint: {self.auth_url}")
        return auth_url

    def get_logout_url(self, redirect_uri: str) -> str:
        """Get Okta logout URL.

        Args:
            redirect_uri: URI to redirect to after logout

        Returns:
            Full logout URL with client_id and post_logout_redirect_uri params
        """
        logger.debug(f"Generating logout URL with redirect_uri: {redirect_uri}")

        params = {
            "client_id": self.client_id,
            "post_logout_redirect_uri": redirect_uri,
        }

        logout_url = f"{self.logout_url}?{urlencode(params)}"
        logger.debug(f"Generated logout URL for endpoint: {self.logout_url}")

        return logout_url

    def refresh_token(self, refresh_token: str) -> dict[str, Any]:
        """Refresh an access token using a refresh token.

        Args:
            refresh_token: The refresh token from a previous token response

        Returns:
            Dictionary containing new token response

        Raises:
            ValueError: If token refresh fails
        """
        try:
            logger.debug("Refreshing access token")

            data = {
                "grant_type": "refresh_token",
                "refresh_token": refresh_token,
                "client_id": self.client_id,
                "client_secret": self.client_secret,
            }

            headers = {
                "Content-Type": "application/x-www-form-urlencoded",
                "Accept": "application/json",
            }

            response = requests.post(
                self.token_url,
                data=data,
                headers=headers,
                timeout=10,
            )
            response.raise_for_status()

            token_data = response.json()
            logger.debug("Token refresh successful")

            return token_data

        except requests.RequestException as e:
            logger.error(f"Failed to refresh token: {e}")
            raise ValueError(f"Token refresh failed: {e}")

    def get_m2m_token(
        self,
        client_id: str | None = None,
        client_secret: str | None = None,
        scope: str | None = None,
    ) -> dict[str, Any]:
        """Get machine-to-machine token using client credentials.

        Args:
            client_id: Optional override client ID (defaults to configured M2M client ID)
            client_secret: Optional override client secret (defaults to configured M2M client secret)
            scope: Optional scope string (defaults to 'openid')

        Returns:
            Token response dictionary containing access_token, etc.

        Raises:
            ValueError: If the M2M token request fails
        """
        try:
            logger.debug("Requesting M2M token using client credentials")
            data = {
                "grant_type": "client_credentials",
                "client_id": client_id or self.m2m_client_id,
                "client_secret": client_secret or self.m2m_client_secret,
                "scope": scope or "openid",
            }
            headers = {
                "Content-Type": "application/x-www-form-urlencoded",
                "Accept": "application/json",
            }
            response = requests.post(self.token_url, data=data, headers=headers, timeout=10)
            response.raise_for_status()
            token_data = response.json()
            logger.debug("M2M token generation successful")
            return token_data
        except requests.RequestException as e:
            logger.error(f"Failed to get M2M token: {e}")
            raise ValueError(f"M2M token generation failed: {e}")

    def authorization_server_metadata(self) -> dict[str, Any]:
        """Return Okta's RFC 8414 metadata.

        Okta serves an RFC 8414-compliant document at either
        `https://{domain}/.well-known/openid-configuration` (org server) or
        `https://{domain}/oauth2/{auth_server_id}/.well-known/openid-configuration`
        (custom auth server). We build the doc directly from the provider's
        known endpoint values, which already account for the OKTA_AUTH_SERVER_ID
        branch in __init__.
        """
        return {
            "issuer": self.issuer,
            "authorization_endpoint": self.auth_url,
            "token_endpoint": self.token_url,
            "userinfo_endpoint": self.userinfo_url,
            "jwks_uri": self.jwks_url,
            "end_session_endpoint": self.logout_url,
            "response_types_supported": ["code"],
            "grant_types_supported": [
                "authorization_code",
                "refresh_token",
                "client_credentials",
            ],
            "token_endpoint_auth_methods_supported": [
                "client_secret_basic",
                "client_secret_post",
            ],
            "code_challenge_methods_supported": ["S256"],
            "subject_types_supported": ["public"],
            "id_token_signing_alg_values_supported": ["RS256"],
            "scopes_supported": ["openid", "email", "profile", "groups"],
        }

    def get_provider_info(self) -> dict[str, Any]:
        """Get provider-specific information.

        Returns:
            Dictionary containing provider configuration and endpoints
        """
        return {
            "provider_type": "okta",
            "okta_domain": self.okta_domain,
            "client_id": self.client_id,
            "endpoints": {
                "auth": self.auth_url,
                "token": self.token_url,
                "userinfo": self.userinfo_url,
                "jwks": self.jwks_url,
                "logout": self.logout_url,
            },
            "issuer": self.issuer,
        }
