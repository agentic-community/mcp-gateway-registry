"""EgressAuthService -- orchestration for the per-user egress credential vault.

Ties together the provider table, the OAuth engine, the AEAD state codec, and
the SecretStore. The SecretStore is the only persistence dependency for token
material; a small ``ReplayGuard`` protocol covers single-use ``state`` nonces.

Handles here: consent-URL build, callback handling (single-use nonce + TTL in
``begin_callback``; browser binding + account-swap guard + code exchange +
store in ``handle_callback``; the route decodes the state once), lazy-on-vend
refresh with an in-process single-flight lock, list, disconnect.

Not handled here: the cross-replica Mongo lease lock, the egress injection in
``mcp_proxy``, and the HTTP routers, which are layered on separately. The
single-flight here is in-process only; the cross-replica double-check/lease
wraps it.
"""

import asyncio
import logging
import secrets
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any, NamedTuple, Protocol

from registry.egress_auth import oauth_engine
from registry.egress_auth.browser_binding import browser_secret_matches
from registry.egress_auth.providers import resolve_provider
from registry.egress_auth.schemas import (
    EgressConnection,
    OAuthProviderConfig,
    OAuthState,
    StoredToken,
    TokenEndpointAuthStyle,
)
from registry.egress_auth.state_codec import encode_state
from registry.egress_auth.upstream_binding import registered_destinations
from registry.secrets import keys
from registry.secrets.interfaces import SecretStoreBase

logger = logging.getLogger(__name__)

# A refresh token the provider rejects is not always dead: another refresher may
# have just rotated it, and a Secrets Manager read can return the previous version
# for a few seconds after a write (#1875), so this refresher used the replaced
# token. Re-read the entry with a short backoff before marking it failed
# (0.1 + 0.2 + 0.4 + 0.8 + 1.6 = 3.1s of sleeps at most), as the store does when
# it verifies its own writes.
_DEAD_REFRESH_REREAD_ATTEMPTS = 6
_DEAD_REFRESH_REREAD_BACKOFF_BASE = 0.1

# auth_method values that represent a real per-user identity and may own a vault
# bucket (canonical values; cookie users are "oauth2", not
# "session_cookie"). The denylist below is authoritative; this set is the
# positive cross-check for the drift test.
PER_USER_AUTH_METHODS: frozenset[str] = frozenset(
    {
        "oauth2",
        "self_signed",
        "jwt",
        "boto3",
        "cognito",
        "keycloak",
        "okta",
        "auth0",
        "entra",
        "pingfederate",
        "oidc",
    }
)
# Non-per-user callers: their sub is a constant or operator-chosen and must
# never address a per-user vault bucket. Fail-closed for unknown/empty too.
NON_PER_USER_AUTH_METHODS: frozenset[str] = frozenset({"federation-static", "network-trusted"})


class EgressAuthError(Exception):
    """Base error for egress-auth orchestration failures."""


class ConsentRequired(EgressAuthError):
    """No usable token; the caller must complete consent at ``authorize_url``."""

    def __init__(self, authorize_url: str | None = None) -> None:
        super().__init__("egress consent required")
        self.authorize_url = authorize_url


class EgressClientNotRegistered(EgressAuthError):
    """A requires_dcr provider has no client_id yet; saving the config registers one.

    The message is fixed and carries no config or secret material, so routes may
    return it to the caller verbatim.
    """

    def __init__(self) -> None:
        super().__init__(
            "The egress OAuth client for this server is not registered yet. "
            "Save the server's egress configuration to run dynamic client registration. "
            "If the provider no longer accepts the registered client, save the "
            "configuration with re_register set to true to register a new one."
        )


def _check_response_issuer(
    expected_issuer: str | None,
    response_issuer: str | None,
) -> None:
    """Apply RFC 9207 section 2.4 to the provider's authorization reply.

    The gateway sends every provider back to one shared callback URL, so a reply
    names its issuer to prove which authorization server produced the code.
    Compared as exact strings, as RFC 9207 requires.

    Raises:
        EgressAuthError: when an expected issuer is configured and the reply
            names a different one.
    """
    if not expected_issuer or not response_issuer:
        return
    if response_issuer != expected_issuer:
        logger.warning(
            "egress callback: authorization reply iss does not match the expected issuer"
        )
        raise EgressAuthError("authorization response issuer mismatch")


class ConsentStartedInAnotherBrowser(EgressAuthError):
    """The callback ran in a browser that did not start this consent.

    Raised when the completing browser holds no consent cookie whose digest the
    state carries, or the state binds no browser at all (minted before the
    binding existed). The provider code may belong to anyone's account, so it
    is never exchanged.
    """


class ReplayGuardUnavailable(Exception):
    """The replay guard could not record a ``state`` nonce.

    Raised when the store behind the guard fails (the database is unreachable,
    for example). The nonce may still be live, so a caller must not exchange
    the code or store anything for that state.
    """


class ReplayGuard(Protocol):
    """Single-use guard for OAuth ``state`` nonces (a Mongo-TTL-backed implementation backs this).

    ``check_and_consume`` returns True if the nonce was unused (and records it),
    False if it has already been consumed (replay). It raises
    ``ReplayGuardUnavailable`` when it cannot tell, because its store failed.
    """

    async def check_and_consume(self, nonce: str, ttl_seconds: int) -> bool: ...


class _InMemoryReplayGuard:
    """Default single-process replay guard (used in single-process runs / tests).

    A Mongo-TTL-backed implementation is swapped in for cross-replica safety.
    """

    def __init__(self) -> None:
        self._seen: set[str] = set()
        self._lock = asyncio.Lock()

    async def check_and_consume(self, nonce: str, ttl_seconds: int) -> bool:
        async with self._lock:
            if nonce in self._seen:
                return False
            self._seen.add(nonce)
            return True


class LeaseManager(Protocol):
    """Cross-replica single-flight lease for refresh (a Mongo-backed implementation backs this).

    ``acquire`` returns True if this caller now holds the lease for ``key``;
    ``release`` drops it iff still held. The post-acquire double-check in the
    service is the correctness anchor -- the lease only prevents refresh storms.
    """

    async def acquire(self, key: str, holder: str, ttl_seconds: int) -> bool: ...
    async def release(self, key: str, holder: str) -> None: ...


class _InProcessLeaseManager:
    """Default single-process lease (used in single-process runs / tests). Per-key asyncio.Lock."""

    def __init__(self) -> None:
        self._locks: dict[str, asyncio.Lock] = {}
        self._guard = asyncio.Lock()
        self._held: set[str] = set()

    async def acquire(self, key: str, holder: str, ttl_seconds: int) -> bool:
        async with self._guard:
            lock = self._locks.setdefault(key, asyncio.Lock())
        await lock.acquire()
        self._held.add(key)
        return True

    async def release(self, key: str, holder: str) -> None:
        lock = self._locks.get(key)
        if lock and lock.locked():
            self._held.discard(key)
            lock.release()


# The single per-user egress bucket. Browser consent keys the vault on this
# (the cookie session's auth_method is enforced == "oauth2"), so vend-read must
# resolve here too for one human identity.
_EGRESS_CANONICAL_PER_USER_METHOD: str = "oauth2"
# Validator ``method`` values that all denote a human authenticated through the
# per-user IdP: different token formats and provider names for one kind of
# principal. ``self_signed`` is absent: a gateway-minted token folds by its own
# ``auth_method`` claim instead (see canonical_auth_method).
_PER_USER_IDP_METHODS: frozenset[str] = frozenset(
    {
        "oauth2",
        "session_cookie",
        "jwt",
        "boto3",
        "keycloak",
        "entra",
        "cognito",
        "okta",
        "auth0",
        "pingfederate",
        "oidc",
    }
)
# The validator ``method`` of a JWT this gateway minted and signed itself.
_SELF_SIGNED_METHOD: str = "self_signed"


def canonical_auth_method(validation_result: Mapping[str, Any]) -> str:
    """The ONE canonical egress principal method, for both services.

    The auth server stamps this into both internal tokens ``/validate`` mints,
    and the registry derives every vault principal through it
    (``vault_principal``), so consent-write and vend-read agree on one bucket
    for one human identity; otherwise the user loops on consent. Different
    token formats and IdP provider names denote the same kind of per-user
    principal and fold into the single per-user bucket (``oauth2``):

    - ``session_cookie``: the browser cookie session, whose inner
      ``auth_method`` is ``oauth2``. This is the consent-write side, so it
      defines the bucket.
    - ``keycloak``/``entra``/``cognito``/``okta``/``auth0``/``pingfederate``: a
      bearer the per-user IdP issued directly, notably what a Dynamic Client
      Registration client (Claude Code, Codex) presents. Without folding, its
      vend keys on bucket ``keycloak`` while consent wrote ``oauth2``.
    - ``jwt``/``boto3``: other per-user token formats.
    - ``self_signed``: a JWT this gateway minted (UI "generate token", or the
      egress OAuth-facade ``/token`` mint). It folds by its own verified
      ``data.auth_method`` claim, not by the format: ``/internal/tokens`` mints
      for ``network-trusted`` callers too (a REGISTRY_API_TOKEN or
      REGISTRY_API_KEYS key) and stamps that method, so folding every
      self-signed token into ``oauth2`` would hand a static key the per-user
      bucket named like it. A missing, non-string or ``self_signed`` claim
      yields ``""``, which no per-user check accepts.

    Non-per-user methods (``federation-static``, ``network-trusted``) and
    unknown methods pass through unchanged, so ``is_per_user_auth_method``
    still rejects them.

    Args:
        validation_result: A validator result, or any mapping with ``method``
            and, for a self-signed token, its verified claims under ``data``.

    Returns:
        The canonical method; ``""`` when there is none.

    Example:
        >>> canonical_auth_method({"method": "self_signed", "data": {"auth_method": "oauth2"}})
        'oauth2'
    """
    method = validation_result.get("method") or ""
    if method == _SELF_SIGNED_METHOD:
        claim = (validation_result.get("data") or {}).get("auth_method")
        method = claim if isinstance(claim, str) and claim != _SELF_SIGNED_METHOD else ""
    if method in _PER_USER_IDP_METHODS:
        return _EGRESS_CANONICAL_PER_USER_METHOD
    return method


def is_per_user_auth_method(auth_method: str) -> bool:
    """Denylist-first (fail-closed): only real per-user methods may vend."""
    if not auth_method or auth_method in NON_PER_USER_AUTH_METHODS:
        return False
    return auth_method in PER_USER_AUTH_METHODS


class VaultPrincipal(NamedTuple):
    """The ``(auth_method, user_id)`` pair a per-user vault bucket is keyed on."""

    auth_method: str
    user_id: str


def vault_auth_method(user_context: Mapping[str, Any]) -> str | None:
    """Return the canonical per-user method of a user context or verified claims.

    The method half of ``vault_principal``. The vend checks it on its own,
    before the user id, because an ``obo_exchange`` server needs a per-user
    caller but never reads the vault.

    Args:
        user_context: A registry user context, or the verified claims of an
            internal token (the same ``auth_method`` key).

    Returns:
        The canonical method, or None for a non-per-user, empty, unknown or
        non-string method.
    """
    raw_method = user_context.get("auth_method")
    auth_method = canonical_auth_method(
        {"method": raw_method if isinstance(raw_method, str) else ""}
    )
    return auth_method if is_per_user_auth_method(auth_method) else None


def vault_principal(user_context: Mapping[str, Any]) -> VaultPrincipal | None:
    """Derive the per-user vault principal from a registry user context.

    Every registry route that reads or writes the per-user vault keys on this:
    consent-write, list, disconnect, PAT and discovery designation from a
    request's user context, and the vend from the verified mcp-proxy token
    claims, which carry the same two keys.

    ``auth_method`` is canonicalized (``vault_auth_method``); a non-per-user,
    empty, unknown or non-string method yields None. ``user_id`` is the
    context's ``egress_user`` and nothing else: an absent, empty or
    non-string value yields None, whatever ``username`` holds. The value was
    resolved before the context was built: by the auth server's
    ``_canonical_egress_user`` for everything that reaches the registry through
    an internal token, and by ``session_vault_user_id`` for a raw session
    cookie (``enhanced_auth``). Neither builds a username fallback key: only
    the auth server's login (``_login_vault_user_id``) computes one, stores it
    on the session, and every later reader takes it from there (see "When the
    key falls back to the username" in ``docs/egress-credential-vault.md``).
    The auth server leaves ``egress_user`` empty exactly for the callers it
    refuses to key, so falling back here would key those callers on their
    login name.

    Args:
        user_context: The verified ``nginx_proxied_auth`` user context, or the
            verified claims of an mcp-proxy token.

    Returns:
        The vault principal, or None when the caller owns no per-user bucket.

    Example:
        >>> vault_principal({"auth_method": "keycloak", "egress_user": "sub-1"})
        VaultPrincipal(auth_method='oauth2', user_id='sub-1')
    """
    auth_method = vault_auth_method(user_context)
    if auth_method is None:
        return None
    user_id = user_context.get("egress_user")
    if not isinstance(user_id, str) or not user_id:
        return None
    return VaultPrincipal(auth_method, user_id)


class EgressAuthService:
    """Orchestrates consent, vend, refresh, and disconnect over a SecretStore."""

    def __init__(
        self,
        secret_store: SecretStoreBase,
        callback_base_url: str,
        refresh_skew_seconds: int = 300,
        state_ttl_seconds: int = 600,
        replay_guard: ReplayGuard | None = None,
        lease_manager: LeaseManager | None = None,
        lease_ttl_seconds: int = 30,
    ) -> None:
        self._store = secret_store
        self._callback_url = callback_base_url.rstrip("/") + "/oauth2/egress/callback"
        self._skew = refresh_skew_seconds
        self._state_ttl = state_ttl_seconds
        self._replay = replay_guard or _InMemoryReplayGuard()
        self._lease = lease_manager or _InProcessLeaseManager()
        self._lease_ttl = lease_ttl_seconds
        # Stable per-process holder id for lease ownership/release.
        self._holder = f"egress-{id(self)}"

    # -- helpers -------------------------------------------------------------- #

    @staticmethod
    def _client_secret(
        cfg: OAuthProviderConfig,
        egress_oauth: dict,
    ) -> str | None:
        """Decrypt the operator client_secret, or None for a public client.

        A provider with ``token_endpoint_auth_style == NONE`` (RFC 7591
        ``token_endpoint_auth_method=none``, e.g. a DCR-minted public client)
        has no secret by design; the engine sends only ``client_id`` + PKCE.
        Confidential styles still fail closed on a missing/undecryptable secret.
        """
        if cfg.token_endpoint_auth_style == TokenEndpointAuthStyle.NONE:
            return None

        from registry.utils.credential_encryption import decrypt_credential

        enc = egress_oauth.get("client_secret_encrypted")
        if not enc:
            raise EgressAuthError("egress_oauth.client_secret_encrypted missing")
        secret = decrypt_credential(enc)
        if secret is None:
            raise EgressAuthError("could not decrypt egress client_secret (SECRET_KEY changed?)")
        return secret

    def _is_near_expiry(self, token: StoredToken) -> bool:
        if not token.expires_at:
            return False  # no expiry info -> treat as long-lived; refresh on 401 elsewhere
        try:
            exp = datetime.fromisoformat(token.expires_at)
        except ValueError:
            return True
        remaining = (exp - datetime.now(UTC)).total_seconds()
        return remaining <= self._skew

    @staticmethod
    def _is_expired(expires_at_iso: str) -> bool:
        """True if the ISO8601 timestamp is in the past (fail-closed on malformed).

        Used by the ``pat`` sink check: an unparsable or past ``expires_at`` is
        treated as expired so a stale/garbled credential is never vended.
        """
        try:
            exp = datetime.fromisoformat(expires_at_iso)
        except ValueError:
            return True
        return (exp - datetime.now(UTC)).total_seconds() <= 0

    # -- consent -------------------------------------------------------------- #

    async def build_consent_url(
        self,
        auth_method: str,
        user_id: str,
        client_id_audit: str,
        session_id: str,
        server_path: str,
        egress_oauth: dict,
        purpose: str = "egress",
        *,
        server: dict,
        browser_binding: str,
    ) -> str:
        """Build the provider authorize URL with an AEAD-encrypted, single-use state.

        The destinations the user is approving are snapshot HERE, into the signed
        state, not re-read at the callback: a version added or retargeted while the
        user is away at the provider must not inherit an approval the user never saw.

        ``browser_binding`` is the digest of the consent cookie the caller sets in
        the browser that starts this consent (see ``browser_binding.py``). The
        callback completes the consent only in a browser holding that cookie, so
        call this only where a browser receives the response.

        Raises:
            EgressClientNotRegistered: a requires_dcr provider has no client_id yet.
            EgressAuthError: the client secret is missing or undecryptable.
            ValueError: a linked server version is unavailable.
        """
        cfg = resolve_provider(egress_oauth)
        # A requires_dcr provider has no static client_id: the gateway registers its
        # own at config time and persists it on the server entry. If that has not
        # happened yet, fail with a clear, actionable error instead of a KeyError/500.
        # Kept DCR-specific so a plain misconfigured provider is not told to re-save
        # for a registration that would never run. Checked before the secret: an
        # unregistered DCR client has neither, and re-saving is the fix for both.
        if cfg.requires_dcr and not egress_oauth.get("client_id"):
            raise EgressClientNotRegistered()

        # Fail here rather than at the callback. The secret is only READ during the
        # code exchange, so a server missing it used to send the user out to the
        # provider, through consent, and back to a generic failure page with the
        # cause recorded only in the registry log. Everything this needs is already
        # known before the redirect, so check it now: the operator sees a
        # configuration error instead of a round trip that cannot succeed.
        #
        # Same call the exchange makes, so the two cannot disagree about what
        # counts as configured, and a public client (auth style NONE) still
        # returns None here without raising.
        self._client_secret(cfg, egress_oauth)
        approved_upstreams = await registered_destinations(server, server_path)

        verifier = oauth_engine.generate_pkce_verifier() if cfg.use_pkce else None
        challenge = oauth_engine.pkce_challenge_s256(verifier) if verifier else None
        state = OAuthState(
            user_id=user_id,
            auth_method=auth_method,
            client_id=client_id_audit,
            provider=egress_oauth["provider"],
            server_path=server_path,
            session_id=session_id,
            pkce_verifier=verifier,
            nonce=secrets.token_urlsafe(16),
            issued_at=datetime.now(UTC).isoformat(),
            purpose=purpose,
            approved_upstreams=approved_upstreams,
            token_url=cfg.token_url,
            expected_issuer=egress_oauth.get("expected_issuer") or None,
            browser_binding=browser_binding,
        )
        return oauth_engine.build_authorize_url(
            cfg=cfg,
            client_id=egress_oauth["client_id"],
            redirect_uri=self._callback_url,
            scopes=list(egress_oauth.get("scopes") or []),
            state=encode_state(state),
            pkce_challenge=challenge,
        )

    # -- callback ------------------------------------------------------------- #

    async def begin_callback(
        self,
        state: OAuthState,
    ) -> None:
        """Consume a decoded consent state's single-use nonce, then check the state.

        The callback route calls this once, right after it decodes the state and
        before it looks at the provider ``code`` or anything else, so every exit
        after it (a provider error, no session, the wrong browser, a gone server)
        has already burned the state. The refusing browser's history keeps the
        ``code`` and the ``state``; a live nonce would let that URL be replayed
        within the TTL from a browser that is signed in as the consenting user.

        After consuming the nonce it refuses a state that carries no approval
        snapshot (minted before the snapshot existed, or the MRTR
        ``request_state`` that reuses this codec), which would bind a credential
        to nothing the user approved, and a state older than the state TTL.

        Args:
            state: The consent state the callback decoded.

        Raises:
            EgressAuthError: The nonce was already used (replay), or the state
                is not a consent state, or it expired.
            ReplayGuardUnavailable: The replay guard could not record the nonce;
                the caller must not exchange the code or store anything.
        """
        if not await self._replay.check_and_consume(state.nonce, self._state_ttl):
            raise EgressAuthError("state already used (replay)")
        if not state.approved_upstreams or not state.token_url:
            raise EgressAuthError("state carries no approved destinations")
        try:
            issued = datetime.fromisoformat(state.issued_at)
        except ValueError as exc:
            raise EgressAuthError("state issued_at malformed") from exc
        if (datetime.now(UTC) - issued).total_seconds() > self._state_ttl:
            raise EgressAuthError("state expired")

    async def handle_callback(
        self,
        code: str,
        state: OAuthState,
        egress_oauth: dict,
        principal: VaultPrincipal,
        *,
        browser_secret: str | None,
        response_issuer: str | None = None,
    ) -> EgressConnection:
        """Check the completing browser, exchange the code, and store the token.

        Call it only with a state ``begin_callback`` accepted: this method does
        not consume the nonce or check the TTL again.

        Security checks before any token write:
        - browser binding: ``browser_secret`` (the consent cookie the completing
          browser presented) must hash to the state's ``browser_binding``, so the
          consent completes only in the browser that started it. Without this,
          whoever holds a state bound to user V finishes the provider step with
          their own account and makes V's browser load the callback, and V's
          vault holds their account. A state without a binding is refused.
        - account-swap guard: ``principal``, the completing browser's live vault
          principal, must match the principal bound in the signed state. Bind to
          (user_id, auth_method), NOT session_id (a legit "same user, new
          session" must still work). The route refuses a browser with no live
          principal before calling this.
        - RFC 9207: when the state names an expected issuer, a reply whose
          ``iss`` (``response_issuer``) differs is refused. A reply without
          ``iss`` is accepted, since the gateway does not know whether the
          provider sends it.
        - token endpoint: the provider's live token URL must be the one the user
          consented under.

        Raises:
            ConsentStartedInAnotherBrowser: the browser binding does not match.
            EgressAuthError: any other refusal, or a failed code exchange.
        """
        if not browser_secret_matches(state.browser_binding, browser_secret):
            raise ConsentStartedInAnotherBrowser("consent completed outside its starting browser")

        # Account-swap guard (bind to canonical principal, not session_id).
        if principal.user_id != state.user_id:
            raise EgressAuthError("state user mismatch")
        if principal.auth_method != state.auth_method:
            raise EgressAuthError("state auth_method mismatch")

        _check_response_issuer(state.expected_issuer, response_issuer)

        cfg = resolve_provider(egress_oauth)
        # The code is exchanged at the token endpoint the user consented under. A
        # repointed custom_token_url must not receive this code + client secret.
        if cfg.token_url != state.token_url:
            raise EgressAuthError("token endpoint changed during consent")
        try:
            token = await oauth_engine.exchange_code(
                cfg=cfg,
                client_id=egress_oauth["client_id"],
                client_secret=self._client_secret(cfg, egress_oauth),
                code=code,
                redirect_uri=self._callback_url,
                pkce_verifier=state.pkce_verifier,
            )
        except oauth_engine.OAuthEngineError as exc:
            # Provider rejected the exchange (e.g. incorrect_client_credentials) or
            # was unreachable. The engine message carries the provider's error code
            # only, never the secret; log it here because callers show a generic page.
            logger.warning(
                "egress code exchange failed provider=%s server=%s: %s",
                state.provider,
                state.server_path,
                exc,
            )
            raise EgressAuthError("code exchange failed") from exc
        # Bind the credential to exactly what the user approved when consent began;
        # the vend refuses any other upstream / token URL (see get_valid_token).
        token = token.model_copy(
            update={
                "bound_upstreams": list(state.approved_upstreams),
                "bound_token_url": state.token_url,
            }
        )
        # `purpose` is part of the ADDRESS, not the payload: this write cannot land on
        # an entry belonging to the other purpose, so there is nothing to collide with,
        # evict, or re-scope, and no stored field a later refresh could reclassify.
        await self._store.put_token(
            state.auth_method,
            state.user_id,
            state.provider,
            state.server_path,
            token,
            purpose=state.purpose,
        )
        return EgressConnection(
            provider=state.provider,
            server_path=state.server_path,
            scopes=token.scopes,
            expires_at=token.expires_at,
            status=token.status,
            last_refreshed_at=token.last_refreshed_at,
        )

    # -- vend ----------------------------------------------------------------- #

    def _vendable(
        self,
        token: StoredToken | None,
        egress_oauth: dict,
        requested_upstream: str,
        server_path: str,
    ) -> bool:
        """The one gate every stored OAuth token passes before it is used or refreshed.

        Applied to EVERY vault read on the vend path -- the first read and each
        re-read inside the refresh single-flight -- because a concurrent re-consent
        can replace the entry between reads with a credential bound elsewhere. A
        check made on one read says nothing about the next.
        """
        provider = egress_oauth["provider"]
        if token is None or token.status == "refresh_failed":
            return False

        # client-id binding: rotated provider app -> re-consent.
        if token.client_id and token.client_id != egress_oauth.get("client_id"):
            logger.info(
                "egress vend: stored client_id != configured client_id for %s/%s; forcing re-consent",
                provider,
                server_path,
            )
            return False

        # Exact destination binding: a credential is only sent to a URL the user
        # approved when it was written.
        if requested_upstream not in token.bound_upstreams:
            logger.warning(
                "egress vend: upstream binding mismatch for %s/%s (requested %r not in "
                "bound set); refusing to vend -- forcing re-consent",
                provider,
                server_path,
                requested_upstream,
            )
            return False

        # token-endpoint binding: a repointed custom_token_url would send the
        # refresh_token + client_secret to a new endpoint on the next refresh.
        # Reject before that refresh can fire. None (pat/legacy) skips the check.
        if token.bound_token_url is not None:
            try:
                live_token_url = resolve_provider(egress_oauth).token_url
            except Exception:  # nosec B110 - provider misconfig -> fail closed below
                live_token_url = None
            if live_token_url != token.bound_token_url:
                logger.warning(
                    "egress vend: token-endpoint binding mismatch for %s/%s; refusing "
                    "to vend -- forcing re-consent",
                    provider,
                    server_path,
                )
                return False
        return True

    async def _read_vendable(
        self,
        auth_method: str,
        user_id: str,
        server_path: str,
        egress_oauth: dict,
        requested_upstream: str,
        purpose: str,
    ) -> StoredToken | None:
        """Read the vault entry; None unless it passes ``_vendable``."""
        token = await self._store.get_token(
            auth_method, user_id, egress_oauth["provider"], server_path, purpose=purpose
        )
        if not self._vendable(token, egress_oauth, requested_upstream, server_path):
            return None
        return token

    async def get_valid_token(
        self,
        auth_method: str,
        user_id: str,
        server_path: str,
        egress_oauth: dict,
        *,
        requested_upstream: str,
        purpose: str,
    ) -> str | None:
        """Vend a valid access token, refreshing if near expiry. None on miss.

        Primary refresh mechanism (lazy-on-vend). Returns None when there is no
        connection, the connection is dead (refresh_failed), the caller is not a
        per-user principal, or the entry fails a binding (``_vendable``).

        ``purpose`` is required, not defaulted, because it selects which vault address
        space to read: a user's own runtime credential (``egress``) and the identity the
        registry borrows for its headless calls (``discovery``) live at different
        addresses. A caller therefore cannot reach the other purpose's credential at
        all -- not "is refused after reading it". Defaulting would let a caller cross
        the boundary by omission, which is the whole failure mode.
        """
        if not is_per_user_auth_method(auth_method):
            return None

        token = await self._read_vendable(
            auth_method, user_id, server_path, egress_oauth, requested_upstream, purpose
        )
        if token is not None and self._is_near_expiry(token):
            token = await self._refresh_single_flight(
                auth_method, user_id, server_path, egress_oauth, requested_upstream, purpose
            )
        return token.access_token if token else None

    async def _refresh_single_flight(
        self,
        auth_method: str,
        user_id: str,
        server_path: str,
        egress_oauth: dict,
        requested_upstream: str,
        purpose: str,
    ) -> StoredToken | None:
        """Single-flight refresh: cross-replica lease + post-acquire double-check.

        The post-acquire re-read is the CORRECTNESS anchor (a second waiter that
        finds a fresh token after acquiring does nothing); the lease only prevents
        refresh storms / rotating-refresh churn across replicas. The lease key is
        the canonical vault tuple -- purpose included -- so it matches the vault
        namespacing exactly and two purposes never contend for one lease.

        Every re-read goes through ``_read_vendable``: the entry may have been
        replaced since the caller's first read.
        """
        provider = egress_oauth["provider"]
        key = f"{purpose}|{auth_method}|{user_id}|{provider}|{server_path}"

        acquired = await self._lease.acquire(key, self._holder, self._lease_ttl)
        if not acquired:
            # Could not take the lease (another replica is refreshing). Re-read
            # once -- if it refreshed, use that; else fall back to the stale token
            # rather than racing a concurrent refresh against a rotating provider.
            return await self._read_vendable(
                auth_method, user_id, server_path, egress_oauth, requested_upstream, purpose
            )

        try:
            current = await self._read_vendable(
                auth_method, user_id, server_path, egress_oauth, requested_upstream, purpose
            )
            if current is None:
                return None
            if not self._is_near_expiry(current):
                return current  # another waiter already refreshed
            if not current.refresh_token:
                return None
            cfg = resolve_provider(egress_oauth)
            try:
                new = await oauth_engine.refresh_token(
                    cfg=cfg,
                    client_id=egress_oauth["client_id"],
                    client_secret=self._client_secret(cfg, egress_oauth),
                    refresh_token_value=current.refresh_token,
                )
            except oauth_engine.DeadRefreshTokenError:
                return await self._handle_dead_refresh(
                    auth_method,
                    user_id,
                    server_path,
                    egress_oauth,
                    requested_upstream,
                    purpose,
                    current,
                )
            # Carry the consent-time bindings forward. The refreshed token is written
            # back to the address it was read from, so a refresh cannot move an entry
            # between purposes -- the failure mode that existed while purpose was a
            # mutable payload field a rewrite could drop.
            new = new.model_copy(
                update={
                    "bound_upstreams": current.bound_upstreams,
                    "bound_token_url": current.bound_token_url,
                }
            )
            await self._store.put_token(
                auth_method, user_id, provider, server_path, new, purpose=purpose
            )
            return new
        finally:
            await self._lease.release(key, self._holder)

    async def _reread_until_rotated(
        self,
        auth_method: str,
        user_id: str,
        provider: str,
        server_path: str,
        purpose: str,
        used_refresh_token: str,
    ) -> StoredToken | None:
        """Re-read the entry until its refresh token differs from the one used.

        Returns the last entry read: one with a new refresh token when another
        refresher rotated it, the same one when nobody did, None when it is gone.
        """
        latest = None
        for attempt in range(_DEAD_REFRESH_REREAD_ATTEMPTS):
            if attempt:
                await asyncio.sleep(_DEAD_REFRESH_REREAD_BACKOFF_BASE * (2 ** (attempt - 1)))
            latest = await self._store.get_token(
                auth_method, user_id, provider, server_path, purpose=purpose
            )
            if latest is None or latest.refresh_token != used_refresh_token:
                break
        return latest

    async def _handle_dead_refresh(
        self,
        auth_method: str,
        user_id: str,
        server_path: str,
        egress_oauth: dict,
        requested_upstream: str,
        purpose: str,
        current: StoredToken,
    ) -> StoredToken | None:
        """Mark the entry failed, unless another refresher already rotated it.

        Writing a ``refresh_failed`` copy of ``current`` over a rotated entry would
        discard the pair the provider just issued and force the user to reconnect.
        """
        provider = egress_oauth["provider"]
        latest = await self._reread_until_rotated(
            auth_method, user_id, provider, server_path, purpose, current.refresh_token
        )
        if latest is None:
            return None  # disconnected meanwhile: nothing to mark
        if latest.refresh_token != current.refresh_token:
            logger.info(
                "egress refresh: refresh token for %s/%s was already rotated by another "
                "refresher; keeping the stored entry",
                provider,
                server_path,
            )
            if not self._vendable(latest, egress_oauth, requested_upstream, server_path):
                return None
            return latest
        # Dead refresh token: mark the entry failed so the next vend
        # returns None -> consent URL, rather than retrying forever.
        failed = current.model_copy(update={"status": "refresh_failed"})
        await self._store.put_token(
            auth_method, user_id, provider, server_path, failed, purpose=purpose
        )
        logger.warning(
            "egress refresh failed (dead refresh token) for %s/%s; marked refresh_failed",
            provider,
            server_path,
        )
        return None

    # -- list / disconnect ---------------------------------------------------- #

    async def list_connections(
        self,
        auth_method: str,
        user_id: str,
    ) -> list[EgressConnection]:
        """List the principal's connections (tokens stripped)."""
        if not is_per_user_auth_method(auth_method):
            return []
        out: list[EgressConnection] = []
        for provider, server_path, token in await self._store.list_for_user(auth_method, user_id):
            out.append(
                EgressConnection(
                    provider=provider,
                    server_path=server_path,
                    scopes=token.scopes,
                    expires_at=token.expires_at,
                    status=token.status,
                    last_refreshed_at=token.last_refreshed_at,
                )
            )
        return out

    async def disconnect(
        self,
        auth_method: str,
        user_id: str,
        provider: str,
        server_path: str,
        *,
        purpose: str,
    ) -> None:
        """Delete the vault entry (idempotent). Provider-side revoke is a future follow-on.

        ``purpose`` is required with no default, for the same reason the vend requires it.
        A default would silently pin every caller to one address space, which is how the
        discovery space ended up reachable for writes and reads but not deletes. Revoking
        a designation MUST reach the discovery entry: otherwise turning discovery off
        leaves a live delegated credential for a real person that nothing removes and
        nobody sees, since it is deliberately absent from that user's Connected Accounts.
        """
        await self._store.delete_token(auth_method, user_id, provider, server_path, purpose=purpose)

    # -- pat (static per-user PAT / API-key) ---------------------------------- #

    async def get_pat(
        self,
        auth_method: str,
        user_id: str,
        provider: str,
        server_path: str,
        *,
        requested_upstream: str,
    ) -> str | None:
        """Vend a stored per-user PAT, enforcing the bounded lifetime. None on miss.

        Deliberately does NOT touch the OAuth refresh/lease machinery: a PAT is
        static (no refresh token) and stores ``client_id=None`` (which the OAuth
        vend path would reject). A PAT with no ``expires_at`` or one in the past is
        treated as a MISS so a stale credential can never linger.

        Args:
            auth_method: The caller's canonical per-user auth method.
            user_id: The vault principal (verified egress user).
            provider: The provider namespace key for this server.
            server_path: The slash-prefixed server path.

        Returns:
            The stored PAT string, or None on a miss (never submitted, expired,
            or a non-per-user caller).
        """
        if not is_per_user_auth_method(auth_method):
            return None
        token = await self._store.get_token(
            auth_method, user_id, provider, server_path, purpose=keys.EGRESS_PURPOSE
        )
        if token is None:
            return None
        # Enforce the bounded lifetime at the sink: an expired PAT is a MISS.
        if not token.expires_at or self._is_expired(token.expires_at):
            return None
        if requested_upstream not in token.bound_upstreams:
            logger.warning(
                "egress vend: pat upstream binding mismatch for %s/%s; treating as a miss",
                provider,
                server_path,
            )
            return None
        return token.access_token

    async def set_pat(
        self,
        auth_method: str,
        user_id: str,
        provider: str,
        server_path: str,
        token: StoredToken,
    ) -> None:
        """Store a per-user PAT (thin wrapper over the SecretStore)."""
        await self._store.put_token(
            auth_method, user_id, provider, server_path, token, purpose=keys.EGRESS_PURPOSE
        )

    async def get_pat_status(
        self,
        auth_method: str,
        user_id: str,
        provider: str,
        server_path: str,
    ) -> StoredToken | None:
        """Read the stored PAT entry for status (presence + expiry only).

        The caller MUST NOT return ``access_token`` from this to any API
        consumer; the PAT is write-only. Returns None on a miss.
        """
        if not is_per_user_auth_method(auth_method):
            return None
        return await self._store.get_token(
            auth_method, user_id, provider, server_path, purpose=keys.EGRESS_PURPOSE
        )

    async def delete_pat(
        self,
        auth_method: str,
        user_id: str,
        provider: str,
        server_path: str,
    ) -> None:
        """Delete the caller's stored PAT (idempotent)."""
        await self._store.delete_token(
            auth_method, user_id, provider, server_path, purpose=keys.EGRESS_PURPOSE
        )
