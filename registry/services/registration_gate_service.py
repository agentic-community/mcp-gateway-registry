"""Registration gate service for admission control.

Calls a configurable external endpoint to approve or deny
registration and update requests before they are persisted.

Security: Credential fields are always stripped from payloads.
Sensitive headers (authorization, cookie, csrf) are excluded.
"""

import asyncio
import logging
import time

from registry.core.config import settings
from registry.exceptions import UrlValidationError
from registry.schemas.registration_gate_models import (
    RegistrationGateAuthType,
    RegistrationGateRequest,
    RegistrationGateResponse,
    RegistrationGateResult,
)
from registry.utils.url_guard import (
    RequestError,
    TimeoutException,
    shared_plain_async_client,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
)

logger = logging.getLogger(__name__)

ALLOWED_STATUS_CODE: int = 200
DENIED_STATUS_CODE: int = 403
INITIAL_BACKOFF_SECONDS: float = 0.5
GATE_ERROR_MAX_LENGTH: int = 500

SENSITIVE_FIELD_SUBSTRINGS: list[str] = [
    "credential",
    "secret",
    "token",
    "password",
    "api_key",
]

SENSITIVE_FIELD_NAMES: set[str] = {
    "auth_credential",
    "auth_credential_encrypted",
    "auth_header_name",
    "custom_headers",
    "custom_headers_encrypted",
}

# Allowlist of non-credential request headers that may be forwarded to the
# external admission-control gate. The outbound header set is rebuilt as an
# allowlist (never a denylist): any header not named here is dropped, so caller
# and gateway-internal credential headers (e.g. authorization, x-authorization,
# cookie, x-internal-token-registry and every other reserved identity/token
# header) can never be exfiltrated to the operator-configured gate, even if new
# credential headers are introduced later. This fails closed by construction.
ALLOWED_FORWARD_HEADERS: frozenset[str] = frozenset(
    {
        "content-type",
        "accept",
        "user-agent",
        "x-request-id",
        "x-forwarded-for",
    }
)


def sanitize_payload(
    payload: dict,
) -> dict:
    """Remove credential and sensitive fields from a registration payload.

    Also strips raw env values from local_runtime entries — env
    values can contain ${VAR} placeholders or non-secret defaults, but they
    shouldn't be sent to external gate webhooks. Keys are preserved so the
    gate can reason about which env vars exist; values are masked.

    Args:
        payload: Raw registration payload dict.

    Returns:
        A new dict with sensitive fields removed.
    """
    sanitized = {}
    for key, value in payload.items():
        if key in SENSITIVE_FIELD_NAMES:
            continue
        key_lower = key.lower()
        if any(sub in key_lower for sub in SENSITIVE_FIELD_SUBSTRINGS):
            continue
        if key == "local_runtime" and isinstance(value, dict):
            sanitized_rt = dict(value)
            if "env" in sanitized_rt and isinstance(sanitized_rt["env"], dict):
                sanitized_rt["env"] = dict.fromkeys(sanitized_rt["env"], "<redacted>")
            # args may also carry sensitive material. Mask values; the count and
            # length of args is preserved so the gate can still reason about
            # shape.
            if isinstance(sanitized_rt.get("args"), list):
                sanitized_rt["args"] = ["<redacted>"] * len(sanitized_rt["args"])
            sanitized[key] = sanitized_rt
            continue
        sanitized[key] = value
    return sanitized


# Backward-compat alias. The function was originally underscore-prefixed
# (private to this module). It's now reused cross-module (webhook_service.py),
# so the public name is preferred — but tests still import the old name.
_sanitize_payload = sanitize_payload


async def _acquire_oauth2_token() -> str | None:
    """Acquire an access token via OAuth2 Client Credentials flow.

    Posts to the configured token endpoint with client_id and
    client_secret. Returns the access_token string on success,
    or None on failure.

    Returns:
        The access token string, or None if acquisition failed.
    """
    token_url = settings.registration_gate_oauth2_token_url
    client_id = settings.registration_gate_oauth2_client_id
    client_secret = settings.registration_gate_oauth2_client_secret
    scope = settings.registration_gate_oauth2_scope
    timeout = settings.registration_gate_timeout_seconds

    form_data: dict[str, str] = {
        "grant_type": "client_credentials",
        "client_id": client_id,
        "client_secret": client_secret,
    }
    if scope:
        form_data["scope"] = scope

    try:
        client = shared_plain_async_client()
        response = await client.post(
            token_url,
            data=form_data,
            timeout=timeout,
        )

        if response.status_code != 200:
            # Do not log the response body: a token-endpoint error can echo the
            # client_id or partial credential context. Log the OAuth error code.
            try:
                _err = response.json().get("error", "unknown")
            except Exception:
                _err = "unknown"
            logger.error(
                f"OAuth2 token acquisition failed: status={response.status_code}, error={_err}"
            )
            return None

        token_data = response.json()
        access_token = token_data.get("access_token")
        if not access_token:
            logger.error("OAuth2 token response missing 'access_token' field")
            return None

        logger.info("OAuth2 token acquired successfully for gate authentication")
        return access_token

    except TimeoutException:
        logger.error(f"OAuth2 token acquisition timed out after {timeout}s")
        return None

    except RequestError as e:
        logger.error(f"OAuth2 token acquisition connection error: {e}")
        return None

    except Exception as e:
        logger.error(f"OAuth2 token acquisition unexpected error: {e}")
        return None


async def _build_auth_headers() -> dict[str, str]:
    """Build authentication headers based on gate auth configuration.

    For oauth2_client_credentials, acquires a fresh token from the
    configured token endpoint before each gate call.

    Returns:
        Dictionary of auth headers to include in the gate request.
    """
    auth_type = settings.registration_gate_auth_type.lower()
    credential = settings.registration_gate_auth_credential

    if auth_type == RegistrationGateAuthType.BEARER and credential:
        return {"Authorization": f"Bearer {credential}"}

    if auth_type == RegistrationGateAuthType.API_KEY and credential:
        header_name = settings.registration_gate_auth_header_name
        return {header_name: credential}

    if auth_type == RegistrationGateAuthType.OAUTH2_CLIENT_CREDENTIALS:
        token = await _acquire_oauth2_token()
        if token:
            return {"Authorization": f"Bearer {token}"}
        logger.error("Failed to acquire OAuth2 token for gate authentication")
        return {}

    return {}


def _extract_request_headers(
    raw_headers: list[tuple[bytes, bytes]],
) -> dict[str, str]:
    """Extract the safe, forwardable request headers as a string dict.

    Only headers named in :data:`ALLOWED_FORWARD_HEADERS` are returned. This is
    an allowlist by design: any credential or gateway-internal header present on
    the inbound request (authorization, x-authorization, cookie,
    x-internal-token-registry, x-user, x-groups, x-api-key, etc.) is dropped and
    never forwarded to the external admission-control gate. Matching is
    case-insensitive.

    Args:
        raw_headers: Raw ASGI header tuples from the request scope.

    Returns:
        Dictionary of allowlisted header name (lowercased) to value strings.
    """
    result = {}
    for name_bytes, value_bytes in raw_headers:
        name = name_bytes.decode("latin-1").lower()
        if name in ALLOWED_FORWARD_HEADERS:
            result[name] = value_bytes.decode("latin-1")
    return result


def _filter_forwardable_headers(
    headers: dict[str, str],
) -> dict[str, str]:
    """Reduce a header dict to the forwardable allowlist (case-insensitive).

    This is the enforcement backstop applied at the outbound sink, independent
    of how the :class:`RegistrationGateRequest` was constructed. Even if a
    future caller populates ``request_headers`` directly (bypassing
    :func:`_extract_request_headers`), credential and gateway-internal headers
    are dropped here before the payload is serialized to the external gate.

    Args:
        headers: Header name to value mapping to filter.

    Returns:
        A new dict containing only allowlisted headers, keyed by lowercased name.
    """
    return {
        name.lower(): value
        for name, value in headers.items()
        if name.lower() in ALLOWED_FORWARD_HEADERS
    }


def _is_gate_configured() -> bool:
    """Check if the registration gate is enabled and properly configured.

    Returns:
        True if the gate should be invoked, False otherwise.
    """
    if not settings.registration_gate_enabled:
        return False

    if not settings.registration_gate_url:
        logger.warning(
            "Registration gate is enabled but no URL is configured. Treating as disabled."
        )
        return False

    return True


def _truncate_error(
    message: str,
) -> str:
    """Truncate gate error message to safe length.

    Args:
        message: Raw error message from gate.

    Returns:
        Truncated message (max GATE_ERROR_MAX_LENGTH chars).
    """
    if len(message) > GATE_ERROR_MAX_LENGTH:
        return message[:GATE_ERROR_MAX_LENGTH] + "..."
    return message


async def _call_gate_endpoint(
    gate_request: RegistrationGateRequest,
) -> RegistrationGateResult:
    """Call the gate endpoint with retry logic.

    Args:
        gate_request: The payload to send to the gate endpoint.

    Returns:
        RegistrationGateResult with the gate decision.
    """
    url = settings.registration_gate_url
    timeout = settings.registration_gate_timeout_seconds
    max_retries = settings.registration_gate_max_retries

    headers = {"Content-Type": "application/json"}
    auth_headers = await _build_auth_headers()

    auth_type = settings.registration_gate_auth_type.lower()
    if auth_type == RegistrationGateAuthType.OAUTH2_CLIENT_CREDENTIALS and not auth_headers:
        logger.error("OAuth2 token acquisition failed. Blocking registration (fail-closed).")
        return RegistrationGateResult(
            allowed=False,
            error_message=(
                "Registration gate authentication failed. Unable to acquire OAuth2 token."
            ),
            gate_status_code=None,
            attempts=0,
        )

    headers.update(auth_headers)

    gate_request = gate_request.model_copy(
        update={"request_headers": _filter_forwardable_headers(gate_request.request_headers)}
    )
    payload_json = gate_request.model_dump_json()
    total_attempts = 1 + max_retries
    last_error = ""

    for attempt in range(1, total_attempts + 1):
        start_time = time.time()
        try:
            client = shared_plain_async_client()
            response = await client.post(
                url,
                content=payload_json,
                headers=headers,
                timeout=timeout,
            )

            elapsed = time.time() - start_time
            logger.info(
                f"Registration gate response: status={response.status_code}, "
                f"attempt={attempt}/{total_attempts}, elapsed={elapsed:.2f}s"
            )

            if response.status_code == ALLOWED_STATUS_CODE:
                return RegistrationGateResult(
                    allowed=True,
                    error_message=None,
                    gate_status_code=response.status_code,
                    attempts=attempt,
                )

            if response.status_code == DENIED_STATUS_CODE:
                error_message = "Registration denied by policy"
                try:
                    gate_response = RegistrationGateResponse(**response.json())
                    if gate_response.error:
                        error_message = _truncate_error(gate_response.error)
                except Exception:
                    raw_text = response.text[:GATE_ERROR_MAX_LENGTH]
                    error_message = raw_text or error_message

                return RegistrationGateResult(
                    allowed=False,
                    error_message=error_message,
                    gate_status_code=response.status_code,
                    attempts=attempt,
                )

            last_error = f"Unexpected status code {response.status_code} from gate endpoint"
            logger.warning(
                f"Registration gate returned unexpected status "
                f"{response.status_code} on attempt {attempt}/{total_attempts}"
            )

        except TimeoutException:
            elapsed = time.time() - start_time
            last_error = f"Gate endpoint timed out after {elapsed:.2f}s"
            logger.warning(
                f"Registration gate timeout on attempt {attempt}/{total_attempts}: {last_error}"
            )

        except (RequestError, UrlValidationError) as e:
            # UrlValidationError: the plain client refused a public plain-http target via the
            # proxy. Treated like a connection error, so registration still fails closed.
            last_error = f"Connection error: {e}"
            logger.warning(
                f"Registration gate connection error on attempt "
                f"{attempt}/{total_attempts}: {last_error}"
            )

        if attempt < total_attempts:
            backoff = INITIAL_BACKOFF_SECONDS * (2 ** (attempt - 1))
            logger.info(
                f"Retrying gate call in {backoff:.1f}s (attempt {attempt + 1}/{total_attempts})"
            )
            await asyncio.sleep(backoff)

    logger.error(
        f"Registration gate exhausted all {total_attempts} attempts. "
        f"Last error: {last_error}. Blocking registration (fail-closed)."
    )
    return RegistrationGateResult(
        allowed=False,
        error_message=(
            "Registration gate is unavailable. Registration blocked (fail-closed policy)."
        ),
        gate_status_code=None,
        attempts=total_attempts,
    )


async def check_registration_gate(
    asset_type: str,
    operation: str,
    source_api: str,
    registration_payload: dict,
    raw_headers: list[tuple[bytes, bytes]],
) -> RegistrationGateResult:
    """Check the registration gate for a registration or update request.

    This is the main public function called by registration and update
    endpoints. Returns immediately with allowed=True if the gate is
    not configured.

    Args:
        asset_type: Type of asset ("agent", "server", or "skill").
        operation: "register" or "update".
        source_api: API path that triggered the request.
        registration_payload: Full request as a dict.
        raw_headers: Raw ASGI headers from the HTTP request scope.

    Returns:
        RegistrationGateResult indicating whether to proceed or block.
    """
    if not _is_gate_configured():
        return RegistrationGateResult(
            allowed=True,
            error_message=None,
            gate_status_code=None,
            attempts=0,
        )

    sanitized_payload = sanitize_payload(registration_payload)
    request_headers = _extract_request_headers(raw_headers)

    gate_request = RegistrationGateRequest(
        asset_type=asset_type,
        operation=operation,
        source_api=source_api,
        registration_payload=sanitized_payload,
        request_headers=request_headers,
    )

    logger.info(f"Calling registration gate for {operation} of {asset_type} from {source_api}")

    return await _call_gate_endpoint(gate_request)


async def verify_gate_connectivity() -> None:
    """Verify connectivity to the gate endpoint at startup.

    Called during application startup when gate is enabled.
    Logs warnings if the gate is unreachable or uses HTTP.
    Does NOT block startup.
    """
    if not _is_gate_configured():
        return

    url = settings.registration_gate_url
    auth_type = settings.registration_gate_auth_type

    logger.info(f"Registration gate enabled: url={url}, auth_type={auth_type}")

    if url.startswith("http://"):
        logger.warning(
            "Registration gate URL uses HTTP. HTTPS is strongly recommended for production."
        )

    try:
        client = shared_plain_async_client()
        response = await client.head(url, timeout=5)
        logger.info(
            f"Registration gate connectivity check: status={response.status_code} (reachable)"
        )
    except Exception as e:
        logger.warning(
            f"Registration gate connectivity check failed: {e}. "
            f"The gate endpoint may be unreachable. "
            f"Registrations will be blocked until the gate is available."
        )

    if auth_type.lower() == RegistrationGateAuthType.OAUTH2_CLIENT_CREDENTIALS:
        token_url = settings.registration_gate_oauth2_token_url
        client_id = settings.registration_gate_oauth2_client_id
        client_secret = settings.registration_gate_oauth2_client_secret

        if token_url.startswith("http://"):
            logger.warning(
                "OAuth2 token endpoint URL uses HTTP. "
                "HTTPS is strongly recommended to protect client credentials."
            )

        missing: list[str] = []
        if not token_url:
            missing.append("REGISTRATION_GATE_OAUTH2_TOKEN_URL")
        if not client_id:
            missing.append("REGISTRATION_GATE_OAUTH2_CLIENT_ID")
        if not client_secret:
            missing.append("REGISTRATION_GATE_OAUTH2_CLIENT_SECRET")

        if missing:
            logger.error(
                f"Registration gate auth_type is 'oauth2_client_credentials' "
                f"but required config is missing: {', '.join(missing)}. "
                f"Gate calls will fail until these are set."
            )
        else:
            masked_id = client_id[:8] + "..." if len(client_id) > 8 else "***"
            logger.info(
                f"Registration gate OAuth2 config: "
                f"token_url={token_url}, client_id={masked_id}, "
                f"scope={settings.registration_gate_oauth2_scope or '(not set)'}"
            )
            test_token = await _acquire_oauth2_token()
            if test_token:
                logger.info("Registration gate OAuth2 startup check: token acquisition succeeded")
            else:
                logger.warning(
                    "Registration gate OAuth2 startup check: "
                    "token acquisition failed. Gate calls will fail "
                    "until the token endpoint is reachable and credentials are valid."
                )
