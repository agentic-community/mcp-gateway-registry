"""The closed set of authentication paths reported through telemetry.

The auth-server counts every ``/validate`` call by the path that authenticated
it and ``$inc``s those counters into the shared stats document; the registry
reads them back when it builds the telemetry heartbeat and allowlists the keys
on the way out, so a stray key in the document cannot turn the share dict into
a free-text channel. Both sides therefore need the same vocabulary, and a value
one side does not recognize is silently dropped -- which is exactly the failure
mode a duplicated list produces.

The telemetry collector's own allowlist
(``terraform/telemetry-collector/lambda/collector/schemas.py``) is a third copy
that cannot import this module: it is deployed as a standalone Lambda. Keep it
in sync by hand.
"""

from __future__ import annotations

KNOWN_AUTH_PATHS: frozenset[str] = frozenset(
    {
        "session_cookie",
        "self_signed",
        "jwt",
        "boto3",
        "federation-static",
        "network-trusted",
        "cognito",
        "keycloak",
        "entra",
        "okta",
        "auth0",
        "pingfederate",
        "unknown",
    }
)
