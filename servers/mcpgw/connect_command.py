"""The ``claude mcp add`` command mcpgw tells agents to run for a discovered server.

When the auth provider has no anonymous Dynamic Client Registration (Entra, Okta,
Cognito, or a generic OIDC provider without a registration endpoint), the operator
registers one public client for IDEs and sets ``IDE_OAUTH_CLIENT_ID`` (and, for an
IdP that matches the redirect URI literally, ``IDE_OAUTH_CALLBACK_PORT``) on the
registry. The registry's Connect dialog then adds ``--client-id`` and
``--callback-port`` to the command it shows. mcpgw reads the same two variables so
the command it gives agents matches; without them Claude Code falls back to DCR,
which such an IdP refuses.
"""

import logging
import os
import re

logger = logging.getLogger(__name__)

# The value is placed in a shell command an agent may run, so only characters an
# OAuth client_id realistically uses are accepted. Anything else is dropped (the
# flag is omitted) with a warning, never quoted through.
_CLIENT_ID_PATTERN = re.compile(r"^[A-Za-z0-9._:@/-]{1,256}$")


def _client_id_from_env(value: str | None) -> str:
    client_id = (value or "").strip()
    if not client_id:
        return ""
    if not _CLIENT_ID_PATTERN.fullmatch(client_id):
        logger.warning(
            "IDE_OAUTH_CLIENT_ID has characters outside [A-Za-z0-9._:@/-]; "
            "leaving --client-id out of the connect command"
        )
        return ""
    return client_id


def _callback_port_from_env(value: str | None) -> int:
    raw = (value or "").strip()
    if not raw:
        return 0
    try:
        port = int(raw)
    except ValueError:
        logger.warning("IDE_OAUTH_CALLBACK_PORT is not an integer; ignoring it")
        return 0
    if not 0 <= port <= 65535:
        logger.warning("IDE_OAUTH_CALLBACK_PORT is outside 0-65535; ignoring it")
        return 0
    return port


def claude_code_add_command(
    client_id: str = "",
    callback_port: int = 0,
    name: str = "<server-name>",
    url: str = "<endpoint_url>",
) -> str:
    """Return the ``claude mcp add`` command for an HTTP MCP server.

    ``--callback-port`` is only meaningful with a client id, as in the registry's
    Connect dialog, so it is left out when there is no client id.
    """
    parts = ["claude mcp add --transport http --scope user"]
    if client_id:
        parts.append(f"--client-id {client_id}")
        if callback_port:
            parts.append(f"--callback-port {callback_port}")
    parts.append(f"{name} {url}")
    return " ".join(parts)


def claude_code_add_command_from_env() -> str:
    """The command with the client id and callback port from the environment."""
    return claude_code_add_command(
        client_id=_client_id_from_env(os.getenv("IDE_OAUTH_CLIENT_ID")),
        callback_port=_callback_port_from_env(os.getenv("IDE_OAUTH_CALLBACK_PORT")),
    )
