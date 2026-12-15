"""Mark per-caller MCP results as private before they leave the gateway.

MCP 2026-07-28 results can carry ``cacheScope``: "public" lets a shared cache
reuse a result for other users, "private" does not (SEP-2549). The Skills
extension's ``skills/list`` and ``skills/get`` results list the skills one
caller may read, so the gateway forces them to "private" whatever the backend
said. Results without ``cacheScope`` (handshake-era replies) pass unchanged.

Spec: https://modelcontextprotocol.io/seps/2640-skills-extension
"""

import json
import logging
from typing import Any

logger = logging.getLogger(__name__)


# Methods whose results are always per caller.
PER_CALLER_RESULT_METHODS: frozenset[str] = frozenset({"skills/list", "skills/get"})
SSE_DATA_PREFIX: str = "data:"
PRIVATE_CACHE_SCOPE: str = "private"


def _mark_payload(
    payload: Any,
) -> bool:
    """Set result.cacheScope to private in one JSON-RPC reply. True when it changed."""
    if not isinstance(payload, dict):
        return False
    result = payload.get("result")
    if not isinstance(result, dict) or "cacheScope" not in result:
        return False
    if result["cacheScope"] == PRIVATE_CACHE_SCOPE:
        return False
    result["cacheScope"] = PRIVATE_CACHE_SCOPE
    return True


def _mark_sse_body(
    body_text: str,
) -> str | None:
    """Mark each SSE data line that carries a reply. Returns None when nothing changed."""
    out: list[str] = []
    changed = False
    for line in body_text.split("\n"):
        stripped = line.lstrip()
        data = (
            stripped[len(SSE_DATA_PREFIX) :].strip() if stripped.startswith(SSE_DATA_PREFIX) else ""
        )
        if not data:
            out.append(line)
            continue
        try:
            payload = json.loads(data)
        except json.JSONDecodeError:
            out.append(line)
            continue
        if not _mark_payload(payload):
            out.append(line)
            continue
        changed = True
        indent = line[: len(line) - len(stripped)]
        # Keep a CRLF upstream's "\r", which split("\n") leaves on the line.
        ending = "\r" if line.endswith("\r") else ""
        out.append(f"{indent}{SSE_DATA_PREFIX} {json.dumps(payload)}{ending}")
    return "\n".join(out) if changed else None


def should_mark_private(
    method: str | None,
    status_code: int,
) -> bool:
    """True for a successful reply to a method whose result is per caller."""
    return method in PER_CALLER_RESULT_METHODS and 200 <= status_code < 300


def mark_results_private(
    body_bytes: bytes,
    is_sse: bool,
) -> bytes:
    """Return the reply with every result's cacheScope set to private.

    A reply this function cannot read is returned unchanged: the backend's own
    default is already private, so the rewrite is a second line of defense,
    and refusing an unreadable reply would break the request for no gain.

    Args:
        body_bytes: The upstream reply body.
        is_sse: True when the reply is text/event-stream.

    Returns:
        The body to forward.
    """
    try:
        body_text = body_bytes.decode("utf-8")
        if is_sse:
            rewritten = _mark_sse_body(body_text)
        else:
            payload = json.loads(body_text)
            rewritten = json.dumps(payload) if _mark_payload(payload) else None
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        logger.warning(f"Per-caller result marking skipped: reply is not readable ({exc})")
        return body_bytes
    if rewritten is None:
        return body_bytes
    logger.info("mcp_proxy: marked a per-caller result cacheScope private")
    return rewritten.encode("utf-8")
