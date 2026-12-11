"""MCP context for the auth server's OpenTelemetry spans.

The auth server's HTTP spans come from the FastAPI auto-instrumentation: one
for the ``/validate`` authorization subrequest and one for the ``/mcp-proxy``
forwarding hop. They say "POST /mcp-proxy/{server_name}" and nothing about the
MCP call. This module adds the MCP view to those same spans, as span
attributes, so a tracing backend can search and group by MCP method, tool and
server, and tell a tool that failed from an HTTP 200.

Attribute names follow the OpenTelemetry MCP and GenAI conventions where they
apply (``mcp.method.name``, ``gen_ai.tool.name``, ``jsonrpc.request.id``,
``error.type``, ``rpc.status_code``); gateway-specific ones sit under
``mcpgw.``. The full list is in docs/OBSERVABILITY.md.

Only metadata is recorded: method, tool or prompt name, JSON-RPC id, protocol
version, server path, outcomes and durations. Tool arguments, results,
resource URIs, session ids, credentials and identity are never attached.
Names that come from the client are stripped of control characters and capped.

When no tracer provider is configured, the current span is not recording and
every function here returns before doing any work.
"""

import json
import logging
import re
import time
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from opentelemetry import trace
from opentelemetry.trace import Span, Status, StatusCode

# Configure logging with basicConfig
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
)
logger = logging.getLogger(__name__)

# OpenTelemetry MCP / GenAI semantic-convention attribute names.
ATTR_MCP_METHOD: str = "mcp.method.name"
ATTR_MCP_PROTOCOL_VERSION: str = "mcp.protocol.version"
ATTR_TOOL_NAME: str = "gen_ai.tool.name"
ATTR_PROMPT_NAME: str = "gen_ai.prompt.name"
ATTR_OPERATION_NAME: str = "gen_ai.operation.name"
ATTR_JSONRPC_REQUEST_ID: str = "jsonrpc.request.id"
ATTR_ERROR_TYPE: str = "error.type"
ATTR_RPC_STATUS_CODE: str = "rpc.status_code"

# Gateway-specific attribute names.
ATTR_SERVER: str = "mcpgw.server"
ATTR_ROUTE: str = "mcpgw.route"
ATTR_REQUEST_ID: str = "mcpgw.request.id"
ATTR_AUTHORIZATION_OUTCOME: str = "mcpgw.authorization.outcome"
ATTR_FORWARD_OUTCOME: str = "mcpgw.forward.outcome"
ATTR_UPSTREAM_DURATION_MS: str = "mcpgw.upstream.duration_ms"

OPERATION_EXECUTE_TOOL: str = "execute_tool"
METHOD_TOOLS_CALL: str = "tools/call"
METHOD_PROMPTS_GET: str = "prompts/get"

# Longest client-supplied value written to a span.
MAX_ATTRIBUTE_CHARS: int = 128
# A response body larger than this is not parsed to classify the outcome.
MAX_CLASSIFIED_BODY_BYTES: int = 1024 * 1024

_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f]")


class AuthorizationOutcome(StrEnum):
    """How an authorization check ended."""

    ALLOWED = "allowed"
    DENIED = "denied"
    UNAUTHENTICATED = "unauthenticated"


class ForwardOutcome(StrEnum):
    """How the hop that forwards a request to the upstream MCP server ended."""

    SUCCESS = "success"
    MCP_ERROR = "mcp_error"
    TOOL_ERROR = "tool_error"
    UPSTREAM_HTTP_ERROR = "upstream_http_error"
    TIMEOUT = "timeout"
    TRANSPORT_ERROR = "transport_error"
    BLOCKED = "blocked"
    LOCAL = "local"
    NOT_FORWARDED = "not_forwarded"


# Outcomes that mark the span as failed.
_ERROR_FORWARD_OUTCOMES: frozenset[ForwardOutcome] = frozenset(
    {
        ForwardOutcome.MCP_ERROR,
        ForwardOutcome.TOOL_ERROR,
        ForwardOutcome.UPSTREAM_HTTP_ERROR,
        ForwardOutcome.TIMEOUT,
        ForwardOutcome.TRANSPORT_ERROR,
        ForwardOutcome.BLOCKED,
    }
)


def clean_attribute(
    value: object,
    max_chars: int = MAX_ATTRIBUTE_CHARS,
) -> str | None:
    """Make a client-supplied value safe to write to a span.

    Args:
        value: The raw value; anything but a non-empty string yields None, and
            a bool is refused (it would otherwise print as "True").
        max_chars: Longest result.

    Returns:
        The value with control characters removed and cut to ``max_chars``, or
        None when nothing usable is left.
    """
    if isinstance(value, bool) or not isinstance(value, str | int):
        return None
    text = _CONTROL_CHARS.sub("", str(value)).strip()
    return text[:max_chars] if text else None


def request_attributes(
    payload: object,
) -> dict[str, str]:
    """Read the MCP attributes out of a parsed JSON-RPC request.

    Args:
        payload: The parsed request body. A batch (list) or anything that is
            not an object yields nothing.

    Returns:
        ``mcp.method.name``, the tool name for ``tools/call``, the prompt name
        for ``prompts/get`` and ``jsonrpc.request.id``, for those that are present.
    """
    if not isinstance(payload, dict):
        return {}
    attributes: dict[str, str] = {}
    method = clean_attribute(payload.get("method"))
    if method:
        attributes[ATTR_MCP_METHOD] = method
    request_id = clean_attribute(payload.get("id"))
    if request_id:
        attributes[ATTR_JSONRPC_REQUEST_ID] = request_id
    params = payload.get("params")
    name = clean_attribute(params.get("name")) if isinstance(params, dict) else None
    if name and method == METHOD_TOOLS_CALL:
        attributes[ATTR_TOOL_NAME] = name
        attributes[ATTR_OPERATION_NAME] = OPERATION_EXECUTE_TOOL
    elif name and method == METHOD_PROMPTS_GET:
        attributes[ATTR_PROMPT_NAME] = name
    return attributes


@dataclass(frozen=True)
class ResponseOutcome:
    """What an upstream JSON-RPC response says about the call."""

    outcome: ForwardOutcome
    rpc_status_code: str | None = None


def _jsonrpc_messages(
    body: bytes,
    is_sse: bool,
) -> list[dict[str, Any]]:
    """Parse a response body into its JSON-RPC objects (SSE events or one JSON document)."""
    try:
        text = body.decode("utf-8", errors="replace")
        if not is_sse:
            parsed = json.loads(text)
            items = parsed if isinstance(parsed, list) else [parsed]
            return [item for item in items if isinstance(item, dict)]
        messages: list[dict[str, Any]] = []
        for line in text.splitlines():
            if not line.startswith("data:"):
                continue
            try:
                item = json.loads(line[len("data:") :].strip())
            except ValueError:
                continue
            if isinstance(item, dict):
                messages.append(item)
        return messages
    except (ValueError, RecursionError):
        return []


def classify_response(
    status_code: int,
    body: bytes,
    is_sse: bool,
) -> ResponseOutcome:
    """Say whether an upstream reply is a success, an MCP error or a tool error.

    An HTTP 200 does not mean the call worked: JSON-RPC puts failures in an
    ``error`` member, and a tool reports its own failure with
    ``result.isError``. Only those two markers are read; no other part of the
    body is looked at or kept.

    Args:
        status_code: The upstream HTTP status.
        body: The upstream body, already buffered by the proxy.
        is_sse: True when the body is a ``text/event-stream``.

    Returns:
        The outcome, and the JSON-RPC error code when the reply carries one.
    """
    messages = (
        _jsonrpc_messages(body, is_sse) if body and len(body) <= MAX_CLASSIFIED_BODY_BYTES else []
    )
    for message in messages:
        error = message.get("error")
        if isinstance(error, dict):
            return ResponseOutcome(ForwardOutcome.MCP_ERROR, clean_attribute(error.get("code")))
        result = message.get("result")
        if isinstance(result, dict) and result.get("isError") is True:
            return ResponseOutcome(ForwardOutcome.TOOL_ERROR)
    if status_code >= 400:
        return ResponseOutcome(ForwardOutcome.UPSTREAM_HTTP_ERROR)
    return ResponseOutcome(ForwardOutcome.SUCCESS)


@dataclass
class McpSpanContext:
    """What one request tells the span about the MCP call it carries.

    A handler creates one, fills it in as the request moves along, and calls
    ``finish`` once. Everything stays in memory until then.
    """

    span: Span = field(default_factory=trace.get_current_span)
    attributes: dict[str, str] = field(default_factory=dict)
    authorization: AuthorizationOutcome | None = None
    forward: ForwardOutcome | None = None
    rpc_status_code: str | None = None
    forwarded: bool = False
    _upstream_started: float | None = None
    upstream_ms: float | None = None

    @property
    def recording(self) -> bool:
        """True when a tracer is exporting this request's span."""
        return self.span.is_recording()

    def describe(
        self,
        payload: object = None,
        *,
        server: str | None = None,
        route: str | None = None,
        request_id: str | None = None,
        protocol_version: str | None = None,
    ) -> None:
        """Record what the request is: method, tool, server, route and ids."""
        if not self.recording:
            return
        self.attributes.update(request_attributes(payload))
        for key, value in (
            (ATTR_SERVER, server),
            (ATTR_ROUTE, route),
            (ATTR_REQUEST_ID, request_id),
            (ATTR_MCP_PROTOCOL_VERSION, protocol_version),
        ):
            cleaned = clean_attribute(value)
            if cleaned:
                self.attributes[key] = cleaned

    def upstream_started(self) -> None:
        """Mark the start of the upstream call."""
        self.forwarded = True
        self._upstream_started = time.perf_counter()

    def upstream_finished(self) -> None:
        """Mark the end of the upstream call, whatever its result."""
        if self._upstream_started is not None and self.upstream_ms is None:
            self.upstream_ms = (time.perf_counter() - self._upstream_started) * 1000

    def classify(
        self,
        status_code: int,
        body: bytes,
        is_sse: bool,
    ) -> None:
        """Set the forward outcome from the upstream reply."""
        if not self.recording:
            return
        result = classify_response(status_code, body, is_sse)
        self.forward = result.outcome
        self.rpc_status_code = result.rpc_status_code

    def finish(
        self,
        status_code: int | None = None,
    ) -> None:
        """Write everything gathered onto the span.

        Args:
            status_code: The HTTP status the gateway answered with, used to mark
                a server error that no outcome explained.
        """
        if not self.recording:
            return
        try:
            self._write(status_code)
        except Exception:
            # Telemetry must never fail a request.
            logger.warning("Failed to record MCP span attributes", exc_info=True)

    def _write(
        self,
        status_code: int | None,
    ) -> None:
        for key, value in self.attributes.items():
            self.span.set_attribute(key, value)
        if self.authorization is not None:
            self.span.set_attribute(ATTR_AUTHORIZATION_OUTCOME, str(self.authorization))
        if self.forward is not None:
            self.span.set_attribute(ATTR_FORWARD_OUTCOME, str(self.forward))
        if self.upstream_ms is not None:
            self.span.set_attribute(ATTR_UPSTREAM_DURATION_MS, round(self.upstream_ms, 2))
        if self.rpc_status_code:
            self.span.set_attribute(ATTR_RPC_STATUS_CODE, self.rpc_status_code)
        error_type = self._error_type(status_code)
        if error_type:
            self.span.set_attribute(ATTR_ERROR_TYPE, error_type)
            self.span.set_status(Status(StatusCode.ERROR, error_type))

    def _error_type(
        self,
        status_code: int | None,
    ) -> str | None:
        """A short fixed label for what went wrong, or None when nothing did."""
        if self.rpc_status_code and self.forward is ForwardOutcome.MCP_ERROR:
            return self.rpc_status_code
        if self.forward in _ERROR_FORWARD_OUTCOMES:
            return str(self.forward)
        if self.authorization in (
            AuthorizationOutcome.DENIED,
            AuthorizationOutcome.UNAUTHENTICATED,
        ):
            return str(self.authorization)
        if status_code is not None and status_code >= 500:
            return str(status_code)
        return None


def authorization_outcome_for_status(
    status_code: int,
) -> AuthorizationOutcome | None:
    """Map an HTTP status that ended an authorization check to an outcome.

    Args:
        status_code: The status of the HTTPException that ended the check.

    Returns:
        ``UNAUTHENTICATED`` for 401, ``DENIED`` for 403, None for anything else
        (an error that says nothing about the caller's access).
    """
    if status_code == 401:
        return AuthorizationOutcome.UNAUTHENTICATED
    if status_code == 403:
        return AuthorizationOutcome.DENIED
    return None
