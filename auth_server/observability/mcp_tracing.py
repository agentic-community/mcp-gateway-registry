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

import functools
import json
import logging
import re
import time
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, ParamSpec, TypeVar
from urllib.parse import urlsplit

from opentelemetry import trace
from opentelemetry.instrumentation.utils import suppress_http_instrumentation
from opentelemetry.trace import (
    Span,
    SpanContext,
    SpanKind,
    Status,
    StatusCode,
    TraceFlags,
)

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
# OpenTelemetry HTTP client conventions, set on the upstream CLIENT span only.
ATTR_SERVER_ADDRESS: str = "server.address"
ATTR_HTTP_RESPONSE_STATUS_CODE: str = "http.response.status_code"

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

# Unicode categories removed from client-supplied values: controls, format characters
# (bidi overrides, zero-width), and line and paragraph separators.
_STRIPPED_CATEGORIES: frozenset[str] = frozenset({"Cc", "Cf", "Zl", "Zp"})
_PROTOCOL_VERSION = re.compile(r"\d{4}-\d{2}-\d{2}")
# A JSON-RPC error code is a 32-bit integer; anything else is reported as this label.
JSONRPC_CODE_MIN: int = -(2**31)
JSONRPC_CODE_MAX: int = 2**31 - 1
OTHER_ERROR_CODE: str = "other"
# Most `data:` lines read when classifying an SSE reply.
MAX_CLASSIFIED_SSE_EVENTS: int = 256
# Replies at least this large are classified in a worker thread, off the event loop.
THREAD_CLASSIFY_BYTES: int = 64 * 1024
_TRACE_ID = re.compile(r"[0-9a-f]{32}")
_SPAN_ID = re.compile(r"[0-9a-f]{16}")
_TRACE_FLAGS = re.compile(r"[0-9a-f]{2}")

# Name of the tracer the gateway's own spans come from.
TRACER_NAME: str = "auth_server.mcp_proxy"
# Name of the child span that wraps the upstream call when the request has no MCP method.
UPSTREAM_SPAN_FALLBACK_NAME: str = "mcp upstream"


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
    # The upstream replied, but the body could not be read to say whether the call worked.
    UNKNOWN = "unknown"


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


_P = ParamSpec("_P")
_R = TypeVar("_R")


def _never_raises(
    func: Callable[_P, _R],
) -> Callable[_P, _R | None]:
    """Make a recorder method safe to call from a request handler.

    Telemetry must never fail a request, and it often runs after the upstream
    has already executed the call, so an exception here would turn a call that
    succeeded into an error the client retries. The failure is logged with a
    fixed message; no value from the request is interpolated. The method returns
    None when it fails.
    """

    @functools.wraps(func)
    def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> _R | None:
        try:
            return func(*args, **kwargs)
        except Exception:
            logger.warning("MCP span recording failed in %s", func.__name__, exc_info=True)
            return None

    return wrapper


def _url_host(
    url: str | None,
) -> str | None:
    """The host part of a URL, for the ``server.address`` attribute, or None.

    Only the host is kept: never the path, query, port or any user info.
    """
    if not url:
        return None
    return clean_attribute(urlsplit(url).hostname)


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
    text = "".join(c for c in str(value) if unicodedata.category(c) not in _STRIPPED_CATEGORIES)
    text = text.strip()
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


def current_trace_claim() -> dict[str, str] | None:
    """The current span's identity, in the form signed into the hop token.

    Returns:
        ``{"t": trace id, "s": span id, "f": flags}`` as lowercase hex strings,
        or None when no recording span is current (tracing off).
    """
    span = trace.get_current_span()
    if not span.is_recording():
        return None
    context = span.get_span_context()
    if not context.is_valid:
        return None
    return {
        "t": f"{context.trace_id:032x}",
        "s": f"{context.span_id:016x}",
        "f": f"{int(context.trace_flags):02x}",
    }


def parse_trace_claim(
    raw: object,
) -> SpanContext | None:
    """Turn a verified ``trace`` hop claim back into a span context.

    The token is signed by the gateway, but the shape is still checked, so a
    malformed value (for example from a future version) is dropped rather than
    raising.

    Args:
        raw: The claim value.

    Returns:
        A remote span context, or None when the claim is absent or invalid
        (wrong shape, wrong length, upper-case or all-zero ids).
    """
    if not isinstance(raw, dict):
        return None
    trace_id, span_id, flags = raw.get("t"), raw.get("s"), raw.get("f")
    if not (
        isinstance(trace_id, str)
        and isinstance(span_id, str)
        and isinstance(flags, str)
        and _TRACE_ID.fullmatch(trace_id)
        and _SPAN_ID.fullmatch(span_id)
        and _TRACE_FLAGS.fullmatch(flags)
    ):
        return None
    context = SpanContext(
        trace_id=int(trace_id, 16),
        span_id=int(span_id, 16),
        is_remote=True,
        trace_flags=TraceFlags(int(flags, 16)),
    )
    return context if context.is_valid else None


@dataclass(frozen=True)
class ResponseOutcome:
    """What an upstream JSON-RPC response says about the call."""

    outcome: ForwardOutcome
    rpc_status_code: str | None = None


def _jsonrpc_messages(
    body: bytes,
    is_sse: bool,
) -> tuple[list[dict[str, Any]], bool] | None:
    """Parse a response body into its JSON-RPC objects, or None when it cannot be read.

    An SSE body is read up to ``MAX_CLASSIFIED_SSE_EVENTS`` ``data:`` lines. A
    line that is not JSON is skipped, as a client does; a body that yields no
    JSON-RPC object at all is unreadable.

    Returns:
        The objects and whether the SSE cap cut the read short, or None.
    """
    try:
        text = body.decode("utf-8", errors="replace")
        if not is_sse:
            parsed = json.loads(text)
            items = parsed if isinstance(parsed, list) else [parsed]
            return [item for item in items if isinstance(item, dict)], False
        messages: list[dict[str, Any]] = []
        data_lines = 0
        for line in text.splitlines():
            if not line.startswith("data:"):
                continue
            data_lines += 1
            if data_lines > MAX_CLASSIFIED_SSE_EVENTS:
                return messages, True
            try:
                item = json.loads(line[len("data:") :].strip())
            except ValueError:
                continue
            if isinstance(item, dict):
                messages.append(item)
        return (messages, False) if messages else None
    except (ValueError, RecursionError):
        return None


def _error_code_label(
    code: object,
) -> str:
    """The label for a JSON-RPC error code: the integer, or ``other``.

    The code comes from the upstream's reply. Only a real 32-bit integer is
    copied into a span; any other value (a string, float, bool or object) could
    carry text the upstream chose, or unbounded variety, so it becomes ``other``.
    """
    if type(code) is int and JSONRPC_CODE_MIN <= code <= JSONRPC_CODE_MAX:
        return str(code)
    return OTHER_ERROR_CODE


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

    A body with neither marker is classified without being parsed. When a marker
    is present but the body is over ``MAX_CLASSIFIED_BODY_BYTES`` or cannot be
    parsed, the outcome is ``unknown`` rather than ``success``, so padding or
    nesting cannot make a failed call look good.

    Args:
        status_code: The upstream HTTP status.
        body: The upstream body, already buffered by the proxy.
        is_sse: True when the body is a ``text/event-stream``.

    Returns:
        The outcome, and the JSON-RPC error code label when the reply carries one.
    """
    if not body or (b'"error"' not in body and b'"isError"' not in body):
        failed = (
            ForwardOutcome.UPSTREAM_HTTP_ERROR if status_code >= 400 else ForwardOutcome.SUCCESS
        )
        return ResponseOutcome(failed)
    parsed = _jsonrpc_messages(body, is_sse) if len(body) <= MAX_CLASSIFIED_BODY_BYTES else None
    if parsed is None:
        return ResponseOutcome(
            ForwardOutcome.UPSTREAM_HTTP_ERROR if status_code >= 400 else ForwardOutcome.UNKNOWN
        )
    messages, truncated = parsed
    for message in messages:
        error = message.get("error")
        if isinstance(error, dict):
            return ResponseOutcome(ForwardOutcome.MCP_ERROR, _error_code_label(error.get("code")))
        result = message.get("result")
        if isinstance(result, dict) and result.get("isError") is True:
            return ResponseOutcome(ForwardOutcome.TOOL_ERROR)
    if status_code >= 400:
        return ResponseOutcome(ForwardOutcome.UPSTREAM_HTTP_ERROR)
    # A marker was present but the read stopped before the end of the stream.
    return ResponseOutcome(ForwardOutcome.UNKNOWN if truncated else ForwardOutcome.SUCCESS)


@dataclass
class McpSpanContext:
    """What one request tells the span about the MCP call it carries.

    A handler creates one, fills it in as the request moves along, and calls
    ``finish`` once. Everything stays in memory until then. Every public method
    swallows and logs its own failures, so telemetry never fails a request.
    """

    span: Span = field(default_factory=trace.get_current_span)
    attributes: dict[str, str] = field(default_factory=dict)
    authorization: AuthorizationOutcome | None = None
    forward: ForwardOutcome | None = None
    rpc_status_code: str | None = None
    forwarded: bool = False
    _upstream_started: float | None = None
    upstream_ms: float | None = None
    # The upstream's HTTP status, set once its response headers arrive. Kept whether or
    # not the span records, because the upstream duration metric is labeled by it.
    upstream_status: int | None = None
    _upstream_span: Span | None = None
    _server_address: str | None = None
    # The httpx-instrumentation suppression context. It is entered in upstream_started
    # and exited in upstream_finished, not in one `with` block, because the upstream call
    # spans many lines of the proxy hop. finish() exits it again if the hop never did.
    _suppression: Any = None

    @property
    def recording(self) -> bool:
        """True when a tracer is exporting this request's span."""
        return self.span.is_recording()

    @_never_raises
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
        version = clean_attribute(protocol_version)
        for key, value in (
            (ATTR_SERVER, server),
            (ATTR_ROUTE, route),
            (ATTR_REQUEST_ID, request_id),
            (
                ATTR_MCP_PROTOCOL_VERSION,
                version if version and _PROTOCOL_VERSION.fullmatch(version) else None,
            ),
        ):
            cleaned = clean_attribute(value)
            if cleaned:
                self.attributes[key] = cleaned

    @_never_raises
    def rename_span(
        self,
        method: str,
        prefix: str,
        server: str | None,
    ) -> None:
        """Name the request's span after the server it targets, e.g. ``POST /mcp-proxy/otel-echo``.

        The auto-instrumentation names the span after the route pattern, which is the
        same for every server. ``server`` must come from the verified hop token, never
        from the URL, so the name is bounded by the registered servers.
        """
        cleaned = clean_attribute(server)
        if cleaned and self.recording:
            self.span.update_name(f"{method} {prefix}/{cleaned}")

    @_never_raises
    def link_to(
        self,
        context: SpanContext | None,
    ) -> None:
        """Link this request's span to the span that authorized it (/validate)."""
        if context is None or not self.recording:
            return
        self.span.add_link(context)

    @_never_raises
    def upstream_started(
        self,
        target_url: str | None = None,
    ) -> None:
        """Mark the start of the upstream call and open its CLIENT span.

        While the upstream call runs, the httpx auto-instrumentation is
        suppressed. Left on, it would write its own ``traceparent`` over
        the client's and over the gateway's, and open a second client span, so
        the ``PROPAGATE_TRACE_CONTEXT_TO_BACKENDS`` setting would not control what
        the upstream receives. ``upstream_finished`` restores it.

        The suppression applies whether or not this request's span is recording:
        the instrumentation writes a ``traceparent`` for an unsampled request too,
        so gating it on ``recording`` would send the gateway's trace id to every
        backend whenever a sampler drops the request.

        Args:
            target_url: The upstream URL the hop is about to call. Only its host is
                kept, as ``server.address`` on the CLIENT span.
        """
        self.forwarded = True
        self._upstream_started = time.perf_counter()
        if self._suppression is None:
            self._suppression = suppress_http_instrumentation()
            self._suppression.__enter__()
        if not self.recording:
            return
        method = self.attributes.get(ATTR_MCP_METHOD)
        self._upstream_span = trace.get_tracer(TRACER_NAME).start_span(
            method or UPSTREAM_SPAN_FALLBACK_NAME,
            context=trace.set_span_in_context(self.span),
            kind=SpanKind.CLIENT,
        )
        # Parsed after the span exists, so a URL that cannot be parsed costs only this attribute.
        self._server_address = _url_host(target_url)

    @_never_raises
    def upstream_responded(
        self,
        status_code: int,
    ) -> None:
        """Record the upstream's HTTP status, as soon as its response headers arrive."""
        self.upstream_status = status_code

    @_never_raises
    def traceparent(self) -> str | None:
        """The W3C ``traceparent`` value that makes the upstream's spans children of the call span."""
        span = self._upstream_span
        if span is None or not span.is_recording():
            return None
        context = span.get_span_context()
        if not context.is_valid:
            return None
        return f"00-{context.trace_id:032x}-{context.span_id:016x}-{int(context.trace_flags):02x}"

    @_never_raises
    def upstream_finished(self) -> None:
        """Mark the end of the upstream call, whatever its result, and restore instrumentation."""
        if self._upstream_started is not None and self.upstream_ms is None:
            self.upstream_ms = (time.perf_counter() - self._upstream_started) * 1000
        suppression, self._suppression = self._suppression, None
        if suppression is not None:
            suppression.__exit__(None, None, None)

    @_never_raises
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
        """Write everything gathered onto the span, and end the upstream CLIENT span.

        The CLIENT span is ended even when writing the attributes fails.

        Args:
            status_code: The HTTP status the gateway answered with, used to mark
                a server error that no outcome explained.
        """
        try:
            if self.recording:
                self._write(status_code)
        except Exception:
            # Telemetry must never fail a request.
            logger.warning("MCP span recording failed in finish", exc_info=True)
        finally:
            # Idempotent: restores the httpx instrumentation if the caller never did.
            self.upstream_finished()
            self._end_upstream_span()

    def _end_upstream_span(self) -> None:
        """Describe the upstream call on its CLIENT span, then end it."""
        span, self._upstream_span = self._upstream_span, None
        if span is None:
            return
        try:
            for key, value in self.attributes.items():
                if key != ATTR_REQUEST_ID:
                    span.set_attribute(key, value)
            if self._server_address:
                span.set_attribute(ATTR_SERVER_ADDRESS, self._server_address)
            if self.upstream_status is not None:
                span.set_attribute(ATTR_HTTP_RESPONSE_STATUS_CODE, self.upstream_status)
            if self.forward is not None:
                span.set_attribute(ATTR_FORWARD_OUTCOME, str(self.forward))
            if self.rpc_status_code:
                span.set_attribute(ATTR_RPC_STATUS_CODE, self.rpc_status_code)
            if self.forward in _ERROR_FORWARD_OUTCOMES:
                error_type = self._error_type(None) or str(self.forward)
                span.set_attribute(ATTR_ERROR_TYPE, error_type)
                span.set_status(Status(StatusCode.ERROR, error_type))
        except Exception:
            logger.warning("MCP span recording failed for the upstream span", exc_info=True)
        finally:
            span.end()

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
