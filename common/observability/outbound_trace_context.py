"""Decide whether an outbound call to a registered server carries trace context.

With tracing on, OpenTelemetry writes the caller's trace context into every
outgoing request: the httpx auto-instrumentation adds ``traceparent`` and
``tracestate`` headers, and the MCP SDK adds the same values to each JSON-RPC
request's ``params._meta``. A trace id tells the receiving service that the
call exists in the operator's tracing system, so the gateway sends one to a
registered server only when the operator asked for it.

Both writers call ``opentelemetry.propagate.inject``, which reads the global
propagator at call time. This module wraps that propagator so ``inject`` does
nothing while the current context is marked "blocked". ``extract`` is never
changed, so incoming trace context is still read.

- The guarded transports in ``url_guard`` and ``url_guard_httpx2``, which every
  call to a registrant URL goes through, mark their requests blocked.
- The registry's MCP discovery client marks its whole session blocked, which
  also covers the SDK's ``_meta`` field.
- A gateway proxy hop whose operator set ``PROPAGATE_TRACE_CONTEXT_TO_BACKENDS``
  marks its upstream call "allowed", which a guarded transport respects.

Internal calls between gateway services use the plain clients, which do not
mark anything, so they keep their trace context.

A scanner the registry runs as a subprocess (``mcp-scanner``, ``a2a-scanner``)
inherits the registry's ``opentelemetry-instrument`` environment and would trace
and inject on its own. ``disable_tracing_for_subprocess`` turns the
OpenTelemetry SDK off in that subprocess's environment instead.
"""

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from opentelemetry import propagate
from opentelemetry.context import Context
from opentelemetry.propagators.textmap import (
    Getter,
    Setter,
    TextMapPropagator,
    default_getter,
    default_setter,
)

logger = logging.getLogger(__name__)

TRACE_CONTEXT_BLOCKED: str = "blocked"
# Standard OpenTelemetry switch: a disabled SDK hands out no-op tracers, so a
# subprocess has no trace context to write into the requests it sends.
OTEL_SDK_DISABLED_ENV: str = "OTEL_SDK_DISABLED"
TRACE_CONTEXT_ALLOWED: str = "allowed"
# The only field an allowed call sends. The incoming request's tracestate and baggage
# are the client's, and a hop that forwards no client headers must not pass them on.
TRACEPARENT_FIELD: str = "traceparent"

# None means no decision was made here: inject behaves as OpenTelemetry configured it.
_outbound_trace_context: ContextVar[str | None] = ContextVar(
    "outbound_trace_context",
    default=None,
)


class _OutboundTraceContextPropagator(TextMapPropagator):
    """The configured propagator, with ``inject`` skipped while the context is blocked.

    While the context is allowed, ``inject`` writes the ``traceparent`` alone. The
    trace state it would otherwise write (``tracestate``, ``baggage``) came in with
    the client's request, so sending it would pass client data to the backend.
    """

    def __init__(
        self,
        inner: TextMapPropagator,
    ) -> None:
        self._inner = inner

    def inject(
        self,
        carrier: Any,
        context: Context | None = None,
        setter: Setter[Any] = default_setter,
    ) -> None:
        decision = _outbound_trace_context.get()
        if decision == TRACE_CONTEXT_BLOCKED:
            return
        if decision == TRACE_CONTEXT_ALLOWED:
            self._inject_traceparent_only(carrier, context, setter)
            return
        self._inner.inject(carrier, context=context, setter=setter)

    def _inject_traceparent_only(
        self,
        carrier: Any,
        context: Context | None,
        setter: Setter[Any],
    ) -> None:
        fields: dict[str, str] = {}
        self._inner.inject(fields, context=context)
        traceparent = fields.get(TRACEPARENT_FIELD)
        if traceparent:
            setter.set(carrier, TRACEPARENT_FIELD, traceparent)

    def extract(
        self,
        carrier: Any,
        context: Context | None = None,
        getter: Getter[Any] = default_getter,
    ) -> Context:
        return self._inner.extract(carrier, context=context, getter=getter)

    @property
    def fields(self) -> set[str]:
        return self._inner.fields


def _ensure_propagator_installed() -> None:
    """Wrap the global propagator once, and again if something replaced it since."""
    current = propagate.get_global_textmap()
    if isinstance(current, _OutboundTraceContextPropagator):
        return
    propagate.set_global_textmap(_OutboundTraceContextPropagator(current))
    logger.debug(
        "Wrapped the OpenTelemetry propagator (%s) for outbound trace context control",
        type(current).__name__,
    )


def current_outbound_trace_context() -> str | None:
    """The current decision: ``"blocked"``, ``"allowed"``, or None when none was made."""
    return _outbound_trace_context.get()


def disable_tracing_for_subprocess(
    env: dict[str, str],
) -> dict[str, str]:
    """Turn OpenTelemetry off in the environment of a subprocess that calls registered servers.

    The registry runs under ``opentelemetry-instrument``, which a child Python
    process inherits through its environment. Without this, the child traces on
    its own and sends trace context to the server it scans, out of reach of the
    in-process block above. The registry's own span for the scan is unaffected.

    Args:
        env: The environment the subprocess will get. Changed in place.

    Returns:
        The same dict, for convenience.
    """
    env[OTEL_SDK_DISABLED_ENV] = "true"
    return env


@contextmanager
def outbound_trace_context_blocked() -> Iterator[None]:
    """Send no trace context on outbound calls made inside this block.

    A block nested inside ``outbound_trace_context_allowed`` keeps the outer
    decision, so a proxy hop the operator opted in still sends trace context
    through a guarded transport.
    """
    if _outbound_trace_context.get() == TRACE_CONTEXT_ALLOWED:
        yield
        return
    _ensure_propagator_installed()
    token = _outbound_trace_context.set(TRACE_CONTEXT_BLOCKED)
    try:
        yield
    finally:
        _outbound_trace_context.reset(token)


@contextmanager
def outbound_trace_context_allowed() -> Iterator[None]:
    """Let outbound calls made inside this block carry trace context.

    Only a gateway proxy hop forwarding a user's request uses this, and only
    when the operator set ``PROPAGATE_TRACE_CONTEXT_TO_BACKENDS``. Calls inside the
    block send the ``traceparent`` only, never the client's trace state.
    """
    _ensure_propagator_installed()
    token = _outbound_trace_context.set(TRACE_CONTEXT_ALLOWED)
    try:
        yield
    finally:
        _outbound_trace_context.reset(token)
