"""Outbound calls to registered servers carry trace context only when allowed.

The httpx instrumentation and the MCP SDK both write trace context through
``opentelemetry.propagate.inject``. These tests call ``inject`` the same way, from
inside the code paths that make outbound calls, under a recording span, and
check whether a ``traceparent`` came out.
"""

from collections.abc import Iterator
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import httpx2
import pytest
from opentelemetry import propagate, trace
from opentelemetry.propagators.textmap import TextMapPropagator
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

from common.observability import outbound_trace_context as otc
from common.observability.outbound_trace_context import (
    TRACE_CONTEXT_ALLOWED,
    TRACE_CONTEXT_BLOCKED,
    current_outbound_trace_context,
    outbound_trace_context_allowed,
    outbound_trace_context_blocked,
)
from common.url_guard import (
    GuardedAsyncTransport,
    GuardedTransport,
    _RoutedRequest,
)
from registry.utils.url_guard_httpx2 import GuardedHttpx2AsyncTransport

pytestmark = pytest.mark.unit

CLIENT_TRACEPARENT: str = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"


@pytest.fixture(autouse=True)
def _tracecontext_propagator() -> Iterator[None]:
    """Give each test a plain W3C propagator and put the real global one back after."""
    original = propagate.get_global_textmap()
    propagate.set_global_textmap(TraceContextTextMapPropagator())
    try:
        yield
    finally:
        propagate.set_global_textmap(original)


@pytest.fixture
def recording_span() -> Iterator[None]:
    """A recording span is current, so inject has a trace context to write."""
    tracer = TracerProvider().get_tracer("test")
    with tracer.start_as_current_span("outer"):
        yield


def _injected() -> dict[str, str]:
    """What the instrumentation would write into an outgoing request right now."""
    carrier: dict[str, str] = {}
    propagate.inject(carrier)
    return carrier


class TestPropagatorWrapper:
    def test_inject_writes_trace_context_with_no_decision(self, recording_span: None) -> None:
        assert "traceparent" in _injected()

    def test_blocked_inject_writes_nothing(self, recording_span: None) -> None:
        with outbound_trace_context_blocked():
            assert _injected() == {}

    def test_block_ends_with_the_block(self, recording_span: None) -> None:
        with outbound_trace_context_blocked():
            pass
        assert "traceparent" in _injected()
        assert current_outbound_trace_context() is None

    def test_allowed_outer_block_wins_over_an_inner_block(self, recording_span: None) -> None:
        with outbound_trace_context_allowed():
            with outbound_trace_context_blocked():
                assert current_outbound_trace_context() == TRACE_CONTEXT_ALLOWED
                assert "traceparent" in _injected()

    def test_blocked_outer_block_is_overridden_by_an_explicit_allow(
        self,
        recording_span: None,
    ) -> None:
        with outbound_trace_context_blocked():
            with outbound_trace_context_allowed():
                assert "traceparent" in _injected()
            assert current_outbound_trace_context() == TRACE_CONTEXT_BLOCKED
            assert _injected() == {}

    def test_extract_still_reads_incoming_trace_context(self) -> None:
        with outbound_trace_context_blocked():
            context = propagate.extract({"traceparent": CLIENT_TRACEPARENT})
        span_context = trace.get_current_span(context).get_span_context()
        assert f"{span_context.trace_id:032x}" == "4bf92f3577b34da6a3ce929d0e0e4736"

    def test_wrapper_is_installed_once(self) -> None:
        with outbound_trace_context_blocked():
            first = propagate.get_global_textmap()
        with outbound_trace_context_blocked():
            assert propagate.get_global_textmap() is first
        assert isinstance(first, otc._OutboundTraceContextPropagator)

    def test_wrapper_is_installed_again_if_replaced(self, recording_span: None) -> None:
        with outbound_trace_context_blocked():
            pass
        propagate.set_global_textmap(TraceContextTextMapPropagator())
        with outbound_trace_context_blocked():
            assert _injected() == {}

    def test_wrapper_keeps_the_inner_fields(self) -> None:
        inner = MagicMock(spec=TextMapPropagator)
        inner.fields = {"traceparent", "tracestate", "baggage"}
        assert otc._OutboundTraceContextPropagator(inner).fields == inner.fields


def _seen_by_inner_transport() -> tuple[MagicMock, list[dict[str, str]]]:
    """A stand-in for the instrumented base transport: it injects, then records."""
    seen: list[dict[str, str]] = []

    def _handle(request: object, *args: object, **kwargs: object) -> MagicMock:
        seen.append(_injected())
        return MagicMock(status_code=200)

    return MagicMock(side_effect=_handle), seen


class TestGuardedTransportsBlockByDefault:
    def test_sync_guarded_transport(self, recording_span: None) -> None:
        transport = GuardedTransport()
        request = httpx.Request("GET", "https://example.com/")
        inner, seen = _seen_by_inner_transport()
        with (
            patch.object(transport, "_route_request", return_value=_RoutedRequest(request, None)),
            patch.object(httpx.HTTPTransport, "handle_request", inner),
        ):
            transport.handle_request(request)
        assert seen == [{}]

    async def test_async_guarded_transport(self, recording_span: None) -> None:
        transport = GuardedAsyncTransport()
        request = httpx.Request("GET", "https://example.com/")
        inner, seen = _seen_by_inner_transport()
        with (
            patch.object(
                transport,
                "_route_request_async",
                AsyncMock(return_value=_RoutedRequest(request, None)),
            ),
            patch.object(
                httpx.AsyncHTTPTransport, "handle_async_request", AsyncMock(side_effect=inner)
            ),
        ):
            await transport.handle_async_request(request)
        assert seen == [{}]

    async def test_httpx2_guarded_transport(self, recording_span: None) -> None:
        transport = GuardedHttpx2AsyncTransport()
        request = httpx2.Request("POST", "https://example.com/mcp")
        inner, seen = _seen_by_inner_transport()
        with (
            patch.object(
                transport,
                "_route_request_async",
                AsyncMock(side_effect=lambda r: _RoutedRequest(r, None)),
            ),
            patch.object(
                httpx2.AsyncHTTPTransport, "handle_async_request", AsyncMock(side_effect=inner)
            ),
        ):
            await transport.handle_async_request(request)
        assert seen == [{}]

    async def test_async_guarded_transport_respects_an_allowed_caller(
        self,
        recording_span: None,
    ) -> None:
        transport = GuardedAsyncTransport()
        request = httpx.Request("GET", "https://example.com/")
        inner, seen = _seen_by_inner_transport()
        with (
            patch.object(
                transport,
                "_route_request_async",
                AsyncMock(return_value=_RoutedRequest(request, None)),
            ),
            patch.object(
                httpx.AsyncHTTPTransport, "handle_async_request", AsyncMock(side_effect=inner)
            ),
            outbound_trace_context_allowed(),
        ):
            await transport.handle_async_request(request)
        assert "traceparent" in seen[0]

    async def test_block_ends_with_the_request(self, recording_span: None) -> None:
        transport = GuardedAsyncTransport()
        request = httpx.Request("GET", "https://example.com/")
        inner, _ = _seen_by_inner_transport()
        with (
            patch.object(
                transport,
                "_route_request_async",
                AsyncMock(return_value=_RoutedRequest(request, None)),
            ),
            patch.object(
                httpx.AsyncHTTPTransport, "handle_async_request", AsyncMock(side_effect=inner)
            ),
        ):
            await transport.handle_async_request(request)
        assert current_outbound_trace_context() is None
        assert "traceparent" in _injected()


class TestMcpDiscoveryBlocksTheSession:
    async def test_sdk_meta_gets_no_trace_context(self, recording_span: None) -> None:
        # The MCP SDK writes trace context into params._meta with propagate.inject.
        from registry.core import mcp_client

        meta_seen: list[dict[str, str]] = []

        async def _list_all_tools(client: object) -> list:
            meta_seen.append(_injected())
            return []

        fake_client = MagicMock()
        fake_client.__aenter__ = AsyncMock(return_value=fake_client)
        fake_client.__aexit__ = AsyncMock(return_value=False)
        fake_client.server_info = None
        with (
            patch.object(mcp_client, "Client", return_value=fake_client),
            patch.object(mcp_client, "_list_all_tools", _list_all_tools),
        ):
            tools, _ = await mcp_client._discover_tools(MagicMock(), mode="auto")
        assert tools == []
        assert meta_seen == [{}]
        assert current_outbound_trace_context() is None


class TestScannerSubprocessesRunWithTracingOff:
    """The scanners inherit opentelemetry-instrument; their environment turns the SDK off."""

    def test_helper_sets_the_standard_switch(self) -> None:
        env = {"PATH": "/usr/bin"}
        assert otc.disable_tracing_for_subprocess(env) is env
        assert env["OTEL_SDK_DISABLED"] == "true"
        assert env["PATH"] == "/usr/bin"

    @staticmethod
    def _env_given_to(
        run_scan,
    ) -> dict:
        seen: list[dict] = []

        def _record(*args, **kwargs):
            seen.append(dict(kwargs.get("env") or {}))
            raise RuntimeError("stop after recording the environment")

        run_scan(_record)
        assert seen, "the scanner subprocess was never started"
        return seen[0]

    def test_mcp_scanner_subprocess(self) -> None:
        from registry.services import security_scanner

        def _run(record) -> None:
            with patch("registry.services.security_scanner.get_security_scan_repository"):
                service = security_scanner.SecurityScannerService()
            with patch("registry.services.security_scanner.subprocess.run", side_effect=record):
                try:
                    service._run_mcp_scanner(
                        server_url="https://mcp.example.com/mcp",
                        analyzers="yara",
                        timeout=5,
                    )
                except Exception:  # noqa: BLE001 - the recorder stops the scan on purpose
                    pass

        assert self._env_given_to(_run)["OTEL_SDK_DISABLED"] == "true"

    def test_a2a_scanner_subprocess(self) -> None:
        from registry.services import agent_scanner

        def _run(record) -> None:
            with patch("registry.services.agent_scanner.get_security_scan_repository"):
                service = agent_scanner.AgentScannerService()
            with patch("registry.services.agent_scanner.subprocess.run", side_effect=record):
                try:
                    service._run_a2a_scanner(
                        agent_card={"name": "a", "url": "https://agent.example.com/"},
                        agent_path="/agents/a",
                        analyzers="yara",
                        timeout=5,
                    )
                except Exception:  # noqa: BLE001 - the recorder stops the scan on purpose
                    pass

        assert self._env_given_to(_run)["OTEL_SDK_DISABLED"] == "true"


class TestAllowedSendsTraceparentOnly:
    """An allowed call must not pass the client's tracestate or baggage to the backend."""

    @pytest.fixture
    def client_trace_with_state(self) -> Iterator[None]:
        from opentelemetry import baggage, context
        from opentelemetry.baggage.propagation import W3CBaggagePropagator
        from opentelemetry.propagators.composite import CompositePropagator

        propagate.set_global_textmap(
            CompositePropagator([TraceContextTextMapPropagator(), W3CBaggagePropagator()])
        )
        incoming = propagate.extract(
            {"traceparent": CLIENT_TRACEPARENT, "tracestate": "vendor=client-state"}
        )
        incoming = baggage.set_baggage("user", "client-chosen-value", context=incoming)
        token = context.attach(incoming)
        try:
            yield
        finally:
            context.detach(token)

    def test_without_a_decision_everything_is_written(self, client_trace_with_state: None) -> None:
        assert set(_injected()) == {"traceparent", "tracestate", "baggage"}

    def test_allowed_writes_traceparent_alone(self, client_trace_with_state: None) -> None:
        with outbound_trace_context_allowed():
            written = _injected()
        assert set(written) == {"traceparent"}
        assert written["traceparent"].split("-")[1] == "4bf92f3577b34da6a3ce929d0e0e4736"

    def test_allowed_installs_the_wrapper_itself(self, client_trace_with_state: None) -> None:
        # No blocked call ran first in this test, so only allowed() can have installed it.
        assert not isinstance(propagate.get_global_textmap(), otc._OutboundTraceContextPropagator)
        with outbound_trace_context_allowed():
            assert isinstance(propagate.get_global_textmap(), otc._OutboundTraceContextPropagator)
            assert "baggage" not in _injected()
