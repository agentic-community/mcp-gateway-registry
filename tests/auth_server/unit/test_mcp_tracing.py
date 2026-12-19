"""MCP-aware span attributes on the auth server's /mcp-proxy and /validate spans.

Unit tests cover the pure helpers in auth_server/observability/mcp_tracing.py.
Route tests drive the real handlers with the FastAPI auto-instrumentation
switched on against an in-memory exporter, so they read the same server span a
tracing backend would receive.
"""

import json
import os
from collections.abc import Iterator
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

os.environ.setdefault("SECRET_KEY", "test-secret-key-that-is-definitely-long-enough-32b")

from fastapi.testclient import TestClient  # noqa: E402
from opentelemetry import trace  # noqa: E402
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor  # noqa: E402
from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor  # noqa: E402
from opentelemetry.sdk.trace import TracerProvider  # noqa: E402
from opentelemetry.sdk.trace.export import SimpleSpanProcessor  # noqa: E402
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (  # noqa: E402
    InMemorySpanExporter,
)
from opentelemetry.sdk.trace.sampling import ALWAYS_OFF, ALWAYS_ON  # noqa: E402
from opentelemetry.trace import SpanKind, StatusCode  # noqa: E402

import auth_server.server as server  # noqa: E402
from auth_server.observability.mcp_tracing import (  # noqa: E402
    ForwardOutcome,
    McpSpanContext,
    authorization_outcome_for_status,
    classify_response,
    clean_attribute,
    current_trace_claim,
    parse_trace_claim,
    request_attributes,
)

pytestmark = pytest.mark.unit

SERVER_NAME: str = "drawio"
UPSTREAM_URL: str = "https://mcp.example.com/mcp"


def _tool_call(
    name: str = "get_weather",
    arguments: dict | None = None,
) -> dict:
    return {
        "jsonrpc": "2.0",
        "id": 7,
        "method": "tools/call",
        "params": {"name": name, "arguments": arguments or {"city": "secret-city"}},
    }


class TestCleanAttribute:
    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            ("tools/call", "tools/call"),
            (7, "7"),
            ("  padded  ", "padded"),
            ("a\nb\x00c\x7f", "abc"),
            ("x" * 500, "x" * 128),
            ("", None),
            ("\n\t", None),
            (None, None),
            (True, None),
            (1.5, None),
            (["a"], None),
            ({"a": 1}, None),
            ("tool\u2028name\u202e\x85\u200b evil", "toolname evil"),
        ],
    )
    def test_clean(self, value: object, expected: str | None) -> None:
        assert clean_attribute(value) == expected


class TestRequestAttributes:
    def test_tool_call(self) -> None:
        assert request_attributes(_tool_call()) == {
            "mcp.method.name": "tools/call",
            "jsonrpc.request.id": "7",
            "gen_ai.tool.name": "get_weather",
            "gen_ai.operation.name": "execute_tool",
        }

    def test_arguments_are_never_recorded(self) -> None:
        assert "secret-city" not in json.dumps(request_attributes(_tool_call()))

    def test_prompt_get(self) -> None:
        payload = {"jsonrpc": "2.0", "id": "a", "method": "prompts/get", "params": {"name": "p"}}
        assert request_attributes(payload)["gen_ai.prompt.name"] == "p"

    def test_a_name_on_another_method_is_not_a_tool(self) -> None:
        payload = {"jsonrpc": "2.0", "id": 1, "method": "resources/read", "params": {"name": "x"}}
        assert "gen_ai.tool.name" not in request_attributes(payload)

    def test_resource_uri_is_not_recorded(self) -> None:
        payload = {"method": "resources/read", "params": {"uri": "file:///etc/passwd"}}
        assert "file:///etc/passwd" not in json.dumps(request_attributes(payload))

    @pytest.mark.parametrize("payload", [None, [], "text", 5, [{"method": "tools/call"}]])
    def test_non_objects_yield_nothing(self, payload: object) -> None:
        assert request_attributes(payload) == {}

    def test_hostile_tool_name_is_cleaned(self) -> None:
        attributes = request_attributes(_tool_call(name="a\nb" + "z" * 300))
        assert "\n" not in attributes["gen_ai.tool.name"]
        assert len(attributes["gen_ai.tool.name"]) == 128


def _sse(payload: dict) -> bytes:
    return f"event: message\ndata: {json.dumps(payload)}\n\n".encode()


class TestClassifyResponse:
    def test_plain_success(self) -> None:
        body = json.dumps({"jsonrpc": "2.0", "id": 1, "result": {"content": []}}).encode()
        assert classify_response(200, body, False).outcome is ForwardOutcome.SUCCESS

    def test_jsonrpc_error_in_a_200(self) -> None:
        body = json.dumps({"jsonrpc": "2.0", "id": 1, "error": {"code": -32602, "message": "x"}})
        result = classify_response(200, body.encode(), False)
        assert (result.outcome, result.rpc_status_code) == (ForwardOutcome.MCP_ERROR, "-32602")

    def test_tool_reporting_is_error(self) -> None:
        body = json.dumps({"jsonrpc": "2.0", "id": 1, "result": {"isError": True}}).encode()
        assert classify_response(200, body, False).outcome is ForwardOutcome.TOOL_ERROR

    def test_is_error_false_is_success(self) -> None:
        body = json.dumps({"jsonrpc": "2.0", "id": 1, "result": {"isError": False}}).encode()
        assert classify_response(200, body, False).outcome is ForwardOutcome.SUCCESS

    def test_error_inside_an_sse_event(self) -> None:
        body = _sse({"jsonrpc": "2.0", "id": 1, "error": {"code": -32000, "message": "x"}})
        assert classify_response(200, body, True).outcome is ForwardOutcome.MCP_ERROR

    def test_tool_error_inside_an_sse_event(self) -> None:
        body = b"data: not-json\n\n" + _sse({"id": 1, "result": {"isError": True}})
        assert classify_response(200, body, True).outcome is ForwardOutcome.TOOL_ERROR

    def test_http_error_without_a_jsonrpc_body(self) -> None:
        assert (
            classify_response(502, b"<html>", False).outcome is ForwardOutcome.UPSTREAM_HTTP_ERROR
        )

    def test_unparsable_success_stays_success(self) -> None:
        assert classify_response(200, b"\xff\xfe", False).outcome is ForwardOutcome.SUCCESS

    def test_deeply_nested_body_with_a_marker_is_unknown(self) -> None:
        body = b'{"error":' + b"[" * 200_000 + b"]" * 200_000 + b"}"
        assert classify_response(200, body, False).outcome is ForwardOutcome.UNKNOWN

    def test_body_without_a_marker_is_not_parsed(self) -> None:
        with patch(
            "auth_server.observability.mcp_tracing._jsonrpc_messages",
            side_effect=AssertionError("parsed"),
        ):
            assert classify_response(200, b'{"result": {"content": []}}', False).outcome is (
                ForwardOutcome.SUCCESS
            )

    def test_sse_with_many_events_is_capped(self) -> None:
        events = b"data: {}\n" * 100_000 + b'data: {"error": {"code": 1}}\n'
        assert classify_response(200, events, True).outcome is ForwardOutcome.UNKNOWN

    def test_oversized_body_with_a_marker_is_unknown_not_success(self) -> None:
        body = b'{"error": {"code": 1}}' + b" " * (1024 * 1024)
        assert classify_response(200, body, False).outcome is ForwardOutcome.UNKNOWN

    @pytest.mark.parametrize(
        "code",
        [
            "Bearer eyJhbGciOi.secret user=alice@corp.com",
            "ab",
            1.5,
            True,
            None,
            [1],
            {"a": 1},
            2**40,
            -(2**40),
        ],
    )
    def test_only_an_integer_code_is_copied_from_the_upstream(self, code: object) -> None:
        body = json.dumps({"error": {"code": code}}).encode()
        result = classify_response(200, body, False)
        assert (result.outcome, result.rpc_status_code) == (ForwardOutcome.MCP_ERROR, "other")

    @pytest.mark.parametrize("code", [-32602, 0, 2**31 - 1, -(2**31)])
    def test_integer_codes_are_kept(self, code: int) -> None:
        body = json.dumps({"error": {"code": code}}).encode()
        assert classify_response(200, body, False).rpc_status_code == str(code)


class TestAuthorizationOutcome:
    @pytest.mark.parametrize(
        ("status", "expected"),
        [(401, "unauthenticated"), (403, "denied"), (404, None), (500, None), (200, None)],
    )
    def test_mapping(self, status: int, expected: str | None) -> None:
        outcome = authorization_outcome_for_status(status)
        assert (str(outcome) if outcome else None) == expected


class TestNotRecording:
    def test_nothing_is_gathered_without_a_recording_span(self) -> None:
        context = McpSpanContext(span=MagicMock(is_recording=MagicMock(return_value=False)))
        context.describe(_tool_call(), server="s", route="direct")
        context.classify(200, b'{"error": {"code": 1}}', False)
        context.finish(500)
        assert context.attributes == {}
        assert context.forward is None
        context.span.set_attribute.assert_not_called()

    def test_a_failing_span_never_raises(self) -> None:
        span = MagicMock(is_recording=MagicMock(return_value=True))
        span.set_attribute.side_effect = RuntimeError("exporter broke")
        context = McpSpanContext(span=span)
        context.describe(_tool_call())
        context.finish(200)


@pytest.fixture
def spans() -> Iterator[InMemorySpanExporter]:
    """Point the FastAPI auto-instrumentation at an in-memory exporter.

    The app instruments itself on import with the global provider, so the
    fixture swaps that for its own provider and puts the default back after.
    """
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    FastAPIInstrumentor.uninstrument_app(server.app)
    FastAPIInstrumentor.instrument_app(server.app, tracer_provider=provider)
    # The middleware stack is built on the first request and cached; drop it so
    # the next request builds it with the instrumentation in place.
    server.app.middleware_stack = None
    # The gateway's own call spans come from the global provider in production; give
    # them this test's provider.
    tracer_patch = patch(
        "auth_server.observability.mcp_tracing.trace.get_tracer",
        return_value=provider.get_tracer("test"),
    )
    tracer_patch.start()
    try:
        yield exporter
    finally:
        tracer_patch.stop()
        FastAPIInstrumentor.uninstrument_app(server.app)
        FastAPIInstrumentor.instrument_app(server.app)
        server.app.middleware_stack = None
        exporter.clear()


def _server_span(
    exporter: InMemorySpanExporter,
    path_prefix: str,
):
    """The request's SERVER span (the ASGI send and receive child spans are skipped)."""
    matches = [
        s
        for s in exporter.get_finished_spans()
        if s.kind is SpanKind.SERVER and path_prefix in s.name + str(s.attributes)
    ]
    assert matches, [(s.name, s.kind) for s in exporter.get_finished_spans()]
    return matches[0]


def _upstream(
    body: bytes,
    status_code: int = 200,
    content_type: str = "application/json",
) -> MagicMock:
    upstream = MagicMock()
    upstream.status_code = status_code
    upstream.headers = {"content-type": content_type}

    async def _aiter(chunk_size: int = 64 * 1024):
        yield body

    upstream.aiter_bytes = _aiter
    return upstream


def _proxy_headers(
    virtual_backend: bool = False,
    trace_context: dict | None = None,
) -> dict:
    from auth_server.internal_request_token import mint_mcp_proxy_token

    token = mint_mcp_proxy_token(
        subject="test-user",
        scopes=["admin:all"],
        server_name=SERVER_NAME,
        upstream_url=UPSTREAM_URL,
        virtual_backend=virtual_backend,
        trace_context=trace_context,
    )
    return {
        "X-Internal-Token": token,
        "X-Registered-Server-Path": "/" + SERVER_NAME,
        "X-Registered-Route-Mode": "virtual" if virtual_backend else "direct",
    }


def _scope_repo(
    allow: bool = True,
):
    repo = AsyncMock()

    async def _get_server_scopes(scope_name: str):
        if allow and scope_name == "admin:all":
            return [{"server": "*", "methods": ["*"], "tools": ["*"]}]
        return []

    repo.get_server_scopes.side_effect = _get_server_scopes
    return patch("auth_server.server.get_scope_repository", return_value=repo)


def _post(
    body: dict,
    *,
    upstream: MagicMock | None = None,
    stream_error: Exception | None = None,
    allow: bool = True,
    virtual_backend: bool = False,
    trace_context: dict | None = None,
    extra_headers: dict | None = None,
    propagate: bool = False,
    sent: list | None = None,
):
    stream_cm = AsyncMock()
    if stream_error is not None:
        stream_cm.__aenter__ = AsyncMock(side_effect=stream_error)
    else:
        stream_cm.__aenter__ = AsyncMock(return_value=upstream)
    stream_cm.__aexit__ = AsyncMock(return_value=False)
    client = AsyncMock()
    client.stream = MagicMock(return_value=stream_cm)
    with (
        patch("registry.utils.url_guard.shared_guarded_async_client", return_value=client),
        patch.object(
            server.settings, "propagate_trace_context_to_backends", propagate, create=True
        ),
        _scope_repo(allow),
        patch.object(server, "_read_mcp_filter_enabled", return_value=False),
        patch.object(server, "_get_blocked_tools", new=AsyncMock(return_value=set())),
    ):
        response = TestClient(server.app, raise_server_exceptions=False).post(
            # A virtual route's path is exactly the registered server; a direct one may add /mcp.
            f"/mcp-proxy/{SERVER_NAME}" + ("" if virtual_backend else "/mcp"),
            json=body,
            headers={**_proxy_headers(virtual_backend, trace_context), **(extra_headers or {})},
        )
        if sent is not None and client.stream.call_args is not None:
            sent.append(dict(client.stream.call_args.kwargs["headers"]))
        return response


class TestMcpProxySpan:
    def test_successful_tool_call_is_described(self, spans: InMemorySpanExporter) -> None:
        reply = json.dumps({"jsonrpc": "2.0", "id": 7, "result": {"content": []}}).encode()

        response = _post(_tool_call(), upstream=_upstream(reply))

        assert response.status_code == 200
        attributes = _server_span(spans, "/mcp-proxy").attributes
        assert attributes["mcp.method.name"] == "tools/call"
        assert attributes["gen_ai.tool.name"] == "get_weather"
        assert attributes["gen_ai.operation.name"] == "execute_tool"
        assert attributes["jsonrpc.request.id"] == "7"
        assert attributes["mcpgw.server"] == SERVER_NAME
        assert attributes["mcpgw.route"] == "direct"
        assert attributes["mcpgw.authorization.outcome"] == "allowed"
        assert attributes["mcpgw.forward.outcome"] == "success"
        assert attributes["mcpgw.upstream.duration_ms"] >= 0
        assert "error.type" not in attributes

    def test_virtual_route_is_labelled(self, spans: InMemorySpanExporter) -> None:
        reply = json.dumps({"jsonrpc": "2.0", "id": 7, "result": {}}).encode()
        _post(_tool_call(), upstream=_upstream(reply), virtual_backend=True)
        assert _server_span(spans, "/mcp-proxy").attributes["mcpgw.route"] == "virtual"

    def test_arguments_and_results_never_reach_the_span(self, spans: InMemorySpanExporter) -> None:
        reply = json.dumps(
            {"jsonrpc": "2.0", "id": 7, "result": {"content": [{"text": "secret-answer"}]}}
        ).encode()
        _post(_tool_call(), upstream=_upstream(reply))
        recorded = json.dumps(
            {k: str(v) for s in spans.get_finished_spans() for k, v in (s.attributes or {}).items()}
        )
        assert "secret-city" not in recorded
        assert "secret-answer" not in recorded
        assert "test-user" not in recorded

    def test_http_200_with_a_jsonrpc_error_is_an_error(self, spans: InMemorySpanExporter) -> None:
        reply = json.dumps(
            {"jsonrpc": "2.0", "id": 7, "error": {"code": -32602, "message": "bad params"}}
        ).encode()

        response = _post(_tool_call(), upstream=_upstream(reply))

        assert response.status_code == 200
        span = _server_span(spans, "/mcp-proxy")
        assert span.attributes["mcpgw.forward.outcome"] == "mcp_error"
        assert span.attributes["rpc.status_code"] == "-32602"
        assert span.attributes["error.type"] == "-32602"
        assert span.status.status_code is StatusCode.ERROR

    def test_tool_reporting_is_error_is_an_error(self, spans: InMemorySpanExporter) -> None:
        reply = json.dumps(
            {"jsonrpc": "2.0", "id": 7, "result": {"isError": True, "content": []}}
        ).encode()
        _post(_tool_call(), upstream=_upstream(reply))
        span = _server_span(spans, "/mcp-proxy")
        assert span.attributes["mcpgw.forward.outcome"] == "tool_error"
        assert span.status.status_code is StatusCode.ERROR

    def test_sse_reply_is_classified(self, spans: InMemorySpanExporter) -> None:
        reply = _sse({"jsonrpc": "2.0", "id": 7, "error": {"code": -32000, "message": "x"}})
        _post(_tool_call(), upstream=_upstream(reply, content_type="text/event-stream"))
        assert _server_span(spans, "/mcp-proxy").attributes["mcpgw.forward.outcome"] == "mcp_error"

    def test_upstream_timeout(self, spans: InMemorySpanExporter) -> None:
        response = _post(_tool_call(), stream_error=httpx.ReadTimeout("slow"))
        assert response.status_code == 504
        span = _server_span(spans, "/mcp-proxy")
        assert span.attributes["mcpgw.forward.outcome"] == "timeout"
        assert span.attributes["error.type"] == "timeout"
        assert span.attributes["mcpgw.upstream.duration_ms"] >= 0

    def test_transport_failure(self, spans: InMemorySpanExporter) -> None:
        response = _post(_tool_call(), stream_error=httpx.ConnectError("refused"))
        assert response.status_code == 502
        assert (
            _server_span(spans, "/mcp-proxy").attributes["mcpgw.forward.outcome"]
            == "transport_error"
        )

    def test_denied_request_is_never_forwarded(self, spans: InMemorySpanExporter) -> None:
        response = _post(_tool_call(), upstream=_upstream(b"{}"), allow=False)
        assert response.status_code == 403
        span = _server_span(spans, "/mcp-proxy")
        assert span.attributes["mcpgw.authorization.outcome"] == "denied"
        assert span.attributes["mcpgw.forward.outcome"] == "not_forwarded"
        assert span.attributes["mcp.method.name"] == "tools/call"
        assert "mcpgw.upstream.duration_ms" not in span.attributes

    def test_gateway_answered_request_is_marked_local(self, spans: InMemorySpanExporter) -> None:
        body = {"jsonrpc": "2.0", "id": 1, "method": "notifications/message"}
        with patch.object(server, "_MCP_PROXY_UNSUPPORTED_METHODS", {"notifications/message"}):
            _post(body, upstream=_upstream(b"{}"))
        span = _server_span(spans, "/mcp-proxy")
        assert span.attributes["mcpgw.forward.outcome"] == "local"
        assert span.attributes["mcpgw.authorization.outcome"] == "allowed"

    def test_response_is_unchanged_by_tracing(self, spans: InMemorySpanExporter) -> None:
        reply = json.dumps({"jsonrpc": "2.0", "id": 7, "result": {"content": []}}).encode()
        response = _post(_tool_call(), upstream=_upstream(reply))
        assert response.content == reply


class TestValidateSpanWrapper:
    def test_validate_failure_is_recorded_without_changing_the_error(
        self, spans: InMemorySpanExporter
    ) -> None:
        from fastapi import HTTPException

        async def _deny(request):
            raise HTTPException(status_code=403, detail="Access denied")

        with patch.object(server, "_validate_request", _deny):
            response = TestClient(server.app, raise_server_exceptions=False).get("/validate")

        assert response.status_code == 403
        span = _server_span(spans, "/validate")
        assert span.attributes["mcpgw.authorization.outcome"] == "denied"
        assert span.attributes["error.type"] == "denied"

    def test_validate_401_is_unauthenticated(self, spans: InMemorySpanExporter) -> None:
        from fastapi import HTTPException

        async def _deny(request):
            raise HTTPException(status_code=401, detail="no")

        with patch.object(server, "_validate_request", _deny):
            TestClient(server.app, raise_server_exceptions=False).get("/validate")

        assert (
            _server_span(spans, "/validate").attributes["mcpgw.authorization.outcome"]
            == "unauthenticated"
        )

    def test_validate_success_is_allowed(self, spans: InMemorySpanExporter) -> None:
        from fastapi.responses import JSONResponse

        async def _allow(request):
            server._mcp_trace_of(request).describe(
                _tool_call(), server=SERVER_NAME, route="direct", request_id="rid-1"
            )
            return JSONResponse({"valid": True})

        with patch.object(server, "_validate_request", _allow):
            response = TestClient(server.app).get("/validate")

        assert response.status_code == 200
        attributes = _server_span(spans, "/validate").attributes
        assert attributes["mcpgw.authorization.outcome"] == "allowed"
        assert attributes["mcp.method.name"] == "tools/call"
        assert attributes["gen_ai.tool.name"] == "get_weather"
        assert attributes["mcpgw.request.id"] == "rid-1"


def _by_kind(
    exporter: InMemorySpanExporter,
    kind: SpanKind,
    path_prefix: str = "",
):
    return [
        s
        for s in exporter.get_finished_spans()
        if s.kind is kind and path_prefix in s.name + str(s.attributes)
    ]


class TestTraceClaim:
    def test_round_trip(self) -> None:
        context = parse_trace_claim({"t": "a" * 32, "s": "b" * 16, "f": "01"})
        assert context is not None
        assert (context.trace_id, context.span_id, bool(context.trace_flags.sampled)) == (
            int("a" * 32, 16),
            int("b" * 16, 16),
            True,
        )
        assert context.is_remote

    @pytest.mark.parametrize(
        "raw",
        [
            None,
            "x",
            [],
            {},
            {"t": "a" * 32, "s": "b" * 16},
            {"t": "A" * 32, "s": "b" * 16, "f": "01"},
            {"t": "a" * 31, "s": "b" * 16, "f": "01"},
            {"t": "a" * 32, "s": "b" * 15, "f": "01"},
            {"t": "a" * 32, "s": "b" * 16, "f": "1"},
            {"t": "0" * 32, "s": "b" * 16, "f": "01"},
            {"t": "a" * 32, "s": "0" * 16, "f": "01"},
            {"t": 1, "s": 2, "f": 3},
            {"t": "g" * 32, "s": "b" * 16, "f": "01"},
        ],
    )
    def test_invalid_claims_are_dropped(self, raw: object) -> None:
        assert parse_trace_claim(raw) is None

    def test_no_claim_without_a_recording_span(self) -> None:
        assert current_trace_claim() is None

    def test_claim_matches_the_current_span(self) -> None:
        provider = TracerProvider()
        with provider.get_tracer("t").start_as_current_span("s") as span:
            claim = current_trace_claim()
            context = span.get_span_context()
        assert claim == {
            "t": f"{context.trace_id:032x}",
            "s": f"{context.span_id:016x}",
            "f": f"{int(context.trace_flags):02x}",
        }

    def test_token_carries_the_claim_when_given(self) -> None:
        import jwt

        claim = {"t": "a" * 32, "s": "b" * 16, "f": "01"}
        token = _proxy_headers(trace_context=claim)["X-Internal-Token"]
        assert jwt.decode(token, options={"verify_signature": False})["trace"] == claim

    def test_token_omits_the_claim_when_not_given(self) -> None:
        import jwt

        token = _proxy_headers()["X-Internal-Token"]
        assert "trace" not in jwt.decode(token, options={"verify_signature": False})


class TestSpanLink:
    CLAIM = {"t": "a" * 32, "s": "b" * 16, "f": "01"}

    def test_proxy_span_links_to_the_validate_span(self, spans: InMemorySpanExporter) -> None:
        reply = json.dumps({"jsonrpc": "2.0", "id": 7, "result": {}}).encode()
        _post(_tool_call(), upstream=_upstream(reply), trace_context=self.CLAIM)
        links = _server_span(spans, "/mcp-proxy").links
        assert [
            (f"{link.context.trace_id:032x}", f"{link.context.span_id:016x}") for link in links
        ] == [("a" * 32, "b" * 16)]

    def test_no_link_without_a_claim(self, spans: InMemorySpanExporter) -> None:
        reply = json.dumps({"jsonrpc": "2.0", "id": 7, "result": {}}).encode()
        _post(_tool_call(), upstream=_upstream(reply))
        assert _server_span(spans, "/mcp-proxy").links == ()

    def test_malformed_claim_is_ignored_and_the_call_still_works(
        self, spans: InMemorySpanExporter
    ) -> None:
        reply = json.dumps({"jsonrpc": "2.0", "id": 7, "result": {}}).encode()
        response = _post(
            _tool_call(),
            upstream=_upstream(reply),
            trace_context={"t": "zz", "s": "b" * 16, "f": "01"},
        )
        assert response.status_code == 200
        assert _server_span(spans, "/mcp-proxy").links == ()


class TestUpstreamClientSpan:
    def test_upstream_call_has_its_own_client_span(self, spans: InMemorySpanExporter) -> None:
        reply = json.dumps({"jsonrpc": "2.0", "id": 7, "result": {}}).encode()
        _post(_tool_call(), upstream=_upstream(reply))

        (client_span,) = _by_kind(spans, SpanKind.CLIENT, "tools/call")
        server_span = _server_span(spans, "/mcp-proxy")
        assert client_span.name == "tools/call"
        assert client_span.parent.span_id == server_span.context.span_id
        assert client_span.attributes["gen_ai.tool.name"] == "get_weather"
        assert client_span.attributes["mcpgw.forward.outcome"] == "success"
        assert "mcpgw.request.id" not in client_span.attributes
        assert client_span.status.status_code is not StatusCode.ERROR

    def test_failed_call_marks_the_client_span(self, spans: InMemorySpanExporter) -> None:
        _post(_tool_call(), stream_error=httpx.ReadTimeout("slow"))
        (client_span,) = _by_kind(spans, SpanKind.CLIENT, "tools/call")
        assert client_span.attributes["mcpgw.forward.outcome"] == "timeout"
        assert client_span.status.status_code is StatusCode.ERROR

    def test_no_client_span_when_nothing_is_forwarded(self, spans: InMemorySpanExporter) -> None:
        _post(_tool_call(), upstream=_upstream(b"{}"), allow=False)
        assert _by_kind(spans, SpanKind.CLIENT, "tools/call") == []

    def test_method_without_a_tool_names_the_span_by_method(
        self, spans: InMemorySpanExporter
    ) -> None:
        reply = json.dumps({"jsonrpc": "2.0", "id": 1, "result": {"tools": []}}).encode()
        _post({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}, upstream=_upstream(reply))
        assert [s.name for s in _by_kind(spans, SpanKind.CLIENT, "tools/list")] == ["tools/list"]


class TestTraceparentToUpstream:
    CLIENT_TRACEPARENT = "00-" + "1" * 32 + "-" + "2" * 16 + "-01"

    def _reply(self) -> MagicMock:
        return _upstream(json.dumps({"jsonrpc": "2.0", "id": 7, "result": {}}).encode())

    def test_off_by_default_nothing_is_added(self, spans: InMemorySpanExporter) -> None:
        sent: list = []
        _post(_tool_call(), upstream=self._reply(), sent=sent)
        assert "traceparent" not in {k.lower() for k in sent[0]}

    def test_off_leaves_the_clients_own_header_alone(self, spans: InMemorySpanExporter) -> None:
        sent: list = []
        _post(
            _tool_call(),
            upstream=self._reply(),
            sent=sent,
            extra_headers={"traceparent": self.CLIENT_TRACEPARENT},
        )
        assert {k.lower(): v for k, v in sent[0].items()}["traceparent"] == self.CLIENT_TRACEPARENT

    def test_on_sends_the_gateway_call_span(self, spans: InMemorySpanExporter) -> None:
        sent: list = []
        _post(_tool_call(), upstream=self._reply(), sent=sent, propagate=True)
        (client_span,) = _by_kind(spans, SpanKind.CLIENT, "tools/call")
        context = client_span.context
        expected = (
            f"00-{context.trace_id:032x}-{context.span_id:016x}-{int(context.trace_flags):02x}"
        )
        assert {k.lower(): v for k, v in sent[0].items()}["traceparent"] == expected

    def test_on_replaces_the_clients_trace_context(self, spans: InMemorySpanExporter) -> None:
        sent: list = []
        _post(
            _tool_call(),
            upstream=self._reply(),
            sent=sent,
            propagate=True,
            extra_headers={"traceparent": self.CLIENT_TRACEPARENT, "tracestate": "vendor=client"},
        )
        headers = {k.lower(): v for k, v in sent[0].items()}
        assert headers["traceparent"] != self.CLIENT_TRACEPARENT
        assert "tracestate" not in headers

    def test_on_without_a_tracer_sends_the_clients_header_unchanged(self) -> None:
        sent: list = []
        _post(
            _tool_call(),
            upstream=self._reply(),
            sent=sent,
            propagate=True,
            extra_headers={"traceparent": self.CLIENT_TRACEPARENT},
        )
        assert {k.lower(): v for k, v in sent[0].items()}["traceparent"] == self.CLIENT_TRACEPARENT

    def test_gateway_tokens_still_never_reach_the_upstream(
        self, spans: InMemorySpanExporter
    ) -> None:
        sent: list = []
        _post(_tool_call(), upstream=self._reply(), sent=sent, propagate=True)
        assert "x-internal-token" not in {k.lower() for k in sent[0]}


class TestValidateReturnedRefusals:
    """/validate returns some refusals instead of raising them."""

    @pytest.mark.parametrize(
        ("status", "expected"),
        [(200, "allowed"), (401, "unauthenticated"), (403, "denied")],
    )
    def test_outcome_follows_the_returned_status(
        self, spans: InMemorySpanExporter, status: int, expected: str
    ) -> None:
        from fastapi.responses import JSONResponse

        async def _respond(request):
            return JSONResponse({"x": 1}, status_code=status)

        with patch.object(server, "_validate_request", _respond):
            response = TestClient(server.app, raise_server_exceptions=False).get("/validate")

        assert response.status_code == status
        assert (
            _server_span(spans, "/validate").attributes["mcpgw.authorization.outcome"] == expected
        )

    def test_other_returned_status_sets_no_outcome(self, spans: InMemorySpanExporter) -> None:
        from fastapi.responses import JSONResponse

        async def _respond(request):
            return JSONResponse({}, status_code=429)

        with patch.object(server, "_validate_request", _respond):
            TestClient(server.app, raise_server_exceptions=False).get("/validate")

        assert "mcpgw.authorization.outcome" not in _server_span(spans, "/validate").attributes


class TestForwardOutcomeAfterTheUpstreamReplied:
    def test_oversized_reply_is_not_reported_as_not_forwarded(
        self, spans: InMemorySpanExporter
    ) -> None:
        big = json.dumps({"jsonrpc": "2.0", "id": 7, "result": {"x": "y" * 5000}}).encode()
        with patch.object(server, "_read_mcp_proxy_max_body_bytes", return_value=1024):
            response = _post(_tool_call(), upstream=_upstream(big))
        assert response.status_code == 413
        span = _server_span(spans, "/mcp-proxy")
        assert span.attributes["mcpgw.forward.outcome"] == "transport_error"
        assert span.attributes["mcpgw.upstream.duration_ms"] >= 0


class TestRecorderNeverFailsARequest:
    def test_methods_swallow_their_own_errors(self) -> None:
        provider = TracerProvider()
        with provider.get_tracer("t").start_as_current_span("s"):
            context = McpSpanContext()
            with patch(
                "auth_server.observability.mcp_tracing.trace.get_tracer",
                side_effect=RuntimeError("tracer broke"),
            ):
                context.upstream_started()
            with patch(
                "auth_server.observability.mcp_tracing.classify_response",
                side_effect=RuntimeError("classify broke"),
            ):
                context.classify(200, b"{}", False)
            with patch(
                "auth_server.observability.mcp_tracing.request_attributes",
                side_effect=RuntimeError("describe broke"),
            ):
                context.describe(_tool_call())
            assert context.traceparent() is None
            context.upstream_finished()
            context.finish(200)

    def test_upstream_span_is_ended_even_when_writing_fails(self) -> None:
        provider = TracerProvider()
        exporter = InMemorySpanExporter()
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        with patch(
            "auth_server.observability.mcp_tracing.trace.get_tracer",
            return_value=provider.get_tracer("t"),
        ):
            with provider.get_tracer("t").start_as_current_span("server"):
                context = McpSpanContext()
                context.describe(_tool_call())
                context.upstream_started()
                with patch.object(McpSpanContext, "_write", side_effect=RuntimeError("boom")):
                    context.finish(200)
        assert [s.name for s in exporter.get_finished_spans() if s.kind is SpanKind.CLIENT] == [
            "tools/call"
        ]

    def test_cancelled_request_still_finishes_the_span(self) -> None:
        import asyncio

        from starlette.requests import Request

        finished: list = []

        async def _cancelled(server_name, request, mcp_trace):
            mcp_trace.upstream_started()
            raise asyncio.CancelledError

        request = Request({"type": "http", "method": "POST", "path": "/", "headers": []})
        with (
            patch.object(server, "_mcp_proxy_hop", _cancelled),
            # The server module may hold a different copy of the class than this test imports.
            patch.object(
                server.McpSpanContext,
                "finish",
                lambda self, status=None: finished.append(status),
            ),
            pytest.raises(asyncio.CancelledError),
        ):
            asyncio.run(server.mcp_proxy("x", request))
        assert finished == [None]

    @pytest.mark.parametrize("size", [10, 200 * 1024])
    def test_reply_not_classified_when_tracing_is_off(self, size: int) -> None:
        import asyncio

        from starlette.requests import Request
        from starlette.responses import Response

        async def _forwarded(server_name, request, mcp_trace):
            mcp_trace.upstream_started()
            mcp_trace.upstream_finished()
            return Response(content=b"x" * size, media_type="application/json")

        request = Request({"type": "http", "method": "POST", "path": "/", "headers": []})
        with (
            patch.object(server, "_mcp_proxy_hop", _forwarded),
            patch.object(server.McpSpanContext, "classify") as classify,
            patch.object(server.asyncio, "to_thread") as to_thread,
        ):
            response = asyncio.run(server.mcp_proxy("x", request))
        assert (response.status_code, classify.called, to_thread.called) == (200, False, False)


class TestHttpxInstrumentationIsSuppressed:
    """The httpx auto-instrumentation would overwrite the traceparent the gateway sends."""

    CLIENT_TRACEPARENT = "00-" + "1" * 32 + "-" + "2" * 16 + "-01"

    @staticmethod
    def _send(
        suppress: bool,
        sampled: bool = True,
    ) -> str | None:
        """Send one request through an instrumented httpx client; return the traceparent it carried."""
        import asyncio

        sent: list[str | None] = []

        class _Transport(httpx.AsyncHTTPTransport):
            async def handle_async_request(self, request):
                try:
                    return await super().handle_async_request(request)
                finally:
                    sent.append(request.headers.get("traceparent"))

        async def _go() -> None:
            client = httpx.AsyncClient(transport=_Transport())
            try:
                async with client.stream(
                    "POST",
                    "http://127.0.0.1:9/mcp",
                    headers={
                        "traceparent": TestHttpxInstrumentationIsSuppressed.CLIENT_TRACEPARENT
                    },
                    content=b"{}",
                ):
                    pass
            except httpx.HTTPError:
                pass

        provider = TracerProvider(sampler=ALWAYS_ON if sampled else ALWAYS_OFF)
        instrumentor = HTTPXClientInstrumentor()
        instrumentor.instrument(tracer_provider=provider)
        try:
            with (
                patch(
                    "auth_server.observability.mcp_tracing.trace.get_tracer",
                    return_value=provider.get_tracer("t"),
                ),
                provider.get_tracer("t").start_as_current_span("server"),
            ):
                context = McpSpanContext()
                if suppress:
                    context.upstream_started()
                asyncio.run(_go())
                if suppress:
                    context.upstream_finished()
        finally:
            instrumentor.uninstrument()
        return sent[0]

    def test_instrumentation_overwrites_the_header_without_suppression(self) -> None:
        assert self._send(suppress=False) != self.CLIENT_TRACEPARENT

    def test_suppressed_during_the_upstream_call(self) -> None:
        assert self._send(suppress=True) == self.CLIENT_TRACEPARENT

    def test_unsampled_request_also_overwritten_without_suppression(self) -> None:
        # Pins why suppression cannot be gated on the span recording.
        assert self._send(suppress=False, sampled=False) != self.CLIENT_TRACEPARENT

    def test_suppressed_for_an_unsampled_request(self) -> None:
        assert self._send(suppress=True, sampled=False) == self.CLIENT_TRACEPARENT

    def test_suppressed_with_no_tracer_provider(self) -> None:
        from opentelemetry.instrumentation.utils import is_http_instrumentation_enabled

        context = McpSpanContext(span=trace.INVALID_SPAN)
        context.upstream_started()
        assert not is_http_instrumentation_enabled()
        context.finish(200)
        assert is_http_instrumentation_enabled()

    def test_instrumentation_is_back_after_the_call(self) -> None:
        from opentelemetry.instrumentation.utils import is_http_instrumentation_enabled

        provider = TracerProvider()
        with patch(
            "auth_server.observability.mcp_tracing.trace.get_tracer",
            return_value=provider.get_tracer("t"),
        ):
            with provider.get_tracer("t").start_as_current_span("outer"):
                context = McpSpanContext()
                context.upstream_started()
                assert not is_http_instrumentation_enabled()
                context.upstream_finished()
                assert is_http_instrumentation_enabled()


class TestProtocolVersionAttribute:
    @pytest.mark.parametrize("value", ["2025-06-18", "2026-07-28"])
    def test_dated_versions_are_kept(self, value: str) -> None:
        provider = TracerProvider()
        with provider.get_tracer("t").start_as_current_span("s"):
            context = McpSpanContext()
            context.describe(protocol_version=value)
        assert context.attributes["mcp.protocol.version"] == value

    @pytest.mark.parametrize("value", ["draft", "2025-06-18; DROP", "x" * 200, "", "20250618"])
    def test_anything_else_is_dropped(self, value: str) -> None:
        provider = TracerProvider()
        with provider.get_tracer("t").start_as_current_span("s"):
            context = McpSpanContext()
            context.describe(protocol_version=value)
        assert "mcp.protocol.version" not in context.attributes


class TestDeniedValidateStillDescribesTheRequest:
    """A refusal by /validate records what the caller asked for, not only that it was refused."""

    def test_scope_denial_carries_method_tool_and_server(
        self,
        spans: InMemorySpanExporter,
        auth_env_vars,
        valid_session_cookie,
    ) -> None:
        from tests.auth_server.unit.test_mcp_origin_and_denied import (
            CALL_BODY,
            DIRECT_URL,
            GATEWAY_ORIGIN,
            _cookie_validate,
        )

        # A repository that grants this user nothing: the refusal comes from the
        # "no scopes" check, which runs before the per-tool scope check.
        empty_repo = AsyncMock()
        empty_repo.get_server_scopes.return_value = []
        empty_repo.get_server_scopes_bulk.return_value = {}
        empty_repo.get_group_mappings.return_value = []
        response = _cookie_validate(
            auth_env_vars,
            valid_session_cookie,
            empty_repo,
            DIRECT_URL,
            "POST",
            GATEWAY_ORIGIN,
            CALL_BODY,
        )

        assert response.status_code == 403
        (span,) = [s for s in spans.get_finished_spans() if s.name == "GET /validate"]
        attributes = span.attributes
        assert attributes["mcpgw.authorization.outcome"] == "denied"
        assert attributes["mcp.method.name"] == "tools/call"
        assert attributes["gen_ai.tool.name"] == "delete_everything"
        assert attributes["mcpgw.server"] == "test-server"
        assert attributes["mcpgw.request.id"]
        assert "mcpgw.forward.outcome" not in attributes


class TestSpanName:
    def test_proxy_span_is_named_after_the_registered_server(
        self, spans: InMemorySpanExporter
    ) -> None:
        reply = json.dumps({"jsonrpc": "2.0", "id": 7, "result": {}}).encode()
        _post(_tool_call(), upstream=_upstream(reply))
        span = _server_span(spans, "/mcp-proxy")
        assert span.name == f"POST /mcp-proxy/{SERVER_NAME}"
        assert span.attributes["http.route"] == "/mcp-proxy/{server_name:path}"

    def test_name_survives_a_refusal(self, spans: InMemorySpanExporter) -> None:
        _post(_tool_call(), upstream=_upstream(b"{}"), allow=False)
        assert _server_span(spans, "/mcp-proxy").name == f"POST /mcp-proxy/{SERVER_NAME}"

    def test_name_survives_an_upstream_failure(self, spans: InMemorySpanExporter) -> None:
        _post(_tool_call(), stream_error=httpx.ReadTimeout("slow"))
        assert _server_span(spans, "/mcp-proxy").name == f"POST /mcp-proxy/{SERVER_NAME}"

    def test_name_comes_from_the_signed_claim_not_the_url(
        self, spans: InMemorySpanExporter
    ) -> None:
        """A path that does not match the token's server is refused before any naming."""
        from auth_server.internal_request_token import mint_mcp_proxy_token

        token = mint_mcp_proxy_token(
            subject="u",
            scopes=["admin:all"],
            server_name=SERVER_NAME,
            upstream_url=UPSTREAM_URL,
        )
        response = TestClient(server.app, raise_server_exceptions=False).post(
            "/mcp-proxy/attacker-chosen-name",
            json=_tool_call(),
            headers={
                "X-Internal-Token": token,
                "X-Registered-Server-Path": "/attacker-chosen-name",
                "X-Registered-Route-Mode": "direct",
            },
        )
        assert response.status_code == 401
        assert all("attacker-chosen-name" not in s.name for s in spans.get_finished_spans())

    def test_hostile_server_name_is_cleaned(self) -> None:
        provider = TracerProvider()
        with provider.get_tracer("t").start_as_current_span("POST /x") as span:
            context = McpSpanContext()
            context.rename_span("POST", "/mcp-proxy", "a\u202eb\n" + "z" * 300)
            assert "\u202e" not in span.name and "\n" not in span.name
            assert len(span.name) < 200


class TestFinishRestoresInstrumentation:
    def test_finish_restores_httpx_instrumentation_if_the_caller_did_not(self) -> None:
        from opentelemetry.instrumentation.utils import is_http_instrumentation_enabled

        provider = TracerProvider()
        with patch(
            "auth_server.observability.mcp_tracing.trace.get_tracer",
            return_value=provider.get_tracer("t"),
        ):
            with provider.get_tracer("t").start_as_current_span("outer"):
                context = McpSpanContext()
                context.upstream_started()
                assert not is_http_instrumentation_enabled()
                context.finish(200)
                assert is_http_instrumentation_enabled()


class TestUpstreamClientSpanHttpAttributes:
    """The CLIENT span carries the backend host and status the httpx span used to."""

    def test_client_span_has_backend_host_and_status(self, spans: InMemorySpanExporter) -> None:
        reply = json.dumps({"jsonrpc": "2.0", "id": 7, "result": {}}).encode()
        _post(_tool_call(), upstream=_upstream(reply, status_code=200))

        (client_span,) = _by_kind(spans, SpanKind.CLIENT, "tools/call")
        assert client_span.attributes["server.address"] == "mcp.example.com"
        assert client_span.attributes["http.response.status_code"] == 200

    def test_client_span_has_upstream_error_status(self, spans: InMemorySpanExporter) -> None:
        _post(_tool_call(), upstream=_upstream(b"busy", status_code=503))

        (client_span,) = _by_kind(spans, SpanKind.CLIENT, "tools/call")
        assert client_span.attributes["http.response.status_code"] == 503

    def test_no_status_when_the_upstream_never_answered(self, spans: InMemorySpanExporter) -> None:
        _post(_tool_call(), stream_error=httpx.ConnectError("refused"))

        (client_span,) = _by_kind(spans, SpanKind.CLIENT, "tools/call")
        assert "http.response.status_code" not in client_span.attributes
        assert client_span.attributes["server.address"] == "mcp.example.com"

    @pytest.mark.parametrize(
        ("url", "expected"),
        [
            ("https://user:secret@mcp.example.com:8443/mcp?key=abc", "mcp.example.com"),
            ("http://10.0.0.5:8000/", "10.0.0.5"),
            ("", None),
            (None, None),
            ("not a url", None),
        ],
    )
    def test_only_the_host_is_kept(self, url: str | None, expected: str | None) -> None:
        from auth_server.observability.mcp_tracing import _url_host

        assert _url_host(url) == expected


class TestUpstreamDurationMetric:
    """mcpgw_registry_mcp_upstream_duration replaces httpx's http.client.duration for the hop."""

    def _recorded(
        self,
        **post_kwargs,
    ) -> list[tuple[float, str]]:
        recorder = MagicMock()
        with patch.object(server, "record_mcp_upstream_duration", recorder):
            _post(_tool_call(), **post_kwargs)
        return [(call.args[0], call.args[1]) for call in recorder.call_args_list]

    @pytest.mark.parametrize(
        ("status_code", "outcome"),
        [(200, "ok"), (202, "ok"), (404, "upstream_4xx"), (503, "upstream_5xx")],
    )
    def test_outcome_follows_the_upstream_status(
        self,
        spans: InMemorySpanExporter,
        status_code: int,
        outcome: str,
    ) -> None:
        reply = json.dumps({"jsonrpc": "2.0", "id": 7, "result": {}}).encode()
        recorded = self._recorded(upstream=_upstream(reply, status_code=status_code))

        assert len(recorded) == 1
        duration_ms, label = recorded[0]
        assert label == outcome
        assert duration_ms >= 0

    def test_a_tool_error_inside_a_200_is_still_ok(self, spans: InMemorySpanExporter) -> None:
        # The label reads the transport and HTTP status only, so it does not change
        # with tracing; the tool error is on the span (mcpgw.forward.outcome).
        reply = json.dumps({"jsonrpc": "2.0", "id": 7, "result": {"isError": True}}).encode()
        assert [label for _, label in self._recorded(upstream=_upstream(reply))] == ["ok"]

    @pytest.mark.parametrize(
        ("error", "outcome"),
        [
            (httpx.ReadTimeout("slow"), "timeout"),
            (httpx.ConnectError("refused"), "upstream_error"),
        ],
    )
    def test_transport_failures(
        self,
        spans: InMemorySpanExporter,
        error: Exception,
        outcome: str,
    ) -> None:
        assert [label for _, label in self._recorded(stream_error=error)] == [outcome]

    def test_blocked_target(self, spans: InMemorySpanExporter) -> None:
        from registry.exceptions import UrlValidationError

        with patch(
            "registry.utils.url_guard.proxy_profile_for_mcp_hop",
            side_effect=UrlValidationError(UPSTREAM_URL, "blocked for the test"),
        ):
            recorded = self._recorded(upstream=_upstream(b"{}"))
        assert [label for _, label in recorded] == ["egress_blocked"]

    def test_nothing_recorded_when_nothing_is_forwarded(self, spans: InMemorySpanExporter) -> None:
        assert self._recorded(upstream=_upstream(b"{}"), allow=False) == []

    def test_recorded_with_tracing_off(self) -> None:
        # No spans fixture: the global provider is not recording, as in a deployment
        # without OTEL_EXPORTER_OTLP_ENDPOINT. The metric must still count the call.
        reply = json.dumps({"jsonrpc": "2.0", "id": 7, "result": {}}).encode()
        assert [label for _, label in self._recorded(upstream=_upstream(reply))] == ["ok"]

    def test_recorder_failure_never_fails_the_request(self, spans: InMemorySpanExporter) -> None:
        from auth_server.observability import meters

        reply = json.dumps({"jsonrpc": "2.0", "id": 7, "result": {}}).encode()
        with patch.object(
            meters.mcp_upstream_duration_ms, "record", side_effect=RuntimeError("exporter broke")
        ):
            response = _post(_tool_call(), upstream=_upstream(reply))
        assert response.status_code == 200
