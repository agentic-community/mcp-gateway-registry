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
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor  # noqa: E402
from opentelemetry.sdk.trace import TracerProvider  # noqa: E402
from opentelemetry.sdk.trace.export import SimpleSpanProcessor  # noqa: E402
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (  # noqa: E402
    InMemorySpanExporter,
)
from opentelemetry.trace import SpanKind, StatusCode  # noqa: E402

import auth_server.server as server  # noqa: E402
from auth_server.observability.mcp_tracing import (  # noqa: E402
    ForwardOutcome,
    McpSpanContext,
    authorization_outcome_for_status,
    classify_response,
    clean_attribute,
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

    def test_deeply_nested_body_does_not_raise(self) -> None:
        assert classify_response(200, b"[" * 200_000 + b"]" * 200_000, False).outcome is (
            ForwardOutcome.SUCCESS
        )

    def test_oversized_body_is_not_parsed(self) -> None:
        body = b'{"error": {"code": 1}}' + b" " * (1024 * 1024)
        assert classify_response(200, body, False).outcome is ForwardOutcome.SUCCESS

    def test_error_code_is_cleaned(self) -> None:
        body = json.dumps({"error": {"code": "a\nb"}}).encode()
        assert classify_response(200, body, False).rpc_status_code == "ab"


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
    try:
        yield exporter
    finally:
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
) -> dict:
    from auth_server.internal_request_token import mint_mcp_proxy_token

    token = mint_mcp_proxy_token(
        subject="test-user",
        scopes=["admin:all"],
        server_name=SERVER_NAME,
        upstream_url=UPSTREAM_URL,
        virtual_backend=virtual_backend,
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
        _scope_repo(allow),
        patch.object(server, "_read_mcp_filter_enabled", return_value=False),
        patch.object(server, "_get_blocked_tools", new=AsyncMock(return_value=set())),
    ):
        return TestClient(server.app, raise_server_exceptions=False).post(
            # A virtual route's path is exactly the registered server; a direct one may add /mcp.
            f"/mcp-proxy/{SERVER_NAME}" + ("" if virtual_backend else "/mcp"),
            json=body,
            headers=_proxy_headers(virtual_backend),
        )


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
