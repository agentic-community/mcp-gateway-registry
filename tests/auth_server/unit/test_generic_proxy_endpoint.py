"""End-to-end tests for the generic_proxy endpoint.

Drives the /proxy/{entity_type}/{entity_path} route via TestClient with the
token dependency overridden (verified separately in test_generic_proxy_token)
and httpx mocked, to lock in the runtime behavior:

- feature latch: fail-closed 503 when the process latch is off (flag disabled or
  egress self-check failed) even with a valid token;
- redirect NOT auto-followed: a 302 upstream is returned verbatim with Location
  forwarded and produces no second outbound (follow_redirects=False);
- Set-Cookie from the backend is dropped; gateway security headers are set;
- the pinned upstream is used (inbound X-Upstream-Url ignored).
"""

import os
from contextlib import asynccontextmanager
from unittest.mock import patch

import pytest

os.environ.setdefault("SECRET_KEY", "test-secret-key-that-is-definitely-long-enough-32b")

from fastapi import Request  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

import auth_server.server as server_module  # noqa: E402
from auth_server.internal_request_token import verify_generic_proxy_token  # noqa: E402
from auth_server.server import app  # noqa: E402

pytestmark = pytest.mark.unit


def _override_claims(upstream="https://backend.example/", server="skills/proxy-demo"):
    """Return a dependency override that stashes generic_proxy_claims + passes."""

    async def _dep(request: Request):
        request.state.generic_proxy_claims = {
            "upstream_url": upstream,
            "server": server,
            "entity_type": "skill",
            "scopes": ["s/read"],
            "sub": "alice",
        }

    return _dep


class _FakeStreamResponse:
    def __init__(self, status_code, headers, body=b""):
        self.status_code = status_code
        self.headers = headers
        self._body = body

    async def aiter_bytes(self, chunk_size=65536):
        yield self._body


class _FakeGuardedClient:
    """Stand-in for the object guarded_async_client() returns. Works both as an
    ``async with`` context (buffered path) and used directly + aclose()'d
    (streaming path)."""

    def __init__(self, captured, response: _FakeStreamResponse):
        self._captured = captured
        self._response = response

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    async def aclose(self):
        return None

    def stream(self, method, url, **kw):
        self._captured["method"] = method
        self._captured["url"] = url
        self._captured["request_kwargs"] = kw

        @asynccontextmanager
        async def _cm():
            yield self._response

        return _cm()


def _fake_guarded_async_client(captured, response: _FakeStreamResponse):
    """Build a guarded_async_client replacement that records how it was called.

    The hop now uses url_guard.guarded_async_client (the pinned SSRF-safe client),
    NOT a bare httpx.AsyncClient. Patching this asserts the guarded path is wired
    in AND captures profile/verify/follow_redirects so a regression to a raw
    client (or a dropped profile) fails the test."""

    def _factory(*a, **kw):
        captured["client_kwargs"] = kw
        return _FakeGuardedClient(captured, response)

    return _factory


@pytest.fixture(autouse=True)
def _clear_overrides():
    yield
    app.dependency_overrides.clear()


class TestFeatureLatchFailClosed:
    def test_503_when_feature_latch_off(self):
        app.dependency_overrides[verify_generic_proxy_token] = _override_claims()
        with patch.object(server_module, "_generic_proxy_feature_active", False):
            client = TestClient(app)
            resp = client.get("/proxy/skill/skills/proxy-demo")
        assert resp.status_code == 503

    def test_503_when_latch_none_prestartup(self):
        app.dependency_overrides[verify_generic_proxy_token] = _override_claims()
        with patch.object(server_module, "_generic_proxy_feature_active", None):
            client = TestClient(app)
            resp = client.get("/proxy/skill/skills/proxy-demo")
        assert resp.status_code == 503


class TestHappyPathAndRedirect:
    def test_forwards_to_pinned_upstream_and_sets_security_headers(self):
        app.dependency_overrides[verify_generic_proxy_token] = _override_claims(
            upstream="https://backend.example/"
        )
        captured = {}
        resp_obj = _FakeStreamResponse(
            200,
            {
                "Content-Type": "application/json",
                "Content-Length": "999",
                "Content-Encoding": "gzip",
                "Content-Range": "bytes 0-998/999",
                "Set-Cookie": "evil=1",
            },
            b'{"ok":true}',
        )
        with (
            patch.object(server_module, "_generic_proxy_feature_active", True),
            patch(
                "auth_server.server.guarded_async_client",
                _fake_guarded_async_client(captured, resp_obj),
            ),
        ):
            client = TestClient(app)
            resp = client.get(
                "/proxy/skill/skills/proxy-demo",
                headers={
                    "X-Upstream-Url": "https://attacker.example/",
                    "X-Arbitrary-Caller": "must-not-forward",
                    "Accept-Language": "en-US",
                },
            )
        assert resp.status_code == 200
        # pinned upstream used, forgeable inbound header ignored
        assert captured["url"] == "https://backend.example/"
        # the SSRF-safe guarded client was used with the proxy egress profile
        assert captured["client_kwargs"]["profile"] is server_module.PROXY_PROFILE
        # backend Set-Cookie dropped; gateway security headers set
        assert "set-cookie" not in {k.lower() for k in resp.headers}
        assert resp.headers["X-Content-Type-Options"] == "nosniff"
        assert resp.headers["X-Frame-Options"] == "DENY"
        assert resp.headers["Content-Length"] == str(len(b'{"ok":true}'))
        assert "Content-Encoding" not in resp.headers
        assert "Content-Range" not in resp.headers
        forwarded = {
            key.lower(): value for key, value in captured["request_kwargs"]["headers"].items()
        }
        assert "x-arbitrary-caller" not in forwarded
        assert forwarded["accept-language"] == "en-US"

    def test_redirect_not_followed_location_forwarded(self):
        app.dependency_overrides[verify_generic_proxy_token] = _override_claims()
        captured = {}
        resp_obj = _FakeStreamResponse(
            302, {"Location": "http://169.254.169.254/latest/meta-data/"}, b""
        )
        with (
            patch.object(server_module, "_generic_proxy_feature_active", True),
            patch(
                "auth_server.server.guarded_async_client",
                _fake_guarded_async_client(captured, resp_obj),
            ),
        ):
            client = TestClient(app, follow_redirects=False)
            resp = client.get("/proxy/skill/skills/proxy-demo")
        # 302 returned verbatim; the guarded client was created with follow_redirects=False
        assert resp.status_code == 302
        assert resp.headers["Location"] == "http://169.254.169.254/latest/meta-data/"
        assert captured["client_kwargs"].get("follow_redirects") is False
        assert captured["client_kwargs"]["profile"] is server_module.PROXY_PROFILE

    def test_egress_block_at_fetch_returns_502_not_500(self):
        """When the guarded transport blocks the outbound (rebind/denied IP at
        connect time) it raises UrlValidationError. The hop must catch it and
        return a deliberate 502, not let it escape as an opaque 500."""
        from common.exceptions import UrlValidationError

        app.dependency_overrides[verify_generic_proxy_token] = _override_claims()

        class _BlockingClient:
            def __init__(self, *a, **kw):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                return False

            def stream(self, *a, **kw):
                raise UrlValidationError("https://backend.example/", "resolves to blocked IP")

        with (
            patch.object(server_module, "_generic_proxy_feature_active", True),
            patch(
                "auth_server.server.guarded_async_client",
                lambda *a, **kw: _BlockingClient(),
            ),
        ):
            client = TestClient(app)
            resp = client.get("/proxy/skill/skills/proxy-demo")
        assert resp.status_code == 502
        # The raw target/reason must NOT leak into the client response body.
        assert "blocked IP" not in resp.text
        assert "backend.example" not in resp.text

    def test_subpath_appended_to_pinned_base(self):
        app.dependency_overrides[verify_generic_proxy_token] = _override_claims(
            upstream="https://backend.example/api", server="skills/proxy-demo"
        )
        captured = {}
        resp_obj = _FakeStreamResponse(200, {"Content-Type": "application/json"}, b"{}")
        with (
            patch.object(server_module, "_generic_proxy_feature_active", True),
            patch(
                "auth_server.server.guarded_async_client",
                _fake_guarded_async_client(captured, resp_obj),
            ),
        ):
            client = TestClient(app)
            resp = client.get("/proxy/skill/skills/proxy-demo/reports/2024")
        assert resp.status_code == 200
        assert captured["url"] == "https://backend.example/api/reports/2024"

    def test_query_and_subpath_are_built_once_without_httpx_params(self):
        app.dependency_overrides[verify_generic_proxy_token] = _override_claims(
            upstream="https://backend.example/api?fixed=registered&token=a%2Fb",
            server="skills/proxy-demo",
        )
        captured = {}
        resp_obj = _FakeStreamResponse(200, {"Content-Type": "application/json"}, b"{}")
        with (
            patch.object(server_module, "_generic_proxy_feature_active", True),
            patch(
                "auth_server.server.guarded_async_client",
                _fake_guarded_async_client(captured, resp_obj),
            ),
        ):
            client = TestClient(app)
            resp = client.get(
                "/proxy/skill/skills/proxy-demo/reports/2024"
                "?fixed=caller&tag=one&tag=two&other=allowed"
            )

        assert resp.status_code == 200
        assert captured["url"] == (
            "https://backend.example/api/reports/2024"
            "?fixed=registered&token=a%2Fb&tag=one&tag=two&other=allowed"
        )
        assert "params" not in captured["request_kwargs"]


def _override_claims_upstream_auth(upstream="https://backend.example/", server="skills/proxy-demo"):
    """Dependency override whose claims mark the entity as having upstream auth."""

    async def _dep(request: Request):
        request.state.generic_proxy_claims = {
            "upstream_url": upstream,
            "server": server,
            "entity_type": "skill",
            "scopes": ["s/read"],
            "sub": "alice",
            "has_upstream_auth": True,
        }

    return _dep


class TestUpstreamAuthVend:
    def test_vend_none_fails_closed_502_without_reaching_upstream(self):
        """has_upstream_auth=True + vend returns None -> 502 'Upstream auth
        unavailable', and the upstream is never contacted (fail closed)."""
        app.dependency_overrides[verify_generic_proxy_token] = _override_claims_upstream_auth()

        async def _vend_none(*a, **kw):
            return None

        def _must_not_call(*a, **kw):
            raise AssertionError("upstream client must not be created when vend fails")

        with (
            patch.object(server_module, "_generic_proxy_feature_active", True),
            patch.object(server_module, "_vend_generic_upstream_headers", _vend_none),
            patch("auth_server.server.guarded_async_client", _must_not_call),
        ):
            client = TestClient(app)
            resp = client.get("/proxy/skill/skills/proxy-demo")
        assert resp.status_code == 502
        assert resp.json()["detail"] == "Upstream auth unavailable"

    def test_vend_success_merges_headers_and_forwards(self):
        """has_upstream_auth=True + vend returns (defaults, overridable) -> the
        vended operator header is merged onto egress and the request succeeds."""
        app.dependency_overrides[verify_generic_proxy_token] = _override_claims_upstream_auth()
        captured = {}
        resp_obj = _FakeStreamResponse(200, {"Content-Type": "application/json"}, b"{}")

        async def _vend_ok(*a, **kw):
            return ({"X-Api-Key": "secret"}, ["x-caller"])

        with (
            patch.object(server_module, "_generic_proxy_feature_active", True),
            patch.object(server_module, "_vend_generic_upstream_headers", _vend_ok),
            patch(
                "auth_server.server.guarded_async_client",
                _fake_guarded_async_client(captured, resp_obj),
            ),
        ):
            client = TestClient(app)
            resp = client.get("/proxy/skill/skills/proxy-demo")
        assert resp.status_code == 200
        forwarded = {
            key.lower(): value for key, value in captured["request_kwargs"]["headers"].items()
        }
        assert forwarded["x-api-key"] == "secret"


class TestEncodedSubpathRefused:
    """A double-encoded dot segment, or a "?" or "#" in the sub-path, never
    reaches the upstream and never triggers a credential vend. The token
    dependency is overridden, so these exercise the handler's own checks.

    Behind nginx, uvicorn hands the handler the client path decoded once, so a
    client's "%252e%252e" arrives as "%2e%2e". TestClient decodes twice (httpx
    decodes URL.path, then Starlette unquotes it), so each request below carries
    one more layer, and the test records the entity_path the handler received to
    prove it is the once-decoded form.
    """

    @pytest.mark.parametrize("method", ["GET", "POST", "DELETE"])
    @pytest.mark.parametrize(
        ("request_subpath", "handler_subpath"),
        [
            ("%25252e%25252e/admin", "%2e%2e/admin"),
            ("%25252E%25252e/admin", "%2E%2e/admin"),
            ("..%25252fadmin", "..%2fadmin"),
            ("%25255c..%25255cadmin", "%5c..%5cadmin"),
            ("x%253Ftenant=other", "x?tenant=other"),
            ("x%2523", "x#"),
        ],
    )
    def test_unsafe_subpath_never_reaches_upstream(self, method, request_subpath, handler_subpath):
        app.dependency_overrides[verify_generic_proxy_token] = _override_claims_upstream_auth(
            upstream="https://backend.example/v1?tenant=acme", server="skills/proxy-demo"
        )
        vend_calls = []
        seen_paths = []
        real_build = server_module._build_generic_outbound_url

        async def _vend_must_not_run(*a, **kw):
            vend_calls.append(a)
            return ({"X-Api-Key": "secret"}, [])

        def _must_not_call(*a, **kw):
            raise AssertionError("upstream client must not be created for an unsafe sub-path")

        def _recording_build(upstream_url, entity_path, *rest):
            seen_paths.append(entity_path)
            return real_build(upstream_url, entity_path, *rest)

        with (
            patch.object(server_module, "_generic_proxy_feature_active", True),
            patch.object(server_module, "_vend_generic_upstream_headers", _vend_must_not_run),
            patch.object(server_module, "_build_generic_outbound_url", _recording_build),
            patch("auth_server.server.guarded_async_client", _must_not_call),
        ):
            client = TestClient(app)
            resp = client.request(method, f"/proxy/skill/skills/proxy-demo/{request_subpath}")
        assert seen_paths == [f"skills/proxy-demo/{handler_subpath}"]
        assert resp.status_code == 400
        assert vend_calls == []


class TestRequestBodyReadError:
    def test_body_read_failure_returns_400(self):
        """request.body() raising -> 400 'Invalid request body'."""
        app.dependency_overrides[verify_generic_proxy_token] = _override_claims()

        async def _raise_body(self):
            raise RuntimeError("body stream broke")

        with (
            patch.object(server_module, "_generic_proxy_feature_active", True),
            patch.object(Request, "body", _raise_body),
        ):
            client = TestClient(app)
            resp = client.post("/proxy/skill/skills/proxy-demo", content=b"payload")
        assert resp.status_code == 400
        assert resp.json()["detail"] == "Invalid request body"
