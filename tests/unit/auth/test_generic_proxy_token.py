"""Unit tests for the generic-proxy internal token (auth_server/internal_request_token).

Covers mint round-trip (the TWO-claim shape: entity_type + full registered path)
and verify_generic_proxy_token's accept/reject paths, with emphasis on the two
security properties that distinguish it from the mcp-proxy token:
- cross-type replay is rejected (a skill token can't be used on an /a2a_agent/ route);
- the path guard binds the FULL multi-segment registered path and allows a
  sub-path UNDER it but NOT a sibling (skills/proxy-demo vs skills/proxy-demo-evil).

The audience/token_use pair, the TTL knobs and the mint primitive come from
common/auth/hop_tokens.py, shared with the registry-side verifier.
"""

import os
import time
from types import SimpleNamespace
from unittest.mock import patch

import jwt as pyjwt
import pytest
from fastapi import HTTPException

from auth_server.internal_request_token import (
    mint_generic_proxy_token,
    verify_generic_proxy_token,
)
from common.auth.hop_tokens import GENERIC_PROXY, ISSUER, MCP_PROXY, mint

_SECRET = "test-secret-key-for-testing-only"

# Caller sub-paths (as uvicorn delivers them, decoded once) that must be refused.
_REFUSED_SUBPATHS: list[str] = [
    "%2e%2e",
    "%2E%2e",
    ".%2e",
    "%2e.",
    "..%2fadmin",
    "%2e%2e%2fadmin",
    "%252e%252e",
    "%5c..%5cadmin",
    "a\\b",
    ".",
    "x/%2e%2e/%2e%2e",
    "x?tenant=other",
    "x#",
    "a\x00b",
]

# Ordinary caller sub-paths that must keep working.
_ALLOWED_SUBPATHS: list[str] = [
    "reports/2024",
    "a/.hidden",
    "a/..b",
    ".well-known/x",
    "v1.2/x",
    "file.tar.gz",
    "with space",
]


def _claims(tok: str) -> dict:
    """Decode a generic-hop token without the hop's claim guards, to inspect the
    minted shape (the guards are exercised through verify_generic_proxy_token)."""
    return pyjwt.decode(tok, _SECRET, algorithms=["HS256"], audience=GENERIC_PROXY.audience)


def _forge(*, audience: str, token_use: str, **extra: object) -> str:
    """Sign an arbitrary claim set with the shared secret.

    ``mint`` pins ``aud`` and ``token_use`` together (both come from one HopToken
    descriptor) and lets neither be overridden, so a mismatched pair -- the attacker
    shape these reject-path tests need -- can only be produced by signing directly.
    """
    now = int(time.time())
    claims: dict = {
        "iss": ISSUER,
        "aud": audience,
        "sub": "alice",
        "scopes": [],
        "token_use": token_use,
        "iat": now,
        "exp": now + 30,
    }
    claims.update(extra)
    return pyjwt.encode(claims, _SECRET, algorithm="HS256")


def _request(headers, entity_type="skill", entity_path="skills/proxy-demo", method="GET"):
    lower = {k.lower(): v for k, v in headers.items()}
    return SimpleNamespace(
        headers=SimpleNamespace(get=lambda k, default=None: lower.get(k.lower(), default)),
        path_params={"entity_type": entity_type, "entity_path": entity_path},
        method=method,
        state=SimpleNamespace(),
    )


@pytest.fixture(autouse=True)
def _secret_env():
    with patch.dict(os.environ, {"SECRET_KEY": _SECRET}, clear=False):
        yield


def _token(
    entity_type="skill",
    registered_path="skills/proxy-demo",
    upstream="https://backend.example/",
    subject="alice",
    method="GET",
):
    return mint_generic_proxy_token(
        subject=subject,
        scopes=["s/read"],
        entity_type=entity_type,
        registered_path=registered_path,
        upstream_url=upstream,
        http_method=method,
    )


class TestMint:
    def test_binds_entity_type_and_full_path_as_two_claims(self):
        tok = _token(entity_type="skill", registered_path="skills/proxy-demo")
        claims = _claims(tok)
        assert claims["entity_type"] == "skill"
        assert claims["server"] == "skills/proxy-demo"  # FULL path, not first segment
        assert claims["upstream_url"] == "https://backend.example/"
        assert claims["method"] == "GET"
        assert claims["token_use"] == GENERIC_PROXY.token_use
        assert claims["aud"] == GENERIC_PROXY.audience

    def test_empty_subject_refused(self):
        with pytest.raises(ValueError):
            _token(subject="")

    def test_streaming_claim_defaults_false(self):
        tok = _token()
        claims = _claims(tok)
        assert claims["streaming"] is False

    def test_streaming_claim_bound_when_true(self):
        # The hop reads this SIGNED claim (never a forgeable header) to decide
        # whether to stream, so minting must carry the opt-in verbatim.
        tok = mint_generic_proxy_token(
            subject="alice",
            scopes=["s/read"],
            entity_type="custom-llm",
            registered_path="custom-llm/chat",
            upstream_url="https://llm.example/",
            http_method="GET",
            streaming=True,
        )
        claims = _claims(tok)
        assert claims["streaming"] is True

    def test_has_upstream_auth_claim_defaults_false(self):
        tok = _token()
        claims = _claims(tok)
        assert claims["has_upstream_auth"] is False

    def test_has_upstream_auth_claim_bound_when_true(self):
        # The hop fetches + injects the entity's upstream headers only on this
        # SIGNED claim, never on a forgeable inbound header.
        tok = mint_generic_proxy_token(
            subject="alice",
            scopes=["s/read"],
            entity_type="custom-llm",
            registered_path="custom-llm/chat",
            upstream_url="https://llm.example/",
            http_method="GET",
            has_upstream_auth=True,
        )
        claims = _claims(tok)
        assert claims["has_upstream_auth"] is True


class TestVerifyAccept:
    async def test_exact_path_accepted(self):
        tok = _token()
        req = _request({"X-Internal-Token-Generic": tok})
        await verify_generic_proxy_token(req)  # no raise
        assert req.state.generic_proxy_claims["server"] == "skills/proxy-demo"

    async def test_subpath_under_bound_accepted(self):
        tok = _token(registered_path="skills/proxy-demo")
        req = _request({"X-Internal-Token-Generic": tok}, entity_path="skills/proxy-demo/sub/x")
        await verify_generic_proxy_token(req)  # sub-resource of the bound entity

    async def test_matching_non_get_method_accepted(self):
        tok = _token(method="PATCH")
        req = _request({"X-Internal-Token-Generic": tok}, method="PATCH")
        await verify_generic_proxy_token(req)

    @pytest.mark.parametrize("subpath", _ALLOWED_SUBPATHS)
    async def test_ordinary_subpaths_accepted(self, subpath):
        tok = _token(registered_path="skills/proxy-demo")
        req = _request(
            {"X-Internal-Token-Generic": tok},
            entity_path=f"skills/proxy-demo/{subpath}",
        )
        await verify_generic_proxy_token(req)
        assert req.state.generic_proxy_claims["server"] == "skills/proxy-demo"

    async def test_registered_prefix_is_not_checked(self):
        """Only the caller's part is checked, so a registered path holding "%"
        or "." keeps working."""
        tok = _token(registered_path="skills/v1.2%20demo")
        req = _request({"X-Internal-Token-Generic": tok}, entity_path="skills/v1.2%20demo")
        await verify_generic_proxy_token(req)


class TestVerifyReject:
    async def test_method_replay_rejected(self):
        tok = _token(method="GET")
        req = _request({"X-Internal-Token-Generic": tok}, method="DELETE")
        with pytest.raises(HTTPException) as excinfo:
            await verify_generic_proxy_token(req)
        assert excinfo.value.status_code == 401
        assert "Method" in excinfo.value.detail

    async def test_missing_method_claim_rejected(self):
        tok = mint(
            GENERIC_PROXY,
            subject="alice",
            scopes=[],
            extra_claims={
                "server": "skills/proxy-demo",
                "upstream_url": "https://b/",
                "entity_type": "skill",
            },
        )
        with pytest.raises(HTTPException) as excinfo:
            await verify_generic_proxy_token(_request({"X-Internal-Token-Generic": tok}))
        assert excinfo.value.status_code == 401

    async def test_missing_token(self):
        with pytest.raises(HTTPException) as e:
            await verify_generic_proxy_token(_request({}))
        assert e.value.status_code == 401

    async def test_wrong_audience_mcp_token_rejected(self):
        # An mcp-proxy-audience token must not verify on the generic hop.
        mcp_tok = mint(
            MCP_PROXY,
            subject="alice",
            scopes=[],
            extra_claims={
                "server": "skills/proxy-demo",
                "upstream_url": "https://b/",
                "entity_type": "skill",
            },
        )
        with pytest.raises(HTTPException) as e:
            await verify_generic_proxy_token(_request({"X-Internal-Token-Generic": mcp_tok}))
        assert e.value.status_code == 401

    async def test_wrong_token_use_rejected(self):
        tok = _forge(
            audience=GENERIC_PROXY.audience,
            token_use="something-else",
            server="skills/proxy-demo",
            upstream_url="https://b/",
            entity_type="skill",
        )
        with pytest.raises(HTTPException) as e:
            await verify_generic_proxy_token(_request({"X-Internal-Token-Generic": tok}))
        assert e.value.status_code == 401

    async def test_missing_upstream_rejected(self):
        tok = mint(
            GENERIC_PROXY,
            subject="alice",
            scopes=[],
            extra_claims={
                "server": "skills/proxy-demo",
                "entity_type": "skill",
            },
        )
        with pytest.raises(HTTPException) as e:
            await verify_generic_proxy_token(_request({"X-Internal-Token-Generic": tok}))
        assert e.value.status_code == 401

    async def test_expired_rejected(self):
        # Mint with the clock far in the past so exp is already elapsed when the
        # verifier (which uses the real clock) decodes it.
        with patch("common.auth.hop_tokens.time.time", return_value=time.time() - 10000):
            tok = _token()
        with pytest.raises(HTTPException) as e:
            await verify_generic_proxy_token(_request({"X-Internal-Token-Generic": tok}))
        assert e.value.status_code == 401

    async def test_cross_type_replay_rejected(self):
        """A token bound to (skill, skills/proxy-demo) must NOT verify on an
        /a2a_agent/ route with the same path."""
        tok = _token(entity_type="skill", registered_path="skills/proxy-demo")
        req = _request(
            {"X-Internal-Token-Generic": tok},
            entity_type="a2a_agent",
            entity_path="skills/proxy-demo",
        )
        with pytest.raises(HTTPException) as e:
            await verify_generic_proxy_token(req)
        assert e.value.status_code == 401

    async def test_sibling_path_rejected(self):
        """skills/proxy-demo token must NOT authorize skills/proxy-demo-evil
        (prefix match must be on a segment boundary)."""
        tok = _token(registered_path="skills/proxy-demo")
        req = _request({"X-Internal-Token-Generic": tok}, entity_path="skills/proxy-demo-evil")
        with pytest.raises(HTTPException) as e:
            await verify_generic_proxy_token(req)
        assert e.value.status_code == 401

    async def test_different_entity_path_rejected(self):
        tok = _token(registered_path="skills/proxy-demo")
        req = _request({"X-Internal-Token-Generic": tok}, entity_path="skills/other")
        with pytest.raises(HTTPException) as e:
            await verify_generic_proxy_token(req)
        assert e.value.status_code == 401

    async def test_tampered_signature_rejected(self):
        tok = _token()
        tampered = tok[:-4] + ("aaaa" if not tok.endswith("aaaa") else "bbbb")
        with pytest.raises(HTTPException) as e:
            await verify_generic_proxy_token(_request({"X-Internal-Token-Generic": tampered}))
        assert e.value.status_code == 401

    async def test_dotdot_segment_rejected(self):
        """A dot-dot escape under the bound prefix must be rejected even though it
        literally starts with '<bound>/'."""
        tok = _token(registered_path="skills/proxy-demo")
        req = _request(
            {"X-Internal-Token-Generic": tok},
            entity_path="skills/proxy-demo/../../secret",
        )
        with pytest.raises(HTTPException) as e:
            await verify_generic_proxy_token(req)
        assert e.value.status_code == 401

    @pytest.mark.parametrize("subpath", _REFUSED_SUBPATHS)
    async def test_encoded_dot_segment_and_delimiters_rejected(self, subpath):
        """A client that double-encodes a dot segment (%252e%252e) reaches the hop
        as %2e%2e, which a decoding backend resolves as "..". It and the other
        unsafe forms are refused before any credential is vended."""
        tok = _token(registered_path="skills/proxy-demo")
        req = _request(
            {"X-Internal-Token-Generic": tok},
            entity_path=f"skills/proxy-demo/{subpath}/secret",
        )
        with pytest.raises(HTTPException) as e:
            await verify_generic_proxy_token(req)
        assert e.value.status_code == 401
        assert e.value.detail == "Illegal path segment"
        assert not hasattr(req.state, "generic_proxy_claims")

    async def test_encoded_escape_outside_prefix_reports_prefix_mismatch(self):
        tok = _token(registered_path="skills/proxy-demo")
        req = _request({"X-Internal-Token-Generic": tok}, entity_path="skills/other/%2e%2e")
        with pytest.raises(HTTPException) as e:
            await verify_generic_proxy_token(req)
        assert e.value.status_code == 401
        assert e.value.detail == "Entity path claim/path mismatch"


class TestClaimOverrideProtection:
    def test_extra_claims_cannot_override_reserved_base_claims(self):
        """A caller passing a reserved key in extra_claims must NOT override the base
        claim (aud/token_use/exp/iss). Base claims win regardless of extra order."""
        tok = mint(
            GENERIC_PROXY,
            subject="alice",
            scopes=[],
            extra_claims={
                "aud": "attacker-audience",  # attempt to hijack audience
                "iss": "attacker",
                "token_use": "attacker-use",  # attempt to repurpose the hop
                "exp": 99999999999,  # attempt to extend lifetime
                "server": "skills/x",
                "upstream_url": "https://b/",
                "entity_type": "skill",
            },
        )
        claims = _claims(tok)
        assert claims["aud"] == GENERIC_PROXY.audience  # base won, not "attacker-audience"
        assert claims["iss"] == ISSUER
        assert claims["token_use"] == GENERIC_PROXY.token_use
        assert claims["exp"] != 99999999999  # base exp won


class TestTtlKnob:
    def test_generic_ttl_falls_back_to_shared(self):
        from common.auth.hop_tokens import generic_ttl_seconds, ttl_seconds

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("GENERIC_PROXY_TOKEN_TTL_SECONDS", None)
            assert generic_ttl_seconds() == ttl_seconds()

    def test_generic_ttl_own_value_and_floor(self):
        from common.auth.hop_tokens import generic_ttl_seconds

        with patch.dict(os.environ, {"GENERIC_PROXY_TOKEN_TTL_SECONDS": "120"}, clear=False):
            assert generic_ttl_seconds() == 120
        with patch.dict(os.environ, {"GENERIC_PROXY_TOKEN_TTL_SECONDS": "1"}, clear=False):
            assert generic_ttl_seconds() == 5  # clamped to floor
