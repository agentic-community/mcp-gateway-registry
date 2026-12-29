"""Unit tests for the hardened SSRF URL guard (registry.utils.url_guard).

Covers, for both validation profiles:
- scheme rejection (only http/https, optional https-only),
- private / loopback / link-local / reserved / multicast / unspecified / cloud
  metadata rejection,
- IPv4-mapped IPv6 unwrapping,
- nginx metacharacter rejection for proxy_pass_url,
- operator allowlist bypass (github_extra_hosts for skills; ssrf_allowed_hosts /
  ssrf_allowed_cidrs for proxy targets),
- DNS-rebinding defeat: the pinned transport rewrites the connection target to a
  validated IP, preserving Host + SNI, and re-validates literal IPs.
"""

from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from registry.exceptions import UrlValidationError
from registry.utils import url_guard


def _reset_caches() -> None:
    url_guard._skill_allowlist.cache_clear()
    url_guard._proxy_allowlist.cache_clear()
    url_guard._builtin_airegistry_tools_allowlist.cache_clear()
    url_guard._credentialed_oauth_allowlist.cache_clear()


@pytest.fixture(autouse=True)
def _clear_allowlist_caches():
    _reset_caches()
    yield
    _reset_caches()


def _resolve_to(*ips: str):
    """getaddrinfo stub resolving any host to the given IP(s)."""

    def _stub(host, port, **kw):
        return [(2, 1, 6, "", (ip, port)) for ip in ips]

    return _stub


def _settings(
    github_extra_hosts="",
    ssrf_allowed_hosts="",
    ssrf_allowed_cidrs="",
    gateway_proxy_allow_private_targets=False,
    egress_oauth_trusted_idp_hosts="",
    builtin_proxy_allowed_query_params="",
):
    s = MagicMock()
    s.github_extra_hosts = github_extra_hosts
    s.ssrf_allowed_hosts = ssrf_allowed_hosts
    s.ssrf_allowed_cidrs = ssrf_allowed_cidrs
    s.gateway_proxy_allow_private_targets = gateway_proxy_allow_private_targets
    s.egress_oauth_trusted_idp_hosts = egress_oauth_trusted_idp_hosts
    s.builtin_proxy_allowed_query_params = builtin_proxy_allowed_query_params
    return s


# ---------------------------------------------------------------------------
# Scheme validation
# ---------------------------------------------------------------------------


class TestScheme:
    @pytest.mark.parametrize("url", ["ftp://x/y", "file:///etc/passwd", "gopher://x", "//x/y"])
    def test_non_http_scheme_rejected(self, url):
        with pytest.raises(UrlValidationError):
            url_guard.validate_url(url)

    def test_http_rejected_when_https_required(self):
        with patch.object(url_guard, "settings", _settings()):
            with patch.object(url_guard.socket, "getaddrinfo", _resolve_to("93.184.216.34")):
                with pytest.raises(UrlValidationError):
                    url_guard.validate_url("http://acme.com/x", require_https=True)

    def test_missing_host_rejected(self):
        with pytest.raises(UrlValidationError):
            url_guard.validate_url("https:///nohost")

    def test_empty_url_rejected(self):
        with pytest.raises(UrlValidationError):
            url_guard.validate_url("")

    @pytest.mark.parametrize(
        "url",
        [
            "https://user@example.com/path",
            "https://user:secret@example.com/path",
            "https://example.com/path#fragment",
        ],
    )
    def test_userinfo_and_fragments_rejected(self, url):
        with pytest.raises(UrlValidationError):
            url_guard.validate_url(url, resolve=False)

    def test_query_is_preserved_in_normalized_identity(self):
        assert (
            url_guard.normalize_url_identity(
                "HTTPS://Example.COM:443/v1/resource?tenant=a&mode=full"
            )
            == "https://example.com/v1/resource?tenant=a&mode=full"
        )


# ---------------------------------------------------------------------------
# Private / metadata blocking
# ---------------------------------------------------------------------------


class TestPrivateAndMetadata:
    @pytest.mark.parametrize(
        "ip",
        [
            "127.0.0.1",
            "10.1.2.3",
            "192.168.1.5",
            "172.16.0.9",
            "169.254.169.254",
            "100.100.100.200",
            "::ffff:100.100.100.200",
            "64:ff9b::6464:64c8",
            "2002:6464:64c8::",
            "0.0.0.0",
            "224.0.0.1",
            "::1",
            "::ffff:10.0.0.1",
            "fe80::1",
            "fc00::1",
        ],
    )
    def test_blocked_targets_rejected(self, ip):
        with patch.object(url_guard, "settings", _settings()):
            with patch.object(url_guard.socket, "getaddrinfo", _resolve_to(ip)):
                with pytest.raises(UrlValidationError):
                    url_guard.validate_url("https://evil.example/x")

    def test_public_ip_allowed(self):
        with patch.object(url_guard, "settings", _settings()):
            with patch.object(url_guard.socket, "getaddrinfo", _resolve_to("93.184.216.34")):
                assert url_guard.validate_url("https://acme.com/x") == ["93.184.216.34"]

    def test_any_private_in_resolution_set_rejected(self):
        """If a host resolves to a public AND a private IP, it is rejected."""
        with patch.object(url_guard, "settings", _settings()):
            with patch.object(
                url_guard.socket, "getaddrinfo", _resolve_to("93.184.216.34", "10.0.0.1")
            ):
                with pytest.raises(UrlValidationError):
                    url_guard.validate_url("https://acme.com/x")

    def test_literal_private_ip_host_rejected(self):
        with patch.object(url_guard, "settings", _settings()):
            with pytest.raises(UrlValidationError):
                url_guard.validate_url("http://169.254.169.254/latest/meta-data/")

    def test_literal_public_ip_host_allowed(self):
        with patch.object(url_guard, "settings", _settings()):
            assert url_guard.validate_url("https://93.184.216.34/x") == ["93.184.216.34"]

    def test_dns_failure_fails_closed(self):
        def _boom(host, port, **kw):
            raise url_guard.socket.gaierror("nope")

        with patch.object(url_guard, "settings", _settings()):
            with patch.object(url_guard.socket, "getaddrinfo", _boom):
                with pytest.raises(UrlValidationError):
                    url_guard.validate_url("https://acme.com/x")


# ---------------------------------------------------------------------------
# Carrier-grade NAT (RFC 6598) explicit block
# ---------------------------------------------------------------------------


class TestCgnatBlock:
    """CGNAT (100.64.0.0/10) must be blocked independently of Python's is_private.

    These pin the exact range so a runtime/semantics change fails loudly here
    rather than silently re-opening an SSRF pivot to a shared-address-space host.
    """

    @pytest.mark.parametrize(
        "ip",
        [
            "100.64.0.1",
            "100.64.0.0",
            "100.100.50.1",
            "100.127.255.254",
            "::ffff:100.64.0.1",  # IPv4-mapped IPv6 form
        ],
    )
    def test_cgnat_ip_is_blocked(self, ip):
        assert url_guard._is_blocked_ip(ip, url_guard._Allowlist()) is True

    @pytest.mark.parametrize(
        "ip",
        [
            "100.63.255.255",  # just below the range
            "100.128.0.1",  # just above the range
        ],
    )
    def test_addresses_adjacent_to_cgnat_range_are_public(self, ip):
        assert url_guard._is_blocked_ip(ip, url_guard._Allowlist()) is False

    def test_cgnat_range_pinned_exactly(self):
        """The pinned network must be exactly 100.64.0.0/10 (RFC 6598)."""
        import ipaddress

        assert url_guard._CGNAT_NET == ipaddress.ip_network("100.64.0.0/10")

    def test_cgnat_literal_host_rejected(self):
        with patch.object(url_guard, "settings", _settings()):
            with pytest.raises(UrlValidationError):
                url_guard.validate_url("https://100.64.0.1/x")

    def test_cgnat_resolution_rejected(self):
        with patch.object(url_guard, "settings", _settings()):
            with patch.object(url_guard.socket, "getaddrinfo", _resolve_to("100.64.0.1")):
                with pytest.raises(UrlValidationError):
                    url_guard.validate_url("https://sneaky.example/x")


# ---------------------------------------------------------------------------
# nginx metacharacters
# ---------------------------------------------------------------------------


class TestNginxMetacharacters:
    @pytest.mark.parametrize(
        "url",
        [
            'http://evil.com/"; } location / { proxy_pass http://x;',
            "http://evil.com/\n}",
            "http://evil.com/a;b",
            "http://evil.com/${x}",
            "http://evil.com/a b",
        ],
    )
    def test_metacharacters_rejected(self, url):
        with pytest.raises(UrlValidationError):
            url_guard.validate_url(url, reject_nginx_metacharacters=True)

    def test_validate_proxy_pass_url_rejects_injection(self):
        with pytest.raises(UrlValidationError):
            url_guard.validate_proxy_pass_url('http://x/";}')

    def test_validate_proxy_pass_url_rejects_metadata_literal(self):
        with patch.object(url_guard, "settings", _settings()):
            with pytest.raises(UrlValidationError):
                url_guard.validate_proxy_pass_url("http://169.254.169.254/")

    def test_validate_proxy_pass_url_rejects_private_literal(self):
        with patch.object(url_guard, "settings", _settings()):
            with pytest.raises(UrlValidationError):
                url_guard.validate_proxy_pass_url("http://10.0.0.1/mcp")

    def test_validate_proxy_pass_url_rejects_bad_scheme(self):
        with patch.object(url_guard, "settings", _settings()):
            with pytest.raises(UrlValidationError):
                url_guard.validate_proxy_pass_url("ftp://acme.com/mcp")

    def test_validate_proxy_pass_url_allows_hostname_without_dns(self):
        """Registration-time validation does not resolve DNS (structural only)."""

        def _boom(*a, **k):
            raise AssertionError("registration validation must not perform DNS resolution")

        with patch.object(url_guard, "settings", _settings()):
            with patch.object(url_guard.socket, "getaddrinfo", _boom):
                url_guard.validate_proxy_pass_url("https://acme.com/mcp")
                url_guard.validate_agent_url("https://agent.example.com/a2a")

    def test_validate_proxy_pass_url_allows_exact_builtin_registration(self):
        with patch.object(url_guard, "settings", _settings()):
            url_guard.validate_proxy_pass_url(
                "http://mcpgw-server:8003/", server_path="/airegistry-tools/"
            )

    @pytest.mark.parametrize(
        "path,target",
        [
            ("/other/", "http://mcpgw-server:8003/"),
            ("/airegistry-tools/", "http://mcpgw-server:8004/"),
            ("/airegistry-tools/", "http://mcpgw-server:8003/other"),
        ],
    )
    def test_validate_proxy_pass_url_rejects_inexact_builtin_registration(self, path, target):
        with patch.object(url_guard, "settings", _settings()):
            with pytest.raises(UrlValidationError):
                url_guard.validate_proxy_pass_url(target, server_path=path)

    @pytest.mark.parametrize(
        "path",
        [
            "/evil; }",
            "/a\nb",
            "/x${y}",
            "/a b",
            '/"quote',
            "/has#comment",
        ],
    )
    def test_validate_server_path_rejects_metacharacters(self, path):
        with pytest.raises(UrlValidationError):
            url_guard.validate_server_path(path)

    @pytest.mark.parametrize(
        "path",
        ["/github", "/tools/currenttime", "/a-b_c.d/leaf"],
    )
    def test_validate_server_path_allows_normal_paths(self, path):
        url_guard.validate_server_path(path)  # does not raise

    def test_validate_server_path_rejects_empty(self):
        with pytest.raises(UrlValidationError):
            url_guard.validate_server_path("")

    @pytest.mark.parametrize(
        "path",
        [
            "/all",
            "all",
            "/ALL",
            "/All",
            "all/",
            "//all//",
            "/*",
            "*",
        ],
    )
    def test_validate_server_path_rejects_reserved_wildcard_names(self, path):
        """Reserved cross-server wildcard names (all/*), any case or slash
        wrapping, must be rejected (privilege escalation)."""
        with pytest.raises(UrlValidationError):
            url_guard.validate_server_path(path)

    @pytest.mark.parametrize(
        "path",
        [
            "/github",
            "/my-server",
            "/fininfo",
            "/all-tools",
            "/all/leaf",
            "/callthing",
        ],
    )
    def test_validate_server_path_allows_adjacent_names(self, path):
        """Only the EXACT reserved names are blocked; superstrings and paths
        that merely contain 'all' as a segment or substring stay valid."""
        url_guard.validate_server_path(path)  # does not raise

    @pytest.mark.parametrize("path", ["/", "//", "///"])
    def test_validate_server_path_rejects_root_and_slashes_only(self, path):
        """A slashes-only path normalizes to an empty server name and, after the
        trailing-slash location normalization (issue #1501), renders as a
        gateway-wide `location /` block that subjects every URL to the /validate
        auth subrequest. No real server registers at the root, so reject it."""
        with pytest.raises(UrlValidationError):
            url_guard.validate_server_path(path)


# ---------------------------------------------------------------------------
# Allowlist bypass behaviour
# ---------------------------------------------------------------------------


class TestAllowlists:
    def test_skill_profile_does_not_bypass_public_forge_domain(self):
        """github.com is NOT auto-trusted; it must pass IP validation."""
        with patch.object(url_guard, "settings", _settings(github_extra_hosts="")):
            with patch.object(url_guard.socket, "getaddrinfo", _resolve_to("10.0.0.5")):
                with pytest.raises(UrlValidationError):
                    url_guard.validate_url("https://github.com/x", profile=url_guard.SKILL_PROFILE)

    def test_skill_profile_ghes_host_resolves_classifies_and_pins(self):
        with patch.object(url_guard, "settings", _settings(github_extra_hosts="github.corp")):
            with patch.object(url_guard.socket, "getaddrinfo", _resolve_to("10.0.0.8")):
                assert url_guard.validate_url(
                    "https://github.corp/x", profile=url_guard.SKILL_PROFILE
                ) == ["10.0.0.8"]

    def test_proxy_profile_host_allowlist_resolves_classifies_and_pins(self):
        with patch.object(url_guard, "settings", _settings(ssrf_allowed_hosts="mcpgw,localhost")):
            with patch.object(url_guard.socket, "getaddrinfo", _resolve_to("10.1.2.3")):
                assert url_guard.validate_url(
                    "http://mcpgw:8000/mcp", profile=url_guard.PROXY_PROFILE
                ) == ["10.1.2.3"]

    def test_proxy_profile_mcpgw_is_reserved_not_globally_trusted(self):
        with patch.object(url_guard, "settings", _settings(ssrf_allowed_hosts="")):
            with pytest.raises(UrlValidationError, match="reserved"):
                url_guard.validate_url("http://mcpgw-server:8003/", profile=url_guard.PROXY_PROFILE)

    def test_exact_builtin_identity_selects_supported_profile(self):
        profile = url_guard.proxy_profile_for_entity_target(
            "mcp_server", "/airegistry-tools/", "http://mcpgw-server:8003/"
        )
        assert profile is url_guard.BUILTIN_AIREGISTRY_TOOLS_PROFILE
        with patch.object(url_guard, "settings", _settings(ssrf_allowed_hosts="")):
            with patch.object(url_guard.socket, "getaddrinfo", _resolve_to("10.0.0.9")):
                assert url_guard.validate_url("http://mcpgw-server:8003/", profile=profile) == [
                    "10.0.0.9"
                ]

    @pytest.mark.parametrize(
        "entity_type,path,target",
        [
            ("skill", "/skills/fake", "http://mcpgw-server:8003/"),
            ("a2a_agent", "/agents/fake", "http://mcpgw-server:8003/"),
            ("workflow", "/workflow/fake", "http://mcpgw-server:8003/"),
            ("mcp_server", "/not-airegistry-tools/", "http://mcpgw-server:8003/"),
            ("mcp_server", "/airegistry-tools/", "http://mcpgw-server:8004/"),
            ("mcp_server", "/airegistry-tools/", "http://mcpgw-server:8003/other"),
        ],
    )
    def test_arbitrary_entity_cannot_select_builtin_trust(self, entity_type, path, target):
        assert (
            url_guard.proxy_profile_for_entity_target(entity_type, path, target)
            is url_guard.PROXY_PROFILE
        )

    def test_proxy_profile_demo_servers_not_trusted_by_default(self):
        """Demo servers (currenttime, realserverfaketools) are opt-in and are NOT
        in the built-in trust set: they resolve normally and a private IP is
        blocked unless the operator allowlists them."""
        with patch.object(url_guard, "settings", _settings(ssrf_allowed_hosts="")):
            with patch.object(url_guard.socket, "getaddrinfo", _resolve_to("10.0.0.7")):
                for host in ("currenttime-server", "realserverfaketools-server"):
                    with pytest.raises(UrlValidationError):
                        url_guard.validate_url(
                            f"http://{host}:8000/mcp", profile=url_guard.PROXY_PROFILE
                        )

    @pytest.mark.parametrize(
        "credential_ip",
        [
            "169.254.169.254",
            "169.254.170.2",
            "169.254.170.23",
            "100.100.100.200",
            "::ffff:100.100.100.200",
            "64:ff9b::6464:64c8",
            "2002:6464:64c8::",
            "fd00:ec2::23",
            "fd00:ec2::23%eth0",
            "fd00:ec2::254",
            "fd00:ec2::254%eth0",
        ],
    )
    def test_proxy_profile_trusted_host_never_permits_credential_endpoint(self, credential_ip):
        with patch.object(url_guard, "settings", _settings(ssrf_allowed_hosts="internal.corp")):
            with patch.object(url_guard.socket, "getaddrinfo", _resolve_to(credential_ip)):
                with pytest.raises(UrlValidationError):
                    url_guard.validate_url(
                        "http://internal.corp/mcp", profile=url_guard.PROXY_PROFILE
                    )

    def test_proxy_profile_cidr_allowlist_permits_private(self):
        with patch.object(url_guard, "settings", _settings(ssrf_allowed_cidrs="10.0.0.0/8")):
            with patch.object(url_guard.socket, "getaddrinfo", _resolve_to("10.1.2.3")):
                assert url_guard.validate_url(
                    "http://internal.corp/mcp", profile=url_guard.PROXY_PROFILE
                ) == ["10.1.2.3"]

    @pytest.mark.parametrize(
        "credential_ip,cidr",
        [
            ("169.254.169.254", "169.254.0.0/16"),
            ("169.254.170.2", "169.254.0.0/16"),
            ("169.254.170.23", "169.254.0.0/16"),
            ("100.100.100.200", "100.64.0.0/10"),
            ("fd00:ec2::23", "fd00:ec2::/64"),
            ("fd00:ec2::23%eth0", "fd00:ec2::/64"),
            ("fd00:ec2::254", "fd00:ec2::/64"),
            ("fd00:ec2::254%eth0", "fd00:ec2::/64"),
        ],
    )
    def test_proxy_profile_cidr_allowlist_never_permits_credential_endpoints(
        self, credential_ip, cidr
    ):
        with patch.object(url_guard, "settings", _settings(ssrf_allowed_cidrs=cidr)):
            with patch.object(url_guard.socket, "getaddrinfo", _resolve_to(credential_ip)):
                with pytest.raises(UrlValidationError):
                    url_guard.validate_url("http://sneaky.corp/x", profile=url_guard.PROXY_PROFILE)

    @pytest.mark.parametrize("host", ["fd00:ec2::23%25eth0", "fd00:ec2::254%25eth0"])
    def test_proxy_profile_cidr_allowlist_never_permits_scoped_literal(self, host):
        with patch.object(url_guard, "settings", _settings(ssrf_allowed_cidrs="fd00:ec2::/64")):
            with pytest.raises(UrlValidationError):
                url_guard.validate_url(f"http://[{host}]/x", profile=url_guard.PROXY_PROFILE)

    def test_proxy_profile_cidr_allowlist_permits_reserved_istio_range(self):
        # #2018: Istio auto-allocates ServiceEntry VIPs from 240.240.0.0/16,
        # which Python classifies as reserved. An operator CIDR must admit it.
        with patch.object(url_guard, "settings", _settings(ssrf_allowed_cidrs="240.240.0.0/16")):
            with patch.object(url_guard.socket, "getaddrinfo", _resolve_to("240.240.0.1")):
                assert url_guard.validate_url(
                    "http://mesh-svc.internal/mcp", profile=url_guard.PROXY_PROFILE
                ) == ["240.240.0.1"]

    def test_proxy_profile_reserved_outside_cidr_stays_denied(self):
        with patch.object(url_guard, "settings", _settings(ssrf_allowed_cidrs="240.240.0.0/16")):
            with patch.object(url_guard.socket, "getaddrinfo", _resolve_to("240.1.0.1")):
                with pytest.raises(UrlValidationError):
                    url_guard.validate_url(
                        "http://other.internal/x", profile=url_guard.PROXY_PROFILE
                    )

    def test_proxy_profile_trusted_host_does_not_admit_reserved(self):
        # The exact /32 synthesized for a trusted hostname must not reopen reserved.
        with patch.object(url_guard, "settings", _settings(ssrf_allowed_hosts="mesh-svc.internal")):
            with patch.object(url_guard.socket, "getaddrinfo", _resolve_to("240.240.0.1")):
                with pytest.raises(UrlValidationError):
                    url_guard.validate_url(
                        "http://mesh-svc.internal/mcp", profile=url_guard.PROXY_PROFILE
                    )

    def test_proxy_profile_private_flag_does_not_admit_reserved(self):
        with patch.object(
            url_guard, "settings", _settings(gateway_proxy_allow_private_targets=True)
        ):
            with patch.object(url_guard.socket, "getaddrinfo", _resolve_to("240.240.0.1")):
                with pytest.raises(UrlValidationError):
                    url_guard.validate_url(
                        "http://mesh-svc.internal/mcp", profile=url_guard.PROXY_PROFILE
                    )

    @pytest.mark.parametrize(
        "profile_name",
        [
            "SKILL_PROFILE",
            "FEDERATION_PROFILE",
            "CREDENTIALED_OAUTH_PROFILE",
            "ENTRA_GRAPH_PROFILE",
            "EGRESS_UPSTREAM_PROFILE",
        ],
    )
    def test_non_proxy_profiles_never_admit_reserved(self, profile_name):
        # #2018: only PROXY_PROFILE (and the built-in tools profile that reuses
        # it) may carry operator CIDRs. A credentialed or federation profile
        # that gained them would reach reserved space, so pin it with every
        # relaxation the settings offer turned on.
        profile = getattr(url_guard, profile_name)
        relaxed = _settings(
            github_extra_hosts="mesh.internal",
            ssrf_allowed_hosts="mesh.internal",
            ssrf_allowed_cidrs="240.240.0.0/16,0.0.0.0/0",
            gateway_proxy_allow_private_targets=True,
            egress_oauth_trusted_idp_hosts="mesh.internal",
        )
        with patch.object(url_guard, "settings", relaxed):
            allowlist = profile.allowlist_factory()
            assert allowlist.cidrs == ()
            assert (
                url_guard._is_blocked_ip(
                    "240.240.0.1",
                    allowlist,
                    trusted_hostname=True,
                    allow_private=profile.allow_private,
                )
                is True
            )

    def test_reserved_literal_admitted_by_operator_cidr(self):
        allowlist = url_guard._Allowlist(cidrs=(url_guard.ipaddress.ip_network("240.240.0.0/16"),))
        assert url_guard._is_blocked_ip("240.240.0.1", allowlist) is False
        assert url_guard._is_blocked_ip("240.1.0.1", allowlist) is True

    def test_reserved_literal_not_admitted_by_trusted_hostname(self):
        assert (
            url_guard._is_blocked_ip("240.240.0.1", url_guard._Allowlist(), trusted_hostname=True)
            is True
        )

    def test_skill_allowlist_does_not_leak_into_proxy_profile(self):
        with patch.object(url_guard, "settings", _settings(github_extra_hosts="github.corp")):
            with patch.object(url_guard.socket, "getaddrinfo", _resolve_to("10.0.0.5")):
                with pytest.raises(UrlValidationError):
                    url_guard.validate_url("https://github.corp/x", profile=url_guard.PROXY_PROFILE)


# ---------------------------------------------------------------------------
# Pinned transport (DNS-rebinding defeat)
# ---------------------------------------------------------------------------


class TestPinnedTransport:
    def test_pin_rewrites_host_to_validated_ip(self):
        with patch.object(url_guard, "settings", _settings()):
            with patch.object(url_guard.socket, "getaddrinfo", _resolve_to("93.184.216.34")):
                transport = url_guard.GuardedAsyncTransport(guard_profile=url_guard.SKILL_PROFILE)
                request = httpx.Request("GET", "https://acme.com/path")
                pinned = transport._pin_request(request)

        # Connection target rewritten to the validated public IP.
        assert pinned.url.host == "93.184.216.34"
        # Host header and SNI preserve the original hostname (so TLS + vhost work).
        assert pinned.headers["Host"] == "acme.com"
        assert pinned.extensions["sni_hostname"] == "acme.com"

    async def test_async_pin_uses_async_resolver_and_rewrites(self):
        with patch.object(url_guard, "settings", _settings()):
            transport = url_guard.GuardedAsyncTransport(guard_profile=url_guard.SKILL_PROFILE)
            request = httpx.Request("GET", "https://acme.com/path")
            with patch.object(
                url_guard,
                "_resolve_public_ips_async",
                new=AsyncMock(return_value=["93.184.216.34"]),
            ) as resolver:
                pinned = await transport._pin_request_async(request)
        resolver.assert_awaited_once()
        assert pinned.url.host == "93.184.216.34"
        assert pinned.headers["Host"] == "acme.com"
        assert pinned.extensions["sni_hostname"] == "acme.com"

    def test_pin_blocks_private_resolution(self):
        with patch.object(url_guard, "settings", _settings()):
            with patch.object(url_guard.socket, "getaddrinfo", _resolve_to("10.0.0.5")):
                transport = url_guard.GuardedAsyncTransport(guard_profile=url_guard.SKILL_PROFILE)
                request = httpx.Request("GET", "https://acme.com/path")
                with pytest.raises(UrlValidationError):
                    transport._pin_request(request)

    def test_pin_blocks_metadata_literal_ip(self):
        with patch.object(url_guard, "settings", _settings()):
            transport = url_guard.GuardedAsyncTransport(guard_profile=url_guard.PROXY_PROFILE)
            request = httpx.Request("GET", "http://169.254.169.254/latest/meta-data/")
            with pytest.raises(UrlValidationError):
                transport._pin_request(request)

    def test_pin_rebinding_between_check_and_connect_is_defeated(self):
        """A host that validated once but rebinds to a private IP is still blocked.

        The transport resolves+validates at connect time, so a rebind after an
        earlier validate_url() call cannot slip a private IP through.
        """
        with patch.object(url_guard, "settings", _settings()):
            # First: passes an out-of-band pre-check (public IP).
            with patch.object(url_guard.socket, "getaddrinfo", _resolve_to("93.184.216.34")):
                url_guard.validate_url("https://rebind.example/x")

            # Then: the host rebinds to a private IP. The transport re-resolves
            # inside _pin_request and blocks it.
            with patch.object(url_guard.socket, "getaddrinfo", _resolve_to("10.0.0.5")):
                transport = url_guard.GuardedAsyncTransport(guard_profile=url_guard.SKILL_PROFILE)
                request = httpx.Request("GET", "https://rebind.example/x")
                with pytest.raises(UrlValidationError):
                    transport._pin_request(request)

    def test_sync_transport_pins_too(self):
        with patch.object(url_guard, "settings", _settings()):
            with patch.object(url_guard.socket, "getaddrinfo", _resolve_to("93.184.216.34")):
                transport = url_guard.GuardedTransport(guard_profile=url_guard.SKILL_PROFILE)
                request = httpx.Request("GET", "https://acme.com/path")
                pinned = transport._pin_request(request)
        assert pinned.url.host == "93.184.216.34"

    def test_proxy_profile_rebind_to_metadata_is_defeated(self):
        """The generic-proxy fetch path (PROXY_PROFILE) blocks a rebind to the
        metadata IP at connect time — the core Step-2 guarantee."""
        with patch.object(url_guard, "settings", _settings()):
            with patch.object(url_guard.socket, "getaddrinfo", _resolve_to("93.184.216.34")):
                url_guard.validate_url("https://dash.example/x", profile=url_guard.PROXY_PROFILE)
            with patch.object(url_guard.socket, "getaddrinfo", _resolve_to("169.254.169.254")):
                transport = url_guard.GuardedAsyncTransport(guard_profile=url_guard.PROXY_PROFILE)
                request = httpx.Request("GET", "https://dash.example/x")
                with pytest.raises(UrlValidationError):
                    transport._pin_request(request)

    def test_guarded_client_denies_redirect_to_metadata_ip(self):
        """End-to-end: a public host that 302-redirects to the metadata IP is
        denied at the SECOND hop.

        httpx's own redirect-following machinery re-issues the redirected
        request through GuardedTransport, whose _pin_request rejects the
        metadata literal before any connection is made. This documents the
        per-redirect guarantee through the real httpx.Client path (not just a
        direct _pin_request call)."""
        metadata_url = "http://169.254.169.254/latest/meta-data/"
        seen: list[str] = []

        def _fake_base_handle(self, request):
            # Records every hop that reaches the underlying (network) transport.
            # The metadata hop must never appear here: the guard blocks it in
            # _pin_request, before super().handle_request runs.
            seen.append(request.url.host)
            return httpx.Response(302, headers={"Location": metadata_url})

        with patch.object(url_guard, "settings", _settings()):
            with patch.object(url_guard.socket, "getaddrinfo", _resolve_to("93.184.216.34")):
                with patch.object(httpx.HTTPTransport, "handle_request", _fake_base_handle):
                    with url_guard.guarded_client(
                        profile=url_guard.PROXY_PROFILE,
                        follow_redirects=True,
                    ) as client:
                        with pytest.raises(UrlValidationError):
                            client.get("https://public.example/start")

        # Only the first (public) hop reached the network; the metadata IP the
        # redirect pointed at was blocked before a second connection.
        assert seen == ["93.184.216.34"]


class TestProxyProfileAllowlistTiers:
    """Explicit trust cannot reopen hard-denied destination categories."""

    @pytest.mark.parametrize("ip", ["169.254.10.10", "0.0.0.0", "fe80::1", "::"])
    def test_explicit_cidr_does_not_override_link_local_or_unspecified(self, ip):
        cidr = "169.254.0.0/16" if ":" not in ip else "::/0"
        with patch.object(url_guard, "settings", _settings(ssrf_allowed_cidrs=cidr)):
            with pytest.raises(UrlValidationError):
                url_guard.validate_url(
                    f"http://[{ip}]/x" if ":" in ip else f"http://{ip}/x",
                    profile=url_guard.PROXY_PROFILE,
                    resolve=False,
                )

    def test_obfuscated_metadata_literal_denied_via_proxy_profile(self):
        with patch.object(url_guard, "settings", _settings()):
            for spelling in ("http://0xA9FEA9FE/x", "http://2852039166/x"):
                with pytest.raises(UrlValidationError):
                    url_guard.validate_url(spelling, profile=url_guard.PROXY_PROFILE, resolve=False)


class TestBuiltinExactOutboundIdentity:
    @pytest.mark.parametrize(
        "actual",
        [
            "http://other.example/mcp",
            "http://mcpgw-server:8004/mcp",
            "http://mcpgw-server:8003/other",
            "http://mcpgw-server:8003/mcp?tenant=other",
        ],
    )
    def test_registered_builtin_rejects_different_actual_identity(self, actual):
        with pytest.raises(UrlValidationError, match="exact built-in"):
            url_guard.proxy_profile_for_entity_target(
                "mcp_server",
                "/airegistry-tools/",
                "http://mcpgw-server:8003/",
                actual,
            )

    def test_missing_registered_target_cannot_select_builtin_trust(self):
        profile = url_guard.proxy_profile_for_entity_target(
            "mcp_server",
            "/airegistry-tools/",
            None,
            "http://mcpgw-server:8003/",
        )
        assert profile is url_guard.PROXY_PROFILE
        with pytest.raises(UrlValidationError, match="reserved"):
            url_guard.validate_url(
                "http://mcpgw-server:8003/",
                profile=profile,
                resolve=False,
            )

    @pytest.mark.parametrize(
        "actual",
        [
            "http://mcpgw-server:8003/",
            "http://mcpgw-server:8003/mcp",
            "http://mcpgw-server:8003/mcp/",
        ],
    )
    def test_registered_builtin_accepts_only_known_exact_identities(self, actual):
        assert (
            url_guard.proxy_profile_for_entity_target(
                "mcp_server",
                "/airegistry-tools/",
                "http://mcpgw-server:8003/",
                actual,
            )
            is url_guard.BUILTIN_AIREGISTRY_TOOLS_PROFILE
        )


class TestBuiltinQueryParamAllowlist:
    """BUILTIN_PROXY_ALLOWED_QUERY_PARAMS widens the identity match by name only."""

    BUILTIN: str = "http://mcpgw-server:8003/mcp"

    def _validate(self, url: str, allowed: str = ""):
        with patch.object(
            url_guard, "settings", _settings(builtin_proxy_allowed_query_params=allowed)
        ):
            with patch.object(url_guard.socket, "getaddrinfo", _resolve_to("172.18.0.7")):
                return url_guard.validate_url(
                    url, profile=url_guard.BUILTIN_AIREGISTRY_TOOLS_PROFILE
                )

    def test_no_query_still_accepted_with_an_empty_allowlist(self):
        assert self._validate(self.BUILTIN) == ["172.18.0.7"]

    def test_allowlisted_parameter_is_accepted(self):
        assert self._validate(f"{self.BUILTIN}?codemode=false", allowed="codemode") == [
            "172.18.0.7"
        ]

    def test_allowlisted_parameter_without_a_value_is_accepted(self):
        assert self._validate(f"{self.BUILTIN}?codemode", allowed="codemode") == ["172.18.0.7"]

    def test_two_allowlisted_parameters_are_accepted(self):
        assert self._validate(
            f"{self.BUILTIN}?codemode=false&trace=1", allowed="codemode, trace"
        ) == ["172.18.0.7"]

    def test_unlisted_parameter_rejected_with_the_default_empty_allowlist(self):
        with pytest.raises(UrlValidationError, match="exact outbound identity"):
            self._validate(f"{self.BUILTIN}?tenant=other")

    def test_allowlisted_parameter_rejected_with_the_default_empty_allowlist(self):
        with pytest.raises(UrlValidationError, match="exact outbound identity"):
            self._validate(f"{self.BUILTIN}?codemode=false")

    def test_unlisted_parameter_rejected_when_another_name_is_allowlisted(self):
        with pytest.raises(UrlValidationError, match="exact outbound identity"):
            self._validate(f"{self.BUILTIN}?tenant=other", allowed="codemode")

    def test_mix_of_allowlisted_and_unlisted_is_rejected(self):
        with pytest.raises(UrlValidationError, match="exact outbound identity"):
            self._validate(f"{self.BUILTIN}?codemode=false&tenant=other", allowed="codemode")

    # An element whose name is allowlisted is removed whole, so nothing inside
    # it may read as a second parameter. Only the name is matched against the
    # list, so the rest of the element is checked for ambiguity instead.
    @pytest.mark.parametrize(
        "query",
        [
            "codemode=false;tenant=other",  # raw legacy separator
            "codemode=a=b;tenant=other",  # legacy separator after a second '='
            "codemode=false%3Btenant=other",  # encoded ';'
            "codemode=false%3btenant=other",  # encoded ';', lower-case hex
            "codemode=false%26tenant=other",  # encoded '&'
            "codemode=false%26tenant%3Dother",  # encoded '&' and '='
            "codemode=false%0Atenant=other",  # encoded newline
            "codemode=false%09tenant=other",  # encoded tab
            "codemode=false%00tenant=other",  # encoded NUL
            "codemode=false%0Btenant=other",  # encoded vertical tab
            "codemode=false%C2%A0tenant=other",  # encoded non-ASCII whitespace
            "codemode=false%A0tenant=other",  # not valid UTF-8, so decoders disagree
            "codemode=false+tenant=other",  # '+' is a space to parse_qsl
            "codemode=false tenant=other",  # raw space
            "codemode=false\x00tenant=other",  # raw NUL
            "codemode=false\x0btenant=other",  # raw vertical tab
            "codemode=false\xa0tenant=other",  # raw non-ASCII whitespace
            "code+mode=false",  # '+' in the name
            "code mode=false",  # raw space in the name
        ],
    )
    def test_nothing_rides_a_second_parameter_out_on_an_allowlisted_name(self, query):
        with pytest.raises(UrlValidationError, match="separator, control character or whitespace"):
            self._validate(f"{self.BUILTIN}?{query}", allowed="codemode")

    @pytest.mark.parametrize("raw", ["\t", "\n", "\r"])
    def test_urlsplit_strips_tab_and_newline_before_the_guard_sees_them(self, raw):
        # Pinned because the deny above would otherwise look like the thing
        # stopping these: urlsplit removes them, so no second parameter
        # survives into the query at all and one parameter is left behind.
        normalized = url_guard.normalize_url_identity(
            f"{self.BUILTIN}?codemode=false{raw}tenant=other"
        )
        assert normalized == f"{self.BUILTIN}?codemode=falsetenant=other"

    def test_an_ambiguous_element_denies_rather_than_silently_failing_the_match(self):
        # The deny must not be mistaken for the ordinary identity mismatch: an
        # operator needs to see that the query was unreadable, not that the
        # destination was wrong.
        with pytest.raises(UrlValidationError) as excinfo:
            self._validate(f"{self.BUILTIN}?codemode=false%26tenant=other", allowed="codemode")
        assert "exact outbound identity" not in excinfo.value.reason

    def test_an_ambiguous_element_error_repeats_no_value(self):
        with pytest.raises(UrlValidationError) as excinfo:
            self._validate(f"{self.BUILTIN}?codemode=s3cret%26tenant=other", allowed="codemode")
        assert "s3cret" not in excinfo.value.reason

    def test_allowlist_is_case_sensitive(self):
        with pytest.raises(UrlValidationError, match="exact outbound identity"):
            self._validate(f"{self.BUILTIN}?CodeMode=false", allowed="codemode")

    def test_repeated_parameter_name_denies(self):
        with pytest.raises(UrlValidationError, match="'codemode' is repeated"):
            self._validate(f"{self.BUILTIN}?codemode=false&codemode=true", allowed="codemode")

    @pytest.mark.parametrize("query", ["&codemode=false", "codemode=false&", "=x&codemode=false"])
    def test_blank_parameter_name_denies(self, query):
        with pytest.raises(UrlValidationError, match="blank name"):
            self._validate(f"{self.BUILTIN}?{query}", allowed="codemode")

    @pytest.mark.parametrize("name", ["code%6Dode", "code/mode", "code:mode"])
    def test_non_token_parameter_name_denies(self, name):
        # A '+' or a raw space in a name denies too, but as an ambiguous
        # element, which is checked first; those live in the test above.
        with pytest.raises(UrlValidationError, match="not a plain token"):
            self._validate(f"{self.BUILTIN}?{name}=false", allowed="codemode")

    def test_error_message_never_carries_the_parameter_value(self):
        with pytest.raises(UrlValidationError) as excinfo:
            self._validate(f"{self.BUILTIN}?codemode=s3cret&codemode=s3cret", allowed="codemode")
        assert "s3cret" not in excinfo.value.reason

    def test_allowlist_cannot_reopen_a_different_path(self):
        with pytest.raises(UrlValidationError, match="exact outbound identity"):
            self._validate("http://mcpgw-server:8003/other?codemode=false", allowed="codemode")

    def test_allowlist_cannot_reopen_a_different_host(self):
        with pytest.raises(UrlValidationError):
            self._validate("http://other.example/mcp?codemode=false", allowed="codemode")

    def test_ordinary_proxy_profile_is_unaffected(self):
        assert url_guard.PROXY_PROFILE.allowed_query_param_factory is None

    def test_setting_defaults_to_empty(self):
        from registry.core.config import Settings

        assert Settings.model_fields["builtin_proxy_allowed_query_params"].default == ""

    def test_names_keep_their_case_and_lose_surrounding_whitespace(self):
        assert url_guard._parse_query_param_names(" codeMode , trace ,, ") == frozenset(
            {"codeMode", "trace"}
        )

    def test_a_non_string_setting_tolerates_nothing(self):
        with patch.object(url_guard, "settings", MagicMock()):
            assert url_guard._builtin_proxy_allowed_query_params() == frozenset()

    def test_a_query_is_never_tolerated_on_profile_selection(self):
        # Profile selection compares the registered and outbound identities,
        # which are both derived from the registration and never carry the
        # client's query. It stays strict.
        with patch.object(
            url_guard, "settings", _settings(builtin_proxy_allowed_query_params="codemode")
        ):
            with pytest.raises(UrlValidationError, match="exact built-in"):
                url_guard.proxy_profile_for_entity_target(
                    "mcp_server",
                    "/airegistry-tools/",
                    "http://mcpgw-server:8003/",
                    f"{self.BUILTIN}?codemode=false",
                )


class TestCredentialedOAuthProfile:
    def test_profile_is_empty_by_default_and_requires_https(self):
        with patch.object(url_guard, "settings", _settings()):
            profile = url_guard.CREDENTIALED_OAUTH_PROFILE
            allowlist = profile.allowlist_factory()
            assert profile.name == "credentialed-oauth"
            assert profile.require_https is True
            assert allowlist.hosts == frozenset()
            assert allowlist.cidrs == ()

    def test_trusted_idp_host_is_read_from_its_own_setting(self):
        with patch.object(
            url_guard,
            "settings",
            _settings(egress_oauth_trusted_idp_hosts="Keycloak.Internal.Example.COM, "),
        ):
            allowlist = url_guard.CREDENTIALED_OAUTH_PROFILE.allowlist_factory()
        # Normalized to lower case and whitespace-stripped, and hosts-only: a
        # trusted IdP never brings CIDRs with it.
        assert allowlist.hosts == frozenset({"keycloak.internal.example.com"})
        assert allowlist.cidrs == ()

    def test_trusted_idp_may_resolve_to_a_private_address(self):
        # The whole point: a self-hosted IdP legitimately resolves to RFC1918,
        # and the gateway is already required to trust it via KEYCLOAK_URL.
        with patch.object(
            url_guard,
            "settings",
            _settings(egress_oauth_trusted_idp_hosts="keycloak.internal"),
        ):
            with patch.object(url_guard.socket, "getaddrinfo", _resolve_to("10.20.30.40")):
                ips = url_guard.validate_url(
                    "https://keycloak.internal/realms/x/protocol/openid-connect/token",
                    profile=url_guard.CREDENTIALED_OAUTH_PROFILE,
                )
        assert ips == ["10.20.30.40"]

    def test_untrusted_private_idp_is_still_blocked(self):
        with patch.object(
            url_guard,
            "settings",
            _settings(egress_oauth_trusted_idp_hosts="keycloak.internal"),
        ):
            with patch.object(url_guard.socket, "getaddrinfo", _resolve_to("10.20.30.40")):
                with pytest.raises(UrlValidationError):
                    url_guard.validate_url(
                        "https://not-the-idp.internal/oauth/token",
                        profile=url_guard.CREDENTIALED_OAUTH_PROFILE,
                    )

    def test_trusted_idp_hosts_match_exactly_with_no_wildcards(self):
        # Naming one host must not implicitly trust its subdomains or parent.
        with patch.object(
            url_guard,
            "settings",
            _settings(egress_oauth_trusted_idp_hosts="idp.example.com"),
        ):
            with patch.object(url_guard.socket, "getaddrinfo", _resolve_to("10.0.0.9")):
                for host in ("evil.idp.example.com", "example.com", "idp.example.com.evil.net"):
                    with pytest.raises(UrlValidationError):
                        url_guard.validate_url(
                            f"https://{host}/token",
                            profile=url_guard.CREDENTIALED_OAUTH_PROFILE,
                        )

    def test_trusted_idp_does_not_relax_the_metadata_endpoint(self):
        # Hard-denied categories run before the hostname relaxation, so naming a
        # host cannot turn it into a credential-endpoint bypass.
        with patch.object(
            url_guard,
            "settings",
            _settings(egress_oauth_trusted_idp_hosts="keycloak.internal"),
        ):
            with patch.object(url_guard.socket, "getaddrinfo", _resolve_to("169.254.169.254")):
                with pytest.raises(UrlValidationError):
                    url_guard.validate_url(
                        "https://keycloak.internal/token",
                        profile=url_guard.CREDENTIALED_OAUTH_PROFILE,
                    )

    def test_trusted_idp_still_requires_https(self):
        with patch.object(
            url_guard,
            "settings",
            _settings(egress_oauth_trusted_idp_hosts="keycloak.internal"),
        ):
            with patch.object(url_guard.socket, "getaddrinfo", _resolve_to("10.20.30.40")):
                with pytest.raises(UrlValidationError):
                    url_guard.validate_url(
                        "http://keycloak.internal/token",
                        profile=url_guard.CREDENTIALED_OAUTH_PROFILE,
                    )

    def test_trusted_idp_transport_pins_to_resolved_ip(self):
        with patch.object(
            url_guard,
            "settings",
            _settings(egress_oauth_trusted_idp_hosts="keycloak.internal"),
        ):
            with patch.object(url_guard.socket, "getaddrinfo", _resolve_to("10.20.30.40")):
                transport = url_guard.GuardedAsyncTransport(
                    guard_profile=url_guard.CREDENTIALED_OAUTH_PROFILE
                )
                pinned = transport._pin_request(
                    httpx.Request("POST", "https://keycloak.internal/token")
                )
        assert pinned.url.host == "10.20.30.40"
        assert pinned.headers["Host"] == "keycloak.internal"

    def test_skill_allowlist_cannot_relax_oauth_token_target(self):
        with patch.object(
            url_guard,
            "settings",
            _settings(github_extra_hosts="token.internal"),
        ):
            with patch.object(url_guard.socket, "getaddrinfo", _resolve_to("10.0.0.8")):
                with pytest.raises(UrlValidationError):
                    url_guard.validate_url(
                        "https://token.internal/oauth/token",
                        profile=url_guard.CREDENTIALED_OAUTH_PROFILE,
                    )

    def test_proxy_allowlists_cannot_relax_oauth_token_target(self):
        with patch.object(
            url_guard,
            "settings",
            _settings(
                ssrf_allowed_hosts="token.internal",
                ssrf_allowed_cidrs="10.0.0.0/8",
            ),
        ):
            with patch.object(url_guard.socket, "getaddrinfo", _resolve_to("10.0.0.8")):
                with pytest.raises(UrlValidationError):
                    url_guard.validate_url(
                        "https://token.internal/oauth/token",
                        profile=url_guard.CREDENTIALED_OAUTH_PROFILE,
                    )

    def test_transport_rejects_http_even_for_public_host(self):
        transport = url_guard.GuardedAsyncTransport(
            guard_profile=url_guard.CREDENTIALED_OAUTH_PROFILE
        )
        with pytest.raises(UrlValidationError):
            transport._pin_request(httpx.Request("POST", "http://93.184.216.34/token"))


class TestEntraGraphProfile:
    """Only the configured Graph fetch hostname may gain private-IP trust."""

    def test_default_is_public_only_https_and_credential_bearing(self, monkeypatch):
        monkeypatch.delenv("ENTRA_GRAPH_BASE_URL", raising=False)
        profile = url_guard.ENTRA_GRAPH_PROFILE
        assert profile.name == "entra-graph"
        assert profile.require_https is True
        assert profile.credential_bearing is True
        assert profile.allowlist_factory().hosts == frozenset()
        assert profile.allowlist_factory().cidrs == ()
        with patch.object(url_guard.socket, "getaddrinfo", _resolve_to("93.184.216.34")):
            assert url_guard.validate_url(
                "https://graph.microsoft.com/v1.0/me/transitiveMemberOf", profile=profile
            ) == ["93.184.216.34"]
        with patch.object(url_guard.socket, "getaddrinfo", _resolve_to("10.20.30.40")):
            with pytest.raises(UrlValidationError):
                url_guard.validate_url("https://graph.microsoft.com/v1.0/me", profile=profile)

    def test_configured_private_literal_is_not_trusted_proxy_hostname(self, monkeypatch):
        monkeypatch.setenv("ENTRA_GRAPH_BASE_URL", "https://10.20.30.40")
        with pytest.raises(UrlValidationError):
            url_guard.validate_url(
                "https://10.20.30.40/v1.0/me", profile=url_guard.ENTRA_GRAPH_PROFILE
            )

    def test_only_exact_explicit_proxy_host_may_resolve_private(self, monkeypatch):
        monkeypatch.setenv("ENTRA_GRAPH_BASE_URL", "https://graph.proxy.example.com")
        with patch.object(url_guard.socket, "getaddrinfo", _resolve_to("10.20.30.40")):
            assert url_guard.validate_url(
                "https://graph.proxy.example.com/v1.0/me/transitiveMemberOf",
                profile=url_guard.ENTRA_GRAPH_PROFILE,
            ) == ["10.20.30.40"]
            for host in (
                "other.proxy.example.com",
                "evil.graph.proxy.example.com",
                "graph.proxy.example.com.evil.net",
            ):
                with pytest.raises(UrlValidationError):
                    url_guard.validate_url(
                        f"https://{host}/v1.0/me", profile=url_guard.ENTRA_GRAPH_PROFILE
                    )

        with patch.object(url_guard.socket, "getaddrinfo", _resolve_to("93.184.216.34")):
            assert url_guard.validate_url(
                "https://graph.microsoft.com/v1.0/me", profile=url_guard.ENTRA_GRAPH_PROFILE
            ) == ["93.184.216.34"]

    def test_dod_graph_native_fetch_remains_public_only(self, monkeypatch):
        monkeypatch.setenv("ENTRA_GRAPH_BASE_URL", "https://dod-graph.microsoft.us")
        profile = url_guard.ENTRA_GRAPH_PROFILE
        with patch.object(url_guard.socket, "getaddrinfo", _resolve_to("93.184.216.34")):
            assert url_guard.validate_url(
                "https://dod-graph.microsoft.us/v1.0/me", profile=profile
            ) == ["93.184.216.34"]
        with patch.object(url_guard.socket, "getaddrinfo", _resolve_to("10.20.30.40")):
            with pytest.raises(UrlValidationError):
                url_guard.validate_url("https://dod-graph.microsoft.us/v1.0/me", profile=profile)

    def test_wildcard_proxy_configuration_never_trusts_private_subdomains(self, monkeypatch):
        monkeypatch.setenv("ENTRA_GRAPH_BASE_URL", "https://*.proxy.example.com")
        with patch.object(url_guard.socket, "getaddrinfo", _resolve_to("10.20.30.40")):
            with pytest.raises(UrlValidationError):
                url_guard.validate_url(
                    "https://graph.proxy.example.com/v1.0/me",
                    profile=url_guard.ENTRA_GRAPH_PROFILE,
                )

    def test_proxy_rejects_mixed_public_and_metadata_dns_answers(self, monkeypatch):
        monkeypatch.setenv("ENTRA_GRAPH_BASE_URL", "https://graph.proxy.example.com")
        with patch.object(
            url_guard.socket, "getaddrinfo", _resolve_to("10.20.30.40", "169.254.169.254")
        ):
            with pytest.raises(UrlValidationError):
                url_guard.validate_url(
                    "https://graph.proxy.example.com/v1.0/me",
                    profile=url_guard.ENTRA_GRAPH_PROFILE,
                )

    def test_proxy_trust_never_comes_from_other_allowlists_or_cidrs(self, monkeypatch):
        monkeypatch.delenv("ENTRA_GRAPH_BASE_URL", raising=False)
        with patch.object(
            url_guard,
            "settings",
            _settings(
                ssrf_allowed_hosts="graph.proxy.example.com", ssrf_allowed_cidrs="10.0.0.0/8"
            ),
        ):
            with patch.object(url_guard.socket, "getaddrinfo", _resolve_to("10.20.30.40")):
                with pytest.raises(UrlValidationError):
                    url_guard.validate_url(
                        "https://graph.proxy.example.com/v1.0/me",
                        profile=url_guard.ENTRA_GRAPH_PROFILE,
                    )

    def test_generic_proxy_cidr_does_not_extend_graph_private_hostname(self, monkeypatch):
        monkeypatch.setenv("ENTRA_GRAPH_BASE_URL", "https://graph.proxy.example.com")
        with patch.object(url_guard, "settings", _settings(ssrf_allowed_cidrs="10.0.0.0/8")):
            with patch.object(url_guard.socket, "getaddrinfo", _resolve_to("10.20.30.40")):
                with pytest.raises(UrlValidationError):
                    url_guard.validate_url(
                        "https://other.example.com/v1.0/me",
                        profile=url_guard.ENTRA_GRAPH_PROFILE,
                    )

    @pytest.mark.parametrize(
        "ip", ["169.254.169.254", "169.254.170.2", "100.100.100.200", "fd00:ec2::254"]
    )
    def test_configured_proxy_cannot_resolve_to_metadata(self, monkeypatch, ip):
        monkeypatch.setenv("ENTRA_GRAPH_BASE_URL", "https://graph.proxy.example.com")
        with patch.object(url_guard.socket, "getaddrinfo", _resolve_to(ip)):
            with pytest.raises(UrlValidationError):
                url_guard.validate_url(
                    "https://graph.proxy.example.com/v1.0/me",
                    profile=url_guard.ENTRA_GRAPH_PROFILE,
                )

    def test_configured_proxy_rejects_plaintext_even_when_private_trusted(self, monkeypatch):
        monkeypatch.setenv("ENTRA_GRAPH_BASE_URL", "https://graph.proxy.example.com")
        with patch.object(url_guard.socket, "getaddrinfo", _resolve_to("10.20.30.40")):
            with pytest.raises(UrlValidationError):
                url_guard.validate_url(
                    "http://graph.proxy.example.com/v1.0/me", profile=url_guard.ENTRA_GRAPH_PROFILE
                )

    def test_configured_proxy_transport_pins_private_ip_preserving_host_and_sni(self, monkeypatch):
        monkeypatch.setenv("ENTRA_GRAPH_BASE_URL", "https://graph.proxy.example.com")
        with patch.object(url_guard.socket, "getaddrinfo", _resolve_to("10.20.30.40")):
            pinned = url_guard.GuardedAsyncTransport(
                guard_profile=url_guard.ENTRA_GRAPH_PROFILE
            )._pin_request(httpx.Request("GET", "https://graph.proxy.example.com/v1.0/me"))
        assert pinned.url.host == "10.20.30.40"
        assert pinned.headers["Host"] == "graph.proxy.example.com"
        assert pinned.extensions["sni_hostname"] == "graph.proxy.example.com"


class TestEgressUpstreamProfile:
    """The egress-injected proxy hop pins to the resolved IP and permits private /
    hostname-private MCP upstreams, but never metadata/credential endpoints."""

    def test_profile_is_settings_free_and_allows_private(self):
        profile = url_guard.EGRESS_UPSTREAM_PROFILE
        allowlist = profile.allowlist_factory()  # must not touch registry settings
        assert profile.name == "egress-upstream"
        assert profile.allow_private is True
        assert profile.require_https is False
        assert allowlist.hosts == frozenset() and allowlist.cidrs == ()

    def test_private_upstream_is_pinned_not_blocked(self):
        # An internal MCP server resolving to a private IP stays reachable, and
        # the connection is pinned to that resolved IP (rebinding-safe).
        with patch.object(url_guard.socket, "getaddrinfo", _resolve_to("10.0.0.5")):
            transport = url_guard.GuardedAsyncTransport(
                guard_profile=url_guard.EGRESS_UPSTREAM_PROFILE
            )
            pinned = transport._pin_request(httpx.Request("POST", "http://internal-mcp:8003/mcp"))
        assert pinned.url.host == "10.0.0.5"
        assert pinned.headers["Host"] == "internal-mcp:8003"

    def test_metadata_literal_is_blocked_even_with_allow_private(self):
        transport = url_guard.GuardedAsyncTransport(guard_profile=url_guard.EGRESS_UPSTREAM_PROFILE)
        with pytest.raises(UrlValidationError):
            transport._pin_request(
                httpx.Request("POST", "http://169.254.169.254/latest/meta-data/")
            )

    def test_credential_endpoint_literal_is_blocked(self):
        # ECS task-credential endpoint: hard-denied regardless of allow_private.
        transport = url_guard.GuardedAsyncTransport(guard_profile=url_guard.EGRESS_UPSTREAM_PROFILE)
        with pytest.raises(UrlValidationError):
            transport._pin_request(httpx.Request("POST", "http://169.254.170.2/creds"))

    def test_rebind_to_metadata_is_defeated(self):
        # allow_private permits private unicast, but a rebind to the metadata IP
        # is still blocked at connect time.
        with patch.object(url_guard.socket, "getaddrinfo", _resolve_to("169.254.169.254")):
            transport = url_guard.GuardedAsyncTransport(
                guard_profile=url_guard.EGRESS_UPSTREAM_PROFILE
            )
            with pytest.raises(UrlValidationError):
                transport._pin_request(httpx.Request("POST", "http://rebind.example/mcp"))


class TestProxyProfilePrivateTargetToggle:
    def test_bool_relaxes_private_but_not_credential_endpoints(self):
        settings = _settings(gateway_proxy_allow_private_targets=True)
        with patch.object(url_guard, "settings", settings):
            assert url_guard.validate_url(
                "http://10.0.0.5/x", profile=url_guard.PROXY_PROFILE, resolve=False
            ) == ["10.0.0.5"]
            for target in (
                "http://169.254.169.254/x",
                "http://169.254.170.2/x",
                "http://[fd00:ec2::254]/x",
                "http://[fd00:ec2::23]/x",
            ):
                with pytest.raises(UrlValidationError):
                    url_guard.validate_url(target, profile=url_guard.PROXY_PROFILE, resolve=False)

    def test_bool_does_not_relax_noncredential_link_local(self):
        settings = _settings(gateway_proxy_allow_private_targets=True)
        with patch.object(url_guard, "settings", settings):
            with pytest.raises(UrlValidationError):
                url_guard.validate_url(
                    "http://169.254.10.10/x",
                    profile=url_guard.PROXY_PROFILE,
                    resolve=False,
                )
