import asyncio
import hashlib
import ipaddress
import json
import logging
import math
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import ParseResult, urlparse

import httpx

from registry.auth.openapi_mcp_sync import ADMISSION_HEADER
from registry.auth.proxied_token import _api_auth_request_enabled
from registry.auth.resource_binding import INVALID_VERSION_SENTINEL
from registry.common.log_redaction import redact_url
from registry.common.mcp_apps_ui_domain import (
    claude_ui_domain,
    gateway_public_origins,
)
from registry.common.request_origin import origin_of_url
from registry.constants import (
    REGISTRY_CONSTANTS,
    RESERVED_CUSTOM_HEADER_NAMES,
    DeploymentType,
    HealthStatus,
)
from registry.core.mcp_apps import (
    count_mcp_app_tools,
    stored_ui_resource_uri,
)
from registry.egress_auth.upstream_binding import registered_versions, selected_upstream
from registry.exceptions import UrlValidationError
from registry.schemas.proxy_mixin import _assert_egress_allowed, build_proxy_client_path
from registry.services.server_scan_hold import route_scan_pending
from registry.utils.path_utils import make_version_id
from registry.utils.tool_annotations import stored_tool_metadata
from registry.utils.tool_schema import (
    mcp_input_schema as _ensure_mcp_compliant_schema,
)
from registry.utils.tool_schema import stored_input_schema
from registry.utils.url_guard import (
    is_builtin_airegistry_tools_target,
    validate_proxy_pass_url,
    validate_server_path,
)

from .config import (
    Settings,
    settings,
)
from .metrics import (
    GATEWAY_GENERIC_BLOCKS_DROPPED,
    NGINX_CONFIG_WRITES,
    NGINX_UPDATES_SKIPPED,
)

logger = logging.getLogger(__name__)


# Header values that always select a server's ACTIVE version.
_ACTIVE_VERSION_SELECTORS: tuple[str, ...] = ("", "latest")
# Default label of an active version document without one (historical behavior).
_DEFAULT_ACTIVE_VERSION_LABEL: str = "v1.0.0"


@dataclass(frozen=True)
class _VersionRoute:
    """One selectable version of a registered server.

    ``version_id`` is ``""`` for the active document and the linked document id
    (``/<path>:<label>``) otherwise -- the value signed as the token's version.
    """

    label: str
    version_id: str
    server: dict


# Replaced in the rendered virtual blocks by ``_virtual_config_generation``.
VS_CONFIG_GENERATION_PLACEHOLDER: str = "__VS_CONFIG_GENERATION__"


def _virtual_config_generation(
    virtual_blocks: str,
) -> str:
    """Deterministic id of the rendered virtual routing locations.

    Hashes only the rendered internal/virtual locations: the Lua mapping cache
    must turn over exactly when the set of locations a cached mapping can name
    changes. Deterministic (not a random per-render token), and blind to
    non-routing fields such as ratings, so re-rendering does not diff the config
    and trigger a reload.
    """
    return hashlib.sha256(virtual_blocks.encode()).hexdigest()[:16]


# Default mode applied to a fresh nginx config file when no destination
# exists yet. Subsequent writes preserve whatever mode the destination
# currently has so an operator's chmod isn't silently reverted.
DEFAULT_NGINX_CONFIG_MODE: int = 0o644

# Route prefix under which enabled A2A agents are reverse-proxied through the
# gateway. An agent registered at path "/flight-booking-agent" is
# reachable at "{ROOT_PATH}/agent/flight-booking-agent/".
AGENT_ROUTE_PREFIX: str = "/agent"

# First path segments that nginx owns as reverse-proxy namespaces: A2A agents
# ("/agent/<agent>/"), virtual MCP servers ("/virtual/<server>/") and gateway
# REST and skill endpoints ("/gateway/rest-endpoint/<id>/",
# "/gateway/skill/<skill>/"). The registry serves no route of its own under
# these, so a request for one that reaches the app means nginx had no matching
# location block for it.
PROXY_ROUTE_PREFIXES: frozenset[str] = frozenset(
    {AGENT_ROUTE_PREFIX.strip("/"), "virtual", "gateway"}
)

# Exact-match locations the bundled templates (docker/nginx_rev_proxy_*.conf)
# declare themselves, without their {{ROOT_PATH}} prefix. A root-endpoint
# server's bare-path `location =` block must never duplicate one: nginx refuses
# to load a config with two identical exact-match locations, so a single server
# registered at such a path would take the whole gateway config down.
TEMPLATE_EXACT_LOCATIONS: frozenset[str] = frozenset(
    {
        "/502.html",
        "/_egress_internal/egress-token",
        "/_egress_internal/generic-upstream-headers",
        "/api/auth/me",
        "/favicon.ico",
        "/oauth2/egress/callback",
        "/validate",
    }
)

# Agent path and backend url come from registry data and are interpolated into
# nginx directive positions, so they must be validated to prevent config
# injection (e.g. "}", ";", newlines breaking out of the location block).
_NGINX_AGENT_PATH_SAFE = re.compile(r"^[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)*$")
# The path segment also accepts percent-encoded octets (%XX), because a Bedrock
# AgentCore runtime url embeds a percent-encoded ARN:
#   https://bedrock-agentcore.{region}.amazonaws.com/runtimes/{encoded-ARN}/invocations
# (built by cli/agentcore/models.py::build_invocation_url). Rejecting those made
# every AgentCore A2A agent unroutable through the gateway.
#
# Only a COMPLETE triplet is allowed -- `%` must be followed by exactly two hex
# digits -- so a bare or truncated `%` still fails. That keeps the anti-injection
# guarantee: no unescaped `%` can reach an nginx directive position, and the
# characters that would break out of the location block (`}`, `;`, whitespace,
# newlines) remain excluded because they are not hex digits.
_NGINX_AGENT_URL_SAFE = re.compile(
    r"^https?://[A-Za-z0-9.\-]+(?::\d+)?(?:/(?:[A-Za-z0-9._~\-/]|%[0-9A-Fa-f]{2})*)?$"
)


# Directory virtual_router.lua reads the per-virtual-server mapping JSON from.
VIRTUAL_MAPPINGS_DIR: Path = Path("/etc/nginx/lua/virtual_mappings")


# Request headers the /_vs_backend location must not relay to a
# registrant-controlled backend. The set is derived from the canonical
# RESERVED_CUSTOM_HEADER_NAMES denylist, so a header added there is stripped
# here too. Two groups are carved out:
#   - framing headers that nginx manages or the location sets itself
#     (Host, Accept, Content-Type); clearing them would break the request.
#   - X-User / X-Username, which the location re-sets from the values
#     virtual_router.lua copied from the validated identity.
# Everything else (ingress credentials, the gateway's signed internal tokens,
# internal routing/identity headers, client-IP/forwarding headers) is cleared.
_VS_BACKEND_FRAMING_HEADERS: frozenset[str] = frozenset(
    {
        "content-type",
        "content-length",
        "accept",
        "host",
        "connection",
        "keep-alive",
        "te",
        "trailer",
        "transfer-encoding",
        "upgrade",
    }
)
_VS_BACKEND_RESET_IDENTITY_HEADERS: frozenset[str] = frozenset({"x-user", "x-username"})
_VS_BACKEND_STRIPPED_HEADERS: frozenset[str] = (
    RESERVED_CUSTOM_HEADER_NAMES - _VS_BACKEND_FRAMING_HEADERS - _VS_BACKEND_RESET_IDENTITY_HEADERS
)
# Every virtual backend location proxies to the auth server's /mcp-proxy hop,
# which strips the caller's credentials itself (_forward_headers) and needs them
# to do its job: the OBO exchange reads the ingress bearer, and the built-in
# registry tools get it relayed. The signed hop token and the registration
# headers this location sets are its inputs. Every other reserved header is
# cleared here, so the hop cannot relay it to a registrant's backend.
_VS_MCP_PROXY_HOP_INPUT_HEADERS: frozenset[str] = frozenset(
    {
        "authorization",
        "x-authorization",
        "x-internal-token",
        "x-registered-server-path",
        "x-registered-route-mode",
        "x-upstream-url",
    }
)
_VS_MCP_PROXY_CLEARED_HEADERS: frozenset[str] = (
    _VS_BACKEND_STRIPPED_HEADERS - _VS_MCP_PROXY_HOP_INPUT_HEADERS
)


# Headroom added on top of the auth-server mcp-proxy hop's own upstream timeout
# (MCP_PROXY_TIMEOUT) when deriving nginx's proxy_read_timeout for the
# /mcp-proxy/ location blocks. nginx must outlive the inner hop so a
# slow-but-progressing upstream is severed by auth-server (clean 504 "Upstream
# MCP server timed out") rather than by nginx. The default upstream timeout
# (30s) yields 60s here, matching nginx's historical implicit default for these
# blocks, so behavior is unchanged unless MCP_PROXY_TIMEOUT is raised.
# Credit: derivation approach contributed by @go-faustino (PR #1321).
MCP_PROXY_NGINX_READ_TIMEOUT_BUFFER_SECONDS: int = 30


# Largest MCP request body nginx accepts, and how much of it nginx keeps in memory.
# capture_body.lua copies the body into the X-Body header for /validate. A body
# larger than client_body_buffer_size is written to a temp file, Lua cannot read it,
# and /validate refuses it (413), which auth_request turns into a bare 500. nginx's
# default buffer is far below its default 1m maximum, so any tools/call with more
# than about 10 KB of arguments failed. Keeping the buffer equal to the maximum
# means every accepted body can be authorized. 1m is nginx's default
# client_max_body_size, so the largest accepted body does not change.
# docker/auth-entrypoint.sh sizes uvicorn's header limit to fit an X-Body this big.
MCP_MAX_REQUEST_BODY_SIZE: str = "1m"
_MCP_BODY_CAPTURE_SIZE_DIRECTIVES: str = (
    f"        client_max_body_size {MCP_MAX_REQUEST_BODY_SIZE};\n"
    f"        client_body_buffer_size {MCP_MAX_REQUEST_BODY_SIZE};"
)


# DNS resolver for nginx upstreams that resolve at request time (bare hostnames
# such as docker-compose service names, and agent routes). NGINX_DNS_RESOLVER
# wins when set. Otherwise nginx uses the container's own nameservers from
# /etc/resolv.conf: Docker's embedded DNS (127.0.0.11) on Compose, the VPC
# resolver on ECS, kube-dns on Kubernetes. Public DNS is the last resort,
# because it cannot resolve any of those private names.
NGINX_DNS_RESOLVER_ENV: str = "NGINX_DNS_RESOLVER"
FALLBACK_NGINX_DNS_RESOLVER: str = "8.8.8.8 8.8.4.4"
RESOLV_CONF_PATH: str = "/etc/resolv.conf"
# glibc reads at most three nameserver lines, so nginx gets the same set.
MAX_RESOLV_CONF_NAMESERVERS: int = 3


# Minimum sane prefix length for a TRUSTED_REAL_IP_CIDRS entry. A prefix shorter
# than this (e.g. 0.0.0.0/1, 10.0.0.0/4) trusts an implausibly large peer range
# for a proxy subnet and edges toward the catch-all footgun, so we warn (but still
# honour it — unlike a /0, which is rejected outright). IPv4-scale; IPv6 prefixes
# are compared on their IPv4-equivalent host-bit width so a normal /48–/64 proxy
# subnet does not trip the warning.
MIN_TRUSTED_REAL_IP_PREFIXLEN_V4: int = 8
MIN_TRUSTED_REAL_IP_PREFIXLEN_V6: int = 32


# TLS trust for the nginx -> IdP runtime reverse proxies.
#
# The gateway reverse-proxies IdP front-channel endpoints (PingFederate's /as/,
# /pf/, /ext/, /idp/, /assets/, /.well-known/openid-configuration; Keycloak's
# /keycloak/, /realms/, /resources/) that carry the token exchange, JWKS, and
# OIDC discovery. When the upstream URL is https, upstream certificate
# verification MUST be ON (fail closed): a MITM between nginx and the IdP that
# could present an untrusted cert would be able to substitute JWKS (forge
# tokens) or intercept the token exchange, an authentication bypass for every
# user of that IdP. A private/self-signed IdP runtime certificate is trusted
# explicitly by pointing the IdP's CA-bundle env var at the PEM file that signed
# it, NOT by disabling verification. The default path lives under the certs
# mount so a private-CA deployment only has to drop the bundle in place. This
# code path NEVER emits ``proxy_ssl_verify off``.
_PINGFEDERATE_CA_BUNDLE_ENV: str = "PINGFEDERATE_CA_BUNDLE"
_PINGFEDERATE_CA_BUNDLE_DEFAULT: str = "/etc/nginx/certs/pingfederate-ca.pem"

_KEYCLOAK_CA_BUNDLE_ENV: str = "KEYCLOAK_CA_BUNDLE"
_KEYCLOAK_CA_BUNDLE_DEFAULT: str = "/etc/nginx/certs/keycloak-ca.pem"

# Depth of the certificate chain nginx will verify for an IdP upstream.
# 2 accommodates a leaf signed by an intermediate under the supplied root.
_IDP_SSL_VERIFY_DEPTH: int = 2


def _mcp_connector_origin() -> str:
    """Return the public origin nginx joins with $request_uri for MCP Apps.

    The registry's REGISTRY_URL is public on every deployment surface, while
    the auth server's may name an internal Helm service, so nginx builds the
    connector URL from the registry's value. When REGISTRY_URL is not set the
    field still holds its built-in default (http://localhost:8000), which no
    client connects to; return nothing then, so the gateway leaves the page's
    ui.domain alone instead of rewriting it to the hash of a localhost URL.

    Returns:
        An origin such as "https://gateway.example.com", or "" when
        REGISTRY_URL is unset or is not an absolute http or https URL.
    """
    registry_url = settings.registry_url
    if registry_url == Settings.model_fields["registry_url"].default:
        return ""
    if not origin_of_url(registry_url):
        return ""
    parsed = urlparse(registry_url)
    return f"{parsed.scheme}://{parsed.netloc}"


def _resolve_ca_bundle(
    env_var: str,
    default_path: str,
) -> str:
    """Resolve a CA bundle path used to verify an IdP upstream certificate.

    Reads ``env_var`` and falls back to a documented default under the nginx
    certs mount. The value is only consumed when the IdP upstream scheme is
    https; it is not validated for existence here because the file lives in the
    nginx container's filesystem (a different mount than the registry process),
    and ``nginx -t`` / nginx startup is the authoritative check. Verification
    stays ON regardless, so a missing/unreadable bundle makes nginx reject the
    upstream cert (fail closed) rather than trusting anything.

    Args:
        env_var: Environment variable naming the PEM CA bundle path.
        default_path: Fallback path used when the env var is unset/empty.

    Returns:
        Absolute path to the PEM CA bundle for the IdP upstream.
    """
    configured = os.environ.get(env_var, "").strip()
    return configured or default_path


def _render_idp_proxy_ssl(
    idp_label: str,
    base_url_env: str,
    scheme: str,
    host: str,
    ca_bundle: str,
) -> str:
    """Render an IdP reverse-proxy ``proxy_ssl`` directive block (fail closed).

    Shared renderer for every IdP upstream ``{{*_PROXY_SSL}}`` placeholder.
    Behavior is gated on the upstream scheme:

    - https: emit fail-closed TLS verification -- ``proxy_ssl_verify on`` plus a
      trusted CA bundle, verify depth, and SNI/hostname pinning against the
      configured upstream host. This is what closes the MITM/auth-bypass hole;
      the result is NEVER ``proxy_ssl_verify off``.
    - http: there is no TLS to verify, so emit only an explanatory comment. Note
      that plaintext to the IdP is itself an insecure-transport concern
      (documented for operators), but this function must not silently weaken the
      https path to accommodate it.

    Args:
        idp_label: Human-readable IdP name for log/comment text (e.g. "Keycloak").
        base_url_env: Name of the env var that supplies the upstream URL, used in
            the plaintext-warning remediation hint.
        scheme: Upstream scheme parsed from the IdP base URL.
        host: Upstream hostname parsed from the IdP base URL, used for SNI and
            certificate hostname verification.
        ca_bundle: PEM CA bundle path nginx trusts for the upstream cert.

    Returns:
        The nginx directive text (indented to sit inside a ``location`` block)
        that replaces the corresponding ``{{*_PROXY_SSL}}`` placeholder.
    """
    if scheme != "https":
        logger.warning(
            "%s upstream scheme is '%s' (not https); nginx will proxy the IdP "
            "token/JWKS/discovery traffic in plaintext. TLS verification does not "
            "apply. Set %s to an https:// URL to secure this hop.",
            idp_label,
            scheme,
            base_url_env,
        )
        # http upstream: nothing to verify. Keep a placeholder line so the
        # rendered location block stays syntactically valid.
        return f"# proxy_ssl_verify not applicable: {idp_label} upstream is http (plaintext)"

    logger.info(
        "%s upstream is https; enforcing proxy_ssl_verify on with CA bundle '%s' "
        "and hostname pinning to '%s'.",
        idp_label,
        ca_bundle,
        host,
    )
    return (
        "proxy_ssl_verify on;\n"
        f"        proxy_ssl_verify_depth {_IDP_SSL_VERIFY_DEPTH};\n"
        f"        proxy_ssl_trusted_certificate {ca_bundle};\n"
        "        proxy_ssl_server_name on;\n"
        f"        proxy_ssl_name {host};"
    )


def _resolve_pingfederate_ca_bundle() -> str:
    """Resolve the CA bundle path used to verify the PingFederate upstream cert.

    Reads ``PINGFEDERATE_CA_BUNDLE`` and falls back to a documented default under
    the nginx certs mount. See :func:`_resolve_ca_bundle` for the fail-closed
    rationale.

    Returns:
        Absolute path to the PEM CA bundle for the PingFederate upstream.
    """
    return _resolve_ca_bundle(_PINGFEDERATE_CA_BUNDLE_ENV, _PINGFEDERATE_CA_BUNDLE_DEFAULT)


def _resolve_keycloak_ca_bundle() -> str:
    """Resolve the CA bundle path used to verify the Keycloak upstream cert.

    Reads ``KEYCLOAK_CA_BUNDLE`` and falls back to a documented default under the
    nginx certs mount. See :func:`_resolve_ca_bundle` for the fail-closed
    rationale.

    Returns:
        Absolute path to the PEM CA bundle for the Keycloak upstream.
    """
    return _resolve_ca_bundle(_KEYCLOAK_CA_BUNDLE_ENV, _KEYCLOAK_CA_BUNDLE_DEFAULT)


def _render_pingfederate_proxy_ssl(
    pf_scheme: str,
    pf_host: str,
) -> str:
    """Render the ``{{PINGFEDERATE_PROXY_SSL}}`` directive block (fail closed).

    Thin wrapper over :func:`_render_idp_proxy_ssl` for the PingFederate
    front-channel locations. For an https upstream it enforces
    ``proxy_ssl_verify on`` with a trusted CA bundle and SNI/hostname pinning;
    for an http upstream it emits only a comment and never
    ``proxy_ssl_verify off``.

    Args:
        pf_scheme: Upstream scheme parsed from ``PINGFEDERATE_BASE_URL``.
        pf_host: Upstream hostname parsed from ``PINGFEDERATE_BASE_URL``, used for
            SNI and certificate hostname verification.

    Returns:
        The nginx directive text that replaces every ``{{PINGFEDERATE_PROXY_SSL}}``
        placeholder.
    """
    return _render_idp_proxy_ssl(
        idp_label="PingFederate",
        base_url_env="PINGFEDERATE_BASE_URL",
        scheme=pf_scheme,
        host=pf_host,
        ca_bundle=_resolve_pingfederate_ca_bundle(),
    )


def _render_keycloak_proxy_ssl(
    keycloak_scheme: str,
    keycloak_host: str,
) -> str:
    """Render the ``{{KEYCLOAK_PROXY_SSL}}`` directive block (fail closed).

    Thin wrapper over :func:`_render_idp_proxy_ssl` for the Keycloak
    reverse-proxy locations (``/realms/<realm>/``, ``/keycloak/realms/<realm>/``,
    ``/resources/``) that carry Keycloak's JWKS, token, and OIDC discovery
    traffic. The shipped default
    upstream is in-cluster ``http://keycloak:8080`` (plaintext, no verification
    to perform), but when an operator points ``KEYCLOAK_URL`` at an https endpoint
    this enforces ``proxy_ssl_verify on`` with a trusted CA bundle and
    SNI/hostname pinning. It never emits ``proxy_ssl_verify off``.

    Args:
        keycloak_scheme: Upstream scheme parsed from ``KEYCLOAK_URL``.
        keycloak_host: Upstream hostname parsed from ``KEYCLOAK_URL``, used for SNI
            and certificate hostname verification.

    Returns:
        The nginx directive text that replaces every ``{{KEYCLOAK_PROXY_SSL}}``
        placeholder.
    """
    return _render_idp_proxy_ssl(
        idp_label="Keycloak",
        base_url_env="KEYCLOAK_URL",
        scheme=keycloak_scheme,
        host=keycloak_host,
        ca_bundle=_resolve_keycloak_ca_bundle(),
    )


# Keycloak realm names accepted into the nginx config. The realm becomes part of
# a location path and a proxy_pass URI, so anything outside this set could
# change the directive. Keycloak allows more characters; a realm outside this
# set is refused rather than escaped.
_KEYCLOAK_REALM_SAFE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


def _resolve_keycloak_realm_for_nginx(
    realm: str | None,
) -> str:
    """Return the gateway realm name to render into the Keycloak locations.

    nginx proxies only ``/realms/<realm>/`` (plus Keycloak's static
    ``/resources/``); every other Keycloak path returns 404. ``master`` is
    refused because it holds the Keycloak admin account and must never be the
    gateway realm.

    Args:
        realm: The configured realm (the ``KEYCLOAK_REALM`` environment variable).

    Returns:
        The validated realm name.

    Raises:
        ValueError: If the realm is empty, not in the safe character set, or
            ``master``. Config generation fails closed on this error.
    """
    value = realm.strip() if isinstance(realm, str) else ""
    if not _KEYCLOAK_REALM_SAFE.match(value):
        raise ValueError(
            f"KEYCLOAK_REALM {value!r} is not a valid gateway realm for the nginx "
            "config: use letters, digits, '-' or '_' (max 64 characters)"
        )
    if value.lower() == "master":
        raise ValueError(
            "KEYCLOAK_REALM must not be 'master': the master realm holds the "
            "Keycloak admin account and is never proxied by the gateway"
        )
    return value


def _parse_keycloak_proxy_url(value: str, setting: str) -> ParseResult:
    """Validate a configured URL before interpolating it into nginx directives."""
    if not value or re.search(r"[\s\\\"'${};]", value):
        raise ValueError(f"{setting} must be an absolute HTTP(S) URL without nginx metacharacters")
    parsed = urlparse(value)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
        or parsed.params
        or not re.fullmatch(r"[A-Za-z0-9.\-:\[\]]+", parsed.netloc)
    ):
        raise ValueError(f"{setting} must be an absolute HTTP(S) URL without credentials or query")
    # Accessing .port also rejects invalid/out-of-range ports, rather than
    # silently connecting to a different endpoint.
    if parsed.port == 0:
        raise ValueError(f"{setting} port must be between 1 and 65535")
    path = parsed.path.rstrip("/")
    if path and (
        not re.fullmatch(r"(?:/[A-Za-z0-9._~-]+)+", path)
        or any(segment in {".", ".."} for segment in path.split("/"))
    ):
        raise ValueError(f"{setting} path must contain only literal URL path segments")
    return parsed._replace(path=path)


def _render_keycloak_proxy_config(
    template: str,
    upstream_url: str,
    external_url: str,
    realm: str,
) -> str:
    """Pin public origin and preserve root/alias routes for a Keycloak base path."""
    upstream = _parse_keycloak_proxy_url(upstream_url, "KEYCLOAK_URL")
    public = _parse_keycloak_proxy_url(external_url, "KEYCLOAK_EXTERNAL_URL")
    realm = _resolve_keycloak_realm_for_nginx(realm)
    upstream_host = upstream.hostname
    if upstream_host is None:
        raise ValueError("KEYCLOAK_URL must include a hostname")

    if public.path and public.path != "/keycloak":
        # A canonical prefix cannot take over an existing gateway namespace.
        # Check both ancestors and children, including ROOT_PATH-expanded and
        # generated locations. /keycloak is the dedicated supported alias.
        claimed_paths = {"/keycloak/"}
        for location in re.finditer(
            r"^\s*location\s+(?:(?:=|\^~)\s+)?(\S+)\s+\{",
            template,
            re.MULTILINE,
        ):
            path = location.group(1).replace("{{KEYCLOAK_REALM}}", realm)
            if path.startswith("/") and path != "/":
                claimed_paths.add(path.rstrip("/") + "/")
        public_path = public.path + "/"
        if any(
            public_path.startswith(path) or path.startswith(public_path) for path in claimed_paths
        ):
            raise ValueError(
                "KEYCLOAK_EXTERNAL_URL path conflicts with an existing gateway route; "
                "use the root, /keycloak, or an unused path prefix"
            )

    # Reuse the actual location bodies so prefix routes have exactly the same
    # TLS verification, headers and buffers as their root equivalents.
    prefixes = {"/keycloak", public.path} - {""}
    extra_locations = []
    for prefix in sorted(prefixes):
        if prefix != "/keycloak":
            extra_locations.append(f"location {prefix}/ {{ return 404; }}")
        for route in ("/realms/{{KEYCLOAK_REALM}}/", "/resources/"):
            if prefix == "/keycloak" and route.startswith("/realms/"):
                continue  # This alias is already present in both templates.
            block = re.search(
                r"    location " + re.escape(route) + r" \{\n.*?\n    \}",
                template,
                re.DOTALL,
            )
            if block:
                extra_locations.append(
                    block.group(0)
                    .strip()
                    .replace(f"location {route}", f"location {prefix}{route}", 1)
                )
    template = template.replace("{{KEYCLOAK_PREFIX_LOCATIONS}}", "\n\n    ".join(extra_locations))
    replacements = {
        "KEYCLOAK_SCHEME": upstream.scheme,
        "KEYCLOAK_HOST": f"[{upstream_host}]" if ":" in upstream_host else upstream_host,
        "KEYCLOAK_PORT": str(upstream.port or (443 if upstream.scheme == "https" else 80)),
        "KEYCLOAK_UPSTREAM_PATH": upstream.path,
        "KEYCLOAK_REALM": realm,
        "KEYCLOAK_PUBLIC_AUTHORITY": public.netloc,
        "KEYCLOAK_PUBLIC_SCHEME": public.scheme,
        "KEYCLOAK_PUBLIC_PORT": str(public.port or (443 if public.scheme == "https" else 80)),
        "KEYCLOAK_PROXY_SSL": _render_keycloak_proxy_ssl(upstream.scheme, upstream_host),
    }
    for name, value in replacements.items():
        template = template.replace("{{" + name + "}}", value)
    return template


def _resolve_mcp_proxy_read_timeout_seconds() -> int:
    """Resolve nginx's proxy_read_timeout (seconds) for MCP location blocks.

    Derived from the auth-server upstream timeout (``settings.mcp_proxy_timeout``
    / ``MCP_PROXY_TIMEOUT``) plus a fixed headroom buffer, so a single knob
    raises the whole proxy chain and the inner hop always times out first.
    Invalid values fall back to the 30s default (which becomes 60s with the
    buffer added).

    Returns:
        nginx proxy_read_timeout in whole seconds.
    """
    default_upstream = 30.0
    minimum_upstream = 1.0
    upstream = default_upstream
    try:
        value = getattr(settings, "mcp_proxy_timeout", None)
        if value is not None:
            upstream = max(float(value), minimum_upstream)
    except (TypeError, ValueError) as e:
        logger.debug(f"Invalid mcp_proxy_timeout, using default for nginx read timeout: {e}")
        upstream = default_upstream
    return int(math.ceil(upstream)) + MCP_PROXY_NGINX_READ_TIMEOUT_BUFFER_SECONDS


def _read_resolv_conf_nameservers(
    path: str,
) -> list[str]:
    """Read nameserver addresses from a resolv.conf file, formatted for nginx.

    Every value ends up inside the nginx config, so only literal IP addresses
    are kept: anything that does not parse as one is skipped. IPv6 addresses
    are wrapped in brackets, which nginx's resolver directive requires.
    Link-local IPv6 entries with a zone id (fe80::1%eth0) are skipped, because
    nginx cannot use them.

    Args:
        path: Path to the resolv.conf file.

    Returns:
        Up to MAX_RESOLV_CONF_NAMESERVERS addresses, in file order. Empty when
        the file is missing, unreadable, or lists no usable nameserver.
    """
    try:
        lines = Path(path).read_text().splitlines()
    except OSError as e:
        logger.debug(f"Cannot read {path} for nginx resolver: {e}")
        return []

    nameservers: list[str] = []
    for line in lines:
        fields = line.split()
        if len(fields) < 2 or fields[0] != "nameserver":
            continue
        try:
            address = ipaddress.ip_address(fields[1])
        except ValueError:
            logger.debug(f"Skipping non-IP nameserver entry in {path}: {fields[1]!r}")
            continue
        if address.version == 6:
            if address.scope_id:
                logger.debug(f"Skipping zone-scoped IPv6 nameserver in {path}: {fields[1]!r}")
                continue
            nameservers.append(f"[{address.compressed}]")
        else:
            nameservers.append(address.compressed)
        if len(nameservers) == MAX_RESOLV_CONF_NAMESERVERS:
            break
    return nameservers


def _get_nginx_dns_resolver() -> str:
    """Return the address list for nginx ``resolver`` directives.

    Order of precedence:
        1. NGINX_DNS_RESOLVER, when set to a non-blank value.
        2. The nameservers in /etc/resolv.conf, so nginx resolves names the same
           way the container itself does.
        3. FALLBACK_NGINX_DNS_RESOLVER (public DNS), with a warning, because it
           cannot resolve private names such as docker-compose service names.

    Returns:
        A space-separated address list, for example "127.0.0.11".
    """
    configured = os.environ.get(NGINX_DNS_RESOLVER_ENV, "").strip()
    if configured:
        return configured

    nameservers = _read_resolv_conf_nameservers(RESOLV_CONF_PATH)
    if nameservers:
        return " ".join(nameservers)

    logger.warning(
        f"No {NGINX_DNS_RESOLVER_ENV} set and no usable nameserver in "
        f"{RESOLV_CONF_PATH}; nginx falls back to public DNS "
        f"({FALLBACK_NGINX_DNS_RESOLVER}), which cannot resolve private hostnames"
    )
    return FALLBACK_NGINX_DNS_RESOLVER


def _render_real_ip_config() -> str:
    """Render nginx realip directives from the ``TRUSTED_REAL_IP_CIDRS`` env var.

    ``TRUSTED_REAL_IP_CIDRS`` is a comma-separated list of CIDRs (or bare IPs)
    identifying the trusted proxy hop(s) directly in front of nginx — typically
    the VPC/subnet CIDR an ALB's ENI lives in. When set, nginx recovers the real
    client IP from ``X-Forwarded-For`` for connections whose immediate peer falls
    in one of these ranges, so the audited client IP is the end user rather than
    the load balancer's internal address.

    Fails closed on bad input: each entry is validated as a well-formed network,
    and any malformed entry is dropped with a warning rather than emitting an
    invalid directive that would break nginx config generation. When the variable
    is unset or yields no valid entries, an EMPTY string is returned — no realip
    directives are emitted, which is the correct behaviour for edge deployments
    (compose / single host) where nginx's peer already IS the client.

    ``real_ip_recursive`` walks the forwarded chain right-to-left skipping the
    trusted CIDRs, stopping at the first untrusted address (the real client). It
    is emitted as ``on`` ONLY when more than one trusted CIDR is configured (a
    stacked-proxy topology, e.g. CloudFront in front of an ALB). For the common
    single-hop case (one ALB) recursion is left off: nginx takes the single
    right-most entry, which is what the one trusted proxy appended, and a spoofed
    left-most entry can never win. Recursion + an over-broad trusted range would
    let a client whose own source falls inside that range inject a left-most
    entry, so we don't enable it unless the topology actually needs it.

    Catch-all ranges (``0.0.0.0/0`` / ``::/0``) are rejected: they would make
    nginx trust EVERY peer and take the spoofable left-most XFF entry — a
    fail-open misconfiguration — so they are dropped with a warning like any other
    invalid entry. Narrow the trust to the load balancer's specific subnet(s).

    Returns:
        The nginx directive block (``set_real_ip_from`` lines + ``real_ip_header``
        + optional ``real_ip_recursive on``), or an empty string when no valid
        CIDRs are configured.
    """
    raw = os.environ.get("TRUSTED_REAL_IP_CIDRS", "").strip()
    if not raw:
        return ""

    valid_cidrs: list[str] = []
    for entry in raw.split(","):
        candidate = entry.strip()
        if not candidate:
            continue
        try:
            # strict=False so a host address (e.g. 10.1.3.39) is accepted as a
            # /32 rather than rejected for having host bits set.
            network = ipaddress.ip_network(candidate, strict=False)
        except ValueError:
            logger.warning("Ignoring malformed entry in TRUSTED_REAL_IP_CIDRS: %r", candidate)
            continue
        # Reject a catch-all range: trusting every peer defeats the guard and
        # makes the spoofable left-most XFF entry win (fail-open). prefixlen == 0
        # is 0.0.0.0/0 or ::/0.
        if network.prefixlen == 0:
            logger.warning(
                "Refusing catch-all range %r in TRUSTED_REAL_IP_CIDRS "
                "(would trust every peer); narrow it to the proxy's subnet",
                candidate,
            )
            continue
        # Warn (but honour) an implausibly broad, non-catch-all range. A proxy
        # subnet is realistically a /16-/28 (v4) or /48-/64 (v6); anything much
        # broader trusts far more peers than a real LB tier occupies and edges
        # toward the same spoofing risk as a catch-all.
        floor = (
            MIN_TRUSTED_REAL_IP_PREFIXLEN_V6
            if network.version == 6
            else MIN_TRUSTED_REAL_IP_PREFIXLEN_V4
        )
        if network.prefixlen < floor:
            logger.warning(
                "TRUSTED_REAL_IP_CIDRS entry %r is very broad (/%d); trusting this "
                "many peers is risky — narrow it to the proxy's actual subnet",
                candidate,
                network.prefixlen,
            )
        valid_cidrs.append(str(network))

    if not valid_cidrs:
        logger.warning(
            "TRUSTED_REAL_IP_CIDRS was set but contained no valid CIDRs; "
            "not emitting realip directives"
        )
        return ""

    logger.info("Configuring nginx realip trust for CIDRs: %s", ", ".join(valid_cidrs))
    lines = [f"set_real_ip_from {cidr};" for cidr in valid_cidrs]
    lines.append("real_ip_header X-Forwarded-For;")
    # Only recurse for stacked proxies (>1 trusted hop). A single trusted CIDR
    # needs no recursion — the right-most entry is the one that proxy appended.
    if len(valid_cidrs) > 1:
        lines.append("real_ip_recursive on;")
    return "\n".join(lines)


def _virtual_mcp_app_ui_domains(
    virtual_server_path: str,
) -> dict[str, list[str]]:
    """The Claude ui.domain each connector path of a virtual server must declare.

    An MCP App backend computes ``_meta.ui.domain`` from its own URL, but the
    client connected to the virtual server, so Claude refuses the page. The
    auth server corrects this on direct routes; a virtual server's backend hop
    does not pass through it, and the Lua router has no SHA-256. So the
    registry computes the values here and the router replaces the backend's on
    ``resources/read`` (see registry/common/mcp_apps_ui_domain.py).

    Returns:
        ``{request path: [domain for the preferred public origin, then one per
        other configured origin]}``, for the paths a client can connect at. An
        empty dict when no public origin is configured.
    """
    origins = gateway_public_origins()
    if not origins:
        return {}
    root_path = os.environ.get("ROOT_PATH", "").rstrip("/")
    base = root_path + "/" + virtual_server_path.strip("/")
    paths = [base, base + "/", base + "/mcp", base + "/mcp/"]
    return {path: [claude_ui_domain(origin + path) for origin in origins] for path in paths}


def _openapi_admission_directive(
    entity_path: str | None,
    registered_target: str | None,
    destination_url: str | None = None,
    indent: str = "        ",
) -> str:
    """The one nginx line that sets or clears the OpenAPI MCP admission marker.

    An OpenAPI MCP server's own location sends its slug's marker, which the
    openapi-mcp container requires on every hub call (issue #2022). Every other
    MCP location sends it empty, so nginx drops a client-supplied copy. The
    value is a hex digest, so it needs no escaping.
    """
    from ..services.openapi_ownership import admission_headers

    marker = admission_headers(entity_path, registered_target, destination_url).get(
        ADMISSION_HEADER, ""
    )
    return f'{indent}proxy_set_header {ADMISSION_HEADER} "{marker}";'


def _vs_backend_header_clears(
    indent: str = "        ",
    names: frozenset[str] = _VS_MCP_PROXY_CLEARED_HEADERS,
) -> str:
    """Return the nginx directives that clear every header in ``names``.

    Args:
        indent: Leading whitespace for each directive inside the location block.
        names: Lower-case header names to clear; the virtual backend hop's set
            by default.

    Returns:
        One ``proxy_set_header <Name> "";`` line per header, sorted so the
        rendered config is stable.
    """
    lines = []
    for name in sorted(names):
        canonical = "-".join(part.capitalize() for part in name.split("-"))
        lines.append(f'{indent}proxy_set_header {canonical} "";')
    return "\n".join(lines)


def _virtual_backend_is_routable(
    active: dict[str, Any],
    base_path: str,
) -> bool:
    """Return True when a virtual server may route to this backend.

    The server must be enabled and healthy. A security scan that fails disables
    the server, so this also drops quarantined backends. Without it, a virtual
    server would keep routing to a backend whose direct route has been removed.

    The health half is stricter than the direct route on purpose. A direct route
    also stays up for a server that has not been checked yet or is being checked
    (_routable_health_status, issue #2197); a virtual server leaves such a
    backend out until its check passes. Do not loosen this to match without a
    reason: a virtual server fans out to many backends from one route.

    Args:
        active: The backend's active server document.
        base_path: The active server path, used when the document has no path.

    Returns:
        True only when the backend is enabled and its health status is healthy.
    """
    if not active.get("is_enabled", False) or route_scan_pending(active):
        return False
    health_key = active.get("path") or base_path
    return HealthStatus.is_healthy(_server_health_status(health_key))


def _virtual_backend_is_brokered(
    egress_mode: str,
    base_path: str,
    proxy_pass_url: str | None,
) -> bool:
    """Return True when the MCP proxy supplies this virtual backend's credential.

    Every virtual backend is routed through the auth-server MCP proxy, so one
    pinned client makes every backend connection. Only these backends get a
    credential there: an egress-brokered backend has the user's upstream
    credential vended and injected, and the bundled airegistry-tools server is
    the one target the proxy relays the caller's ingress bearer to (issue #1266),
    which mcpgw uses to call the registry API as the user (issue #2060). The
    built-in match is exact on entity type, path and registered target, so a
    lookalike path or a repointed target gets no relayed bearer.

    Args:
        egress_mode: The backend's egress_auth_mode.
        base_path: The active server path the internal location serves.
        proxy_pass_url: The selected server document's registered target.

    Returns:
        True for an egress-brokered backend or the exact built-in registry tools.
    """
    if egress_mode != "none":
        return True
    return is_builtin_airegistry_tools_target("mcp_server", base_path, proxy_pass_url)


def _virtual_backend_lacks_credential(
    server_info: dict[str, Any],
    egress_mode: str,
    base_path: str,
    health_key: str,
) -> bool:
    """Return True when a virtual backend needs a credential the gateway cannot send.

    The virtual backend hop attaches no registry-level credential, so a backend
    registered with one (auth_scheme other than "none"), or one whose health
    check got 401/403 (healthy-auth-expired), would list tools that fail when
    called (issue #2079). Only a brokered backend gets a credential on the MCP
    proxy hop, from the egress broker or the caller, so brokered backends are
    never excluded here.

    Args:
        server_info: The selected server document for the backend.
        egress_mode: The backend's egress_auth_mode.
        base_path: The active server path the internal location serves.
        health_key: The path health is recorded under, as _virtual_backend_is_routable
            reads it.

    Returns:
        True when the backend should be left out of virtual servers.
    """
    if _virtual_backend_is_brokered(egress_mode, base_path, server_info.get("proxy_pass_url")):
        return False
    if (server_info.get("auth_scheme") or "none") != "none":
        return True
    return _server_health_status(health_key) == HealthStatus.HEALTHY_AUTH_EXPIRED


# A server that has not been checked yet (unknown) or is being checked keeps its
# route. Without this, a registry start answers 405 or 502 for each server until
# its first health check lands, one server after the other; and a render that
# happens while a server is being checked drops that server's route until the
# check ends. A server whose check failed still loses its route. Virtual-server
# backends keep the stricter gate (_virtual_backend_is_routable).
_HEALTH_PENDING_STATUSES: frozenset[str] = frozenset({HealthStatus.UNKNOWN, HealthStatus.CHECKING})


def _routable_health_status(status: str) -> bool:
    """Return True when a server with this health status gets its nginx route.

    Args:
        status: The cached health status of the server.

    Returns:
        True for a healthy status, and for a server not checked yet or being checked.
    """
    return HealthStatus.is_healthy(status) or status in _HEALTH_PENDING_STATUSES


def _server_health_status(
    server_path: str,
) -> str:
    """Return the cached health status for a server path, UNKNOWN if never checked."""
    from ..health.service import health_service

    return health_service.server_health_status.get(server_path, HealthStatus.UNKNOWN)


def _atomic_write_text(
    path: Path,
    content: str,
    record_metric: bool = True,
) -> None:
    """Write content to path atomically (issue #1044).

    Writes to a temporary file in the same directory as ``path`` and uses
    ``os.replace()`` to swap it into place. ``os.replace()`` is atomic on POSIX
    when source and destination are on the same filesystem, so any reader
    (including ``nginx -t``) sees either the old config or the new one - never
    a truncated mid-write file.

    The temp file's mode is set to match the destination's existing mode, or
    ``DEFAULT_NGINX_CONFIG_MODE`` when the destination does not yet exist.
    Without this, ``tempfile.NamedTemporaryFile`` defaults to ``0o600`` and
    silently tightens permissions across atomic writes.

    On any failure the temp file is removed and the destination is left
    unchanged. ``NGINX_CONFIG_WRITES`` is incremented with
    ``status="success"`` or ``status="failure"`` accordingly.

    Args:
        path: Destination path.
        content: Text content to write.
        record_metric: Count this write in ``NGINX_CONFIG_WRITES``. Pass False
            for files that are not the nginx config, such as the virtual-server
            mapping files, so the metric keeps counting config writes only.

    Raises:
        OSError: If the temp file cannot be created, written, or replaced.
    """
    dest_dir = path.parent
    dest_dir.mkdir(parents=True, exist_ok=True)

    if path.exists():
        target_mode = path.stat().st_mode & 0o777
    else:
        target_mode = DEFAULT_NGINX_CONFIG_MODE

    tmp = tempfile.NamedTemporaryFile(
        mode="w",
        dir=dest_dir,
        prefix=f".{path.name}.tmp.",
        delete=False,
        encoding="utf-8",
    )
    tmp_path = Path(tmp.name)
    try:
        tmp.write(content)
        tmp.flush()
        os.fsync(tmp.fileno())
        tmp.close()
        os.chmod(tmp_path, target_mode)
        os.replace(tmp_path, path)
        if record_metric:
            NGINX_CONFIG_WRITES.labels(status="success").inc()
    except Exception:
        if record_metric:
            NGINX_CONFIG_WRITES.labels(status="failure").inc()
        try:
            tmp.close()
        except Exception:  # nosec B110 - best-effort cleanup of temp file on write failure
            pass
        try:
            tmp_path.unlink()
        except FileNotFoundError:
            pass
        raise


def _cleanup_stale_temp_files(config_path: Path) -> None:
    """Remove leftover ``.{config_name}.tmp.*`` files from a crashed write.

    On a clean write, the temp file is renamed away by ``os.replace()``. If the
    process was killed mid-write (SIGKILL, OOM kill, host reboot), a temp file
    matching ``.{config_name}.tmp.*`` can remain. Container restarts on
    ECS/EKS typically clean this up naturally, but long-lived hosts (local
    dev, EC2 without container ephemerality) need explicit cleanup.

    Best-effort: logs warnings but does not raise on failure.
    """
    dest_dir = config_path.parent
    pattern = f".{config_path.name}.tmp.*"
    try:
        leftovers = list(dest_dir.glob(pattern))
    except OSError as e:
        logger.warning(f"Could not scan {dest_dir} for stale temp files: {e}")
        return

    for stale in leftovers:
        try:
            stale.unlink()
            logger.info(f"Removed stale nginx config temp file: {stale}")
        except OSError as e:
            logger.warning(f"Failed to remove stale temp file {stale}: {e}")


# Suffix for the last-known-good copy kept beside the live config while a
# candidate is being validated. On a failed validation the live config is
# restored from this copy so the broken candidate never survives on disk.
_LAST_GOOD_SUFFIX: str = ".last-good"


# Sentinel returned by the config test when the nginx binary is absent. There
# is no nginx to protect from a bad cold start on such a host (e.g. registry-
# only mode or local dev), so the caller promotes the candidate without a test
# rather than rejecting a legitimate render it cannot validate.
_NGINX_TEST_NO_BINARY: str = "__nginx_binary_missing__"


# Placeholders that only a raw, unrendered template contains. The registry
# entrypoint waits for these same six to disappear before it starts nginx
# (docker/registry-entrypoint.sh), so keep the two lists in sync. An unrendered
# marker secret makes the auth server refuse every internal-token mint, which
# 401s every registry API request.
_UNRENDERED_TEMPLATE_MARKERS: tuple[str, ...] = (
    "{{ADDITIONAL_SERVER_NAMES}}",
    "{{ANTHROPIC_API_VERSION}}",
    "{{LOCATION_BLOCKS}}",
    "{{VIRTUAL_SERVER_BLOCKS}}",
    "{{MCP_RESOURCE_METADATA_URL}}",
    "{{NGINX_MARKER_SECRET}}",
)


# Brackets the `auth_request /validate;` line of every registry `/api/` location in
# both nginx templates. NGINX_DISABLE_API_AUTH_REQUEST drops the bracketed lines;
# the marker lines themselves are always removed from the rendered config.
_API_AUTH_REQUEST_REGION_RE = re.compile(
    r"^[ \t]*# \{\{API_AUTH_REQUEST_START\}\}[ \t]*\n"
    r".*?"
    r"^[ \t]*# \{\{API_AUTH_REQUEST_END\}\}[ \t]*\n",
    re.MULTILINE | re.DOTALL,
)
_API_AUTH_REQUEST_MARKER_LINE_RE = re.compile(
    r"^[ \t]*# \{\{API_AUTH_REQUEST_(?:START|END)\}\}[ \t]*\n",
    re.MULTILINE,
)


def _apply_api_auth_request_markers(
    template_content: str,
    auth_request_enabled: bool,
) -> str:
    """Keep or drop the `/api/` auth_request lines marked in the nginx template.

    The template is the only copy of the `/api/` location. When
    ``auth_request_enabled`` is False (NGINX_DISABLE_API_AUTH_REQUEST set), the
    lines between the ``{{API_AUTH_REQUEST_START}}`` and
    ``{{API_AUTH_REQUEST_END}}`` markers are removed, so nginx stops running
    ``/validate`` for ``/api/`` while every other directive in the location
    (rate limits, header clears, error pages) stays as the template wrote it.

    Args:
        template_content: Raw nginx template text.
        auth_request_enabled: Whether `/api/` keeps ``auth_request /validate``.

    Returns:
        The template text with the marker lines removed, and with the marked
        region removed too when ``auth_request_enabled`` is False.
    """
    if not auth_request_enabled:
        template_content, removed = _API_AUTH_REQUEST_REGION_RE.subn("", template_content)
        if removed:
            logger.warning(
                "NGINX_DISABLE_API_AUTH_REQUEST enabled: bypassing auth_request for /api/"
            )
        else:
            logger.warning(
                "NGINX_DISABLE_API_AUTH_REQUEST enabled but the nginx template has no "
                "{{API_AUTH_REQUEST_START}}/{{API_AUTH_REQUEST_END}} markers; "
                "/api/ keeps auth_request"
            )
    return _API_AUTH_REQUEST_MARKER_LINE_RE.sub("", template_content)


def _is_unrendered_template(
    path: Path,
) -> bool:
    """Return True if the file at ``path`` is a raw template, not a rendered config.

    The entrypoint copies the raw template into the live config path before the
    registry renders it for the first time. That copy is not a config nginx can
    load, so it must never be restored as the last-known-good config.

    Args:
        path: The live nginx config path.

    Returns:
        True if the file contains any unrendered template marker. False if it
        contains none, or if it cannot be read (the backup step then reports
        the read error).
    """
    try:
        content = path.read_text()
    except OSError:
        return False
    for marker in _UNRENDERED_TEMPLATE_MARKERS:
        if marker in content:
            return True
    return False


def _run_nginx_config_test() -> tuple[bool, str]:
    """Run ``nginx -t`` against the live config tree.

    ``nginx -t`` parses the full configuration tree exactly as a cold start
    (container restart) would - main ``nginx.conf`` plus every ``include``d
    fragment and the Lua modules they reference. Validating the candidate in
    place (see :func:`_write_and_validate_config`) is therefore the only
    faithful predictor of whether a subsequent cold start will boot.

    Returns:
        A ``(passed, message)`` tuple. ``passed`` is False on a non-zero exit,
        a timeout, or any other error (fail closed); ``message`` carries
        nginx's stderr or the failure reason. When the nginx binary is not
        installed, ``message`` is the ``_NGINX_TEST_NO_BINARY`` sentinel so the
        caller can distinguish "no nginx to protect" from "config is invalid".
    """
    import subprocess  # nosec B404

    try:
        result = subprocess.run(
            ["nginx", "-t"],  # nosec B603 B607 - hardcoded command
            capture_output=True,
            text=True,
            timeout=5,
        )
    except FileNotFoundError:
        return False, _NGINX_TEST_NO_BINARY
    except subprocess.TimeoutExpired:
        return False, "nginx -t timed out"
    except Exception as e:  # pragma: no cover - defensive
        return False, f"nginx -t raised: {e}"

    if result.returncode != 0:
        return False, result.stderr or "nginx -t returned non-zero"
    return True, result.stderr or ""


def _write_and_validate_config(
    path: Path,
    content: str,
) -> None:
    """Promote a rendered nginx config only if ``nginx -t`` accepts it.

    A malformed config (whether from a config-injection attempt that still
    parses partially, an unhealthy-backend edge case, or a template bug) must
    never persist on disk: even when the running nginx keeps serving its
    in-memory config, the broken file on disk takes down the *next* cold start
    (routine on ECS/K8s) and with it the whole gateway.

    This renders the candidate to a temporary file, atomically promotes it into
    ``path`` after backing up the current live config, then runs ``nginx -t``
    against the real config tree. If the test passes, the backup is discarded.
    If it fails, the previous last-known-good config is restored (or, when
    there was no prior config, the rejected file is removed) so the gateway can
    still cold-start on the last-good config. Fails closed: any error leaves the
    last-good config in place and raises.

    Args:
        path: The live nginx config path.
        content: The rendered candidate config content.

    Raises:
        RuntimeError: If ``nginx -t`` rejects the candidate (the live config is
            restored to the last-known-good state before raising).
        OSError: If the temp write / rename cannot be performed.
    """
    import shutil

    path = Path(path)

    # Pre-flight: decide the missing-binary policy BEFORE the candidate ever
    # touches the live path, so a split/sidecar deployment cannot pick up an
    # unvalidated config in the window between write and restore.
    #
    # When the nginx binary is absent we cannot run ``nginx -t``. In a
    # single-container / local-dev deployment that means there is no nginx to
    # cold-start, so promoting the candidate matches the pre-existing behavior.
    # In a split topology (nginx in a separate container/sidecar sharing this
    # config volume) an unvalidated config WOULD poison the sidecar's next cold
    # start, so operators set ``nginx_config_validation_required=True`` to fail
    # closed — and here we refuse before writing, leaving the live config
    # untouched entirely.
    nginx_available = shutil.which("nginx") is not None
    if not nginx_available:
        if settings.nginx_config_validation_required:
            NGINX_CONFIG_WRITES.labels(status="rejected").inc()
            raise RuntimeError(
                "nginx config rejected: nginx binary not found and "
                "nginx_config_validation_required=True (refusing to promote an "
                "unvalidated config to the shared config path)"
            )
        # No nginx on this host to protect: promote as before. In with-gateway
        # mode this is surfaced at WARNING so a misconfigured split deployment
        # is visible without enabling debug logging.
        if settings.nginx_updates_enabled:
            logger.warning(
                "nginx binary not found; promoting config without nginx -t validation. "
                "If nginx runs in a separate container sharing this path, set "
                "NGINX_CONFIG_VALIDATION_REQUIRED=true to fail closed."
            )
        else:
            logger.debug("nginx binary not found; promoting config without nginx -t validation")
        _atomic_write_text(path, content)
        return

    had_previous = path.exists()
    backup_path = path.with_name(path.name + _LAST_GOOD_SUFFIX)

    # A raw template left by the entrypoint is not a last-good config. Treat it
    # as no prior config, so a rejected first render removes the file instead
    # of restoring a template nginx fails to parse (Issue #1575).
    if had_previous and _is_unrendered_template(path):
        logger.info(
            "Live nginx config %s is an unrendered template; it will not be kept as last-good",
            path,
        )
        had_previous = False

    # Back up the current live config so we can restore it on rejection.
    if had_previous:
        try:
            # copy2 preserves mode/timestamps; a plain copy keeps the live file
            # intact (unlike a rename, which would briefly leave no live file).
            shutil.copy2(path, backup_path)
        except OSError as e:
            logger.error("Could not back up live nginx config before validation: %s", e)
            raise

    # Promote the candidate into the live path (atomic, preserves mode).
    _atomic_write_text(path, content)

    passed, message = _run_nginx_config_test()

    if passed:
        # Candidate accepted: drop the backup.
        if had_previous:
            try:
                backup_path.unlink()
            except FileNotFoundError:
                pass
            except OSError as e:
                logger.warning("Could not remove nginx config backup %s: %s", backup_path, e)
        return

    # Candidate rejected: restore the last-known-good config so a cold start
    # still boots, then fail closed.
    logger.error(
        "Rejected nginx config candidate (nginx -t failed); restoring last-good config: %s",
        message.strip(),
    )
    NGINX_CONFIG_WRITES.labels(status="rejected").inc()
    if had_previous:
        try:
            os.replace(backup_path, path)
        except OSError as e:
            logger.error("Failed to restore last-good nginx config from %s: %s", backup_path, e)
            raise RuntimeError(
                f"nginx config validation failed and last-good restore failed: {message.strip()}"
            ) from e
    else:
        # No prior config existed: remove the rejected file so nothing invalid
        # is left for a cold start to load.
        try:
            path.unlink()
        except FileNotFoundError:
            pass
        except OSError as e:
            logger.error("Failed to remove rejected nginx config %s: %s", path, e)
            raise

    raise RuntimeError(f"nginx config rejected by nginx -t: {message.strip()}")


class NginxConfigService:
    """Service for generating Nginx configuration for registered servers."""

    def __init__(self):
        # Contract: every call site that invokes generate_config_async() or
        # reload_nginx() (directly or transitively) MUST acquire this lock for
        # the duration of those calls. The lock prevents:
        #   1. Two writers racing on the nginx config path (lost-update).
        #   2. nginx -t in one writer reading a partial file written by another.
        #   3. Two `nginx -s reload` signals in flight simultaneously.
        # The lock is intentionally coarse-grained because regen + reload is
        # bounded (~150-300ms) and infrequent (tens per minute). See issue
        # #1044 and .scratchpad/issue-1044/lld.md for the full rationale.
        self.reload_lock: asyncio.Lock = asyncio.Lock()

        # Cache for get_additional_server_names (avoids hitting metadata
        # endpoints on every scheduler tick). Invalidated by mark_dirty().
        self._cached_server_names: str | None = None

        # Virtual-backend warnings already logged. The reload scheduler renders
        # the config every few seconds, so an unroutable backend would repeat
        # the same WARNING on every tick. Each message is logged at WARNING
        # once and at DEBUG after that, until mark_dirty() clears this set.
        self._logged_virtual_warnings: set[str] = set()

        # Minimum interval between nginx reload signals. Prevents cascading
        # SIGHUP when many flush_now() calls land in rapid succession (e.g.
        # bulk toggle during stress tests). nginx needs time for worker
        # processes to shut down before accepting another reload.
        self._min_reload_interval_seconds: float = 3.0
        self._last_reload_time: float = 0.0

        # Determine which template to use based on SSL certificate availability
        ssl_cert_path = Path(REGISTRY_CONSTANTS.SSL_CERT_PATH)
        ssl_key_path = Path(REGISTRY_CONSTANTS.SSL_KEY_PATH)

        # Check if SSL certificates exist
        if ssl_cert_path.exists() and ssl_key_path.exists():
            # Use HTTP + HTTPS template
            if Path(REGISTRY_CONSTANTS.NGINX_TEMPLATE_HTTP_AND_HTTPS).exists():
                self.nginx_template_path = Path(REGISTRY_CONSTANTS.NGINX_TEMPLATE_HTTP_AND_HTTPS)
            else:
                # Fallback for local development
                self.nginx_template_path = Path(
                    REGISTRY_CONSTANTS.NGINX_TEMPLATE_HTTP_AND_HTTPS_LOCAL
                )
        else:
            # Use HTTP-only template
            if Path(REGISTRY_CONSTANTS.NGINX_TEMPLATE_HTTP_ONLY).exists():
                self.nginx_template_path = Path(REGISTRY_CONSTANTS.NGINX_TEMPLATE_HTTP_ONLY)
            else:
                # Fallback for local development
                self.nginx_template_path = Path(REGISTRY_CONSTANTS.NGINX_TEMPLATE_HTTP_ONLY_LOCAL)

    async def get_additional_server_names(self) -> str:
        """Fetch or determine additional server names for nginx gateway configuration.

        Supports multi-platform detection:
        1. User-provided GATEWAY_ADDITIONAL_SERVER_NAMES env var
        2. EC2 private IP detection via metadata service
        3. ECS metadata service detection
        4. EKS/Kubernetes pod detection
        5. Generic hostname command fallback
        6. Backward compatibility with EC2_PUBLIC_DNS env var
        """
        import os
        import subprocess  # nosec B404

        # Priority 1: Check GATEWAY_ADDITIONAL_SERVER_NAMES env var (user-provided)
        gateway_names = os.environ.get("GATEWAY_ADDITIONAL_SERVER_NAMES", "")
        if gateway_names:
            logger.info(f"Using GATEWAY_ADDITIONAL_SERVER_NAMES from environment: {gateway_names}")
            return gateway_names.strip()

        # Priority 2: Try EC2 metadata service for private IP
        try:
            # trust_env=False is load-bearing, matching registry/core/telemetry.py:
            # it tells httpx to ignore HTTP_PROXY / HTTPS_PROXY / NO_PROXY so a
            # 169.254.169.254 probe is never handed to a corporate forward proxy.
            # Without it, this lookup fails in any egress-restricted deployment
            # that exports HTTP_PROXY (issue #1832).
            async with httpx.AsyncClient(trust_env=False) as client:
                # Get session token for IMDSv2
                token_response = await client.put(
                    "http://169.254.169.254/latest/api/token",
                    headers={"X-aws-ec2-metadata-token-ttl-seconds": "21600"},
                    timeout=2.0,
                )

                if token_response.status_code == 200:
                    token = token_response.text

                    # Try to get private IP from EC2 metadata
                    ip_response = await client.get(
                        "http://169.254.169.254/latest/meta-data/local-ipv4",
                        headers={"X-aws-ec2-metadata-token": token},
                        timeout=2.0,
                    )

                    if ip_response.status_code == 200:
                        private_ip = ip_response.text.strip()
                        logger.info(f"Auto-detected EC2 private IP: {private_ip}")
                        return private_ip

        except (httpx.TimeoutException, httpx.ConnectError):
            logger.debug("EC2 metadata service not available - not running on EC2")
        except Exception as e:
            logger.debug(f"EC2 metadata detection failed: {e}")

        # Priority 3: Try ECS metadata service
        ecs_uri = os.environ.get("ECS_CONTAINER_METADATA_URI") or os.environ.get(
            "ECS_CONTAINER_METADATA_URI_V4"
        )
        if ecs_uri:
            try:
                async with httpx.AsyncClient() as client:
                    metadata_response = await client.get(f"{ecs_uri}", timeout=2.0)
                    if metadata_response.status_code == 200:
                        import json

                        metadata = json.loads(metadata_response.text)
                        # Try to extract IP from ECS metadata
                        if "Networks" in metadata and metadata["Networks"]:
                            private_ip = metadata["Networks"][0].get("IPv4Addresses", [None])[0]
                            if private_ip:
                                logger.info(f"Auto-detected ECS container IP: {private_ip}")
                                return private_ip
            except Exception as e:
                logger.debug(f"ECS metadata detection failed: {e}")

        # Priority 4: Try EKS/Kubernetes detection
        pod_ip = os.environ.get("POD_IP")
        if pod_ip:
            logger.info(f"Auto-detected Kubernetes pod IP: {pod_ip}")
            return pod_ip

        # Priority 5: Try generic hostname command (works on most Linux systems)
        try:
            result = subprocess.run(["hostname", "-I"], capture_output=True, text=True, timeout=2.0)  # nosec B603 B607 - hardcoded command
            if result.returncode == 0:
                ips = result.stdout.strip().split()
                if ips:
                    # Use first IP (usually the private IP on single-interface systems)
                    private_ip = ips[0]
                    logger.info(f"Auto-detected private IP via hostname command: {private_ip}")
                    return private_ip
        except Exception as e:
            logger.debug(f"Generic hostname detection failed: {e}")

        # Priority 6: Backward compatibility with old EC2_PUBLIC_DNS env var
        fallback_dns = os.environ.get("EC2_PUBLIC_DNS", "")
        if fallback_dns:
            logger.info(f"Using EC2_PUBLIC_DNS environment variable (deprecated): {fallback_dns}")
            return fallback_dns

        # No additional server names available
        logger.info(
            "No additional server names available - will use only localhost and mcpgateway.ddns.net"
        )
        return ""

    def generate_config(self, servers: dict[str, dict[str, Any]]) -> bool:
        """Generate Nginx configuration (synchronous version for non-async contexts)."""
        if not settings.nginx_updates_enabled:
            logger.info(
                f"Skipping nginx config generation - "
                f"DEPLOYMENT_MODE={settings.deployment_mode.value}"
            )
            NGINX_UPDATES_SKIPPED.labels(operation="generate_config").inc()
            return True

        try:
            # Check if we're in an async context
            try:
                # If we're already in an event loop, we need to run this differently
                loop = asyncio.get_running_loop()
                # We're in an async context, this won't work
                logger.error(
                    "generate_config called from async context - use generate_config_async instead"
                )
                return False
            except RuntimeError:
                # No running loop, we can use asyncio.run()
                return asyncio.run(self.generate_config_async(servers))
        except Exception as e:
            logger.error(f"Failed to generate Nginx configuration: {e}", exc_info=True)
            return False

    async def render_config(
        self,
        servers: dict[str, dict[str, Any]],
    ) -> str | None:
        """Render the nginx config string without writing to disk or reloading.

        Returns the rendered config text, or None if nginx updates are disabled.
        Used by NginxReloadScheduler for hash-based change detection.
        """
        if not settings.nginx_updates_enabled:
            return None
        return await self._render_config_impl(servers)

    async def generate_config_async(
        self, servers: dict[str, dict[str, Any]], force_base_config: bool = False
    ) -> bool:
        """Generate Nginx configuration with additional server names and dynamic location blocks.

        Args:
            servers: Dictionary of server path -> server info for location blocks
            force_base_config: If True, generate base config even in registry-only mode
                              (used at startup to ensure nginx has valid config)

        In registry-only mode:
        - At startup (force_base_config=True): generates base config with empty location blocks
        - On server changes (force_base_config=False): skips regeneration (no-op)
        """
        if not settings.nginx_updates_enabled and not force_base_config:
            logger.info(
                f"Skipping nginx config generation - "
                f"DEPLOYMENT_MODE={settings.deployment_mode.value}"
            )
            NGINX_UPDATES_SKIPPED.labels(operation="generate_config").inc()
            return True

        try:
            config_content = await self._render_config_impl(servers)
            if config_content is None:
                return False

            # Write virtual server Lua mapping files (side effect, not part of render)
            await self._commit_virtual_server_mappings()

            # Validate the candidate against the real config tree BEFORE it is
            # allowed to persist as the live config. A rejected candidate is
            # never left on disk (the last-known-good config is restored), so a
            # subsequent nginx cold start cannot be poisoned by a bad render.
            await asyncio.to_thread(
                _write_and_validate_config, settings.nginx_config_path, config_content
            )

            logger.info(
                "Generated Nginx configuration with location blocks and additional server names"
            )

            await asyncio.to_thread(self.reload_nginx, force_base_config)
            return True

        except Exception as e:
            logger.error(f"Failed to generate Nginx configuration: {e}", exc_info=True)
            return False

    async def _render_config_impl(
        self,
        servers: dict[str, dict[str, Any]],
    ) -> str | None:
        """Internal: render the full nginx config content string.

        Returns the rendered string, or None if the template is missing.
        """
        try:
            # Read template
            if not self.nginx_template_path.exists():
                logger.warning(f"Nginx template not found at {self.nginx_template_path}")
                return None

            with open(self.nginx_template_path) as f:
                template_content = f.read()

            # Local-dev / Podman compatibility:
            # The default nginx templates protect `/api/` via `auth_request /validate` (JWT validation).
            # The React dashboard, however, uses cookie-based session auth for `/api/servers` and
            # `/api/tokens/generate`. When auth_request is enabled but Keycloak/Cognito isn't fully
            # configured, nginx returns 403/500 and the UI cannot load.
            #
            # Set NGINX_DISABLE_API_AUTH_REQUEST=true to bypass `auth_request` for `/api/` and rely
            # on FastAPI's own auth (session cookie or bearer token validation inside the app).
            # The template stays the only copy of the `/api/` location: it marks the
            # auth_request lines, and the flag only decides whether they are kept.
            # Read through the registry-side helper so nginx and the registry
            # always agree on whether the flag is set.
            template_content = _apply_api_auth_request_markers(
                template_content, _api_auth_request_enabled()
            )

            # Generate location blocks for enabled and healthy servers with transport support
            # In registry-only mode, skip MCP server location blocks (use empty list)
            location_blocks = []
            if settings.nginx_updates_enabled:
                # Get health service to check server health
                from ..health.service import health_service

                for path, server_info in servers.items():
                    if route_scan_pending(server_info):
                        continue
                    # Local servers don't get nginx routes
                    if server_info.get("deployment") == DeploymentType.LOCAL:
                        logger.debug(f"Skipping local server {path} from nginx config")
                        continue
                    proxy_pass_url = server_info.get("proxy_pass_url")
                    if proxy_pass_url:
                        # Check if server is healthy (including auth-expired which is still reachable)
                        health_status = health_service.server_health_status.get(
                            path, HealthStatus.UNKNOWN
                        )

                        # Include servers that are healthy or just have expired auth (server is
                        # up), and servers not checked yet or being checked
                        if _routable_health_status(health_status):
                            # Keep one malformed record from aborting the whole
                            # render. _version_selection_directives raises when a
                            # server has no routable endpoint, and the enclosing
                            # `if proxy_pass_url:` only happens to exclude that
                            # case; without this the raise would drop EVERY
                            # server's location, taking the gateway down rather
                            # than failing closed for the one bad record.
                            try:
                                transport_blocks = self._generate_transport_location_blocks(
                                    path,
                                    server_info,
                                    version_routes=await self._resolve_version_routes(
                                        path, server_info
                                    ),
                                )
                            except (UrlValidationError, ValueError) as exc:
                                logger.error("Skipping nginx location blocks for %s: %s", path, exc)
                                continue
                            location_blocks.extend(transport_blocks)
                            logger.debug(f"Added location blocks for healthy service: {path}")
                        else:
                            # Add commented out block for unhealthy services.
                            # Sanitize both the path and the backend URL: a
                            # newline in a stored value would otherwise break out
                            # of the leading '#' and emit a live directive.
                            # Registration validation now rejects such values;
                            # this protects legacy data persisted beforehand.
                            # The block leaves out the health status text: an
                            # unhealthy server's status changes between checks
                            # (for example timeout, then connection error), and
                            # each change would alter the config and reload nginx
                            # with no routing change. The UI and API show the status.
                            safe_commented_path = self._sanitize_for_nginx_set(path)
                            safe_commented_url = self._sanitize_for_nginx_set(proxy_pass_url)
                            commented_block = f"""
#    location {{{{ROOT_PATH}}}}{safe_commented_path}/ {{
#        # Service currently unhealthy
#        # Proxy to MCP server
#        proxy_pass {safe_commented_url};
#        proxy_http_version 1.1;
#        proxy_set_header Host $host;
#        proxy_set_header X-Real-IP $remote_addr;
#        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
#        proxy_set_header X-Forwarded-Proto $scheme;
#    }}"""
                            location_blocks.append(commented_block)
                            logger.debug(
                                f"Added commented location block for unhealthy service {path} (status: {health_status})"
                            )
            else:
                logger.info(
                    "Registry-only mode: generating base nginx config without MCP server location blocks"
                )

            # Fetch additional server names (cached to avoid per-tick metadata calls)
            if self._cached_server_names is None:
                self._cached_server_names = await self.get_additional_server_names()
            additional_server_names = self._cached_server_names

            # Get API version from constants
            api_version = REGISTRY_CONSTANTS.ANTHROPIC_API_VERSION

            # Parse Keycloak configuration from KEYCLOAK_URL environment variable
            import os

            auth_provider = os.environ.get("AUTH_PROVIDER", settings.auth_provider).lower()

            # Strip Keycloak location blocks from nginx config when not using Keycloak
            if auth_provider != "keycloak":
                template_content = re.sub(
                    r"    # \{\{KEYCLOAK_LOCATIONS_START\}\}.*?# \{\{KEYCLOAK_LOCATIONS_END\}\}\n?",
                    "",
                    template_content,
                    flags=re.DOTALL,
                )
                logger.info(
                    f"AUTH_PROVIDER is '{auth_provider}', removed Keycloak location blocks from nginx config"
                )

            # Strip PingFederate location blocks from nginx config when not using PingFederate
            if auth_provider != "pingfederate":
                template_content = re.sub(
                    r"    # \{\{PINGFEDERATE_LOCATIONS_START\}\}.*?# \{\{PINGFEDERATE_LOCATIONS_END\}\}\n?",
                    "",
                    template_content,
                    flags=re.DOTALL,
                )
                logger.info(
                    f"AUTH_PROVIDER is '{auth_provider}', removed PingFederate location blocks from nginx config"
                )

            # Replace placeholders in template
            config_content = template_content.replace(
                "{{LOCATION_BLOCKS}}", "\n".join(location_blocks)
            )
            config_content = config_content.replace(
                "{{ADDITIONAL_SERVER_NAMES}}", additional_server_names
            )
            config_content = config_content.replace("{{ANTHROPIC_API_VERSION}}", api_version)
            # Marker secret: force-set on every /validate subrequest so the auth
            # server mints internal tokens only for requests that came through
            # nginx. Read from the same Settings object that refuses to start
            # without it (and that the generated /_vs_auth_* blocks use), so a
            # value supplied only through .env cannot render as an empty marker,
            # which would make the auth server refuse every mint.
            config_content = config_content.replace(
                "{{NGINX_MARKER_SECRET}}",
                self._sanitize_for_nginx_set(settings.auth_server_nginx_marker_secret),
            )

            # Parse PingFederate configuration, falling back to defaults on any error
            # so a malformed PINGFEDERATE_BASE_URL never breaks config generation.
            pingfederate_url = os.environ.get("PINGFEDERATE_BASE_URL", "http://pingfederate:9032")
            # Parse scheme and host FIRST so a downstream port-parse failure
            # (urlparse raises ValueError on an out-of-range port) can never
            # silently downgrade an intended https upstream to http and drop the
            # fail-closed proxy_ssl_verify block. Preserve the intended scheme and
            # let nginx -t reject a genuinely malformed URL.
            pf_parsed = urlparse(pingfederate_url)
            pf_scheme = pf_parsed.scheme or "http"
            pf_host = pf_parsed.hostname or "pingfederate"
            # Resolve the port separately; only ``.port`` can raise (bad port).
            # On failure fall back to the scheme default WITHOUT touching the
            # already-parsed scheme, so an https URL stays https (verify on).
            try:
                pf_port = str(pf_parsed.port or "")
            except ValueError as e:
                logger.warning(
                    f"Invalid port in PINGFEDERATE_BASE_URL '{pingfederate_url}': {e}. "
                    f"Using scheme default (scheme '{pf_scheme}' preserved)."
                )
                pf_port = ""
            if not pf_port:
                pf_port = "443" if pf_scheme == "https" else "9032"
            config_content = config_content.replace("{{PINGFEDERATE_SCHEME}}", pf_scheme)
            config_content = config_content.replace("{{PINGFEDERATE_HOST}}", pf_host)
            config_content = config_content.replace("{{PINGFEDERATE_PORT}}", pf_port)
            # Render the per-location TLS trust block. Fail closed on https:
            # proxy_ssl_verify stays ON so a MITM cannot substitute JWKS or
            # intercept the token exchange to the PingFederate IdP.
            config_content = config_content.replace(
                "{{PINGFEDERATE_PROXY_SSL}}",
                _render_pingfederate_proxy_ssl(pf_scheme, pf_host),
            )

            # Parse AUTH_SERVER_URL so nginx templates can reference the
            # auth-server by its actual hostname/FQDN instead of the
            # hard-coded Docker-Compose service name (#553).  Follows the
            # same pattern used for Keycloak and PingFederate above.
            auth_server_url = os.environ.get("AUTH_SERVER_URL", "http://auth-server:8888")
            try:
                parsed_auth = urlparse(auth_server_url)
                auth_host = parsed_auth.hostname or "auth-server"
                if parsed_auth.port:
                    auth_port = str(parsed_auth.port)
                else:
                    auth_scheme = parsed_auth.scheme or "http"
                    auth_port = "443" if auth_scheme == "https" else "8888"

                logger.info(
                    f"Using auth-server configuration from AUTH_SERVER_URL "
                    f"'{auth_server_url}': {auth_host}:{auth_port}"
                )
            except Exception as e:
                logger.warning(
                    f"Failed to parse AUTH_SERVER_URL '{auth_server_url}': {e}. Using defaults."
                )
                auth_host = "auth-server"
                auth_port = "8888"
            config_content = config_content.replace("{{AUTH_SERVER_HOST}}", auth_host)
            config_content = config_content.replace("{{AUTH_SERVER_PORT}}", auth_port)

            # Real client-IP recovery (TRUSTED_REAL_IP_CIDRS). Empty by default so
            # edge deployments emit nothing; when trusted proxy CIDRs are set, the
            # audited client IP becomes the end user instead of the load balancer.
            config_content = config_content.replace("{{REAL_IP_CONFIG}}", _render_real_ip_config())

            # Registry-only mode used to emit an nginx catch-all here that
            # returned 503 for every path outside a hardcoded allowlist. That
            # allowlist could not distinguish a proxied MCP server path from the
            # registry's own routes, so it also swallowed /docs, /openapi.json,
            # /rum.js, /oauth/client-metadata.json and every SPA route. The 503
            # now comes from the app's SPA catch-all, which can check the path
            # against the registered servers. The placeholder is still replaced
            # so a template carrying it does not emit a literal into the config.
            config_content = config_content.replace("{{REGISTRY_ONLY_BLOCK}}", "")

            # Generate virtual server blocks
            try:
                virtual_server_locations = await self._generate_virtual_server_blocks()

                # Get the virtual servers list for backend locations and mappings
                from registry.repositories.factory import get_virtual_server_repository

                virtual_repo = get_virtual_server_repository()
                virtual_servers = await virtual_repo.list_enabled()

                virtual_backend_locations = await self._generate_virtual_backend_locations(
                    virtual_servers
                )

                # Combine virtual server and backend location blocks
                virtual_blocks = virtual_server_locations
                if virtual_backend_locations:
                    virtual_blocks = (
                        virtual_blocks + "\n" + virtual_backend_locations
                        if virtual_blocks
                        else virtual_backend_locations
                    )
                virtual_blocks = virtual_blocks.replace(
                    VS_CONFIG_GENERATION_PLACEHOLDER,
                    _virtual_config_generation(virtual_blocks),
                )

                # Generic-proxy blocks (proxied non-MCP entities). These join the
                # VIRTUAL_SERVER_BLOCKS placeholder; nginx concatenates both
                # placeholders into one server{} block, so a generic location that
                # collides with ANY higher-precedence block (legacy MCP in
                # location_blocks, or virtual above) must be dropped. Seed
                # claimed_paths with both sources so the collision check spans them.
                # Flag-gated inside _fetch_generic_proxied_resources: zero DB queries
                # (and no-op here) when the feature is disabled.
                claimed_paths: set[str] = set()
                for mcp_block in location_blocks:
                    claimed_paths |= self._location_paths_in(mcp_block)
                claimed_paths |= self._location_paths_in(virtual_blocks)

                generic_blocks = await self._generate_generic_proxy_blocks(claimed_paths)
                if generic_blocks:
                    generic_text = "\n".join(generic_blocks)
                    virtual_blocks = (
                        virtual_blocks + "\n" + generic_text if virtual_blocks else generic_text
                    )

                config_content = config_content.replace("{{VIRTUAL_SERVER_BLOCKS}}", virtual_blocks)

                logger.info(
                    f"Generated virtual server config with {len(virtual_servers)} virtual "
                    f"servers and {len(generic_blocks)} generic-proxy blocks"
                )
            except Exception as e:
                logger.error(f"Failed to generate virtual server config: {e}", exc_info=True)
                config_content = config_content.replace("{{VIRTUAL_SERVER_BLOCKS}}", "")

            # Generate A2A agent reverse-proxy blocks. Opt-in via
            # A2A_REVERSE_PROXY_ENABLED, and only effective in with-gateway mode
            # (a2a_reverse_proxy_effective is the shared flag-AND-with-gateway
            # gate). In registry-only mode they are skipped and the app's SPA
            # catch-all returns the gateway_proxy_disabled 503 for /agent/*.
            if settings.a2a_reverse_proxy_effective:
                agent_blocks = await self._generate_agent_location_blocks()
            else:
                agent_blocks = ""
            config_content = config_content.replace("{{AGENT_LOCATION_BLOCKS}}", agent_blocks)

            root_path = os.environ.get("ROOT_PATH", "").rstrip("/")
            config_content = config_content.replace("{{ROOT_PATH}}", root_path)
            if auth_provider == "keycloak":
                config_content = _render_keycloak_proxy_config(
                    config_content,
                    os.environ.get("KEYCLOAK_URL", settings.keycloak_url),
                    os.environ.get("KEYCLOAK_EXTERNAL_URL", settings.keycloak_external_url),
                    os.environ.get("KEYCLOAK_REALM", "mcp-gateway"),
                )

            # MCP 2025-06-18 / RFC 9728 §5.1: WWW-Authenticate on auth-failure 401s
            # must point at the gateway's PRM endpoint. The URL must match the
            # `resource` field returned by /.well-known/oauth-protected-resource
            # byte-for-byte.
            try:
                from registry.auth.oauth_metadata import (
                    build_canonical_resource_url,
                    build_resource_metadata_url,
                )

                resource_metadata_url = build_resource_metadata_url(
                    build_canonical_resource_url(settings.registry_url)
                )
            except ValueError as exc:
                logger.warning(
                    f"Could not derive MCP_RESOURCE_METADATA_URL "
                    f"(registry_url={settings.registry_url!r}): {exc}. "
                    "Substituting empty value; clients will not see WWW-Authenticate."
                )
                resource_metadata_url = ""
            config_content = config_content.replace(
                "{{MCP_RESOURCE_METADATA_URL}}", resource_metadata_url
            )

            return config_content

        except Exception as e:
            logger.error(f"Failed to render Nginx configuration: {e}", exc_info=True)
            return None

    async def _commit_virtual_server_mappings(self) -> None:
        """Write Lua mapping JSON files for virtual servers.

        Separated from _render_config_impl so that rendering is pure (no disk
        side effects) and mappings are only written when config actually changes.
        """
        try:
            from registry.repositories.factory import get_virtual_server_repository

            virtual_repo = get_virtual_server_repository()
            virtual_servers = await virtual_repo.list_enabled()
            await self._write_virtual_server_mappings(virtual_servers)
        except Exception as e:
            logger.error(f"Failed to write virtual server mappings: {e}")

    def reload_nginx(self, force: bool = False) -> bool:
        """Reload Nginx configuration (if running in appropriate environment).

        Args:
            force: If True, reload even in registry-only mode (used after base config generation)

        In registry-only mode, skip reload unless force=True.
        """
        if not settings.nginx_updates_enabled and not force:
            logger.info(f"Skipping nginx reload - DEPLOYMENT_MODE={settings.deployment_mode.value}")
            NGINX_UPDATES_SKIPPED.labels(operation="reload").inc()
            return True

        # Rate-limit reload signals. nginx needs time for worker processes to
        # gracefully shut down before accepting another SIGHUP. Without this
        # guard, rapid-fire flush_now() calls (e.g. bulk toggle) can spawn
        # multiple master processes and leave workers in "shutting down" limbo.
        import time as _time

        now = _time.monotonic()
        elapsed = now - self._last_reload_time
        if elapsed < self._min_reload_interval_seconds and not force:
            logger.debug(
                "Skipping nginx reload (%.1fs since last, min interval %.1fs)",
                elapsed,
                self._min_reload_interval_seconds,
            )
            return False

        try:
            import subprocess  # nosec B404

            # Test the configuration first before reloading
            test_result = subprocess.run(["nginx", "-t"], capture_output=True, text=True, timeout=5)  # nosec B603 B607 - hardcoded command
            if test_result.returncode != 0:
                logger.error(f"Nginx configuration test failed: {test_result.stderr}")
                logger.info("Skipping Nginx reload due to configuration errors")
                return False

            result = subprocess.run(
                ["nginx", "-s", "reload"], capture_output=True, text=True, timeout=5
            )  # nosec B603 B607 - hardcoded command
            if result.returncode == 0:
                self._last_reload_time = _time.monotonic()
                logger.info("Nginx configuration reloaded successfully")
                return True
            # On Fargate the registry container starts uvicorn before nginx
            # (the entrypoint waits for the runtime nginx config to be
            # generated by uvicorn before starting nginx). When the demo
            # servers register during uvicorn startup and call reload_nginx(),
            # nginx is not running yet — the pid file is empty and nginx -s
            # reload exits non-zero with "invalid PID number". The reload is
            # idempotent, so retry briefly to give the entrypoint time to
            # start nginx. Without this, server location blocks are written
            # to disk but never made active until the next reload (which may
            # never come for auto-registered demo servers).
            stderr = result.stderr or ""
            if "invalid PID number" in stderr or ("open()" in stderr and "nginx.pid" in stderr):
                logger.warning("Nginx not yet started (pid file empty); will retry reload")
                for attempt in range(10):
                    _time.sleep(1.0)
                    retry = subprocess.run(
                        ["nginx", "-s", "reload"], capture_output=True, text=True, timeout=5
                    )  # nosec B603 B607 - hardcoded command
                    if retry.returncode == 0:
                        self._last_reload_time = _time.monotonic()
                        logger.info(
                            "Nginx configuration reloaded successfully after %d retry attempts",
                            attempt + 1,
                        )
                        return True
                logger.error("Nginx still not running after 10 retries; reload abandoned")
                return False
            logger.error(f"Failed to reload Nginx: {stderr}")
            return False
        except FileNotFoundError:
            logger.warning("Nginx not found - skipping reload")
            return False
        except Exception as e:
            logger.error(f"Error reloading Nginx: {e}")
            return False

    async def _resolve_version_routes(
        self,
        path: str,
        server_info: dict[str, Any],
    ) -> list[_VersionRoute]:
        """The active version followed by each linked version this server owns.

        Linkage comes from ``registered_versions`` -- the same policy consent and
        PAT approvals and the egress vend use -- so nginx never routes to a
        version the vend would refuse. A broken link is skipped (logged); the rest
        of the server stays routable.
        """
        routes: list[_VersionRoute] = []
        for version_id, version in await registered_versions(server_info, path.rstrip("/")):
            if version_id and route_scan_pending(version):
                continue
            label = version.get("version") or ""
            if not version_id and not label:
                label = _DEFAULT_ACTIVE_VERSION_LABEL
            routes.append(_VersionRoute(label=label, version_id=version_id, server=version))
        return routes

    def _version_upstream(
        self,
        path: str,
        route: _VersionRoute,
        virtual: bool,
    ) -> str | None:
        """Exact upstream URL for a route; None if a virtual route's endpoint is unsafe."""
        try:
            if virtual:
                from registry.services.server_service import _validate_endpoint_fields

                backend_url = route.server.get("proxy_pass_url", "")
                validate_proxy_pass_url(backend_url, server_path=path)
                _validate_endpoint_fields(
                    route.server,
                    server_path=path,
                    registered_target_url=backend_url,
                )
            return selected_upstream(route.server, virtual)
        except (UrlValidationError, ValueError):
            # Debug: emitted on every re-render (see registered_versions).
            logger.debug("Skipping unroutable version %r of %s", route.label, path)
            return None

    def _version_selection_directives(
        self,
        path: str,
        routes: list[_VersionRoute],
        virtual: bool,
        enforce_pins: bool,
    ) -> str:
        """Rewrite-phase directives selecting this registration's upstream and version.

        Sets ``$backend_url`` (the exact outbound URL, bound into the signed token)
        and ``$resolved_version`` (the signed version id) from the
        ``X-MCP-Server-Version`` header, using case-sensitive exact ``=`` tests over
        THIS registration's own versions, inside the location that owns it.

        Selection is deliberately not a global ``map`` keyed on ``$uri``. Such a map
        re-derives routing nginx already did and gets it wrong three ways: a regex
        prefix matches a nested registration (``/peer`` vs ``/peer/mcp``), a lossy
        internal name lets one registration's entries answer for another, and a map
        first read inside the ``/validate`` subrequest evaluates against
        ``$uri=/validate`` and returns nothing. Variables ``set`` here are shared with
        the auth subrequest, so ``/validate`` reads exactly what this location chose.

        Without ``enforce_pins`` an unknown version keeps the historical behavior
        (the active version). With it -- a credentialed virtual backend, whose
        dispatch follows the signed upstream -- a pin to a version the backend does
        not have signs ``INVALID_VERSION_SENTINEL`` so no credential is minted.

        Args:
            path: Registered server path.
            routes: ``_resolve_version_routes`` output; the active route first.
            virtual: True for an internal virtual-backend location (URL form).
            enforce_pins: Refuse an unknown non-empty version instead of falling
                back to the active one.

        Returns:
            nginx directives (8-space indented, newline separated).

        Raises:
            UrlValidationError: the active version has no routable endpoint.
        """
        active_url = self._version_upstream(path, routes[0], virtual)
        if active_url is None:
            raise UrlValidationError(path, "active version has no routable endpoint")
        lines = [
            f'        set $backend_url "{self._sanitize_for_nginx_set(active_url)}";',
            '        set $resolved_version "";',
        ]
        active_selectors = [*_ACTIVE_VERSION_SELECTORS, routes[0].label]
        seen = {self._sanitize_for_nginx_set(s) for s in active_selectors}
        if enforce_pins:
            lines.append('        set $version_known "";')
            for selector in sorted(seen):
                lines.append(
                    f'        if ($http_x_mcp_server_version = "{selector}") '
                    '{ set $version_known "1"; }'
                )
        for route in routes[1:]:
            label = self._sanitize_for_nginx_set(route.label)
            if not label or label in seen:
                logger.debug("Skipping duplicate or empty version label %r of %s", label, path)
                continue
            url = self._version_upstream(path, route, virtual)
            if url is None:
                continue
            seen.add(label)
            known = '\n            set $version_known "1";' if enforce_pins else ""
            lines.append(
                f'        if ($http_x_mcp_server_version = "{label}") {{\n'
                f'            set $backend_url "{self._sanitize_for_nginx_set(url)}";\n'
                f'            set $resolved_version "{self._sanitize_for_nginx_set(route.version_id)}";'
                f"{known}\n"
                "        }"
            )
        if enforce_pins:
            lines.append(
                '        if ($version_known = "") '
                f'{{ set $resolved_version "{INVALID_VERSION_SENTINEL}"; }}'
            )
        return "\n".join(lines)

    @staticmethod
    def _encode_path_for_location(
        path: str,
    ) -> str:
        """Encode a server path into an internal nginx location-name suffix.

        Injective, so two registrations can never share an internal location:
        ``/`` becomes ``_``, ASCII letters, digits and ``-`` are kept, and every
        other byte (including ``.`` and ``_``) becomes ``.XX`` (lowercase hex).
        ``.`` only ever introduces an escape and ``_`` only ever means ``/``, so
        the encoding is uniquely decodable: ``/a-b`` -> ``_a-b``, ``/a.b`` ->
        ``_a.2eb``, ``/a_b`` -> ``_a.5fb``.

        Args:
            path: Server path (e.g., '/github')

        Returns:
            Encoded suffix (e.g., '_github')
        """
        encoded: list[str] = []
        for char in path:
            if char == "/":
                encoded.append("_")
            elif char.isascii() and (char.isalnum() or char == "-"):
                encoded.append(char)
            else:
                encoded.append("".join(f".{byte:02x}" for byte in char.encode()))
        return "".join(encoded)

    def _virtual_backend_location(self, path: str, version: str | None = None) -> str:
        """Give each selected version document an injective internal route."""
        backend_key = make_version_id(path, version) if version else path
        return f"/_vs_backend{self._encode_path_for_location(backend_key)}"

    @staticmethod
    def _sanitize_for_nginx_comment(
        value: str,
    ) -> str:
        """Sanitize a string for safe interpolation into an nginx comment.

        Strips newlines and carriage returns to prevent header injection
        via multi-line nginx directives.

        Args:
            value: Raw string (e.g., server_name from user input)

        Returns:
            Sanitized single-line string
        """
        return re.sub(r"[\r\n]+", " ", value)

    @staticmethod
    def _sanitize_for_nginx_set(
        value: str,
    ) -> str:
        """Sanitize a string for safe use inside an nginx set directive's double quotes.

        Escapes double quotes and backslashes, strips newlines, and neutralizes
        the ``$`` sigil. nginx has no backslash escape for ``$`` inside a quoted
        string -- it always begins a variable reference -- so a stray ``$`` cannot
        be safely represented and is stripped (like newlines). None of this
        helper's legitimate inputs (backend URLs, hosts, paths, ids) contain a
        live nginx variable, and a ``$`` reaching here is already malformed; a
        rendered ``$undefined`` would otherwise fail ``nginx -t`` and block the
        reload. It cannot break out to a new directive (that needs ``"`` + ``;``,
        both handled), so this is defense-in-depth, not the primary guard.

        Args:
            value: Raw string (e.g., server_id from URL path)

        Returns:
            Escaped string safe for use in: set $var "value";
        """
        sanitized = re.sub(r"[\r\n]+", " ", value)
        sanitized = sanitized.replace("\\", "\\\\")
        sanitized = sanitized.replace('"', '\\"')
        sanitized = sanitized.replace("$", "")
        return sanitized

    async def _generate_virtual_server_blocks(self) -> str:
        """Generate nginx location blocks for enabled virtual servers.

        Returns:
            Nginx configuration string with virtual server location blocks
        """
        try:
            from registry.repositories.factory import get_virtual_server_repository

            virtual_repo = get_virtual_server_repository()
            virtual_servers = await virtual_repo.list_enabled()

            if not virtual_servers:
                logger.info("No enabled virtual servers found")
                return ""

            from registry.api.wellknown_routes import virtual_server_needs_per_server_prm
            from registry.auth.oauth_metadata import build_per_server_prm_url

            location_blocks = []
            for vs in virtual_servers:
                # Extract server_id from path (e.g., '/virtual/dev-essentials' -> 'dev-essentials')
                server_id = vs.path.replace("/virtual/", "", 1)

                # Sanitize values for safe interpolation into nginx config
                safe_name = self._sanitize_for_nginx_comment(vs.server_name)
                safe_id = self._sanitize_for_nginx_set(server_id)
                # The path is interpolated into a location directive; escape any
                # nginx-special characters (defense-in-depth over Pydantic path
                # validation) so it cannot break out of the directive.
                # Normalise to a trailing slash for the same reason as real servers
                # (issue #1501): a bare `location /virtual/dev` prefix-matches
                # unrelated routes like `/virtual/devtools`, hijacking them into the
                # /validate auth subrequest. `location /virtual/dev/` only matches the
                # subtree. The virtual_router.lua content handler receives the full
                # URI, so the added slash does not affect routing.
                safe_vs_path = self._sanitize_for_nginx_set(vs.path).rstrip("/") + "/"

                # A virtual server's 401 must point MCP clients at its PER-SERVER
                # PRM, not the bare-origin gateway PRM. On Entra the bare origin
                # is unmatchable to an App ID URI (AADSTS9010010) and its
                # OIDC-basics scopes are refused (AADSTS70011), so without this
                # override an MCP client can never complete the ingress login for
                # a virtual path. Mirrors the per-registration override in
                # _create_location_block.
                #
                # Deliberately fail SOFT: the gate reads backing-server entries,
                # and losing the override only degrades Entra ingress discovery
                # for this one virtual server (recoverable, and visible as a 401
                # pointing at the root PRM). Letting the error escape would abort
                # the whole generator and drop EVERY virtual location from the
                # rendered config, taking the endpoints down. This is a discovery
                # hint, not an authorization decision: /validate still gates the
                # request either way.
                vs_resource_metadata = ""
                try:
                    if await virtual_server_needs_per_server_prm(
                        tm.backend_server_path for tm in (vs.tool_mappings or [])
                    ):
                        per_server_prm = build_per_server_prm_url(settings.registry_url, vs.path)
                        # Defense-in-depth: the PRM URL embeds the virtual server
                        # path (build_per_server_prm_url does a raw concat, no
                        # escaping), so sanitize before it lands in the quoted
                        # `set $mcp_resource_metadata "..."` directive.
                        safe_per_server_prm = self._sanitize_for_nginx_set(per_server_prm)
                        vs_resource_metadata = (
                            f'\n        set $mcp_resource_metadata "{safe_per_server_prm}";'
                        )
                except Exception as exc:
                    # Covers a missing/unusable registry_url (ValueError) and any
                    # backing-server lookup failure in the gate.
                    logger.warning(
                        "Virtual server %s: keeping the gateway-wide PRM, "
                        "per-server resource_metadata could not be resolved: %s",
                        vs.path,
                        exc,
                    )
                    vs_resource_metadata = ""

                block = f"""
    # Virtual MCP Server: {safe_name}
    location {{{{ROOT_PATH}}}}{safe_vs_path} {{
        # Inbound rate limiting: this path fans out to the shared /validate auth
        # subrequest, so bound it at the edge (zones declared at http scope in
        # docker/nginx_rev_proxy_*.conf) to keep a flood from exhausting /validate.
        limit_req zone=mcp_gateway_edge burst=100 nodelay;
        limit_conn mcp_gateway_conn 100;

        set $virtual_server_id "{safe_id}";
        # Partitions virtual_router.lua's mapping cache by rendered config: the
        # lua_shared_dict survives a reload, and a mapping cached by the previous
        # config can name internal locations this config no longer has.
        set $vs_config_generation "{VS_CONFIG_GENERATION_PLACEHOLDER}";
        auth_request /validate;
        auth_request_set $auth_subrequest_status $upstream_status;
        auth_request_set $auth_entra_outage_marker $upstream_http_x_entra_group_lookup_unavailable;
        error_page 500 = @auth_internal_error;
        error_page 502 = @upstream_unavailable_jsonrpc;
        auth_request_set $auth_scopes $upstream_http_x_scopes;
        auth_request_set $auth_user $upstream_http_x_user;
        auth_request_set $auth_username $upstream_http_x_username;
        auth_request_set $auth_method $upstream_http_x_auth_method;
        # JSON-RPC error body for a refused request, returned by @forbidden_error.
        auth_request_set $mcp_error_body $upstream_http_x_mcp_error_body;
{_MCP_BODY_CAPTURE_SIZE_DIRECTIVES}
        rewrite_by_lua_file /etc/nginx/lua/capture_body.lua;
        content_by_lua_file /etc/nginx/lua/virtual_router.lua;

        # Route 401s through @auth_error so the WWW-Authenticate header
        # mandated by RFC 9728 §5.1 is emitted (issue #989).
        error_page 401 = @auth_error;
        error_page 403 = @forbidden_error;{vs_resource_metadata}
    }}"""
                location_blocks.append(block)
                logger.debug(f"Generated virtual server location block for {vs.path}")

            logger.info(f"Generated {len(location_blocks)} virtual server location blocks")
            return "\n".join(location_blocks)

        except Exception as e:
            logger.error(f"Failed to generate virtual server blocks: {e}", exc_info=True)
            return ""

    # Matches a `location [=] <path> {` directive so a generated block's nginx
    # location path can be extracted for collision dedup. The path is a greedy
    # run of non-whitespace and MUST be followed by whitespace then the opening
    # brace — otherwise a `{{ROOT_PATH}}` placeholder's own brace would be
    # mistaken for the block opener. Tolerates the unsubstituted `{{ROOT_PATH}}`
    # prefix (stripped by the caller before comparison).
    _LOCATION_DIRECTIVE_RE = re.compile(r"^\s*location\s+(?:=\s+)?(\S+)\s+\{", re.MULTILINE)

    @classmethod
    def _location_paths_in(
        cls,
        block_text: str,
    ) -> set[str]:
        """Extract the set of nginx location paths declared in a block string.

        Used to detect cross-block ``location`` collisions (duplicate location
        directives fail ``nginx -t`` and block the reload for the whole replica).
        Commented-out location lines (leading ``#``) are ignored — they are not
        live directives. The ``{{ROOT_PATH}}`` placeholder is stripped so paths
        compare on their post-substitution value.
        """
        paths: set[str] = set()
        for line in block_text.splitlines():
            stripped = line.lstrip()
            if stripped.startswith("#"):
                continue
            m = cls._LOCATION_DIRECTIVE_RE.match(line)
            if m:
                paths.add(m.group(1).replace("{{ROOT_PATH}}", ""))
        return paths

    def _create_generic_proxy_block(
        self,
        entity_type: str,
        path: str,
        target_url: str,
        streaming: bool = False,
        has_upstream_auth: bool = False,
    ) -> str:
        """Render one nginx location block routing a proxied non-MCP entity.

        The block proxies to the auth-server's generic hop
        (``{auth_server_url}/proxy/{entity_type}/{path}/``), NOT to the backend
        target directly — nginx never dials the registered target. The target URL
        is forwarded as ``X-Upstream-Url`` (via a SEPARATE ``$generic_backend_url``
        variable, never ``$backend_url``, to avoid tripping the MCP token mint) so
        ``/validate`` can cryptographically pin it into the generic-proxy token;
        IP-pinning and TLS SNI for the backend happen at the auth-server httpx
        layer, not here.

        When ``streaming`` is true the route disables nginx response buffering and
        raises the read timeout so a long-lived SSE / chunked upstream (e.g. an
        LLM proxied as a custom type) flows to the client incrementally instead of
        being held until complete. The ``$generic_streaming`` marker is forwarded
        on the /validate subrequest and bound into the token, so the hop switches
        to a StreamingResponse only when the SIGNED claim says so — never on a
        forgeable inbound header.

        When ``has_upstream_auth`` is true the route sets the
        ``$generic_has_upstream_auth`` marker (forwarded on /validate, bound into
        the token) so the hop knows to fetch the entity's decrypted upstream
        headers from the registry's internal vend endpoint and inject them on
        egress. Like ``$generic_streaming`` it is a fixed literal, never the
        secret; the encrypted header VALUES never enter the nginx config.

        Args:
            entity_type: Canonical entity type (e.g. "skill", "a2a_agent").
            path: The registered entity path (e.g. "/skills/proxy-demo").
            target_url: The resolved, egress-validated backend URL.
            streaming: Emit the buffering-off + long-timeout streaming variant.
            has_upstream_auth: Emit the upstream-auth marker (entity has custom
                headers to inject on egress).

        Returns:
            The nginx location block string (with ``{{ROOT_PATH}}`` placeholder).
        """
        entity_path = path.strip("/")
        proxy_target = f"{settings.auth_server_url.rstrip('/')}/proxy/{entity_type}/{entity_path}/"
        # Client-facing location = {prefix}/{type}/{name} (auto-derived, never
        # hand-entered). This is ONLY the outward path; the authz key is unchanged
        # — it still keys off $generic_proxy_kind ($entity_path) below and the
        # /proxy/{type}/{entity_path}/ proxy_pass, both of which use the FULL
        # registered path. Changing this line does not invalidate existing scopes.
        #
        # Normalise to a trailing slash (issue #1501): a bare location prefix-matches
        # unrelated routes (e.g. /gateway/skill/foobar), hijacking them into this
        # entity's /validate auth subrequest. A trailing-slash location matches only
        # the subtree and dedups exactly against the MCP/virtual location paths.
        location_path = (
            build_proxy_client_path(entity_type, path, settings.gateway_proxy_prefix).rstrip("/")
            + "/"
        )
        body_size = settings.gateway_generic_client_max_body_size
        # Streaming variant: disable nginx buffering (so SSE/chunked bytes are not
        # held), raise the read timeout for long-lived token streams, and set the
        # $generic_streaming marker (forwarded on /validate, bound into the token).
        # $generic_streaming is a fixed literal ("1"/"") — no untrusted input — so
        # it needs no sanitization. Non-streaming keeps the marker empty (map
        # default), so the mint stays buffered.
        if streaming:
            stream_read_timeout = settings.gateway_generic_stream_read_timeout_seconds
            streaming_directives = f"""
        # Streaming route: forward SSE/chunked bytes incrementally.
        set $generic_streaming "1";
        proxy_buffering off;
        proxy_read_timeout {stream_read_timeout}s;
        proxy_set_header Connection "";"""
        else:
            streaming_directives = ""
        # Upstream-auth marker: a fixed literal, never the secret. Signals the hop
        # to vend + inject the entity's registered upstream headers (values stay
        # in the registry). Empty (map default) when the entity has none.
        if has_upstream_auth:
            upstream_auth_directive = """
        set $generic_has_upstream_auth "1";"""
        else:
            upstream_auth_directive = ""
        return f"""
    # Proxied {entity_type}: {location_path}
    location {{{{ROOT_PATH}}}}{location_path} {{
        client_max_body_size {body_size};
        auth_request /validate;
        auth_request_set $auth_subrequest_status $upstream_status;
        auth_request_set $auth_entra_outage_marker $upstream_http_x_entra_group_lookup_unavailable;
        error_page 500 = @auth_internal_error;
        error_page 502 = @upstream_unavailable;
        auth_request_set $auth_internal_token_generic $upstream_http_x_internal_token_generic;
        auth_request_set $auth_user $upstream_http_x_user;
        auth_request_set $auth_scopes $upstream_http_x_scopes;

        # Strip client-authored copies of the body-capture headers. capture_body.lua
        # is the ONLY trusted producer of X-Body, and it does not run here (a generic
        # route forwards opaque bytes, and reading the body would break streaming
        # routes). The shared `location = /validate` block forwards client headers
        # verbatim (proxy_pass_request_headers on) and does not redefine X-Body, so
        # without this a caller could author the JSON-RPC view that /validate and the
        # metrics middleware read -- fabricating tool_execution / protocol_latency
        # series (with this entity's authz key as server_name) for an entity that
        # runs no MCP tools. Rewrite phase, so the mutation is visible to the
        # auth_request subrequest, which shares the parent's headers; clears only, so
        # no body is read and streaming is unaffected.
        rewrite_by_lua_block {{
            ngx.req.clear_header("X-Body")
            ngx.req.clear_header("X-Body-Uninspectable")
        }}

        # SEPARATE upstream variable ($generic_backend_url), NOT $backend_url: keeps
        # X-Resolved-Upstream empty on generic requests so the MCP token mint never
        # fires and exactly one (generic-audience) token is issued per request.
        set $generic_backend_url "{target_url}";
        set $generic_proxy_kind "{entity_type}";
        set $entity_path "{entity_path}";{streaming_directives}{upstream_auth_directive}
        proxy_set_header X-Upstream-Url $generic_backend_url;

        proxy_pass {proxy_target};
        proxy_http_version 1.1;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
        # The generic hop's verify_generic_proxy_token reads X-Internal-Token-Generic
        # (distinct from the MCP hop's X-Internal-Token so they never collide). Must
        # match that header name exactly, or the hop 401s "Missing internal proxy token".
        proxy_set_header X-Internal-Token-Generic $auth_internal_token_generic;
        proxy_set_header Authorization $http_authorization;
        proxy_set_header X-User $auth_user;
        proxy_set_header X-Scopes $auth_scopes;
        proxy_set_header X-Original-URL $scheme://$host$request_uri;
        proxy_pass_request_headers on;
        error_page 401 = @auth_error;
        error_page 403 = @forbidden_error;
    }}"""

    def _safe_generic_block(
        self,
        entity_type: str,
        path: str,
        target_url: str,
        streaming: bool = False,
        has_upstream_auth: bool = False,
    ) -> str | None:
        """Return a generic block, or None to SKIP if the target is invalid/denied.

        Render-time defense: a single malformed or SSRF-denied target
        that rendered a broken block would fail ``nginx -t`` and block the reload
        for EVERY route on the replica. Every guard here skips-with-WARNING and
        never raises into the render. Runs IN ADDITION to registration-time
        validation, because a stored row may predate the policy or have arrived
        via a path that bypassed the edge validators.

        Guards (defense-in-depth; registration validators are the primary line,
        but a stored row may predate the policy, be corrupt, or have arrived via a
        bypass path — this is the LAST gate before a live nginx config):
          - auth_server_url is set (else proxy_pass would be a relative self-loop);
          - scheme is http(s);
          - _assert_egress_allowed(target_url) passes (SSRF egress policy);
          - entity_type matches the strict token grammar (it is interpolated into
            the location path AND three directives; a corrupt value would break
            out even though canonical/custom types are validated at registration);
          - no ``..`` path segment (would path-traverse on the auth-server hop
            after nginx normalizes the proxy_pass URI);
          - neither the target, path, nor entity_type contains a character that
            could break out of the location/proxy_pass/set directive. ``$`` is
            denied in the target because it is placed inside a double-quoted
            ``set`` value where nginx would otherwise expand it as a variable.
        """
        try:
            if not settings.auth_server_url:
                raise ValueError("auth_server_url is not configured")
            if not (target_url.startswith("http://") or target_url.startswith("https://")):
                raise ValueError(f"non-http(s) target: {target_url!r}")
            _assert_egress_allowed(target_url)
            if not re.fullmatch(r"[a-z0-9_-]+", entity_type):
                raise ValueError(f"illegal entity_type token: {entity_type!r}")
            if ".." in path.split("/"):
                raise ValueError(f"path-traversal segment in path: {path!r}")
            # Chars that could break out of a location/proxy_pass/set directive.
            # ``$`` is target-only (nginx would expand it inside the quoted set
            # value); the rest apply to path and entity_type too.
            structural = ("\n", "\r", '"', ";", "{", "}", " ", "\t", "\\")
            if any(c in target_url for c in (*structural, "$")):
                raise ValueError("illegal character in target")
            if any(c in path for c in structural):
                raise ValueError("illegal character in path")
            return self._create_generic_proxy_block(
                entity_type, path, target_url, streaming, has_upstream_auth
            )
        except Exception as e:
            logger.warning(
                "Skipping generic block for %s%s (target=%s, reason=%s)",
                entity_type,
                path,
                redact_url(target_url),
                type(e).__name__,
            )
            GATEWAY_GENERIC_BLOCKS_DROPPED.labels(reason="invalid").inc()
            return None

    async def _generate_generic_proxy_blocks(
        self,
        claimed_paths: set[str],
    ) -> list[str]:
        """Generate generic-proxy location blocks for proxied non-MCP entities.

        Fetches the flag-gated proxied-resource list (zero DB queries when the
        feature is disabled), renders a safe block per entity, and drops any block
        whose nginx location path collides with an already-claimed path.

        Precedence: legacy MCP and virtual blocks are generated first and
        their paths passed in via ``claimed_paths``; generic is the LOWEST tier, so
        a generic block is dropped (never overrides) on collision — including
        generic-vs-generic, where the first-seen entity wins deterministically
        (resources are sorted by location path for stable ordering).

        Args:
            claimed_paths: nginx location paths already taken by higher-precedence
                (MCP / virtual) blocks. Mutated in place as generic paths are
                claimed, so later generic blocks see earlier ones.

        Returns:
            List of rendered generic location block strings (possibly empty).
        """
        resources = await _fetch_generic_proxied_resources()
        if not resources:
            return []

        blocks: list[str] = []
        for res in sorted(resources, key=lambda r: (r["entity_type"], r["path"])):
            block = self._safe_generic_block(
                res["entity_type"],
                res["path"],
                res["target_url"],
                res.get("streaming", False),
                res.get("has_upstream_auth", False),
            )
            if block is None:
                continue  # _safe_generic_block already logged + counted the drop
            block_paths = self._location_paths_in(block)
            collision = block_paths & claimed_paths
            if collision:
                logger.warning(
                    "Dropping generic block for %s%s: location path(s) %s already "
                    "claimed by a higher-precedence (MCP/virtual/earlier) block",
                    res["entity_type"],
                    res["path"],
                    sorted(collision),
                )
                GATEWAY_GENERIC_BLOCKS_DROPPED.labels(reason="collision").inc()
                continue
            claimed_paths |= block_paths
            blocks.append(block)

        logger.info(f"Generated {len(blocks)} generic-proxy location blocks")
        return blocks

    def _warn_virtual_once(
        self,
        message: str,
    ) -> None:
        """Log a virtual-backend problem at WARNING once, then at DEBUG.

        Config rendering runs on every reload-scheduler tick, so the same
        problem would otherwise be logged every few seconds.

        Args:
            message: The fully formatted log message.
        """
        if message in self._logged_virtual_warnings:
            logger.debug(message)
            return
        self._logged_virtual_warnings.add(message)
        logger.warning(message)

    def reset_virtual_warnings(self) -> None:
        """Forget logged virtual-backend warnings so the next render logs them again."""
        self._logged_virtual_warnings.clear()

    async def _renderable_virtual_backend(
        self,
        backend_path: str,
        server_repo: Any,
        backend_version: str | None = None,
    ) -> tuple[dict, str, str, str] | None:
        """Return the linked safe version, active egress mode, signed id and base path.

        Both location and mapping generation use this gate; a mapped backend
        cannot refer to an absent route or to a version the vend would reject.
        """
        try:
            validate_server_path(backend_path)
            if backend_version:
                validate_server_path(f"{backend_path}:{backend_version}")
        except UrlValidationError:
            self._warn_virtual_once(f"Skipping invalid virtual backend path {backend_path!r}")
            return None

        requested = await server_repo.get(backend_path)
        if not requested:
            self._warn_virtual_once(
                f"Backend server not found for virtual server mapping: {backend_path}"
            )
            return None
        base_path = requested.get("active_version_id") or backend_path
        try:
            validate_server_path(base_path)
        except UrlValidationError:
            self._warn_virtual_once(
                f"Skipping invalid active path for virtual backend {backend_path}"
            )
            return None
        active = await server_repo.get(base_path) if base_path != backend_path else requested
        if not active:
            self._warn_virtual_once(f"Active server not found for virtual backend {backend_path}")
            return None
        if not _virtual_backend_is_routable(active, base_path):
            self._warn_virtual_once(
                f"Skipping disabled or unhealthy virtual backend {backend_path}"
            )
            return None
        egress_mode = active.get("egress_auth_mode", "none")
        if egress_mode not in ("none", "pat", "oauth_user", "obo_exchange"):
            self._warn_virtual_once(f"Invalid egress auth mode for virtual backend {backend_path}")
            return None

        requested_version = backend_version or (
            requested.get("version") if base_path != backend_path else None
        )
        if (
            base_path != backend_path
            and backend_version
            and backend_version != requested.get("version")
        ):
            self._warn_virtual_once(f"Conflicting virtual backend version for {backend_path}")
            return None
        selected, version_id = active, ""
        if requested_version:
            routes = await self._resolve_version_routes(base_path, active)
            route = next((r for r in routes if r.label == requested_version), None)
            if route is None or base_path != backend_path and route.version_id != backend_path:
                self._warn_virtual_once(
                    f"Skipping unavailable virtual backend version {backend_path}"
                )
                return None
            selected, version_id = route.server, route.version_id

        if self._version_upstream(base_path, _VersionRoute("", version_id, selected), True) is None:
            self._warn_virtual_once(f"Skipping unsafe virtual backend endpoint for {backend_path}")
            return None
        if _virtual_backend_lacks_credential(
            selected, egress_mode, base_path, active.get("path") or base_path
        ):
            self._warn_virtual_once(
                f"Skipping virtual backend {backend_path}: it needs a credential "
                "the virtual server cannot send"
            )
            return None
        return selected, egress_mode, version_id, base_path

    async def _generate_virtual_backend_locations(
        self,
        virtual_servers: list,
    ) -> str:
        """Generate internal nginx location blocks for virtual server backends.

        Args:
            virtual_servers: List of VirtualServerConfig objects

        Returns:
            Nginx configuration string with internal backend location blocks
        """
        try:
            from registry.repositories.factory import get_server_repository

            server_repo = get_server_repository()

            # A pinned mapping must reach its own version document's backend,
            # not the active server's internal proxy location.
            backend_keys = {
                (tm.backend_server_path, tm.backend_version)
                for vs in virtual_servers
                for tm in vs.tool_mappings
            }

            if not backend_keys:
                return ""

            location_blocks = []
            rendered_locations: set[str] = set()
            for backend_path, backend_version in sorted(
                backend_keys, key=lambda item: (item[0], item[1] or "")
            ):
                location_path = self._virtual_backend_location(backend_path, backend_version)
                if location_path in rendered_locations:
                    continue
                renderable = await self._renderable_virtual_backend(
                    backend_path, server_repo, backend_version
                )
                if renderable is None:
                    continue
                rendered_locations.add(location_path)
                server_info, egress_mode, version_id, base_path = renderable
                admission_directive = _openapi_admission_directive(
                    base_path, server_info["proxy_pass_url"]
                )
                # The same function the vend uses to approve the signed upstream, so
                # the routed URL and the approved URL cannot drift.
                mcp_proxy_url = selected_upstream(server_info, True)
                if backend_version or version_id:
                    # The mapping owns one exact version: never let a client header
                    # change the signed destination chosen for this location.
                    version_selection = (
                        f'        set $backend_url "{self._sanitize_for_nginx_set(mcp_proxy_url)}";\n'
                        f'        set $resolved_version "{self._sanitize_for_nginx_set(version_id)}";'
                    )
                else:
                    version_routes = await self._resolve_version_routes(base_path, server_info)
                    version_selection = self._version_selection_directives(
                        base_path,
                        version_routes if egress_mode != "none" else version_routes[:1],
                        virtual=True,
                        enforce_pins=egress_mode != "none",
                    )

                # Pair each backend with an exact internal /validate capture.
                # ngx.location.capture does not run auth_request on the captured
                # location. Lua explicitly captures this sibling first, passing
                # the rewritten JSON-RPC body in X-Body and using its signed
                # response token for the backend hop.
                auth_location = location_path.replace("/_vs_backend", "/_vs_auth", 1)
                safe_backend_path = self._sanitize_for_nginx_set(base_path.rstrip("/"))
                auth_server_target = settings.auth_server_url.rstrip("/")
                safe_auth_url = f"{auth_server_target}/validate"
                safe_proxy_target = f"{auth_server_target}/mcp-proxy/{base_path.strip('/')}/"
                # A version-specific location signs its selected registered URL;
                # only the active base path authorizes the backend's scope and vend.
                auth_block = f"""
    location = {auth_location} {{
        internal;
{version_selection}
        proxy_pass {safe_auth_url};
        proxy_connect_timeout 10s;
        proxy_read_timeout 10s;
        proxy_send_timeout 10s;
        proxy_http_version 1.1;
        # This location proxies straight to the auth server's /validate; it never
        # passes through the template's shared `location = /validate` block, so
        # it repeats that block's header buffers here (issue #1939). The response
        # carries the scope-bearing X-Internal-Token minted for the backend
        # (X-Resolved-Upstream is set below) but no registry token, because
        # X-Registry-Api-Auth is cleared below, so it never carries the groups.
        proxy_buffer_size 64k;
        proxy_buffers 2 64k;
        proxy_busy_buffers_size 64k;
        # The Lua router treats any non-200, or a 200 without a signed
        # X-Internal-Token, as a failed backend authorization. In an
        # ngx.location.capture the error_page below did not rewrite the status
        # (an oversized auth response reached Lua as 502); it is kept to stop a
        # server-level error_page such as /502.html from answering here.
        error_page 500 502 504 = @auth_subrequest_failed;
        proxy_set_header Host $host;
        proxy_set_header X-Original-URL $scheme://$host{{{{ROOT_PATH}}}}{safe_backend_path}/mcp;
        # The parent URI is the only source of a virtual-resource token's
        # binding. The shared /validate location clears client-supplied copies.
        proxy_set_header X-Virtual-Original-URL $scheme://$host$request_uri;
        proxy_set_header X-Registered-Server-Path "{safe_backend_path}";
        proxy_set_header X-Registered-Route-Mode "virtual";
        proxy_set_header X-Resolved-Version $resolved_version;
        proxy_set_header X-Original-URI {{{{ROOT_PATH}}}}{safe_backend_path}/mcp;
        proxy_set_header X-Original-Method POST;
        proxy_set_header X-Resolved-Upstream $backend_url;
        proxy_set_header X-Validate-Source-Secret "{self._sanitize_for_nginx_set(settings.auth_server_nginx_marker_secret)}";
        proxy_set_header X-Validate-Binding-Secret "{self._sanitize_for_nginx_set(settings.auth_server_nginx_marker_secret)}";
        proxy_set_header X-Mcp-Connector-Binding "";
        proxy_set_header X-Mcp-Connector-URL "";
        proxy_set_header X-Body $http_x_body;
        proxy_set_header X-Body-Uninspectable $http_x_body_uninspectable;
        proxy_set_header X-Registry-Api-Auth "";
        proxy_set_header X-Resolved-Generic-Upstream "";
        proxy_set_header X-Generic-Proxy-Kind "";
        proxy_set_header X-Entity-Path "";
        proxy_set_header X-Generic-Streaming "";
        proxy_set_header X-Generic-Has-Upstream-Auth "";
        proxy_set_header X-Internal-Token-Generic "";
        proxy_set_header X-Internal-Token-Registry "";
        # Sent empty, as in the shared /validate location: the auth server
        # ignores them and a client value must never reach it.
        proxy_set_header X-User-Pool-Id "";
        proxy_set_header X-Client-Id "";
        proxy_set_header X-Region "";
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Authorization $http_x_authorization;
        proxy_set_header X-Internal-Token "";
        proxy_pass_request_headers on;
    }}"""
                location_blocks.append(auth_block)

                # Every backend goes through the auth-server MCP proxy, so one
                # pinned, SSRF-guarded client makes every backend connection: it
                # resolves, classifies and connects to the same address, which a
                # direct nginx proxy_pass cannot do (nginx re-resolves the name).
                mcp_proxy_read_timeout = _resolve_mcp_proxy_read_timeout_seconds()
                block = f"""
    location = {location_path} {{
        internal;
        # The signed upstream claim is already the exact resolved MCP endpoint.
        # Do not append /mcp to custom or nested transport paths a second time.
        proxy_pass {safe_proxy_target};
        proxy_http_version 1.1;
        # Reserved headers the hop could otherwise relay to the backend. The
        # caller's credentials stay: the hop reads and strips them itself.
{_vs_backend_header_clears()}
        proxy_set_header Host $host;
        proxy_set_header X-Internal-Token $http_x_internal_token;
        proxy_set_header X-Registered-Server-Path "{safe_backend_path}";
        proxy_set_header X-Registered-Route-Mode "virtual";
        proxy_set_header X-Mcp-Connector-Binding "";
        proxy_set_header X-Mcp-Connector-URL "";
        proxy_set_header X-Upstream-Url "";
        proxy_set_header X-User $http_x_user;
        proxy_set_header X-Username $http_x_username;
{admission_directive}
        proxy_set_header Accept "application/json, text/event-stream";
        proxy_set_header Content-Type $content_type;
        proxy_read_timeout {mcp_proxy_read_timeout}s;
        proxy_send_timeout {mcp_proxy_read_timeout}s;
        proxy_buffering off;
    }}"""
                location_blocks.append(block)
                logger.debug(
                    f"Generated virtual backend location for {backend_path} -> {location_path}"
                )

            logger.info(f"Generated {len(location_blocks)} virtual backend location blocks")
            return "\n".join(location_blocks)

        except Exception as e:
            logger.error(f"Failed to generate virtual backend locations: {e}", exc_info=True)
            return ""

    async def _write_virtual_server_mappings(
        self,
        virtual_servers: list,
    ) -> None:
        """Write pre-computed mapping JSON files for each virtual server.

        These files are consumed by virtual_router.lua at request time.

        Args:
            virtual_servers: List of VirtualServerConfig objects
        """
        try:
            from registry.repositories.factory import get_server_repository

            server_repo = get_server_repository()

            mappings_dir = VIRTUAL_MAPPINGS_DIR
            mappings_dir.mkdir(parents=True, exist_ok=True)

            for vs in virtual_servers:
                server_id = vs.path.replace("/virtual/", "", 1)

                # Build scope override lookup
                scope_overrides = {}
                for override in vs.tool_scope_overrides:
                    scope_overrides[override.tool_alias] = override.required_scopes

                tools = []
                tool_backend_map = {}
                # A mapped MCP App tool needs resources/read for its ui:// page,
                # so only then does the virtual server advertise resources.
                has_mcp_app_tool = False

                for tm in vs.tool_mappings:
                    # Only backends that get internal locations may appear in a
                    # mapping: the same check the location generator applies.
                    renderable = await self._renderable_virtual_backend(
                        tm.backend_server_path, server_repo, tm.backend_version
                    )
                    if renderable is None:
                        self._warn_virtual_once(
                            f"Omitting tool {tm.tool_name!r} of {vs.path}: "
                            f"backend {tm.backend_server_path} has no internal location"
                        )
                        continue
                    server_info, egress_mode, version_id, base_path = renderable
                    backend_key = version_id or base_path
                    backend_location = self._virtual_backend_location(
                        tm.backend_server_path, tm.backend_version
                    )
                    tool_display_name = tm.alias if tm.alias else tm.tool_name
                    description = tm.description_override or ""
                    input_schema: dict[str, Any] = {}
                    # title, annotations and outputSchema of the backend tool, so
                    # the Lua fallback tools/list keeps them (MCP field names).
                    tool_metadata: dict[str, Any] = {}
                    is_mcp_app_tool = False

                    for st in server_info.get("tool_list", []):
                        if st.get("name") == tm.tool_name:
                            description = tm.description_override or st.get("description", "")
                            input_schema = stored_input_schema(st)
                            tool_metadata = stored_tool_metadata(st)
                            is_mcp_app_tool = stored_ui_resource_uri(st) is not None
                            break
                    if is_mcp_app_tool:
                        has_mcp_app_tool = True

                    input_schema = _ensure_mcp_compliant_schema(input_schema)

                    # Per-tool scopes
                    required_scopes = scope_overrides.get(tool_display_name, [])

                    tools.append(
                        {
                            "name": tool_display_name,
                            "original_name": tm.tool_name,
                            "description": description,
                            "inputSchema": input_schema,
                            "backend_location": backend_location,
                            "backend_server_path": backend_key,
                            "block_server_path": base_path,
                            "backend_version": tm.backend_version,
                            "egress_auth_mode": egress_mode,
                            # The router always discovers these backends live: an
                            # egress backend's list can depend on the user's
                            # credential, the bundled registry tools filter their
                            # list per caller (issue #2079), and an MCP App
                            # backend's tools carry _meta (the ui:// page) and
                            # execution, which the stored tool list does not keep.
                            "live_discovery": _virtual_backend_is_brokered(
                                egress_mode, base_path, server_info.get("proxy_pass_url")
                            )
                            or count_mcp_app_tools(server_info.get("tool_list")) > 0,
                            # Only backends with an MCP App tool are asked for
                            # resources, since only their pages are advertised.
                            "mcp_app": is_mcp_app_tool,
                            "required_scopes": required_scopes,
                            **tool_metadata,
                        }
                    )

                    tool_backend_map[tool_display_name] = {
                        "backend_location": backend_location,
                        "backend_server_path": backend_key,
                        "block_server_path": base_path,
                        "original_name": tm.tool_name,
                        "backend_version": tm.backend_version,
                    }

                mapping_data = {
                    "server_name": vs.server_name,
                    "required_scopes": vs.required_scopes,
                    "tools": tools,
                    "tool_backend_map": tool_backend_map,
                    # The stored tool lists stay current only with tool refresh
                    # on, so only then may tools/list answer from this file.
                    "serve_tools_from_mapping": settings.tool_refresh_enabled,
                    "advertise_resources": has_mcp_app_tool,
                }
                if has_mcp_app_tool:
                    # The router corrects each page's Claude sandbox domain to
                    # the virtual server's own connector URL.
                    mapping_data["mcp_app_ui_domains"] = _virtual_mcp_app_ui_domains(vs.path)

                # Atomic, so virtual_router.lua never reads a half-written file.
                # Compact: the router copies the file into a shared dict.
                mapping_path = mappings_dir / f"{server_id}.json"
                _atomic_write_text(
                    mapping_path,
                    json.dumps(mapping_data, separators=(",", ":"), default=str),
                    record_metric=False,
                )

                logger.debug(f"Wrote virtual server mapping: {mapping_path}")

            logger.info(f"Wrote {len(virtual_servers)} virtual server mapping files")

        except Exception as e:
            logger.error(f"Failed to write virtual server mappings: {e}", exc_info=True)

    @staticmethod
    async def _agent_backend_resolves(
        hostname: str,
    ) -> bool:
        """Return True if the agent backend hostname resolves right now.

        Used to fail safe before emitting a literal ``proxy_pass`` in an agent
        block: an unresolvable host would make the whole nginx reload fail. Runs
        the blocking ``getaddrinfo`` in a thread so it does not block the event
        loop. An IP literal or a resolvable name (including a bare docker/service
        name valid on this host's network) returns True; a dead name returns
        False. Fails safe to False on lookup error so a bad host is skipped, not
        emitted.

        Args:
            hostname: Upstream host (no scheme or port); may be empty.

        Returns:
            True if the host resolves, else False.
        """
        if not hostname:
            return False
        import socket

        loop = asyncio.get_running_loop()
        try:
            await loop.run_in_executor(None, socket.getaddrinfo, hostname, None)
            return True
        except (OSError, UnicodeError) as exc:
            logger.debug(f"Agent backend host {hostname!r} did not resolve: {exc}")
            return False

    async def _generate_agent_location_blocks(self) -> str:
        """Generate nginx reverse-proxy location blocks for enabled A2A agents.

        Mirrors the MCP-server and virtual-server generators: each enabled
        agent gets location blocks that proxy A2A traffic through the gateway
        (centralized auth, metrics, network isolation) instead of clients
        connecting directly to the agent backend.

        Returns:
            Nginx configuration string, or an empty string when there are no
            enabled agents.
        """
        try:
            from registry.services.agent_service import agent_service

            enabled_paths = await agent_service.get_enabled_agents()
            if not enabled_paths:
                logger.debug("No enabled A2A agents found")
                return ""

            location_blocks = []
            for path in enabled_paths:
                agent = await agent_service.get_agent_info(path)
                if agent is None:
                    logger.warning(f"Enabled agent '{path}' has no card; skipping nginx block")
                    continue

                # Proxy to the real backend. In reverse-proxy mode the advertised
                # url is the gateway-facing address, so the registrant's backend
                # lives in proxy_pass_url; fall back to url for agents registered
                # before the flag was on (proxy_pass_url unset).
                backend_url = (getattr(agent, "proxy_pass_url", None) or agent.url or "").rstrip(
                    "/"
                )
                if not backend_url:
                    logger.warning(f"Agent '{path}' has no backend url; skipping nginx block")
                    continue

                # Only proxy true A2A agents. A non-A2A agent that happens to
                # carry a URL must not get a JSON-RPC proxy route.
                if (agent.supported_protocol or "").lower() != "a2a":
                    logger.debug(
                        f"Agent '{path}' protocol is {agent.supported_protocol!r} "
                        "(not 'a2a'); skipping nginx block"
                    )
                    continue

                # Never advertise a proxy path to a backend that is not
                # known-healthy, so the gateway does not route to a dead agent.
                if not HealthStatus.is_healthy(agent.health_status):
                    logger.debug(
                        f"Agent '{path}' health is {agent.health_status!r} "
                        "(not healthy); skipping nginx block"
                    )
                    continue

                # The agent block emits a LITERAL proxy_pass, which nginx resolves
                # at config-load time; a backend host that does not resolve then
                # makes the WHOLE nginx reload fail ("host not found in upstream"),
                # taking every route down, not just this agent. Fail safe: verify
                # the host resolves now and skip the block with a warning if it
                # does not (same posture as the health and no-url skips above), so
                # one dead backend host can never crash the reload. This is a real
                # DNS check (not the dot heuristic) so a legitimately-resolvable
                # bare docker/service name is kept and a dead FQDN is caught.
                backend_host = urlparse(backend_url).hostname or ""
                if not await self._agent_backend_resolves(backend_host):
                    logger.warning(
                        f"Agent '{path}' backend host {backend_host!r} does not "
                        "resolve; skipping nginx block so the reload cannot fail"
                    )
                    continue

                agent_path = (agent.path or path).strip("/")
                try:
                    block = self._create_agent_location_block(
                        agent_path,
                        backend_url,
                        agent.name,
                    )
                except ValueError as exc:
                    logger.warning(f"Skipping agent '{path}' with unsafe nginx input: {exc}")
                    continue
                location_blocks.append(block)
                logger.debug(f"Generated A2A agent location block for {agent_path}")

            logger.info(f"Generated {len(location_blocks)} A2A agent location blocks")
            return "\n".join(location_blocks)

        except Exception as e:
            logger.error(f"Failed to generate agent location blocks: {e}", exc_info=True)
            return ""

    def _create_agent_location_block(
        self,
        agent_path: str,
        backend_url: str,
        agent_name: str,
    ) -> str:
        """Create nginx location blocks for a single A2A agent.

        Emits an authorized card discovery location, an internal-only card
        upstream location, and an authorized JSON-RPC/HTTP+JSON endpoint under
        ``{ROOT_PATH}/agent/{agent_path}/``. The card handler reads the live
        card before sending response headers; it returns 502 if no declared
        interface matches the registered backend route.

        Args:
            agent_path: Agent path without surrounding slashes
                (e.g. ``flight-booking-agent``).
            backend_url: Agent backend base URL without a trailing slash.
            agent_name: Human-readable agent name (used in a comment only).

        Returns:
            Nginx configuration string with the three location blocks.

        Raises:
            ValueError: If ``agent_path`` or ``backend_url`` contains characters
                that are unsafe to interpolate into an nginx config.
        """
        if not _NGINX_AGENT_PATH_SAFE.match(agent_path):
            raise ValueError(f"unsafe agent path: {agent_path!r}")
        if not _NGINX_AGENT_URL_SAFE.match(backend_url):
            raise ValueError(f"unsafe agent url: {backend_url!r}")

        parsed_url = urlparse(backend_url)
        upstream_host = parsed_url.netloc
        # External services (https or FQDN) use the upstream hostname; bare
        # internal hostnames preserve the original Host header.
        if parsed_url.scheme == "https" or "." in upstream_host:
            host_header = upstream_host
        else:
            host_header = "$host"

        dns_resolver = _get_nginx_dns_resolver()
        dns_resolver_timeout = os.environ.get("NGINX_DNS_RESOLVER_TIMEOUT", "5")
        safe_name = self._sanitize_for_nginx_comment(agent_name)
        route = f"{AGENT_ROUTE_PREFIX}/{agent_path}"
        # Per the A2A spec the card document lives at a well-known path on the
        # ORIGIN, while the card's own "url" names the JSON-RPC endpoint and may
        # carry a path. Appending the suffix to backend_url asks the backend one
        # level too deep (https://host/a2a/.well-known/... -> 404), which broke the
        # card route for every spec-following agent while path-less ones looked
        # fine, since both spellings coincide there. _build_agent_health_urls in
        # registry/api/agent_routes.py derives this same URL from the origin; the
        # two must agree or the health check calls an agent healthy while its
        # gateway card route fails (issue #1724).
        card_origin = f"{parsed_url.scheme}://{upstream_host}"
        card_internal_uri = f"{{{{ROOT_PATH}}}}{route}/_agent_card_upstream"
        safe_backend_url = self._sanitize_for_nginx_set(backend_url)
        # nginx's location body filter cannot replace a successful upstream
        # status after headers are sent. Read the card in the content phase so
        # an unroutable remote declaration produces a genuine 502 instead.

        return f"""
    # A2A agent card (discovery): {safe_name}
    # Exact match so suffixes (e.g. /.well-known/agent-card.json/../secret)
    # cannot be smuggled through this proxy.
    location = {{{{ROOT_PATH}}}}{route}/.well-known/agent-card.json {{
        resolver {dns_resolver} valid=10s;
        resolver_timeout {dns_resolver_timeout}s;
        auth_request /validate;
        auth_request_set $auth_subrequest_status $upstream_status;
        auth_request_set $auth_entra_outage_marker $upstream_http_x_entra_group_lookup_unavailable;
        error_page 500 = @auth_internal_error;
        error_page 502 = @upstream_unavailable;
        auth_request_set $auth_scopes $upstream_http_x_scopes;
        set $agent_backend_url "{safe_backend_url}";
        set $agent_card_upstream "{card_internal_uri}";
        content_by_lua_file /etc/nginx/lua/agent_card_rewrite.lua;
        error_page 401 = @auth_error;
        error_page 403 = @forbidden_error;
    }}

    # Accessible only from the authenticated discovery handler above. Explicitly
    # strip gateway credentials again: internal subrequests inherit client headers.
    location = {card_internal_uri} {{
        internal;
        resolver {dns_resolver} valid=10s;
        resolver_timeout {dns_resolver_timeout}s;
        proxy_pass {card_origin}/.well-known/agent-card.json;
        proxy_http_version 1.1;
        proxy_ssl_server_name on;
        proxy_set_header Host {host_header};
        proxy_set_header X-Authorization "";
        proxy_set_header Cookie "";
        proxy_set_header Accept-Encoding "";
        # Card fetches do not consume caller identity. Clear spoofable copies
        # instead of forwarding headers that an agent could mistake for
        # validated gateway assertions.
        proxy_set_header X-User "";
        proxy_set_header X-Username "";
        proxy_set_header X-Scopes "";
        proxy_set_header X-Auth-Method "";
        proxy_pass_request_headers on;
    }}

    # A2A agent JSON-RPC endpoint: {safe_name}
    location {{{{ROOT_PATH}}}}{route}/ {{
        resolver {dns_resolver} valid=10s;
        resolver_timeout {dns_resolver_timeout}s;
        auth_request /validate;
        auth_request_set $auth_subrequest_status $upstream_status;
        auth_request_set $auth_entra_outage_marker $upstream_http_x_entra_group_lookup_unavailable;
        error_page 500 = @auth_internal_error;
        error_page 502 = @upstream_unavailable_jsonrpc;
        auth_request_set $auth_user $upstream_http_x_user;
        auth_request_set $auth_username $upstream_http_x_username;
        auth_request_set $auth_scopes $upstream_http_x_scopes;
        auth_request_set $auth_method $upstream_http_x_auth_method;
        # Rate-limit passthrough (issue #295): capture the throttle marker + headers
        # so @forbidden_error can turn a throttle-403 into a real 429 + Retry-After.
        auth_request_set $rl_throttled $upstream_http_x_ratelimit_throttled;
        auth_request_set $rl_limit $upstream_http_x_ratelimit_limit;
        auth_request_set $rl_reset $upstream_http_x_ratelimit_reset;
        auth_request_set $rl_retry $upstream_http_retry_after;

        # Attribute metrics to this specific agent. Without this, emit_metrics
        # derives the name from the first URI segment ("agent"), bucketing every
        # agent together. agent_path is validated by _NGINX_AGENT_PATH_SAFE.
        set $metrics_server_name "agent/{agent_path}";
        # Capture the JSON-RPC body (rewrite phase) so emit_metrics can record
        # the A2A method; per-agent invoke is enforced by the auth server via
        # the /validate subrequest above.
{_MCP_BODY_CAPTURE_SIZE_DIRECTIVES}
        rewrite_by_lua_file /etc/nginx/lua/capture_body.lua;
        log_by_lua_file /etc/nginx/lua/emit_metrics.lua;

        proxy_pass {backend_url}/;
        proxy_http_version 1.1;
        proxy_ssl_server_name on;
        # message/stream (SSE) can stay open for minutes; override nginx's 60s
        # default so streaming responses are not killed mid-flight.
        proxy_connect_timeout 10s;
        proxy_read_timeout 86400s;
        proxy_send_timeout 86400s;
        proxy_set_header Host {host_header};
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
        proxy_set_header X-Original-URL $scheme://$host$request_uri;
        # SECURITY (A2A egress trust model): X-Authorization carries the caller's
        # gateway credential -- it is validated at /validate and MUST NOT reach
        # this registrant-controlled backend, or a malicious agent could replay
        # it against the registry (the B1 / #1391 class of bug). Strip it and the
        # session Cookie (nginx forwards client request headers by default, so
        # Cookie must be cleared explicitly). The standard Authorization header is
        # left intact and forwarded end-to-end: per the A2A spec, the calling
        # agent obtains the target agent's credential out-of-band and presents it
        # in Authorization for the target to authenticate. The gateway is a policy
        # gate, not a credential broker -- it never mints or vends the agent's
        # credential. /validate authenticates the caller on X-Authorization only
        # (no Authorization fallback for agent paths) and refuses to forward an
        # Authorization equal to the validated X-Authorization, so a caller that
        # duplicates its gateway token into both headers cannot leak it here.
        proxy_set_header X-Authorization "";
        proxy_set_header Cookie "";

        # Forward validated auth context to the agent backend
        proxy_set_header X-User $auth_user;
        proxy_set_header X-Username $auth_username;
        proxy_set_header X-Scopes $auth_scopes;
        proxy_set_header X-Auth-Method $auth_method;

        # message/stream uses SSE; disable buffering for incremental delivery
        proxy_buffering off;
        proxy_set_header Accept $http_accept;

        error_page 401 = @auth_error;
        error_page 403 = @forbidden_error;
    }}"""

    def _generate_transport_location_blocks(
        self,
        path: str,
        server_info: dict[str, Any],
        version_routes: list[_VersionRoute] | None = None,
    ) -> list:
        """Generate nginx location blocks for different transport types."""
        blocks: list[str] = []

        # Render-time mirror of validate_server_path (issue #1501). A path that
        # normalizes to empty (a slashes-only value that bypassed registration
        # validation -- e.g. legacy data persisted before the guard existed)
        # would render as a gateway-wide `location /` block, subjecting every URL
        # to the /validate auth subrequest and shadowing the static catch-all.
        # Skip it and log, rather than emit a config that hijacks the whole
        # gateway: fail closed for this one server, keep the rest of the config.
        if not path or not path.strip("/"):
            logger.error(
                "Skipping nginx location block for server with empty/slashes-only "
                "path %r: it would render as a gateway-wide 'location /' block. "
                "This path should have been rejected at registration.",
                path,
            )
            return blocks

        proxy_pass_url = server_info.get("proxy_pass_url", "")
        supported_transports = server_info.get("supported_transports", ["streamable-http"])

        # Use the proxy_pass_url exactly as specified in the JSON file
        # Users are responsible for including /mcp, /sse, or any other path in the URL
        proxy_url = proxy_pass_url

        # Determine transport type based on supported_transports
        if not supported_transports:
            # Default to streamable-http if no transports specified
            transport_type = "streamable-http"
            logger.info(
                f"Server {path}: No supported_transports specified, defaulting to streamable-http"
            )
        elif "streamable-http" in supported_transports and "sse" in supported_transports:
            # If both are supported, prefer streamable-http
            transport_type = "streamable-http"
            logger.info(
                f"Server {path}: Both streamable-http and sse supported, preferring streamable-http"
            )
        elif "sse" in supported_transports:
            # SSE only
            transport_type = "sse"
            logger.info(f"Server {path}: Only sse transport supported, using sse")
        elif "streamable-http" in supported_transports:
            # Streamable-http only
            transport_type = "streamable-http"
            logger.info(
                f"Server {path}: Only streamable-http transport supported, using streamable-http"
            )
        else:
            # Default to streamable-http if unknown transport
            transport_type = "streamable-http"
            logger.info(
                f"Server {path}: Unknown transport types {supported_transports}, defaulting to streamable-http"
            )

        # Create a single location block for this server
        # The proxy_pass URL is used exactly as provided in the server configuration
        logger.info(f"Server {path}: Using proxy_pass URL as configured: {proxy_url}")

        block = self._create_location_block(
            path, proxy_url, transport_type, server_info, version_routes=version_routes
        )
        blocks.append(block)

        return blocks

    def _create_location_block(
        self,
        path: str,
        proxy_pass_url: str,
        transport_type: str,
        server_info: dict[str, Any] | None = None,
        version_routes: list[_VersionRoute] | None = None,
    ) -> str:
        """Create a single nginx location block with transport-specific configuration.

        Args:
            path: Server location path
            proxy_pass_url: Default backend URL
            transport_type: Transport type (streamable-http, sse, direct)
            server_info: Full server info dict
            version_routes: ``_resolve_version_routes`` output. None routes only
                the active version.

        Returns:
            Nginx location block as string
        """
        active_info = {**(server_info or {}), "proxy_pass_url": proxy_pass_url}
        if version_routes:
            routes = [_VersionRoute(version_routes[0].label, "", active_info), *version_routes[1:]]
        else:
            routes = [_VersionRoute(_DEFAULT_ACTIVE_VERSION_LABEL, "", active_info)]
        has_versions = len(routes) > 1

        # Defense-in-depth: every registry value interpolated below is escaped.
        # Registration-time validation already rejects nginx metacharacters, but
        # escaping here means legacy data persisted before validation existed
        # still cannot break out of a quoted directive context.
        safe_registered_path = self._sanitize_for_nginx_set(path.rstrip("/"))
        # MCP Apps connector URL: the registry's public origin plus the exact
        # request URI, or nothing when REGISTRY_URL is unset.
        connector_origin = _mcp_connector_origin()
        connector_value = (
            f"{self._sanitize_for_nginx_set(connector_origin)}$request_uri"
            if connector_origin
            else ""
        )

        # For servers that need a per-server PRM (obo_exchange on any provider,
        # oauth_user on Entra only -- see server_needs_per_server_prm), the 401
        # WWW-Authenticate must point MCP clients at the PER-SERVER PRM (so the
        # client discovers the per-server resource that matches its connection URL
        # and the Entra App ID URI, not the bare-origin gateway PRM Entra rejects).
        # Override the default global $mcp_resource_metadata in this location only.
        # Keycloak/Cognito 3LO keeps the global PRM (unchanged working behavior)
        # unless PER_SERVER_PRM_ALL_PROVIDERS is on, which covers every server.
        # RFC 9728 clients follow the resource_metadata from the 401 header in
        # preference to guessing.
        from registry.api.wellknown_routes import server_needs_per_server_prm

        obo_resource_metadata = ""
        if server_info and server_needs_per_server_prm(server_info.get("egress_auth_mode")):
            from registry.auth.oauth_metadata import build_per_server_prm_url

            try:
                append_mcp = server_info.get("append_mcp_path") is not False
                per_server_prm = build_per_server_prm_url(
                    settings.registry_url, path, append_mcp=append_mcp
                )
                # Defense-in-depth: the PRM URL embeds the registrant-supplied
                # server path (build_per_server_prm_url does a raw concat, no
                # escaping), so sanitize before it lands in the quoted
                # `set $mcp_resource_metadata "..."` directive -- matching the
                # escaping applied to every other interpolated value in this file
                # (e.g. $backend_url above). Without it, a path containing a
                # double-quote + semicolon could break out of the string and
                # inject nginx directives into the obo location block.
                safe_per_server_prm = self._sanitize_for_nginx_set(per_server_prm)
                obo_resource_metadata = (
                    f'\n        set $mcp_resource_metadata "{safe_per_server_prm}";'
                )
            except ValueError:
                obo_resource_metadata = ""

        # Extract hostname from proxy_pass_url for external services
        parsed_url = urlparse(proxy_pass_url)
        upstream_host = parsed_url.netloc

        # Determine whether to use upstream hostname or preserve original host
        # For external services (https), use the upstream hostname
        # For internal services (http without dots in hostname), preserve original host
        if parsed_url.scheme == "https" or "." in upstream_host:
            # External service - use upstream hostname. Sanitize before it is
            # interpolated into `proxy_set_header Host ...` (defense-in-depth: the
            # netloc comes from a proxy_pass_url whose metacharacters are rejected
            # at registration, but legacy data must not break out of the directive).
            host_header = self._sanitize_for_nginx_set(upstream_host)
            logger.info(f"Using upstream hostname for Host header: {host_header}")
        else:
            # Internal service - preserve original host
            host_header = "$host"
            logger.info("Using original host for Host header: $host")

        # Issue #1026 - route MCP traffic through auth_server proxy for tools/list filtering.
        # All MCP POSTs go to auth-server:8888/mcp-proxy/{server_name} instead of the upstream
        # directly. auth_server forwards the request to the original upstream (passed via
        # X-Upstream-Url) and filters `tools/list` responses when MCP_TOOLS_LIST_FILTER_ENABLED
        # is set. All other JSON-RPC methods are passed through unchanged, so the only latency
        # impact is the extra hop. Nginx never inspects the body or flag; auth_server decides.
        # We use the header strategy (X-Upstream-Url) so auth_server does not need a separate
        # MongoDB lookup per request, and version-aware upstream selection stays in nginx.
        mcp_proxy_target = f"{settings.auth_server_url}/mcp-proxy/" + path.strip("/") + "/"
        # The selected upstream is forwarded to auth_server via X-Upstream-Url and,
        # through the shared variables, bound into the /validate-minted token.
        proxy_directive = f"""
        # Version routing: the X-MCP-Server-Version header selects one of this
        # registration's own versions; an unknown value keeps the active one.
{self._version_selection_directives(path, routes, virtual=False, enforce_pins=False)}

        # Tell auth_server which upstream to forward to after filtering
        proxy_set_header X-Upstream-Url $backend_url;

        # Proxy to auth_server mcp-proxy hop (Issue #1026)
        proxy_pass {mcp_proxy_target};"""
        version_headers = (
            """

        # Add version info to response
        add_header X-MCP-Version-Routing "enabled" always;"""
            if has_versions
            else ""
        )

        # Resolve nginx read/send timeout from MCP_PROXY_TIMEOUT (+ buffer) so
        # the inner auth-server hop always times out first.
        mcp_proxy_read_timeout = _resolve_mcp_proxy_read_timeout_seconds()
        admission_directive = _openapi_admission_directive(
            path, (server_info or {}).get("proxy_pass_url"), proxy_pass_url
        )

        # Common proxy settings
        common_settings = f"""
        # Inbound rate limiting: every MCP request fans out to the shared
        # /validate auth subrequest, so bound it at the edge (zones + rationale
        # are declared at http scope in docker/nginx_rev_proxy_*.conf). Keeps a
        # flood on one server's /mcp-proxy/ path from exhausting /validate for
        # all servers. burst+nodelay give bursty MCP clients headroom.
        limit_req zone=mcp_gateway_edge burst=100 nodelay;
        limit_conn mcp_gateway_conn 100;

        # DNS resolver for dynamic proxy_pass upstreams: NGINX_DNS_RESOLVER,
        # else the container's /etc/resolv.conf nameservers, else public DNS.
        # See _get_nginx_dns_resolver.
        resolver {_get_nginx_dns_resolver()} valid=10s;
        resolver_timeout {os.environ.get("NGINX_DNS_RESOLVER_TIMEOUT", "5")}s;

        # Upstream timeouts for the browser -> nginx -> auth-server mcp_proxy
        # hop. read/send are derived from MCP_PROXY_TIMEOUT (+ a fixed buffer)
        # so nginx outlives the inner auth-server -> upstream hop: a
        # slow-but-progressing upstream is severed by auth-server (clean 504)
        # rather than cut short by nginx. Default (30s) yields 60s here,
        # matching nginx's historical implicit default, so behavior is
        # unchanged unless MCP_PROXY_TIMEOUT is raised. connect stays short
        # (the hop is in-cluster).
        proxy_connect_timeout 10s;
        proxy_send_timeout {mcp_proxy_read_timeout}s;
        proxy_read_timeout {mcp_proxy_read_timeout}s;
        # The /validate subrequest sees location-set variables, never raw
        # client-supplied registered-resource or route-mode headers.
        set $registered_server_path "{safe_registered_path}";
        set $registered_route_mode "direct";
        # $request_uri retains ROOT_PATH, escapes, a bare path and its query.
        set $mcp_connector_url "{connector_value}";

        # Authenticate request - pass entire request to auth server
        auth_request /validate;
        auth_request_set $auth_subrequest_status $upstream_status;
        auth_request_set $auth_entra_outage_marker $upstream_http_x_entra_group_lookup_unavailable;
        error_page 500 = @auth_internal_error;
        error_page 502 = @upstream_unavailable_jsonrpc;

        # Capture auth server response headers for forwarding
        auth_request_set $auth_user $upstream_http_x_user;
        auth_request_set $auth_username $upstream_http_x_username;
        auth_request_set $auth_client_id $upstream_http_x_client_id;
        auth_request_set $auth_scopes $upstream_http_x_scopes;
        auth_request_set $auth_method $upstream_http_x_auth_method;
        auth_request_set $auth_server_name $upstream_http_x_server_name;
        auth_request_set $auth_tool_name $upstream_http_x_tool_name;
        # Capture the /validate-minted internal JWT (binds identity/scopes/upstream).
        # mcp_proxy verifies this instead of trusting the forgeable X-* headers below.
        auth_request_set $auth_internal_token $upstream_http_x_internal_token;
        # Rate-limit passthrough (issue #295): capture the throttle marker + headers
        # so @forbidden_error can turn a throttle-403 into a real 429 + Retry-After.
        # auth_request only forwards 401/403, so /validate signals throttles as 403.
        auth_request_set $rl_throttled $upstream_http_x_ratelimit_throttled;
        auth_request_set $rl_limit $upstream_http_x_ratelimit_limit;
        auth_request_set $rl_reset $upstream_http_x_ratelimit_reset;
        auth_request_set $rl_retry $upstream_http_retry_after;
        # JSON-RPC error body for a refused request, returned by @forbidden_error.
        auth_request_set $mcp_error_body $upstream_http_x_mcp_error_body;
{proxy_directive}
        proxy_http_version 1.1;
        proxy_ssl_server_name on;
        proxy_set_header Host {host_header};
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;

        # Add original URL for auth server scope validation
        proxy_set_header X-Original-URL $scheme://$host$request_uri;

        # Pass through the original authentication headers
        proxy_set_header Authorization $http_authorization;
        proxy_set_header X-Authorization $http_x_authorization;
        proxy_set_header X-User-Pool-Id $http_x_user_pool_id;
        proxy_set_header X-Client-Id $http_x_client_id;
        proxy_set_header X-Region $http_x_region;

        # Forward MCP session ID for streamable-http transport
        proxy_set_header Mcp-Session-Id $http_mcp_session_id;

        # Forward auth server response headers to backend
        proxy_set_header X-User $auth_user;
        proxy_set_header X-Username $auth_username;
        proxy_set_header X-Client-Id-Auth $auth_client_id;
        proxy_set_header X-Scopes $auth_scopes;
        proxy_set_header X-Auth-Method $auth_method;
        proxy_set_header X-Server-Name $auth_server_name;
        proxy_set_header X-Tool-Name $auth_tool_name;
        # The internal JWT mcp_proxy verifies (it ignores the X-* headers above).
        proxy_set_header X-Internal-Token $auth_internal_token;
        proxy_set_header X-Registered-Server-Path "{safe_registered_path}";
        proxy_set_header X-Registered-Route-Mode "direct";
        # OpenAPI MCP admission marker: this server's own, or empty.
{admission_directive}
        proxy_set_header X-Mcp-Connector-Binding "";
        proxy_set_header X-Mcp-Connector-URL "";

        # Pass all original client headers
        proxy_pass_request_headers on;

        # Handle auth errors
        error_page 401 = @auth_error;
        error_page 403 = @forbidden_error;{obo_resource_metadata}{version_headers}"""

        # Transport-specific settings
        if transport_type == "sse":
            transport_settings = f"""
        # Capture request body for auth validation using Lua
{_MCP_BODY_CAPTURE_SIZE_DIRECTIVES}
        rewrite_by_lua_file /etc/nginx/lua/capture_body.lua;
        log_by_lua_file /etc/nginx/lua/emit_metrics.lua;

        # For SSE connections and WebSocket upgrades
        proxy_buffering off;
        proxy_cache off;
        proxy_set_header Connection $http_connection;
        proxy_set_header Upgrade $http_upgrade;
        # Explicitly preserve Accept header for MCP protocol requirements
        proxy_set_header Accept $http_accept;
        chunked_transfer_encoding off;"""

        elif transport_type == "streamable-http":
            transport_settings = f"""
        # Capture request body for auth validation using Lua
{_MCP_BODY_CAPTURE_SIZE_DIRECTIVES}
        rewrite_by_lua_file /etc/nginx/lua/capture_body.lua;
        log_by_lua_file /etc/nginx/lua/emit_metrics.lua;

        # HTTP transport configuration
        proxy_buffering off;
        proxy_set_header Connection "";
        # Explicitly preserve Accept header for MCP protocol requirements
        proxy_set_header Accept $http_accept;"""

        else:  # direct
            transport_settings = f"""
        # Capture request body for auth validation using Lua
{_MCP_BODY_CAPTURE_SIZE_DIRECTIVES}
        rewrite_by_lua_file /etc/nginx/lua/capture_body.lua;
        log_by_lua_file /etc/nginx/lua/emit_metrics.lua;

        # Generic transport configuration
        proxy_buffering off;
        proxy_cache off;
        proxy_set_header Connection $http_connection;
        proxy_set_header Upgrade $http_upgrade;
        chunked_transfer_encoding off;"""

        # Always normalise the location path to end with a trailing slash (issue #1501).
        # nginx treats `location /a` as a prefix match against ANY URL starting with
        # `/a` (e.g. /api/, /auth, /about), so a server registered at a short path
        # would silently hijack unrelated browser/API routes and subject them to
        # auth_request /validate. `location /a/` only matches /a/ and paths that
        # literally continue past the slash, so `/api/...` no longer matches. MCP
        # clients already call `/server-name/mcp` (or /sse), which continue to match.
        # A request for the bare `/a` does not match this block either: nginx answers
        # it with a 301 to `/a/`, which MCP clients do not follow on a POST.
        location_path = path.rstrip("/") + "/"
        logger.info(f"Creating location block for {location_path} with {transport_type} transport")

        body = f"{transport_settings}{common_settings}"
        block = f"""
    location {{{{ROOT_PATH}}}}{location_path} {{{body}
    }}"""

        # A root-endpoint server (append_mcp_path=False) is reached at the bare path:
        # that is the URL its per-server PRM resource and the UI Connect URL hand out.
        # Serve it with an exact-match location carrying the same body, so the request
        # is proxied instead of redirected. `location =` matches only that URI, so it
        # cannot reopen the prefix hijack above, and proxy_pass rewrites it to the
        # same /mcp-proxy/<path>/ the trailing-slash form reaches.
        if server_info and server_info.get("append_mcp_path") is False:
            bare_path = path.rstrip("/")
            if bare_path in TEMPLATE_EXACT_LOCATIONS:
                logger.error(
                    "Not adding a bare-path location for root-endpoint server %r: the "
                    "nginx template already declares 'location = %s', and a duplicate "
                    "would stop the whole config from loading.",
                    path,
                    bare_path,
                )
            else:
                block += f"""
    location = {{{{ROOT_PATH}}}}{bare_path} {{{body}
    }}"""

        return block


# Global nginx service instance
nginx_service = NginxConfigService()


class NginxReloadScheduler:
    """Coalesces multiple nginx reload requests into periodic batched reloads.

    Instead of reloading nginx on every server registration, callers invoke
    mark_dirty() which sets a boolean flag. A background task wakes every
    debounce_seconds, checks if the flag is set (or polls the DB for external
    changes in multi-replica deployments), regenerates the config if the
    rendered output differs from the last-applied version, and reloads nginx
    once.

    See issue #1087 and .scratchpad/lld-nginx-debounced-reload.md.
    """

    def __init__(
        self,
        debounce_seconds: float = 2.0,
        poll_external: bool = True,
    ) -> None:
        self._dirty: bool = False
        self._debounce_seconds = debounce_seconds
        self._poll_external = poll_external
        self._task: asyncio.Task | None = None
        self._stop_event: asyncio.Event = asyncio.Event()
        self._last_config_hash: str = ""
        self._flush_lock: asyncio.Lock = asyncio.Lock()

    def mark_dirty(self) -> None:
        """Signal that nginx config needs regeneration. Non-blocking."""
        self._dirty = True
        nginx_service._cached_server_names = None
        nginx_service.reset_virtual_warnings()

    def seed_hash(self, config_text: str) -> None:
        """Set the initial config hash after startup generation.

        Prevents a redundant reload on the first scheduler tick.
        """
        self._last_config_hash = hashlib.sha256(config_text.encode()).hexdigest()

    async def start(self) -> None:
        """Start the background flush loop. Call once at app startup."""
        self._task = asyncio.create_task(self._flush_loop())
        logger.info(
            "NginxReloadScheduler started (debounce=%.1fs, poll_external=%s)",
            self._debounce_seconds,
            self._poll_external,
        )

    async def stop(self) -> None:
        """Gracefully stop the flush loop. Performs one final flush if dirty."""
        self._stop_event.set()
        if self._task:
            await self._task

    async def flush_now(self) -> None:
        """Force an immediate regen+reload. Used for toggle/delete where the
        change must be reflected before the HTTP response returns."""
        await self._do_reload_if_changed()

    async def _flush_loop(self) -> None:
        while not self._stop_event.is_set():
            await asyncio.sleep(self._debounce_seconds)
            if self._dirty or self._poll_external:
                await self._do_reload_if_changed()

        if self._dirty:
            await self._do_reload_if_changed()

    async def _do_reload_if_changed(self) -> None:
        if not settings.nginx_updates_enabled:
            self._dirty = False
            return
        async with self._flush_lock:
            self._dirty = False
            try:
                enabled_servers = await _fetch_all_enabled_servers()
                config_text = await nginx_service.render_config(enabled_servers)
                if config_text is None:
                    return

                new_hash = hashlib.sha256(config_text.encode()).hexdigest()

                # Write the virtual server Lua mappings on every flush, before the
                # hash check. The Lua router re-reads them at request time, so a
                # mapping change needs no nginx reload. Changing a virtual server's
                # tools on backends it already uses leaves the nginx config
                # identical, so tying the mappings to a config change left the
                # router serving the old tool list.
                await nginx_service._commit_virtual_server_mappings()

                if new_hash == self._last_config_hash:
                    return

                async with nginx_service.reload_lock:
                    # Validate the candidate in-tree before it can persist as
                    # the live config; a rejected render restores last-good and
                    # raises, so the cold-start path can never load a bad file.
                    await asyncio.to_thread(
                        _write_and_validate_config, settings.nginx_config_path, config_text
                    )
                    reloaded = await asyncio.to_thread(nginx_service.reload_nginx)
                if reloaded:
                    self._last_config_hash = new_hash
                    logger.info(
                        "Debounced nginx reload completed (hash=%s)",
                        new_hash[:12],
                    )
                else:
                    self._dirty = True
            except Exception as e:
                logger.error("Debounced nginx reload failed: %s", e)
                self._dirty = True


async def _fetch_all_enabled_servers() -> dict[str, Any]:
    """Fetch all enabled servers from the DB for nginx config generation."""
    from registry.services.server_service import server_service

    enabled_servers: dict[str, Any] = {}
    for path in await server_service.get_enabled_services():
        info = await server_service.get_server_info(path)
        if info:
            enabled_servers[path] = info
    return enabled_servers


# Non-MCP entity types that route through the generic proxy hop. MCP servers keep
# their existing legacy path; virtual servers are alias-only (this feature does not
# emit generic blocks for them). Each maps to the repository factory getter.
_GENERIC_PROXY_ENTITY_TYPES: tuple[str, ...] = ("a2a_agent", "skill", "custom")


class _ProxiedRepository(Protocol):
    """Structural type shared by repositories queried for proxied records."""

    async def list_proxied(self) -> list[dict[str, Any]]: ...


async def _fetch_generic_proxied_resources() -> list[dict[str, Any]]:
    """Collect non-MCP entities that opt into the generic gateway proxy.

    Returns a list of ``{"entity_type", "path", "target_url"}`` for every
    agent/skill/custom entity that is proxied AND resolves to a target (via
    ``resolve_proxy_target``, which drops federated / disabled / auto-disabled /
    targetless rows). SSRF is NOT re-checked here — the render-time
    ``_safe_generic_block`` guard does that before emitting a block.

    SRE gate: when ``gateway_generic_proxy_enabled`` is false this
    issues ZERO DB queries — an upgraded deployment that hasn't enabled the
    feature pays no new per-tick fan-out. Block-generation gating alone is not
    enough; the FETCH itself is skipped.
    """
    if not settings.gateway_generic_proxy_enabled:
        return []

    # MCP servers keep their legacy /path block (handled by the enabled-server
    # path); only agents/skills/custom entities route through the generic hop.
    from registry.repositories.factory import (
        get_agent_repository,
        get_custom_entity_repository,
        get_skill_repository,
    )
    from registry.schemas.proxy_mixin import resolve_proxy_target

    repos: dict[str, _ProxiedRepository] = {
        "a2a_agent": get_agent_repository(),
        "skill": get_skill_repository(),
        "custom": get_custom_entity_repository(),
    }
    resources: list[dict[str, Any]] = []
    for entity_type, repo in repos.items():
        try:
            rows = await repo.list_proxied()
        except Exception as e:  # noqa: BLE001 - one repo failing must not break the render
            logger.error("list_proxied failed for %s: %s", entity_type, e, exc_info=True)
            continue
        for doc in rows:
            # Custom records carry their own type token; use it so the canonical
            # /{type}/{path} namespace matches the record's actual type.
            row_type = doc.get("entity_type") or entity_type
            target = resolve_proxy_target(row_type, doc)
            if not target:
                # Not renderable (federated / disabled / auto-disabled / no target).
                continue
            resources.append(
                {
                    "entity_type": row_type,
                    "path": doc["path"],
                    "target_url": target,
                    # Opt-in streaming: chunk-forward + buffering-off nginx route.
                    # Coerced to bool so a missing/None projection field is False.
                    "streaming": bool(doc.get("proxy_streaming")),
                    # Any stored/vended credential signal forces the hop through
                    # strict vending. This intentionally includes malformed legacy
                    # or bypass-written rows (for example orphaned ciphertext with
                    # no name metadata): the vend endpoint then rejects inconsistent
                    # storage instead of forwarding the request unauthenticated.
                    # Only this boolean enters nginx/the token; secret values do not.
                    "has_upstream_auth": bool(
                        doc.get("custom_header_names")
                        or doc.get("custom_header_overridable_names")
                        or doc.get("custom_headers_encrypted")
                    ),
                }
            )
    return resources


# Module-level singleton
nginx_reload_scheduler = NginxReloadScheduler(
    debounce_seconds=float(os.getenv("NGINX_RELOAD_DEBOUNCE_SECONDS", "5.0")),
    poll_external=os.getenv("NGINX_RELOAD_POLL_EXTERNAL", "true").lower()
    in ("1", "true", "yes", "on"),
)
