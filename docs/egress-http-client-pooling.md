# Egress HTTP connection pooling: operations guide

The gateway pools its outbound (egress) HTTP clients so repeated egress calls reuse warm TCP+TLS connections instead of handshaking on every request. This covers the OBO token exchange, the 3LO exchange/refresh, the egress-token vend, every MCP-proxy upstream stream (each MCP tool call, direct or through a virtual server, with or without an injected egress credential), the registry health-check loop, and the browser login OAuth callback (authorization-code token exchange + userinfo).

Calls to operator-configured services are pooled too, on the plain client: the auth-server providers' JWKS, discovery, token, userinfo, refresh and M2M requests; the IdP user and group admin APIs and the Okta and Auth0 M2M sync; registration webhooks, the registration gate, the ANS API, the GitHub App token and release check; telemetry; the remote embeddings endpoint and its IdP token; the federation token request; and the registry's calls to the auth-server and the metrics service. Synchronous code uses `shared_plain_client()`, the sync twin of `shared_plain_async_client()`, with the same pool settings. The cloud metadata probes are the one exception: they use a short-lived direct client, `instance_metadata_client()`, because they run once and must never reach a proxy.

The `mcpgw` MCP server pools the same way: its Registry API calls (`list_services`, `list_agents`, `list_skills`, `get_skill_content`, `search_registry`, `intelligent_tool_finder`, `healthcheck`) and its Keycloak M2M `client_credentials` token POST now all ride one process-lifetime pooled client instead of opening a fresh `httpx.AsyncClient` per call.

Pooling is on by default and requires no configuration. This page documents the tuning knobs, the observability signal, and the correct rollback lever.

## Configuration

All four settings are non-secret and wired across Docker (`.env`), ECS Terraform (`.tfvars`), and EKS Helm (`values.yaml`). See [`docs/unified-parameter-reference.md`](./unified-parameter-reference.md) for the per-surface names.

| Env var | Default | Meaning |
|---|---|---|
| `EGRESS_HTTP_POOL_MAX_CONNECTIONS` | `100` | Max total connections per pooled client. Bounds FD/ephemeral-port use under burst. Size above expected concurrent MCP streams + short calls. On the auth-server, every in-flight MCP tool call holds one connection of its profile's pool for up to `MCP_PROXY_TIMEOUT`, per worker: ordinary backends share the `proxy` pool, egress-credentialed backends the `egress-upstream` pool. A request beyond the limit waits for a free connection and returns 504 when the timeout passes. |
| `EGRESS_HTTP_POOL_MAX_KEEPALIVE` | `20` | Max idle keep-alive connections per pooled client. Clamped to `MAX_CONNECTIONS` at startup. |
| `EGRESS_HTTP_POOL_KEEPALIVE_EXPIRY_SECONDS` | `30` | Idle keep-alive expiry. **Set this below the shortest upstream/LB idle timeout** (see below). |
| `EGRESS_HTTP_POOL_CONNECT_RETRIES` | `1` | httpx transport connect-establishment retries. A request's timeout applies to each connect attempt, so against an unreachable host a call waits up to `(retries + 1) × timeout` before it fails: with the default, a 10 s IdP call can take about 20 s and the 5 s logout call about 10 s. The calls to operator-configured services moved onto the pool in this release and had no retry before. Set `0` to fail on the first connect failure, which also removes the retry from the sign-in and vend paths. For an HTTPS target, the TCP connect and the TLS handshake each get the connect timeout, so a host that is slow at both can take longer than that bound. |

Three processes read these settings: the registry, the auth-server, and the `mcpgw` MCP server. Set them identically on all three.

The standalone `cli/sync_okta_m2m.py` reads the same four variables. It calls registry code that uses the plain pooled client but cannot build the registry's settings, which require `SECRET_KEY`, so it configures the pool with `url_guard.use_standalone_egress_settings()` instead.

The registry and the auth-server share the guard/pool code (`registry/utils/url_guard.py` + `registry/core/config.py`). `mcpgw` cannot: its image (`docker/Dockerfile.mcp-server`) copies only `servers/mcpgw/`, so it has no `registry` package and no pydantic `Settings`. It therefore parses the same four env vars itself with bare `os.getenv` in `servers/mcpgw/http_pool.py`, using the same defaults and bounds (including the keep-alive clamp to `MAX_CONNECTIONS`). The pool code on the mcpgw side is duplicated **by necessity, not shared**: a change to one side has to be mirrored to the other by hand.

Implementation note (both sides): the limits are constructed **on the httpx transport**, not on the `AsyncClient`. `httpx.AsyncClient` ignores its own `limits=` whenever an explicit `transport=` is supplied (`AsyncClient._init_transport` returns the given transport untouched), so passing the limits to the client leaves the pool on httpx's defaults (100 / 20 / 5s) and makes all four settings inert. `tests/unit/utils/test_shared_http_clients.py` and `tests/unit/servers/mcpgw/test_http_pool.py` assert the configured values reach the live connection pool, not just the `httpx.Limits` object.

## Tuning `KEEPALIVE_EXPIRY` (the keep-alive race)

A pooled keep-alive connection can be closed server- or load-balancer-side after an idle period. httpx does **not** auto-retry a non-idempotent POST that lands on such a half-open connection, so the first request after an idle gap can fail.

- Set `EGRESS_HTTP_POOL_KEEPALIVE_EXPIRY_SECONDS` **below** the shortest idle timeout of anything the gateway calls out to (IdP token endpoints, the ALB in front of the registry vend, upstream MCP servers). Many ALBs/NLBs and IdP fronts close idle keep-alives at 10 to 60s. The 30s default is a starting point, not a guarantee: verify it against your fronting infrastructure.
- The OBO exchange and the egress-token vend additionally wrap their POST in a single transparent reconnect retry (they are idempotent), so a reset there is self-healed once. The 3LO exchange/refresh and the streaming paths do **not** retry (see below).
- On the `mcpgw` side *every* pooled hop is wrapped in that same single transparent reconnect retry, because every one of them is idempotent (GET reads, the semantic-search POSTs, and the `client_credentials` grant).

## Observability: `mcpgw_registry_egress_conn_reset_total{site}`

Counts pooled-client keep-alive resets that triggered the transparent reconnect retry, labeled by `site`:

| `site` | Emitted by | Hop |
|---|---|---|
| `obo` | auth-server (meter `mcp-auth-server`) | OBO token exchange POST |
| `vend` | auth-server (meter `mcp-auth-server`) | egress-token vend POST |
| `mcpgw_registry` | mcpgw (meter `mcp-gateway-mcpgw`) | mcpgw → Registry API calls |
| `mcpgw_m2m_token` | mcpgw (meter `mcp-gateway-mcpgw`) | mcpgw → Keycloak M2M `client_credentials` token POST |

A rising count means `KEEPALIVE_EXPIRY_SECONDS` is set **above** an upstream idle timeout. Lower it.

The two `mcpgw_*` label values are emitted by the **mcpgw process** and are scraped from mcpgw's own Prometheus listener (`mcpgw-server:9464`, scrape job `mcp-mcpgw`), not from the auth-server that emits `obo`/`vend` (`auth-server:9464`, job `mcp-auth-server`). The same metric name therefore spans services: aggregate by `job`/`instance` (and `site`) rather than summing the bare name, or one service's resets get silently folded into another's.

**Scope caveat (important):** on the registry/auth-server side this counter only covers the two POST hops that use the reconnect helper (`obo`, `vend`). It does **not** cover:

- the **3LO** exchange/refresh. Its POST is deliberately *not* retried, because authorization-code and refresh-token grants are single-use/rotating and a blind re-POST could double-spend the grant. A reset there surfaces as a transient "token endpoint unreachable" that the refresh worker retries on its next pass.
- the **streaming** hops (MCP-proxy upstream stream, health initialize/probe). A streaming POST cannot be wrapped by the reconnect helper, so a reset surfaces as a 502 (the MCP client) or a failed health check (retried next cycle).
- the **login callback** (authorization-code token exchange + userinfo). Its calls are pooled but not wrapped in the reconnect helper, so a reset surfaces as a failed login that the user retries.
- the **operator-configured calls** listed at the top of this page. They are pooled but not wrapped either, so a reset surfaces as one failed call: an admin API error, a failed webhook delivery, or a token request that its caller retries.

On `mcpgw`, `mcpgw_registry` + `mcpgw_m2m_token` cover every hop mcpgw makes *itself* (all are idempotent, all are wrapped), which is more than the registry/auth-server side gets. They do **not** cover fastmcp's own OAuth hops when `OIDC_ENABLED=true`: `OAuthProxy` builds clients inline for `/token` (login, client refresh, proactive refresh) and `/revoke` with no injection point in fastmcp 3.4.9 or 4.1.6, so those four call sites are unpooled, unguarded and uncounted. They fire per login/refresh rather than per tool call. The `/certs` JWKS fetch *is* covered: `JWTVerifier` accepts a public `http_client=` and is wired to the pooled client.

## Identifying the gateway's requests: `User-Agent`

Every egress client sends `User-Agent: mcp-gateway-registry/<version> (<component>)`, so an upstream server, an IdP or a forward proxy can tell the gateway's own requests apart in its logs. A process that does not name itself, such as `cli/sync_okta_m2m.py`, sends `mcp-gateway-registry/<version>` with no component. The component names the process that sent the request:

| Component | Process |
|---|---|
| `registry` | the registry |
| `auth-server` | the auth-server |
| `mcpgw` | the `mcpgw` MCP server |
| `openapi-mcp` | the OpenAPI MCP bridge |

The version is the release part of the registry version, for example `1.39.0`, taken from `BUILD_VERSION` in a container image or `git describe` in a checkout. A `git describe` suffix such as `-36-g5bc115fa`, which names the exact commit, is dropped, because the User-Agent also reaches MCP servers that any registrant can point the health check at. A version with no leading release number (a bare commit hash), with characters outside `A-Z a-z 0-9 . + _ -`, or longer than 64 characters, is sent as `unknown`. The `mcpgw` and `openapi-mcp` images read it from `BUILD_VERSION`, because they do not ship the registry's version module.

A `User-Agent` the caller sets wins. The MCP proxy hop relays the end client's own `User-Agent` to the MCP server, so a backend still sees, for example, Claude Code rather than the gateway. Only a relayed request that carries no `User-Agent` goes out with the gateway's. The cloud metadata probes send the gateway's `User-Agent` too. The forward-proxy `CONNECT` request itself carries none, because httpx does not copy request headers onto it.

## mcpgw scope

- mcpgw gets **one** process-lifetime, connection-pooled client covering every egress hop it makes: the 7 Registry API calls (`/api/servers`, `/api/agents`, `/api/skills`, skill content, `/api/search/semantic` ×2, `/api/servers/health`) and the Keycloak M2M `client_credentials` token POST.
- That client is **SSRF-guarded**, like the registry/auth-server pooled clients: `servers/mcpgw/http_pool.py::_GuardedAsyncTransport` validates and pins the destination on **every** request, before pool checkout. mcpgw's targets are operator config (`REGISTRY_BASE_URL`, `KEYCLOAK_INTERNAL_URL`), never request- or registrant-derived, so there is no policy decision to make. Trusting the configured hostnames is not the same as trusting what they *resolve to*. Both hops carry a privileged credential (registry API token / M2M access token) and return the response body to the MCP caller. So the guard hard-denies the classes that would turn a DNS answer into credential exfiltration: cloud metadata / workload-identity endpoints (EC2 IMDS, ECS task creds, EKS Pod Identity, Alibaba), link-local, unspecified, multicast and reserved. That includes the IPv6 wrappers that embed an IPv4 address (IPv4-mapped, NAT64, 6to4, Teredo), which are unwrapped before classification. The one exception is reserved IPv4 inside an operator `SSRF_ALLOWED_CIDRS` range (for example an Istio ServiceEntry VIP in `240.240.0.0/16`), which mcpgw reads from its environment with the same rule as the registry: never `255.255.255.255`, never reserved IPv6.
- The guard also restricts requests to the exact `(host, port)` pairs the process is configured for, derived from `REGISTRY_BASE_URL` and `KEYCLOAK_INTERNAL_URL`, so a future tool cannot quietly borrow this client, and its credentials, for a third destination. Both fall back to the same defaults `servers/mcpgw/server.py` uses (they are imported from one place, so the URL the tools build and the destination the guard admits cannot disagree), and Keycloak is admitted even when M2M and OIDC are both off: a spurious entry is harmless, a missing one would be an outage. The set is only ever empty if a configured URL is unparseable. That is a safety valve normal config cannot reach, since httpx would reject such a URL anyway. The IP classification always applies either way.
- Unlike the registry's default profile, mcpgw **allows** private-unicast, CGNAT and loopback addresses (matching the registry's own `EGRESS_UPSTREAM_PROFILE` semantics), because it legitimately talks to in-cluster service names (`registry`, `keycloak`) and to `localhost` in dev/stdio mode.
- When the guard refuses a destination, the MCP caller gets a fixed generic error that names no host or IP. The specific reason (the hostname, the resolved address, and which rule denied it) is logged once at `WARNING` in the mcpgw log as `Egress request blocked: ...`.
- mcpgw does **not** honor the `HTTP_PROXY`, `HTTPS_PROXY` or `NO_PROXY` environment variables. httpx reads them only when it builds its own transport, and mcpgw always supplies the guarded one. Its two destinations are in-cluster service names, so a proxy is not expected on this path; routing through one would also hand the pinned, credentialed request to a third party.
- Multi-address fallback is preserved, **including the timeout budget**: every resolver answer is validated, the transport tries each validated address in resolver order, and the caller's connect budget is *divided* across those attempts. Unguarded httpx hands the hostname to the connect layer, which walks the addresses inside one connect budget. Pinning replaces that, so without the split an N-address host would multiply the caller's timeout by N (a 30s call against a dead dual-stack upstream would hang ~120s with the default one connect retry). With the split the ceiling matches unguarded httpx, where `EGRESS_HTTP_POOL_CONNECT_RETRIES` still multiplies attempts per address. A dual-stack host with an unreachable AAAA (`localhost` → `::1`, IPv4-only listener) connects. A single denied answer fails the whole request closed, and answer ordering can never salvage it.
- The address that last connected is tried **first** on the next request, provided it is still among that request's freshly validated answers. Because the pool is keyed by the pinned IP, plain resolver order would make every request open a fresh connect to an unreachable first answer before reaching the warm keep-alive on the second, and those failed attempts evict the idle connections. That was measured at one new TCP connection per request for `localhost` → `::1, 127.0.0.1`, versus 9 connections for 2000 requests with the preference. It is a reordering hint, not a cache: an address DNS no longer returns is never used (rebind-safe). One residual divergence: only the *connect* budget is divided, so a saturated pool can spend one pool-acquisition budget per address (irrelevant at the default `MAX_CONNECTIONS=100` against 8 hops).
- URL userinfo is rejected outright: credentials belong in a per-request header, and pinning would otherwise carry `user:pass@` onto the rewritten request.
- What mcpgw's guard deliberately omits from the registry's: operator allowlists/profiles, the structural `validate_url` checks, and `coerce_ip_literal`'s obfuscated IPv4-literal spellings (decimal/octal/hex). Those exist for attacker-*supplied* URLs. An obfuscated literal is still handled, by a different mechanism: it does not parse as an IP, so it falls through to the resolver branch where `getaddrinfo` canonicalizes it and every answer is classified.
- The denial table is hand-duplicated from `url_guard`. A test asserts equivalence with `url_guard._ip_denial_reason(ip, allow_private=True)`, so drift on either side fails a test instead of silently narrowing the guard.
- **Per-request timeouts are preserved** (30s on the Registry API calls, 15s on the M2M token POST). The client's default timeout is only a fallback for a call that sets none.
- A **no-store cookie jar** is installed, so a `Set-Cookie` is never persisted onto a later or concurrent request sharing the client.
- Credentials ride **per-request headers only**. The shared client carries no default auth headers.
- Teardown is wired through `FastMCP(lifespan=...)`, which runs on stdio exit and on SIGINT. Under **SIGTERM** (`docker stop`, ECS task stop, Kubernetes pod termination) fastmcp 3.4.9 skipped it (not rechecked on 4.x): uvicorn re-raises the signal with the default handlers restored once `server.serve()` returns, so the lifespan shutdown never runs. That is benign for an httpx pool (no write buffering to flush, and the kernel reclaims the sockets), so do **not** rely on a guaranteed pool close on SIGTERM.

## Rollback

To back out pooling behavior at runtime **without redeploying code**:

- `EGRESS_HTTP_POOL_MAX_KEEPALIVE=0` is the most precise lever: the pool retains zero idle connections, so nothing is ever reused. Valid on all three processes.
- `EGRESS_HTTP_POOL_KEEPALIVE_EXPIRY_SECONDS=0` is equivalent in effect (an idle connection is retired immediately rather than never retained) and also valid on all three processes.

Either way `mcpgw_registry_egress_conn_reset_total` should fall to zero once reuse is off. That is the confirmation signal that the lever took effect.

Do **not** use `EGRESS_HTTP_POOL_MAX_CONNECTIONS=1` as a rollback: a single connection is still kept alive and reused, and it serializes all egress. It is not equivalent to the old per-call behavior.

Note the limits of a runtime rollback on mcpgw: disabling reuse does **not** disable the two other behaviors this change introduced, the multi-address fallback loop and the single reconnect retry. Neither has an env lever; backing those out is a code change.

A full code rollback is reverting the egress call sites to per-call clients. For mcpgw, that means the eight call sites in `servers/mcpgw/server.py` (and dropping the `JWTVerifier(http_client=...)` injection).

## Security notes

- **Registry / auth-server:** the SSRF guard is unchanged. Every request is validated and pinned to a public IP by the guarded transport *before* pool checkout, and the pool is keyed by the pinned IP, so a rebound hostname re-resolves to a new pool entry (rebind-safe). `verify` is part of the pooled-client key (those clients are keyed per `(profile, verify)`; mcpgw has a single client and never varies `verify`).
- **mcpgw:** same per-request validate-and-pin, but private/CGNAT/loopback are allowed by design and the destination set is restricted to the two configured `(host, port)` pairs. See "mcpgw scope" above.
- Shared clients hold no request state, and the registry and auth-server enforce it. A pooled client refuses any change to `auth`, `headers`, `cookies`, `params`, `base_url`, `event_hooks`, `timeout` or `follow_redirects`, refuses in-place edits to its default headers, stores no cookie, and cannot have its cookie jar swapped for one that does. So no caller can add a credential, cookie or hook that would ride on another user's request. Every credential and timeout is passed per request. Using a pooled client as an `async with` (or `with`) target raises, because leaving the block would close the pool for every other caller. mcpgw keeps its own no-store cookie jar and per-request credentials, but does not enforce the rest.
- The IdP CA contexts (`REQUESTS_CA_BUNDLE` / `CURL_CA_BUNDLE` on the auth-server, `PF_ADMIN_CA_BUNDLE` on the registry) are built once per path and cached, so the pool keyed by them is reused. A bundle rotated in place at the same path takes effect after a restart. Under `requests` the file was read on every call.
- The pooled clients follow no redirects. The auth-server providers used to call their IdP with `requests`, which follows redirects, so a token request answered with a `307` or `308` re-sent its client secret to the new location. Such a request now fails instead. Configure the IdP's final URL.
- Because the pool is keyed by the pinned IP, two hostnames that resolve to the same IP can share one connection (coalescing). This is safe, because each request is independently pinned and carries the correct `Host`. But do **not** enable HTTP/2 on these clients, which would coalesce far more aggressively across hostnames on a shared cert. It is not reachable on mcpgw in practice: it has two destinations, they are distinct container IPs / Service Connect aliases / ClusterIPs in every supported deployment, both default to plain HTTP (no cert identity involved), and the destination allowlist rejects anything else.
- The browser-login OAuth callback (authorization-code exchange + userinfo) pools its calls on the **plain** (un-SSRF-guarded) shared client, not the guarded credentialed-OAuth client. Its target is the operator-configured login IdP from `oauth2_providers.yml` (for Keycloak/PingFederate the in-cluster `KEYCLOAK_URL` / base URL, which defaults to `http://`), and the HTTPS-only credentialed-OAuth guard would reject an `http://` in-cluster token endpoint and break login. The target is static operator config, never request- or registrant-derived, so the plain client is appropriate; credentials still ride per-request.
