# Unified Configuration Parameter Reference

*Created: 2026-05-10*
*Status: Living document — update on every PR that adds, renames, or removes a configuration parameter. See also [`configuration.md`](configuration.md) for full parameter semantics.*

---

## Purpose

The MCP Gateway Registry is configured identically across **three deployment surfaces**. The *same logical parameter* carries a different name, lives in a different file, and is verified with a different command depending on how you deploy. This document maps every parameter across all three surfaces so that:

- Operators can find the right variable name for their deployment.
- Reviewers can confirm a new parameter was wired through all three surfaces.
- The naming drift between `SCREAMING_SNAKE_CASE`, `snake_case`, and `camelCase` is visible and intentional, not accidental.

---

## The Three Deployment Surfaces

| # | Surface | Primary Naming | Where you SET the parameter | Where you VERIFY the parameter was applied |
|---|---------|----------------|-----------------------------|--------------------------------------------|
| 1 | **Docker / docker-compose** (local dev + single-host prod) | `SCREAMING_SNAKE_CASE` env vars | `.env` (copy from [`.env.example`](../.env.example)). Also wired into: [`docker-compose.yml`](../docker-compose.yml), [`docker-compose.podman.yml`](../docker-compose.podman.yml), [`docker-compose.prebuilt.yml`](../docker-compose.prebuilt.yml), [`docker-compose.dhi.yml`](../docker-compose.dhi.yml) | `docker exec <container> env \| grep <VAR>`, and the UI at **Settings → System Config → Configuration** (also [`GET /api/config/full`](../registry/api/config_routes.py)) |
| 2 | **Terraform / AWS ECS** (managed AWS deployment) | `snake_case` Terraform variables | `terraform/aws-ecs/terraform.tfvars` (copy from [`terraform.tfvars.example`](../terraform/aws-ecs/terraform.tfvars.example)). Also wired into: [`variables.tf`](../terraform/aws-ecs/variables.tf), [`main.tf`](../terraform/aws-ecs/main.tf), [`modules/mcp-gateway/variables.tf`](../terraform/aws-ecs/modules/mcp-gateway/variables.tf), [`modules/mcp-gateway/ecs-services.tf`](../terraform/aws-ecs/modules/mcp-gateway/ecs-services.tf) | `terraform plan`, ECS console task-definition env block, CloudWatch logs, or hit `/api/config/full` on the deployed ALB |
| 3 | **Helm / Kubernetes (EKS)** | `camelCase` Helm values | [`charts/mcp-gateway-registry-stack/values.yaml`](../charts/mcp-gateway-registry-stack/values.yaml) for the full stack, or per-subchart: [`charts/registry/values.yaml`](../charts/registry/values.yaml), [`charts/auth-server/values.yaml`](../charts/auth-server/values.yaml), [`charts/mcpgw/values.yaml`](../charts/mcpgw/values.yaml), [`charts/mongodb-configure/values.yaml`](../charts/mongodb-configure/values.yaml), [`charts/keycloak-configure/values.yaml`](../charts/keycloak-configure/values.yaml). Container env wired in each chart's `templates/deployment.yaml` and `templates/secret.yaml`. | `helm template charts/mcp-gateway-registry-stack \| grep <VAR>`, `kubectl describe pod <pod> \| grep <VAR>`, or hit `/api/config/full` on the ingress |

### Verifying configuration via the API

The registry already exposes a configuration dump endpoint — we do **not** need to build one for this effort:

| Endpoint | Access | Purpose |
|----------|--------|---------|
| `GET /api/config` | Any authenticated caller (Bearer JWT or cookie session). Nginx gates `/api/*` via `auth_request /validate`. | Minimal config: deployment mode, feature flags |
| `GET /api/config/full` | Admin only, **cookie session only** — Bearer JWT does not currently work even for admin users (see note below) | Grouped full configuration. Sensitive values masked. Wired in [`registry/api/config_routes.py`](../registry/api/config_routes.py) |
| `GET /api/config/export?format={env\|json\|tfvars\|yaml}` | Admin only, **cookie session only** — same limitation as `/api/config/full` | Export config in the surface-native format. Use `include_sensitive=true` with caution. |

These endpoints are the **authoritative source** for what the running registry actually sees — always use them to verify before filing a "config not applied" bug.

#### Current limitation: Bearer token does not work on `/api/config/full` or `/api/config/export` (2026-05-10)

Verified against a deployed registry (`https://<registry-host>`) using a signed JWT from the "Generate JWT Token" UI flow (a self-signed admin token with `is_admin=true`, the same token family `registry_management.py` uses):

| Endpoint | Auth | Result |
|----------|------|--------|
| `GET /api/config` | `Authorization: Bearer <jwt>` | **200 OK** — returns deployment_mode, registry_mode, nginx_updates_enabled, registration_gate_enabled, asset_lifecycle_statuses, features |
| `GET /api/auth/me` | `Authorization: Bearer <jwt>` | **200 OK** — confirms `is_admin: true`, admin groups, admin scopes |
| `GET /api/config/full` | `Authorization: Bearer <jwt>` | **401** `{"detail":"Authentication required"}` — despite token being admin |
| `GET /api/config/export?format=env` | `Authorization: Bearer <jwt>` | **401** `{"detail":"Authentication required"}` — same |

Root cause: the 401 text matches the session-cookie-only helpers in [`registry/auth/dependencies.py:30,74`](../registry/auth/dependencies.py) (`get_current_user` and `get_user_session_data`), not the 403 "Admin access required" that the handler itself would raise. That means the `Depends(enhanced_auth)` chain for these two endpoints resolves into a cookie-session-only path on this deployment and never reaches the `is_admin` check.

**Workarounds for now:**
- Use the UI at **Settings → System Config → Configuration** (logged in as admin via browser).
- Or `curl -b cookies.txt` after logging into the UI and saving the session cookie.
- Or hit `/api/config` (works with Bearer) for the subset of fields exposed there.

**Cookie-based curl attempt (2026-05-10).** Retested with a manually captured `mcp_gateway_session` cookie (1,737 bytes, Starlette-signed). nginx returned HTTP 401 with `WWW-Authenticate: Bearer`, meaning the auth-server's `/validate` rejected the cookie via `validate_session_cookie()` ([auth_server/server.py:630](../auth_server/server.py#L630)). Most likely causes: cookie expired, `SECRET_KEY` rotated since the cookie was issued, or the cookie was issued on a different host. Net effect: even the documented cookie-only path is brittle for out-of-band testing — browser session is the only reliable path right now.

**Follow-up work:** `/api/config/full` and `/api/config/export` should accept Bearer JWTs for admin callers too. The fix is in `registry/auth/dependencies.py` — widen the `enhanced_auth` path so Bearer admin tokens are accepted on these endpoints. **Separate issue to be filed** once we confirm intent (some deployments may deliberately keep these cookie-only as defense-in-depth).

---

## How to read the tables

Each logical-group table has columns:

| Column | Meaning |
|--------|---------|
| **Parameter** | Human-readable name of the setting. |
| **Docker (`.env`)** | Variable name in [`.env.example`](../.env.example) / `.env`. |
| **Terraform (`.tfvars`)** | Variable name in [`terraform/aws-ecs/terraform.tfvars.example`](../terraform/aws-ecs/terraform.tfvars.example). Blank = not exposed on this surface (deployment-agnostic or not yet wired). |
| **Helm (`values.yaml`)** | YAML path in the stack chart, e.g. `registry.app.deploymentMode`. Blank = not exposed on this surface. |
| **Purpose** | One-line description. See [`configuration.md`](configuration.md) for full semantics. |

Conventions:
- A blank cell means the parameter is **not configurable** on that surface — either it is deployment-specific (e.g. CloudFront only applies to ECS) or the wiring is missing (flag this in a PR).
- `—` in **Purpose** means the parameter mirrors the row directly above.
- Secrets/sensitive values are flagged with **(secret)** — these must use AWS Secrets Manager (Terraform) or `existingSecret` / `secretKeyRef` (Helm), never plain values in version control.

---

## Group 1 — Registry Identity & Card

Registry metadata used for federation, discovery, and the header UI.

| Parameter | Docker (`.env`) | Terraform (`.tfvars`) | Helm (`values.yaml`) | Purpose |
|-----------|-----------------|-----------------------|----------------------|---------|
| Public registry URL | `REGISTRY_URL` | — (derived from `base_domain` / `use_regional_domains`) | `global.domain` (plus `registry.registryCard.url`) | Public URL the registry is reachable at. On the auth server its origin is one of the two the gateway accepts for an MCP request signed in with the browser session cookie. |
| Registry display name | `REGISTRY_NAME` | `registry_name` | `registry.registryCard.name` | Human-readable name (falls back to a random docker-style name). |
| Operating organization | `REGISTRY_ORGANIZATION_NAME` | `registry_organization_name` | `registry.registryCard.organizationName` | Organization that runs this registry. |
| Description | `REGISTRY_DESCRIPTION` | `registry_description` | `registry.registryCard.description` | Federation-visible description. |
| Admin contact email | `REGISTRY_CONTACT_EMAIL` | `registry_contact_email` | `registry.registryCard.contactEmail` | Optional contact. |
| Contact / docs URL | `REGISTRY_CONTACT_URL` | `registry_contact_url` | `registry.registryCard.contactUrl` | Optional link. |
| Federation registry id | — (set at runtime via API) | `registry_id` | `global.federation.registryId` / `registry.app.registryId` | Unique identifier for this instance in peer federation. |

### Registry Ingress Hostnames (Helm / Kubernetes)

The stack and standalone Registry charts expose these values under `global.ingress`.
Additional hostnames are aliases for the same registry backend; DNS and TLS
coverage must be configured separately. The chart propagates aliases to the
registry/auth-server trusted-host allowlists, registry CORS origins, nginx server
names, and (when using bundled Keycloak) OAuth redirect and web-origin settings.

| Helm value | Purpose |
|------------|---------|
| `global.ingress.registrySubdomain` | Host prefix used in subdomain routing mode. Defaults to `mcpregistry`, preserving `<prefix>.<global.domain>`. Ignored in path routing mode. |
| `global.ingress.additionalHostnames` | Optional list of full hostnames to add to the Registry Ingress and associated application/auth configuration. Example: `- mcp-registry.example.com`. |

---

## Group 2 — Deployment Mode & UI Visibility

Controls registry-vs-gateway integration and which tabs render in the UI. See [`configuration.md#deployment-mode-configuration`](configuration.md).

| Parameter | Docker (`.env`) | Terraform (`.tfvars`) | Helm (`values.yaml`) | Purpose |
|-----------|-----------------|-----------------------|----------------------|---------|
| Deployment mode | `DEPLOYMENT_MODE` | `deployment_mode` | `registry.app.deploymentMode` | `with-gateway` (nginx integration) or `registry-only`. |
| Registry mode | `REGISTRY_MODE` | `registry_mode` | `registry.app.registryMode` | `full`, `mcp-servers-only`, `agents-only`, `skills-only`. |
| Internal-only deployment | `INTERNAL_ONLY_DEPLOYMENT` | `internal_only_deployment` | `registry.app.internalOnlyDeployment` | Telemetry label marking an internal/workshop deployment (default `false`). Does not change access control. |
| Internal deployment type | `INTERNAL_DEPLOYMENT_TYPE` | `internal_deployment_type` | `registry.app.internalDeploymentType` | `none`/`dev`/`workshop`/`other` (default `none`); forced to `none` when internal-only is false, defaults to `dev` when internal-only is true and unset. |
| Show Servers tab | `SHOW_SERVERS_TAB` | `show_servers_tab` | `registry.app.showServersTab` | UI tab toggle (AND-ed with `REGISTRY_MODE`). |
| Show Virtual Servers tab | `SHOW_VIRTUAL_SERVERS_TAB` | `show_virtual_servers_tab` | `registry.app.showVirtualServersTab` | — |
| Show Skills tab | `SHOW_SKILLS_TAB` | `show_skills_tab` | `registry.app.showSkillsTab` | — |
| Show Agents tab | `SHOW_AGENTS_TAB` | `show_agents_tab` | `registry.app.showAgentsTab` | — |
| UI title override | `UI_TITLE` | `ui_title` | `registry.app.uiTitle` | Custom title shown in the UI header, login, and logout, and written into the page `<title>` and meta description before the UI loads (see [UI branding](ui-branding.md)). Empty defers to the deployment-mode default (`AI Gateway & Registry` or `AI Registry`). Logos, colors and themes are set separately through the branding folder (see Group 25b and [UI branding](ui-branding.md)). |
| Disable built-in demo server | `DISABLE_AI_REGISTRY_TOOLS_SERVER` | `disable_ai_registry_tools_server` | `registry.app.disableAiRegistryToolsServer` | Prevent auto-registration of the built-in `airegistry-tools` demo server. |

---

## Group 3 — Auth Server URLs & JWT

Internal and external URLs for the auth server, plus internal JWT signing.

| Parameter | Docker (`.env`) | Terraform (`.tfvars`) | Helm (`values.yaml`) | Purpose |
|-----------|-----------------|-----------------------|----------------------|---------|
| Podman gateway HTTP port | `REGISTRY_HTTP_HOST_PORT` | N/A | N/A | Host port for the gateway on Podman. Default `8080`. |
| Podman gateway HTTPS port | `REGISTRY_HTTPS_HOST_PORT` | N/A | N/A | Host port for HTTPS on Podman. Default `8443`. |
| Podman auth server port | `AUTH_SERVER_HOST_PORT` | N/A | N/A | Host port for direct auth server checks on Podman. Default `8888`. |
| Auth server internal URL | `AUTH_SERVER_URL` | — (constructed by module) | `registry.app.authServerUrl` | Server-to-server URL inside the container network. |
| Auth server external URL | `AUTH_SERVER_EXTERNAL_URL` | — (from domain config) | `auth-server.app.externalUrl` | Public URL for browser redirects. Its origin is also accepted as the `Origin` of an MCP request signed in with the browser session cookie. |
| Internal JWT issuer | (constant in code) | — | `auth-server.app.jwtIssuer` | `iss` claim on internal service JWTs. |
| Internal JWT audience | (constant in code) | — | `auth-server.app.jwtAudience` | `aud` claim on internal service JWTs. |
| App secret key **(secret)** | `SECRET_KEY` (required) | `secret_key` via `TF_VAR_*` / Secrets Manager (required) | `global.secretKey` (Helm chart auto-generates at install time if unset) | JWT signing + session-cookie signing + at-rest encryption of OAuth `id_token`. **Required** — auth_server and registry refuse to start without it (the previous per-replica random fallback caused `BadSignature` across replicas). Must be identical across all auth_server and registry replicas. Rotating invalidates stored creds and active sessions; rotation requires a process restart, not a SIGHUP reload. **Must be high-entropy (32+ bytes from a CSPRNG)** — read access to the `oauth_sessions_*` collection is equivalent to credential compromise unless this key is strong and never written to a logged location. Generate with `python3 -c 'import secrets; print(secrets.token_urlsafe(32))'`. |
| Advertised OAuth scopes | `MCP_ADVERTISED_SCOPES` | — | `registry.app.mcpAdvertisedScopes` | Space-separated override for the `scopes_supported` array in the PRM (Protected Resource Metadata) document. When set, only these scopes are advertised to MCP discovery clients. Useful when the IdP performs RFC 7591 DCR and rejects scope names it does not recognize. Example: `openid email profile offline_access`. Applies to the gateway-wide PRM and, on non-Entra providers (for example Keycloak), to the per-server PRMs served for `obo_exchange` servers and the virtual servers backed by them. Entra per-server PRMs always advertise `<resource>/user_impersonation` and ignore this setting. When unset, the default IdP-universal scopes `openid email profile offline_access` are advertised. |
| Per-server PRM for every provider | `PER_SERVER_PRM_ALL_PROVIDERS` | `per_server_prm_all_providers` | `global.perServerPrmAllProviders` (stack chart, sets both services); `app.perServerPrmAllProviders` on the standalone registry and auth-server charts | Opt-in, default `false`. Set on both the registry and the auth server. Off, a registered server gets a per-server RFC 9728 protected-resource document only when it is an `obo_exchange` server (any provider) or the provider is Entra. On, every enabled registered server gets one on every provider, and an enabled virtual server gets one when at least one of its backing servers is registered. A disabled server has no nginx location and its document returns 404, including `obo_exchange` and Entra servers. The 401 `resource_metadata` of EVERY server then points at the per-server document, so clients send `resource=<server URL>` to the IdP. The registry and the auth server both read the setting: the auth server then also accepts a token whose audience is that server's URL, bound to the request's path, so sign-in works whether the IdP honors `resource` or ignores it. An IdP that rejects a `resource` value it does not know fails the sign-in. `GET /api/egress/obo-identifier-uris` lists the per-server URLs of the enabled servers, so on Entra it omits disabled servers. Entra scopes are unchanged; other providers advertise the same scopes as the gateway-wide document. Restart the registry after changing it. See [OAuth Discovery Endpoints](oauth-discovery-endpoints.md#per-server-metadata-for-every-provider). |

---

## Group 4 — Gateway Host Configuration

Affects only `with-gateway` deployments (nginx reverse proxy).

| Parameter | Docker (`.env`) | Terraform (`.tfvars`) | Helm (`values.yaml`) | Purpose |
|-----------|-----------------|-----------------------|----------------------|---------|
| Extra nginx `server_name` entries | `GATEWAY_ADDITIONAL_SERVER_NAMES` | — | — (ingress annotations handle this) | Space-separated list of additional hostnames / IPs to accept. |
| Server bind address (IPv6 opt-in) | `BIND_HOST` (and `HOST` for currenttime/mcpgw) | `bind_host` | `mcpgw.app.bindHost` | Default `0.0.0.0` (IPv4) works everywhere. Set to `::` only for IPv6-only deployments — requires `net.ipv6.bindv6only=0` on the host AND an IPv6 loopback in the container. Issue #863 / PR #864. Local-dev `uvicorn` direct invocation and `servers/currenttime` keep the safer `127.0.0.1` default. |
| Nginx IPv6 listeners (opt-in) | `NGINX_ENABLE_IPV6` | — | via `extraEnv` | Default `false` keeps the in-pod nginx reverse proxy's IPv4-only `listen` directives, which work on every host (binding `[::]` fails where IPv6 is unavailable). Set to `true` on IPv6-only / dual-stack clusters so the entrypoint adds `listen [::]:8080;` (and `[::]:8443 ssl;`), letting the load balancer and kubelet readiness probe reach the pod over IPv6. Nginx counterpart to `BIND_HOST=::`. |
| Trusted real-IP CIDRs **(recommended behind a load balancer)** | `TRUSTED_REAL_IP_CIDRS` | `trusted_real_ip_cidrs` (auto-defaults to the VPC CIDR) | via `extraEnv` | `set_real_ip_from` ranges nginx trusts to recover the real client IP from `X-Forwarded-For`. **Without it, behind an ALB/CloudFront the audited client IP and per-IP rate limits collapse to the load balancer's IP** (every client shares one bucket). Leave empty only for direct-exposure / single-host deployments where nginx's peer already IS the client. Terraform auto-sets it to the VPC CIDR; docker-compose behind a proxy must set it. |
| Trusted proxy hops | `TRUSTED_PROXY_HOPS` | `trusted_proxy_hops` | via `extraEnv` | Number of trusted reverse-proxy hops when extracting the client IP from `X-Forwarded-For`. Default `1`. Must match your proxy depth (e.g. CloudFront in front of an ALB = `2`) or the trusted-hop selection is wrong and a client could spoof its apparent IP. |
| Nginx DNS resolver | `NGINX_DNS_RESOLVER` in `extra_env/registry.env` | via `registry_extra_env` | via `extraEnv` | Space-separated IP addresses for the nginx `resolver` directive, used for upstreams nginx resolves at request time: virtual-server backends and A2A agent routes whose host has no dot, such as docker-compose service names. Empty (the default) uses the container's own nameservers from `/etc/resolv.conf` (Docker DNS `127.0.0.11` on docker-compose, the VPC resolver on ECS, kube-dns on Kubernetes), keeping only literal IP addresses. Public DNS (`8.8.8.8 8.8.4.4`) is used only when that file has no usable nameserver, and the registry logs a warning, because public DNS cannot resolve private names. `NGINX_DNS_RESOLVER_TIMEOUT` (default `5` seconds) sets `resolver_timeout`. |
| Disable nginx auth on `/api/` (local only) | `NGINX_DISABLE_API_AUTH_REQUEST` in `extra_env/registry.env` (Podman: `.env`) | via `registry_extra_env` | via `extraEnv` | Default `false` on every surface, including Podman. When `true`, nginx skips `auth_request /validate` on the registry `/api/` location and the registry accepts only the browser session cookie there: Bearer tokens, M2M tokens and static API keys get 401. nginx still clears client-sent identity headers and still applies the `/api/` rate limits. Turn it on only for local testing, for example when the identity provider is not configured yet and the dashboard cannot load. Both the nginx config generator and the registry read this one flag, so the two always agree. |

---

## Group 4a — Gateway Generic Proxy (proxy any registry resource)

Serve non-MCP registry entities (skills, agents, custom types) through the gateway. **Ships DISABLED** and fails closed. The shared switch must reach both registry and auth-server. Helm refuses to render an enabled auth-server unless the chart-managed egress NetworkPolicy is enabled or the operator explicitly sets `auth-server.egress.externalEgressPolicyAcknowledged=true` after deploying an equivalent external control. The 17 environment variables split by consuming process: 6 registry, 11 auth-server.

The egress policy must exclude cloud metadata and workload-credential endpoints even when private targets are otherwise allowed: EC2 IMDS `169.254.169.254` / `fd00:ec2::254`, ECS task credentials `169.254.170.2`, EKS Pod Identity `169.254.170.23` / `fd00:ec2::23`, IPv4/IPv6 link-local ranges, and unspecified addresses. The application URL guard hard-denies these destinations before hostname/CIDR relaxations. On ECS Fargate, EC2 IMDS is unavailable and the task sets `AWS_EC2_METADATA_DISABLED=true` to prevent SDK fallback; `169.254.170.2` must remain reachable so the task can obtain its own IAM-role credentials, but it remains forbidden as a generic-proxy target. ECS security groups are allow-only and cannot express a `0.0.0.0/0` rule with link-local exceptions; use an AWS Network Firewall/NACL equivalent when an additional network-layer deny is required for EC2-backed capacity.

| Parameter | Docker (`.env`) | Terraform (`.tfvars`) | Helm (`values.yaml`) | Purpose |
|-----------|-----------------|-----------------------|----------------------|---------|
| Enable generic proxy (shared) | `GATEWAY_GENERIC_PROXY_ENABLED` | `gateway_generic_proxy_enabled` | `registry.app.gatewayGenericProxyEnabled` **and** `auth-server.app.gatewayGenericProxyEnabled` | Shared master switch for route generation and the auth-server `/proxy` hop. Default `false`; both processes must receive the same value. |
| Canonical namespace aliases (registry) | `GATEWAY_CANONICAL_NAMESPACE_ENABLED` | `gateway_canonical_namespace_enabled` | `registry.app.gatewayCanonicalNamespaceEnabled` | Emit `/entity_type/path` canonical blocks alongside legacy aliases. Default `false`. |
| Allow private proxy targets | `GATEWAY_PROXY_ALLOW_PRIVATE_TARGETS` | `gateway_proxy_allow_private_targets` | `global.gatewayProxyAllowPrivateTargets` (stack chart) or `app.gatewayProxyAllowPrivateTargets` (registry and auth-server standalone subcharts) | Permit any validated private/loopback target through the SSRF guard's ordinary profile: registration and health checks in the registry, and the MCP proxy hop and generic proxy in the auth-server. Set the same value on both services, for the same reason as `SSRF_ALLOWED_HOSTS`; the stack chart refuses a subchart `true` while the global is `false`. Prefer `SSRF_ALLOWED_HOSTS` / `SSRF_ALLOWED_CIDRS`. Default `false`; metadata/workload-credential endpoints remain hard-denied. |
| Generic request-body limit (registry) | `GATEWAY_GENERIC_CLIENT_MAX_BODY_SIZE` | `gateway_generic_client_max_body_size` | `registry.app.gatewayGenericClientMaxBodySize` | nginx `client_max_body_size` for inbound generic requests. Default `1m`. |
| Generated route prefix (registry) | `GATEWAY_PROXY_PREFIX` | `gateway_proxy_prefix` | `registry.app.gatewayProxyPrefix` | Single path segment used for generated `/{prefix}/{type}/{name}` routes. Default `gateway`. |
| Streaming read timeout (registry) | `GATEWAY_GENERIC_STREAM_READ_TIMEOUT_SECONDS` | `gateway_generic_stream_read_timeout_seconds` | `registry.app.gatewayGenericStreamReadTimeoutSeconds` | nginx `proxy_read_timeout` for entities with `proxy_streaming=true`. Default `3600`; buffered routes retain nginx defaults. |
| Generic token TTL (auth-server) | `GENERIC_PROXY_TOKEN_TTL_SECONDS` | `generic_proxy_token_ttl_seconds` | `auth-server.app.genericProxyTokenTtlSeconds` | TTL (s) for the method/target-bound internal token. Default `30`. |
| Buffered response cap (auth-server) | `GENERIC_PROXY_MAX_BODY_BYTES` | `generic_proxy_max_body_bytes` | `auth-server.app.genericProxyMaxBodyBytes` | Maximum decoded upstream response buffered by a non-streaming request. Default `10485760` (10 MiB). |
| CSRF: require Bearer for writes (auth-server) | `GATEWAY_GENERIC_REQUIRE_BEARER_FOR_WRITES` | `gateway_generic_require_bearer_for_writes` | `auth-server.app.gatewayGenericRequireBearerForWrites` | Refuse cookie-authenticated state-changing verbs. Default `true`. |
| Startup egress self-check (auth-server) | `GATEWAY_EGRESS_SELFCHECK_ENABLED` | `gateway_egress_selfcheck_enabled` | `auth-server.app.gatewayEgressSelfcheckEnabled` | Probe metadata reachability at startup; if reachable, disable the hop for that process and emit `gateway_egress_policy_unverified=1`. Default `true`. |
| Generic hop TLS verify (auth-server) | `GATEWAY_GENERIC_TLS_VERIFY` | `gateway_generic_tls_verify` | `auth-server.app.gatewayGenericTlsVerify` | `true` (default), `false`, or a custom CA-bundle path. |
| Buffered concurrency cap (auth-server) | `GATEWAY_GENERIC_MAX_CONCURRENCY` | `gateway_generic_max_concurrency` | `auth-server.app.gatewayGenericMaxConcurrency` | Separate semaphore for buffered requests. Default `32`; worst-case buffered heap is approximately this × `GENERIC_PROXY_MAX_BODY_BYTES`. |
| Stream concurrency cap (auth-server) | `GATEWAY_GENERIC_STREAM_MAX_CONCURRENCY` | `gateway_generic_stream_max_concurrency` | `auth-server.app.gatewayGenericStreamMaxConcurrency` | Isolated semaphore for long-lived streams so they cannot consume buffered-request capacity. Default `8`. |
| Concurrency acquisition timeout (auth-server) | `GATEWAY_GENERIC_ACQUIRE_TIMEOUT_SECONDS` | `gateway_generic_acquire_timeout_seconds` | `auth-server.app.gatewayGenericAcquireTimeoutSeconds` | Maximum wait for either semaphore before returning `503`. Default `5` seconds. |
| Stream duration ceiling (auth-server) | `GATEWAY_GENERIC_STREAM_MAX_DURATION_SECONDS` | `gateway_generic_stream_max_duration_seconds` | `auth-server.app.gatewayGenericStreamMaxDurationSeconds` | Absolute stream lifetime, enforced even while chunks continue arriving. Default `3600` seconds. |
| Stream byte ceiling (auth-server) | `GATEWAY_GENERIC_STREAM_MAX_BYTES` | `gateway_generic_stream_max_bytes` | `auth-server.app.gatewayGenericStreamMaxBytes` | Maximum raw response bytes forwarded by one stream before termination. Default `104857600` (100 MiB). |
| Egress policy prerequisite (Helm only) | — | See ECS guidance above | `auth-server.egress.networkPolicy.enabled` or `auth-server.egress.externalEgressPolicyAcknowledged` | Enabling the Helm generic proxy with both values false fails template rendering. Prefer the chart-managed CIDR policy; acknowledgement is only for an equivalent externally managed policy. |

---

## Group 5 — Registry API Auth (Static Tokens)

Enterprise-perimeter auth for registry APIs without full IdP validation. See [`docs/registry-api-auth.md`](registry-api-auth.md).

| Parameter | Docker (`.env`) | Terraform (`.tfvars`) | Helm (`values.yaml`) | Purpose |
|-----------|-----------------|-----------------------|----------------------|---------|
| Enable static token auth | `REGISTRY_STATIC_TOKEN_AUTH_ENABLED` | `registry_static_token_auth_enabled` | `auth-server.app.registryStaticTokenAuthEnabled` | Master switch for static-token API auth. |
| Legacy single API token **(secret)** | `REGISTRY_API_TOKEN` | `registry_api_token` (use `TF_VAR_*`) | `auth-server.app.registryApiToken` | Single admin-level key. |
| Scoped multi-key JSON map **(secret)** | `REGISTRY_API_KEYS` | `registry_api_keys` (use `TF_VAR_*`) | `registry.app.registryApiKeys` + `registryApiKeysExistingSecret` | Named keys with per-key group assignments. |
| Max tokens / user / hour | — | `max_tokens_per_user_per_hour` | `auth-server.app.maxTokensPerUserPerHour` | Rate limit for token vending. |
| MCP token default TTL (hours) | `MCP_TOKEN_DEFAULT_TTL_HOURS` | `mcp_token_default_ttl_hours` | `registry.app.mcpTokenDefaultTtlHours` / `auth-server.app.mcpTokenDefaultTtlHours` | PR #1477. Lifetime of the self-signed MCP access token (Generate Token page / `POST /api/tokens/generate`) when a caller omits `expires_in_hours`. Default `8`. Read by both registry (validation) and auth-server (minting). |
| MCP token max TTL (hours) | `MCP_TOKEN_MAX_TTL_HOURS` | `mcp_token_max_ttl_hours` | `registry.app.mcpTokenMaxTtlHours` / `auth-server.app.mcpTokenMaxTtlHours` | PR #1477. Hard cap on the requested MCP access-token lifetime; larger requests are rejected/clamped. Default `24`. Floored at 1h and bounded by a hardcoded 7-day (168h) absolute ceiling — these are self-signed bearer tokens with no revocation path, so an unbounded lifetime is refused. Read by both registry and auth-server. |

---

## Group 6 — Registration Webhook (Issue #742)

Fire-and-forget POST on register/delete.

| Parameter | Docker (`.env`) | Terraform (`.tfvars`) | Helm (`values.yaml`) | Purpose |
|-----------|-----------------|-----------------------|----------------------|---------|
| Webhook URL | `REGISTRATION_WEBHOOK_URL` | `registration_webhook_url` | `registry.app.registrationWebhookUrl` | POST target. Empty disables. |
| Auth header name | `REGISTRATION_WEBHOOK_AUTH_HEADER` | `registration_webhook_auth_header` | `registry.app.registrationWebhookAuthHeader` | `Authorization` auto-prefixes `Bearer `. |
| Auth token **(secret)** | `REGISTRATION_WEBHOOK_AUTH_TOKEN` | `registration_webhook_auth_token` | `registry.app.registrationWebhookAuthToken` | Token value. |
| HTTP timeout | `REGISTRATION_WEBHOOK_TIMEOUT_SECONDS` | `registration_webhook_timeout_seconds` | `registry.app.registrationWebhookTimeoutSeconds` | Seconds. Default 10. |
| Signing secret **(secret)** | `REGISTRATION_WEBHOOK_SIGNING_SECRET` | `registration_webhook_signing_secret` | `registry.app.registrationWebhookSigningSecret` | HMAC-SHA256 signing of payloads (`X-Registry-Signature`). Empty disables. (Issue #1330) |
| Enforced initial status | `REGISTRATION_ENFORCED_STATUS` | `registration_enforced_status` | `registry.app.registrationEnforcedStatus` | Mandate initial lifecycle status (e.g. `draft`); mismatch 4xx. Empty = default `active`. (Issue #1330) |

---

## Group 7 — Registration Gate / Admission Control (Issue #809)

Fail-closed external approval of registrations.

| Parameter | Docker (`.env`) | Terraform (`.tfvars`) | Helm (`values.yaml`) | Purpose |
|-----------|-----------------|-----------------------|----------------------|---------|
| Enable | `REGISTRATION_GATE_ENABLED` | `registration_gate_enabled` | `registry.app.registrationGateEnabled` | Master switch. |
| Gate URL | `REGISTRATION_GATE_URL` | `registration_gate_url` | `registry.app.registrationGateUrl` | Required when enabled. |
| Auth type | `REGISTRATION_GATE_AUTH_TYPE` | `registration_gate_auth_type` | `registry.app.registrationGateAuthType` | `none`, `api_key`, `bearer`, `oauth2_client_credentials`. |
| Auth credential **(secret)** | `REGISTRATION_GATE_AUTH_CREDENTIAL` | `registration_gate_auth_credential` | `registry.app.registrationGateAuthCredential` | Used with `api_key` / `bearer`. |
| Auth header name | `REGISTRATION_GATE_AUTH_HEADER_NAME` | `registration_gate_auth_header_name` | `registry.app.registrationGateAuthHeaderName` | Used with `api_key`. |
| HTTP timeout | `REGISTRATION_GATE_TIMEOUT_SECONDS` | `registration_gate_timeout_seconds` | `registry.app.registrationGateTimeoutSeconds` | Per-attempt seconds. |
| Max retries | `REGISTRATION_GATE_MAX_RETRIES` | `registration_gate_max_retries` | `registry.app.registrationGateMaxRetries` | Retries after first attempt. |
| OAuth2 token URL | `REGISTRATION_GATE_OAUTH2_TOKEN_URL` | `registration_gate_oauth2_token_url` | `registry.app.registrationGateOauth2TokenUrl` | For `oauth2_client_credentials`. |
| OAuth2 client id | `REGISTRATION_GATE_OAUTH2_CLIENT_ID` | `registration_gate_oauth2_client_id` | `registry.app.registrationGateOauth2ClientId` | — |
| OAuth2 client secret **(secret)** | `REGISTRATION_GATE_OAUTH2_CLIENT_SECRET` | `registration_gate_oauth2_client_secret` | `registry.app.registrationGateOauth2ClientSecret` | — |
| OAuth2 scope | `REGISTRATION_GATE_OAUTH2_SCOPE` | `registration_gate_oauth2_scope` | `registry.app.registrationGateOauth2Scope` | e.g. `api://app-id/.default`. |

---

## Group 7a — Agent Batch API (Issue #956)

Async batch register/patch/replace/delete for agent cards, drained by an in-process worker. Helm renders these into the `registry-batch-config` ConfigMap (non-secret).

| Parameter | Docker (`.env`) | Terraform (`.tfvars`) | Helm (`values.yaml`) | Purpose |
|-----------|-----------------|-----------------------|----------------------|---------|
| Worker enabled | `BATCH_WORKER_ENABLED` | `batch_worker_enabled` | `registry.app.batchWorkerEnabled` | Enable in-process worker. v1: exactly one replica true. |
| Max ops per job | `BATCH_MAX_OPERATIONS_PER_JOB` | `batch_max_operations_per_job` | `registry.app.batchMaxOperationsPerJob` | Items per submission. Default 1000. |
| Max concurrent jobs/user | `BATCH_MAX_CONCURRENT_JOBS_PER_USER` | `batch_max_concurrent_jobs_per_user` | `registry.app.batchMaxConcurrentJobsPerUser` | Active jobs per submitter. Default 3. |
| Job retention (days) | `BATCH_JOB_RETENTION_DAYS` | `batch_job_retention_days` | `registry.app.batchJobRetentionDays` | TTL on `updated_at`. Default 7. |
| Worker poll interval | `BATCH_WORKER_POLL_INTERVAL_SECONDS` | `batch_worker_poll_interval_seconds` | `registry.app.batchWorkerPollIntervalSeconds` | Queue poll cadence. Default 1.0. |
| Max request bytes | `BATCH_MAX_REQUEST_BYTES` | `batch_max_request_bytes` | `registry.app.batchMaxRequestBytes` | Body size cap. Default 4194304 (4 MiB). |
| Worker lease TTL | `BATCH_WORKER_LEASE_TTL_SECONDS` | `batch_worker_lease_ttl_seconds` | `registry.app.batchWorkerLeaseTtlSeconds` | Seconds before an unrenewed lease expires. Default 60. |
| Worker lease heartbeat | `BATCH_WORKER_LEASE_HEARTBEAT_SECONDS` | `batch_worker_lease_heartbeat_seconds` | `registry.app.batchWorkerLeaseHeartbeatSeconds` | Lease renewal interval. Should be below TTL. Default 15. |

---

## Group 7b — Caller-Supplied Asset ID (Issue #1276)

Fail-closed opt-in for callers to supply their own asset `id` (UUID, ARN, URN, ...) on the public server/agent/skill registration routes instead of auto-generating one. Federation is not affected (peer ids are governed by the peer allowlist).

| Parameter | Docker (`.env`) | Terraform (`.tfvars`) | Helm (`values.yaml`) | Purpose |
|-----------|-----------------|-----------------------|----------------------|---------|
| Enable | `ALLOW_CALLER_SUPPLIED_ASSET_ID` | `allow_caller_supplied_asset_id` | `registry.app.allowCallerSuppliedAssetId` | Master switch. OFF by default (supplied id rejected with 422). When on, a supplied id must pass safe-charset validation and be unique. |

---

## Group 7c — Skill Frontmatter Validation

Opt-in check of the SKILL.md frontmatter when a skill is registered or when an update refetches its SKILL.md, and the setting that lets an update accept new content at an unchanged URL (issue #2200). See the [Agent Skills guide](agent-skills-operational-guide.md#step-1-create-a-skillmd-file).

| Parameter | Docker (`.env`) | Terraform (`.tfvars`) | Helm (`values.yaml`) | Purpose |
|-----------|-----------------|-----------------------|----------------------|---------|
| Enable | `SKILL_FRONTMATTER_VALIDATION_ENABLED` | `skill_frontmatter_validation_enabled` | `registry.app.skillFrontmatterValidationEnabled` | OFF by default. When on, the request fails with 400 if the frontmatter `name` differs from the folder or the registry name, `description` is empty, or the MCP Skills extension could not list the frontmatter. When off, the skill registers and the extension skips it. The frontmatter `version` fill applies either way. |
| Accept new content | `SKILL_UPDATE_REFETCH_ENABLED` | `skill_update_refetch_enabled` | `registry.app.skillUpdateRefetchEnabled` | ON by default. Allows a skill update with `accept_new_content: true` to fetch SKILL.md and its companion files again at an unchanged URL, record them as the new baseline and clear drift. The content is withheld until a scan of those exact bytes passes. When off, such a request returns 400. A URL-changing update is fetched and scanned either way. |

---

## Group 8 — Federation (Peer Registries)

Static-token and OAuth2 config for peer-to-peer federation.

| Parameter | Docker (`.env`) | Terraform (`.tfvars`) | Helm (`values.yaml`) | Purpose |
|-----------|-----------------|-----------------------|----------------------|---------|
| Enable static token auth | `FEDERATION_STATIC_TOKEN_AUTH_ENABLED` | `federation_static_token_auth_enabled` | `global.federation.staticTokenAuthEnabled` | Allow peers to use static Bearer. |
| Federation static token **(secret)** | `FEDERATION_STATIC_TOKEN` | `federation_static_token` | `global.federation.staticToken` | Auto-generated if empty. Helm keeps the generated value across upgrades (see `global.generateSecrets`). |
| Encryption key **(secret)** | `FEDERATION_ENCRYPTION_KEY` | `federation_encryption_key` | `global.federation.encryptionKey` | Fernet key for storing peer tokens in MongoDB. Helm generates it when empty and keeps it across upgrades. |
| Federation token endpoint | `FEDERATION_TOKEN_ENDPOINT` | — | `registry.app.federationTokenEndpoint` | OAuth2 token endpoint for outbound peer auth. |
| Federation client id | `FEDERATION_CLIENT_ID` | — | `registry.app.federationClientId` | — |
| Federation client secret **(secret)** | `FEDERATION_CLIENT_SECRET` | — | `registry.app.federationClientSecret` | — |

---

## Group 9 — Workday ASOR Federation

Single URL; disables itself when unset.

| Parameter | Docker (`.env`) | Terraform (`.tfvars`) | Helm (`values.yaml`) | Purpose |
|-----------|-----------------|-----------------------|----------------------|---------|
| Workday OAuth2 token URL | `WORKDAY_TOKEN_URL` | — | `registry.app.workdayTokenUrl` | Disables ASOR if placeholder. |
| ASOR access token **(secret)** | — | — | `registry.app.asorAccessToken` | Pre-obtained token (bypasses token URL). |

---

## Group 10 — AWS Agent Registry Federation

| Parameter | Docker (`.env`) | Terraform (`.tfvars`) | Helm (`values.yaml`) | Purpose |
|-----------|-----------------|-----------------------|----------------------|---------|
| Enable AWS Agent Registry federation | `AWS_REGISTRY_FEDERATION_ENABLED` | `aws_registry_federation_enabled` | `registry.awsRegistry.federationEnabled` | Overrides the `aws_registry.enabled` flag stored in MongoDB. |
| Cross-account federation assume-role ARNs | — | `aws_registry_federation_assume_role_arns` | — | List of IAM role ARNs the registry task may `sts:AssumeRole` for cross-account AgentCore federation. Empty (default) omits the grant entirely (fail closed). ECS/IAM-only: no Docker env (the task role is an ECS construct) and no Helm value (Kubernetes uses IRSA on the service account instead of this policy). CDK equivalent: `federation.awsRegistryFederationAssumeRoleArns` in `infra/config.yaml`. |

---

## Group 11 — M2M Direct Client Registration (Issue #851)

| Parameter | Docker (`.env`) | Terraform (`.tfvars`) | Helm (`values.yaml`) | Purpose |
|-----------|-----------------|-----------------------|----------------------|---------|
| Enable M2M admin router | `M2M_DIRECT_REGISTRATION_ENABLED` | `m2m_direct_registration_enabled` | `registry.app.m2mDirectRegistrationEnabled` | Exposes `/api/iam/m2m-clients` without an IdP Admin API token. Default on. |

---

## Group 12 — Auth Provider Selection

| Parameter | Docker (`.env`) | Terraform (`.tfvars`) | Helm (`values.yaml`) | Purpose |
|-----------|-----------------|-----------------------|----------------------|---------|
| Provider type | `AUTH_PROVIDER` | Derived from `pingfederate_enabled`, `auth0_enabled`, `okta_enabled`, `entra_enabled`, then `cognito_enabled`; otherwise Keycloak when a domain or CloudFront endpoint exists, or `default` (`oidc` is not derivable yet; Terraform support is deferred) | `global.authProvider.type` | Selecting another provider removes Keycloak-specific nginx locations and ingress paths. Terraform/CDK omit Keycloak public routing and runtime resources while retaining database and credential resources. No separate routing flag is required. |
| IDE OAuth client id | `IDE_OAUTH_CLIENT_ID` | `ide_oauth_client_id` | `registry.ideOauthClientId` | Registry-wide **default** pre-registered **public** OAuth client_id that IDEs (Cursor, Claude Code, Codex) use to start the gateway login flow. When set, a server's Connect config advertises this client_id and omits the static gateway token, so the IDE shows a login button and runs the OAuth/PKCE flow. A per-server `oauth_client_id` (see below) overrides this default. Use when anonymous Dynamic Client Registration is disabled and a fixed public client is registered instead. Empty (default) keeps the static-token Connect config. Not a secret. |
| IDE OAuth callback port | `IDE_OAUTH_CALLBACK_PORT` | `ide_oauth_callback_port` | `registry.ideOauthCallbackPort` | Fixed loopback callback port the IDE uses for the OAuth login redirect (`http://localhost:<port>/callback`). Needed for IdPs that match the redirect_uri literally including the port (Okta, Entra, Cognito): register that exact URI on the public client and set the same port here so the Connect dialog emits `--callback-port` (Claude Code). `0` (default) lets the IDE pick a port, which is correct for Keycloak (wildcard loopback redirect). Note: Codex/Cursor cannot pin the port, so this only fully helps Claude Code. |
| Claude Code connect scope | `IDE_CONNECT_SCOPE` | `ide_connect_scope` | `registry.ideConnectScope` | Optional install scope for the Claude Code Connect snippet: `local`, `project`, or `user`. When set, the generated `claude mcp add` command emits `--scope <value>` so the server installs at that scope — e.g. `user` makes it available in every project instead of only the current directory (Claude Code's `local` default). Empty (default) omits the flag. Invalid values are ignored (flag omitted). Only affects the displayed Claude Code snippet; no effect on Cursor/Codex configs or gateway behaviour. |
| IdP group filter prefixes | `IDP_GROUP_FILTER_PREFIX` | `idp_group_filter_prefix` | `registry.idpGroupFilterPrefix` | Comma-separated prefixes for IAM > Groups. |
| Login-time IdP group allowlist | `ALLOWED_IDP_GROUPS` | `allowed_idp_groups` | `registry.allowedIdpGroups` / `auth-server.allowedIdpGroups` | Comma-separated EXACT IdP group names/IDs stored in a user's session at login. Empty (default) auto-derives the allowlist from scope mappings. Fixes session bloat and per-request slowness for users with very large IdP group memberships (e.g. Entra ID with hundreds of AD groups). Read by both registry and auth-server. |
| IdP user-to-group fallback providers | `IDP_USER_GROUP_FALLBACK_ENABLED_PROVIDERS` | `idp_user_group_fallback_enabled_providers` | `registry.idpUserGroupFallbackEnabledProviders` / `auth-server.idpUserGroupFallbackEnabledProviders` | Issue #1127. Comma-separated IdP providers (e.g. `pingfederate`) for which the registry's local `idp_user_groups` collection is consulted to populate empty JWT groups claims. Empty disables fallback for all providers. Default: `pingfederate`. Read by both registry and auth-server. |
| PingFederate OAuth client secret **(secret)** | `PINGFEDERATE_CLIENT_SECRET` | `pingfederate_client_secret` | `registry.pingfederate.clientSecret` / `registry.pingfederate.clientSecretExistingSecret` (key `PINGFEDERATE_CLIENT_SECRET`) | **Secret.** Client secret of the `mcp-gateway` OAuth client. On the Compose path `pingfederate/setup/init-pingfederate.sh` *stores* this value as the client's secret; on the Terraform/Helm BYO paths it must match the secret already configured in your PingFederate. **No default — required, fail closed:** `.env.example` ships it empty (it previously shipped `changeme`), the bootstrap rejects unset, whitespace-only, denylisted and sub-12-character values before creating anything, and `build_and_run.sh` rejects the same denylist at preflight when `PINGFEDERATE_ENABLED` is true. Read by registry and auth-server. |
| PingFederate admin URL | `PF_ADMIN_URL` | `pf_admin_url` | `registry.pingfederateAdmin.url` | Issue #1127. Admin API URL used by the registry to create OAuth clients and Simple PCV users. Default: dev-only `https://pingfederate:9999`; override for BYO PingFederate. Read by registry only. |
| PingFederate admin user | `PF_ADMIN_USER` | `pf_admin_user` | `registry.pingfederateAdmin.user` | Issue #1127. Basic-auth user for the PF admin API. Default: dev-only `administrator`; override in production. Read by registry only. |
| PingFederate admin password **(secret)** | `PF_ADMIN_PASS` | `pf_admin_pass` | `registry.pingfederateAdmin.password` / `registry.pingfederateAdmin.passwordExistingSecret` | Issue #1127. **Secret.** Basic-auth password for the PF admin API. Used by registry to create OAuth clients and Simple PCV users. **No default — required, fail closed.** `.env.example` ships it empty; compose passes `${PF_ADMIN_PASS:-}`; `build_and_run.sh` and `pingfederate/setup/init-pingfederate.sh` both reject the Ping vendor default `2FederateM0re`, as do `registry/utils/pingfederate_manager.py` and the Terraform `pf_admin_pass` validation. With the bundled container this value also bootstraps the console administrator on first start (compose passes it as `PING_IDENTITY_PASSWORD`). Wired through AWS Secrets Manager (Terraform) and `secretKeyRef` (Helm). Read by registry only. |
| PingFederate registry admin login password **(secret)** | `PF_REGISTRY_ADMIN_PASSWORD` | n/a | n/a | **Secret.** Password for the `admin` browser login that `pingfederate/setup/init-pingfederate.sh` seeds into PingFederate's Simple Password Credential Validator and maps to `registry-admins`. **No default — required, fail closed**: the bootstrap rejects unset, whitespace-only, denylisted and sub-12-character values before creating anything, and overwrites (rotates) a pre-existing `admin` row on every run. Bootstrap-script-only; Terraform and Helm do not run that script, so they have no equivalent variable. |
| PingFederate upstream CA bundle | `PINGFEDERATE_CA_BUNDLE` | n/a | n/a | PR #1540. PEM CA bundle nginx uses to verify the PingFederate runtime TLS cert when `PINGFEDERATE_BASE_URL` is https (`proxy_ssl_verify on`, fail closed). Consulted only for a BYO-https IdP; the shipped in-cluster `http://pingfederate:9032` default takes the plaintext branch and needs none. nginx does not consult a system trust store for `proxy_ssl`, so the bundle is always required for an https upstream (point it at the CA chain even for a publicly-trusted cert). Default `/etc/nginx/certs/pingfederate-ca.pem`. nginx-generator-only (read by `registry/core/nginx_service.py`, not app config); no Helm var. |
| Generic OIDC login enabled | `OIDC_ENABLED` | Not wired yet (deferred to a follow-up) | Set to `true` by the chart when `global.authProvider.type` is `oidc` | Shows the OpenID Connect button and makes the auth server resolve the login endpoints from discovery at startup (fails loud if discovery or the issuer check fails). Default `false`. Read by auth-server and registry. |
| Generic OIDC issuer | `OIDC_ISSUER` | Not wired yet (deferred to a follow-up) | `auth-server.oidc.issuer` / `registry.oidc.issuer` | Issuer identifier exactly as in the tokens' `iss` claim. Endpoints come from `<issuer>/.well-known/openid-configuration`, whose `issuer` must equal this value. Required when `AUTH_PROVIDER=oidc`. See [docs/idp/oidc.md](idp/oidc.md). |
| Generic OIDC client id | `OIDC_CLIENT_ID` | Not wired yet (deferred to a follow-up) | `auth-server.oidc.clientId` / `registry.oidc.clientId` | The gateway's confidential client at the IdP (authorization code flow, redirect `https://<gateway>/oauth2/callback/oidc`). Also the id_token audience, the client that performs `obo_exchange`, and the registry's same-app check for OBO targets. Required. |
| Generic OIDC client secret **(secret)** | `OIDC_CLIENT_SECRET` | Not wired yet (deferred to a follow-up) | `auth-server.oidc.clientSecret` / `auth-server.oidc.clientSecretExistingSecret` (key `OIDC_CLIENT_SECRET`); the stack writes it to `oauth-provider-secret` | **Secret.** Secret for `OIDC_CLIENT_ID`. Sent with `client_secret_basic` or `client_secret_post`, whichever the discovery document lists (basic preferred). Required. |
| Generic OIDC M2M client id | `OIDC_M2M_CLIENT_ID` | Not wired yet (deferred to a follow-up) | `auth-server.oidc.m2mClientId` | Optional client for client-credentials tokens. No fallback to `OIDC_CLIENT_ID`: M2M token requests fail until both M2M values are set. |
| Generic OIDC M2M client secret **(secret)** | `OIDC_M2M_CLIENT_SECRET` | Not wired yet (deferred to a follow-up) | `auth-server.oidc.m2mClientSecret` / `auth-server.oidc.m2mClientSecretExistingSecret` (key `OIDC_M2M_CLIENT_SECRET`) | **Secret.** Secret for `OIDC_M2M_CLIENT_ID`. |
| Generic OIDC allowed audiences | `OIDC_ALLOWED_AUDIENCES` | Not wired yet (deferred to a follow-up) | `auth-server.oidc.allowedAudiences` / `registry.oidc.allowedAudiences` | Comma or space separated `aud` values that make an access token valid at the gateway. Default: the gateway's canonical resource URL (the `resource` in `/.well-known/oauth-protected-resource`, from `AUTH_SERVER_EXTERNAL_URL` or `REGISTRY_URL`), with and without a trailing slash. Tokens for other APIs at the same IdP are rejected, and an `obo_exchange` result carrying any of these is refused. |
| Generic OIDC groups claim | `OIDC_GROUPS_CLAIM` | Not wired yet (deferred to a follow-up) | `auth-server.oidc.groupsClaim` | Claim holding group names: a JSON array of strings, or one string for a single group (never split). Default `groups`. |
| Generic OIDC username claim | `OIDC_USERNAME_CLAIM` | Not wired yet (deferred to a follow-up) | `auth-server.oidc.usernameClaim` | Claim used as the username; `sub` when absent. Default `preferred_username`. |
| Generic OIDC email claim | `OIDC_EMAIL_CLAIM` | Not wired yet (deferred to a follow-up) | `auth-server.oidc.emailClaim` | Claim holding the email address. Default `email`. |
| Generic OIDC login scopes | `OIDC_SCOPES` | Not wired yet (deferred to a follow-up) | `auth-server.oidc.scopes` | Space separated scopes requested at browser login; must include `openid`. Default `openid profile email`. |
| Generic OIDC signing algorithms | `OIDC_ALLOWED_ALGS` | Not wired yet (deferred to a follow-up) | `auth-server.oidc.allowedAlgs` | Algorithms accepted on access tokens and id_tokens. `none` and `HS*` are refused at startup. Default `RS256 ES256 PS256`. |
| Keycloak upstream CA bundle | `KEYCLOAK_CA_BUNDLE` | Set automatically on the registry task when Keycloak is the provider: `/etc/ssl/certs/ca-certificates.crt` | n/a | PR #1540. PEM CA bundle nginx uses to verify the Keycloak runtime TLS cert when `KEYCLOAK_URL` is https (`proxy_ssl_verify on`, fail closed). ECS always reaches Keycloak over https through CloudFront, whose public certificate the image's system bundle verifies; without this value nginx refuses its config and the registry fails health checks. Compose and Helm use the in-cluster `http://keycloak:8080` default, which takes the plaintext branch and needs none. Same no-system-trust-store caveat as `PINGFEDERATE_CA_BUNDLE`. Default `/etc/nginx/certs/keycloak-ca.pem`. nginx-generator-only (read by `registry/core/nginx_service.py`, not app config); no Terraform/Helm var. |

#### Per-server Connect overrides

These live on the **server entry** (registration form / server JSON), not in global
config, and are surfaced through `GET /api/servers/{path}/connect-config` to shape
that server's Connect dialog:

| Server field | Type | Purpose |
|--------------|------|---------|
| `oauth_client_id` | string | Per-server public OAuth client_id. Overrides the registry-wide `IDE_OAUTH_CLIENT_ID` default for this server. When resolved (per-server or global), the Connect config for Cursor (`auth.CLIENT_ID`), Claude Code (`--client-id`), and Codex (`--oauth-client-id`) drops the static gateway token and runs the OAuth/PKCE login flow. |
| `append_mcp_path` | bool \| null | Override the trailing `/mcp` transport segment on the gateway Connect URL. `null` (default) auto-detects from `proxy_pass_url`. Set `false` for root-endpoint servers (e.g. AWS Knowledge) that serve MCP at the server path itself; set `true` to force the suffix. For an entirely custom URL, use `mcp_endpoint`. |

### 12a — Keycloak

Keycloak nginx routes use the resolved `AUTH_PROVIDER` setting, including configuration loaded from `.env`. Stale Keycloak URLs do not enable routes when another provider is selected. In Helm, the provider selects login routing independently of `keycloak.create`, which controls only the bundled server. Terraform and CDK retain persistent Keycloak database and credential resources when switching providers; their existing credential inputs remain required. Review the infrastructure plan before applying a provider switch because it removes the Keycloak public endpoints.

| Parameter | Docker (`.env`) | Terraform (`.tfvars`) | Helm (`values.yaml`) | Purpose |
|-----------|-----------------|-----------------------|----------------------|---------|
| Internal URL | `KEYCLOAK_URL` | Templated from the Keycloak service | Helm service DNS | Transport address for signing-key and token requests. It does not choose the public issuer. |
| External URL | `KEYCLOAK_EXTERNAL_URL` | From `keycloak_domain` / `base_domain` | `global.authProvider.keycloak.externalUrl`, or the ingress-derived URL | Canonical browser URL and token issuer. Keycloak hostname configuration and every consumer must agree. |
| Admin URL | `KEYCLOAK_ADMIN_URL` | — | — | Used by setup scripts. |
| Realm | `KEYCLOAK_REALM` | — | `global.authProvider.keycloak.realm` / `auth-server.keycloak.realm` | e.g. `mcp-gateway`. |
| Admin username | `KEYCLOAK_ADMIN` | `keycloak_admin` | `global.authProvider.keycloak.adminUsername` | — |
| Admin password **(secret)** | `KEYCLOAK_ADMIN_PASSWORD` | `keycloak_admin_password` | `keycloak.auth.adminPassword` | Helm generates the administrator Secret on first install and preserves it on upgrade. Bootstrap creates the administrator once; changing the Secret does not rotate an existing realm password. |
| DB password **(secret)** | `KEYCLOAK_DB_PASSWORD` | `keycloak_database_password` | `keycloak.postgresql.auth.password` / `.postgresPassword` | The Helm stack retains these password inputs for its generated PostgreSQL Secret. The official-image subchart uses `keycloak.postgres.existingSecret` for an operator-owned Secret. Changing either password against retained data does not rotate the database role. |
| DB username | Not exposed | `keycloak_database_username` | `keycloak.postgres.username` | Dedicated non-superuser PostgreSQL role. Helm defaults to `keycloak`; choose and pin the name before initialization. |
| DB name | Not exposed | Not exposed | `keycloak.postgres.database` | Keycloak's PostgreSQL database. Helm defaults to `keycloak`; it can differ from the role name. |
| Web client id | `KEYCLOAK_CLIENT_ID` | — | — | Populated by `init-keycloak.sh`. |
| Web client secret **(secret)** | `KEYCLOAK_CLIENT_SECRET` |  | `global.authProvider.keycloak.clientSecret` | Secret of the `mcp-gateway-web` client. Helm renders it into `keycloak-client-secret`, and the setup-keycloak Job writes it into the realm and fails if the realm holds a different value. Empty generates one on first install and keeps it on upgrade. |
| M2M client id | `KEYCLOAK_M2M_CLIENT_ID` | — | `auth-server.keycloak.m2mClientId` | — |
| M2M client secret **(secret)** | `KEYCLOAK_M2M_CLIENT_SECRET` |  | `global.authProvider.keycloak.m2mClientSecret` (or `auth-server.keycloak.m2mClientSecret` for an externally managed Keycloak) | Secret of the `mcp-gateway-m2m` client, handled like the web client secret. |
| Client-credentials Secret name |  |  | `global.existingKeycloakClientSecret` | Name of a Secret you manage that holds both client secrets. When set, the chart does not render `keycloak-client-secret`. Under ArgoCD, set this or the two client-secret values above, because `helm template` cannot read the previous values back. |
| Enabled flag | `KEYCLOAK_ENABLED` | — | `auth-server.keycloak.enabled` | Enable Keycloak in OAuth2 providers. |
| Initial admin password | `INITIAL_ADMIN_PASSWORD` | — | — | First-run user. |
| Initial user password | `INITIAL_USER_PASSWORD` | — | — | First-run test user. |
| Log level | — | `keycloak_log_level` | — | Keycloak container log level. |
| DB min ACU | — | `keycloak_database_min_acu` | — | Aurora Serverless floor. |
| DB max ACU | — | `keycloak_database_max_acu` | — | Aurora Serverless ceiling. |
| Keycloak image | `KEYCLOAK_VERSION` | `keycloak_image_uri` | `keycloak.image.repository` / `.tag` | Shipped Keycloak version is 26.8.2. Uses the official image without custom providers or a local build. CDK uses `images.keycloak`. |
| Bundled deployment | Compose service selection | Stack resource selection | `keycloak.create` and `global.authProvider.type` | Helm deploys bundled Keycloak and PostgreSQL only when create is true and the active provider is Keycloak. |
| Administrator Secret | Environment value | Secrets Manager | `global.authProvider.keycloak.adminExistingSecret` / `.adminExistingSecretPasswordKey` | Select one administrator credential for Keycloak, its initialization/configuration Jobs, and the registry. Standalone subcharts expose their corresponding local Secret settings. |
| PostgreSQL Secret | Not used by this chart | Not used by this chart | `keycloak.postgres.existingSecret`, `.existingSecretPasswordKey`, `.existingSecretAdminPasswordKey` | Supply an operator-owned Secret for the dedicated Keycloak role and bootstrap administrator. The Helm PostgreSQL image is 17.12; Compose and ECS retain their own database engines. |
| Database bootstrap intent | Not used | Not used | `keycloak.postgres.bootstrap.mode` | Required: `fresh-install` for intentionally empty storage, `restore` for a verified legacy snapshot, or `existing` for verified official-image data. Helm/GitOps never infers intent from release type or database reachability. |
| Restore snapshot | Not used | Not used | `keycloak.postgres.bootstrap.existingClaim`, `.sha256`, `.sourceQuiesced` | Restore requires an operator-owned PVC containing `restore.dump`, its checksum, and confirmation that all source writers have stopped. Keep the source stopped until the new deployment is verified. |
| Existing database acknowledgement | Not used | Not used | `keycloak.postgres.bootstrap.existingVerified` | Required for `existing` mode after checking retained official-image data. It cannot bypass an incomplete restore. |
| Administrator initialization | Setup script | Setup script | `keycloak.sslInit.enabled` | Default true. A separate Helm Job verifies administrator-realm initialization before realm configuration. Pod readiness does not depend on repeated bootstrap authentication. |
| Keycloak cache | Deployment configuration | Deployment configuration | `keycloak.cache` | `local` supports one replica. Multiple replicas require `ispn`, using JDBC discovery through the shared database. |
| Administrator ingress CIDRs | Private local admin listener | `keycloak_admin_cidr_blocks` | Private cluster administration | Terraform/CDK default to the general ingress CIDRs; CDK uses `registry.keycloakAdminCidrBlocks`. A narrower list restricts Keycloak admin/master paths and includes the gateway's NAT addresses. CloudFront cannot enforce a distinct client-IP list at the ALB, so that combination is rejected. |
| A2A issuer URL | `KEYCLOAK_EXTERNAL_URL` in the sample agents | Passed to the sample agents | Not used by these sample deployments | The sample A2A middleware validates the public issuer while fetching signing keys through its internal `KEYCLOAK_URL`. Both inputs are required for verified JWT authentication. |
| DCR realm policy | `ENABLE_DCR_CONFIG` | Setup-script environment | `keycloak-configure.dcr.enabled` | Default false. True permits constrained registration; false disables anonymous registration and inventories existing clients for cleanup. |
| DCR cleanup acknowledgement | `DCR_SWEEP_ACKNOWLEDGED` | Setup-script environment | `keycloak-configure.dcr.sweepAcknowledged` | Default true. Set false to stop for review before disabling enabled clients during DCR-off cleanup. |
| CIMD cleanup acknowledgement | `CIMD_SWEEP_ACKNOWLEDGED` | Setup-script environment | `keycloak-configure.cimd.sweepAcknowledged` | Default false. Set true after reviewing enabled clients affected by CIMD disablement or vendor withdrawal. Does not bypass first-enable refusal of unexpected cached records. |
| DCR preserved clients | `DCR_KEEP_CLIENTS` | Setup-script environment | `keycloak-configure.dcr.keepClients` | Extra exact client IDs to keep during DCR-off cleanup. Shell accepts spaces or commas; Helm accepts a list. Non-built-in registration tokens are still invalidated. |
| Registration scope allowlist | `DCR_ALLOWED_SCOPES` | Setup-script environment | `keycloak-configure.dcr.allowedScopes` | Default `openid basic profile email roles web-origins acr offline_access`. Restricts both realm-default scope sets and token flows using existing catalog scopes. Setup removes Keycloak's stock `address`, `phone` and `microprofile-jwt` scopes from any client without review. Other disallowed scopes on a client of unknown provenance require operator review, and one run lists every such client. Rerun setup after scope catalog changes. Parameterized/dynamic scopes are rejected before enabling registration. Gateway privilege scopes and `kc-admin-api` remain forbidden. |
| Trusted operator clients | `REGISTRATION_TRUSTED_CLIENT_IDS` | Setup-script environment | `keycloak-configure.registrationTrustedClientIds` | JSON array for shell, list for Helm, default empty. Extra operator-provisioned client IDs allowed to retain non-registration scopes. Separate from the cleanup keep-list; do not include self-registered clients. |
| CIMD realm policy | `ENABLE_CIMD_CONFIG` | Setup-script environment | `keycloak-configure.cimd.enabled` | Default false. Requires the pinned official Keycloak 26.8.2 image and `KC_FEATURES=cimd`. First enable refuses unexpected persisted cache-marked records for administrator review without deleting them. False keeps runtime deny, removes its managed metadata policy/profile and disables persisted CIMD clients after any required cleanup acknowledgement. Independent of DCR and the registry's CIMD publisher. |
| CIMD trusted hosts | `CIMD_TRUSTED_DOMAINS` | Setup-script environment | `keycloak-configure.cimd.trustedDomains` | JSON array for shell, list for Helm. Exact hosts only; setup refuses wildcards. Defaults to `vscode.dev`, `code.visualstudio.com`, `claude.ai`, `127.0.0.1`, `localhost`. Native Keycloak shares this list between callbacks and JWKS URLs; loopback entries retain the accepted outbound-fetch risk without independent outbound protection. Vendor removal also revokes affected persisted clients. |
| Keycloak server features | Shipped `KC_FEATURES` includes `cimd` | Shipped ECS task includes `cimd`; CDK matches | `keycloak.features` | Helm defaults to the server's feature defaults; set `cimd` to enable its provider. The realm policy remains a separate opt-in. |
| Disabled server features | Shipped `KC_FEATURES_DISABLED=device-flow,ciba` | Shipped ECS task; CDK matches | `keycloak.disabledFeatures` | Disable device authorization and CIBA. |
| Native client registration provider | Shipped `KC_SPI_CLIENT_REGISTRATION__DEFAULT__ENABLED=false` | Shipped ECS task; CDK matches | Fixed managed environment variable, reserved from `extraEnv` | Disable the unrestricted native registration format while preserving standard OIDC DCR. External Keycloak must use the same startup setting. No custom image is required. |

Keycloak group mappers emit the reserved `mcpgw_group_paths` claim. Readers normalize one leading slash only on that claim. Public OIDC code flows require S256 through the managed PKCE policy.

CIMD has never been enabled in these deployments. Setup uses no one-time deletion or migration receipt. Runtime detection depends on the pinned image's source-generated `display.on.consent.screen` and `consent.screen.text` markers, which vendors cannot control through metadata. Reassess this contract before changing the image version.

Setup denies all CIMD at authorization, code exchange and refresh during lifecycle changes. It restores exact-host allowance only after verifying the metadata profile and policy. Failed setup leaves CIMD denied; rerun full setup to recover. `--reconcile-registration` alone leaves CIMD denied until full setup completes. OIDC DCR remains unchanged.

The persistent runtime deny policy covers saved and late-arriving CIMD outside current trust. Setup installs deny before removing metadata enforcement or sweeping clients and keeps it when CIMD is off. DCR keep-list entries cannot override CIMD trust withdrawal. Setup preserves unrelated policies and never re-enables disabled clients. The gateway can accept already issued JWT access tokens until expiry.

The Helm role and database names must be strings of 1-63 ASCII characters matching `[A-Za-z_][A-Za-z0-9_-]*`. The chart preserves their case and exact spelling. It rejects roles `postgres` and `public` and any `pg_` role prefix, plus databases `postgres`, `template0`, and `template1`, regardless of case. Passwords remain in the existing Secret references.

Choose both names once in the reviewed `upgrade-values.yaml`, for example:

```yaml
keycloak:
  postgres:
    username: "sso_runtime"
    database: "sso_catalog"
```

These are fictional target identities. The backup client's `PGUSER` and `PGDATABASE` select the source connection and do not set either target name. Keep names out of the restore and existing-mode overlays so those overlays cannot override the reviewed base values. Verify the rendered target names before each upgrade and stop if they differ from the names on the retained database. Changing values after initialization does not rename an existing role or database; that requires a planned migration.

For the command sequence, snapshot PVC/client manifests, same-PVC source preservation, verification, and removal of the restore mount, follow the [Keycloak backup, restore, and existing-mode runbook](../charts/mcp-gateway-registry-stack/README.md#keycloak-database-cutover).


### 12b — Amazon Cognito

| Parameter | Docker (`.env`) | Terraform (`.tfvars`) | Helm (`values.yaml`) | Purpose |
|-----------|-----------------|-----------------------|----------------------|---------|
| User Pool ID | `COGNITO_USER_POOL_ID` | — | `auth-server.cognito.userPoolId` | — |
| Client ID | `COGNITO_CLIENT_ID` | — | `auth-server.cognito.clientId` | — |
| Client secret **(secret)** | `COGNITO_CLIENT_SECRET` | — | `auth-server.cognito.clientSecret` | — |
| Enabled | `COGNITO_ENABLED` | — | — | — |
| Hosted-UI domain prefix | `COGNITO_DOMAIN` | `cognito_domain` | `auth-server.cognito.domain` | Optional. A prefix such as `mcp-gw`, not a hostname: the auth server appends `.auth.<region>.amazoncognito.com`, so a custom domain is not supported. Empty, unset or `auto` derives it from the user pool id (`us-east-1_KmP5A3La3` becomes `us-east-1kmp5a3la3`). That works only if the pool's domain uses that prefix, so set it explicitly otherwise. |
| M2M client allowlist | `COGNITO_M2M_CLIENT_IDS` | `cognito_m2m_client_ids` | `auth-server.cognito.m2mClientIds` | Comma/space-separated allowlist of Cognito app-client ids whose machine (`client_credentials`) access tokens the gateway accepts (Cognito access tokens are not audience-bound, so the `client_id` claim is checked against this list). Default-empty = fail closed. Use `*` to accept ANY M2M client in the pool without listing each (machine/no-`username` tokens only; user logins stay restricted to the web + IDE clients) — for one M2M client per agent. Only use `*` when the pool is dedicated to the gateway. Required for Cognito agent/M2M callers, e.g. per-agent rate limiting. |
| Region | `AWS_REGION` | `aws_region` | `auth-server.cognito.region` | — |

### 12c — Microsoft Entra ID

| Parameter | Docker (`.env`) | Terraform (`.tfvars`) | Helm (`values.yaml`) | Purpose |
|-----------|-----------------|-----------------------|----------------------|---------|
| Enable | — (implicit via `AUTH_PROVIDER`) | `entra_enabled` | (set `global.authProvider.type: entra`) | Flag. |
| Tenant ID | `ENTRA_TENANT_ID` | `entra_tenant_id` | `auth-server.entra.tenantId` / `registry.entra.tenantId` | — |
| Client ID | `ENTRA_CLIENT_ID` | `entra_client_id` | `auth-server.entra.clientId` / `registry.entra.clientId` | — |
| Client secret **(secret)** | `ENTRA_CLIENT_SECRET` | `entra_client_secret` | `auth-server.entra.clientSecret` / `registry.entra.clientSecret` | — |
| Enabled flag | `ENTRA_ENABLED` | — | — | — |
| Login base URL | `ENTRA_LOGIN_BASE_URL` | `entra_login_base_url` | Stack chart: `auth-server.entra.loginBaseUrl` (the registry pod reads the same shared `oauth-provider-secret`). Standalone registry chart: `entra.loginBaseUrl`. | Sovereign clouds. Read by BOTH the auth-server (user login, OBO) and the registry (its own `client_credentials` grant for headless backend discovery/health against `obo_exchange` servers), so it must reach both containers. **In stack mode, setting `registry.entra.loginBaseUrl` has no effect** — the umbrella renders only the `auth-server` value, as it does for every other Entra setting. |
| Graph base URL | `ENTRA_GRAPH_BASE_URL` | `entra_graph_base_url` | `auth-server.entra.graphBaseUrl` | Network fetch URL. Leave unset on recognized Entra clouds, which infer it from `ENTRA_LOGIN_BASE_URL`; a custom login proxy requires an explicit HTTPS Graph fetch URL even when recovery is off. |
| Graph OAuth resource | `ENTRA_GRAPH_RESOURCE_URL` | `entra_graph_resource_url` | `auth-server.entra.graphResourceUrl` (standalone auth-server or stack shared secret) | Native Microsoft Graph OAuth audience, separate from the Graph fetch URL above. Leave empty for known-cloud inference. A custom `ENTRA_LOGIN_BASE_URL` proxy requires an official resource when group recovery or browser `User.Read` is enabled; with both off, no Graph audience is requested. Use `https://graph.microsoft.com` (public), `https://graph.microsoft.us` (US Gov), `https://dod-graph.microsoft.us` (DoD), or `https://microsoftgraph.chinacloudapi.cn` (China), matching the login cloud. `login.microsoftonline.us` infers US Gov; set DoD explicitly. Never use a proxy URL here. |
| Browser User.Read request | `ENTRA_BROWSER_USER_READ_ENABLED` | `entra_browser_user_read_enabled` | `auth-server.entra.browserUserReadEnabled` | Auth-server only. Default `false` keeps Entra browser login OIDC-only. Set `true` to request Microsoft Graph `User.Read` consent on browser login; browser Graph lookup also requires `ENTRA_GROUP_RECOVERY_ENABLED=true`. Bearer-token recovery does not depend on this flag. |
| Group recovery enabled | `ENTRA_GROUP_RECOVERY_ENABLED` | `entra_group_recovery_enabled` | `auth-server.entra.groupRecoveryEnabled` | Auth-server only. Default `true` for eligible delegated bearer tokens; browser Graph lookup still requires a login request for `User.Read`. `false` skips Graph and drops unreliable inline groups on overage, which can return users to 403. |
| Group result cache TTL (seconds) | `ENTRA_GROUP_CACHE_TTL_SECONDS` | `entra_group_cache_ttl_seconds` | `auth-server.entra.groupCacheTtlSeconds` | Auth-server only. Positive Graph membership cache lifetime, default `300`, allowed `30` to `3600`. Group removal may remain effective until expiry; stable per-token failures use a separate fixed 30-second denial cache. |
| PRM scope format | `ENTRA_SCOPE_FORMAT` | `entra_scope_format` | `auth-server.entra.scopeFormat` / `registry.entra.scopeFormat` | `v1` or `v2` (default `v2`). Controls the form of custom resource scopes advertised in the OAuth PRM `scopes_supported` array. `v1` emits `api://<app-id>/<scope>` (required by apps exposing v1-style scopes; fixes AADSTS650053 at IDE login); `v2` emits the bare fragment. Standard OIDC scopes are always advertised bare. See [Entra v1 vs v2 scope format](entra-scope-format.md). |
| Application ID URI | `ENTRA_APPLICATION_ID_URI` | `entra_application_id_uri` | `auth-server.entra.applicationIdUri` / `registry.entra.applicationIdUri` | Application ID URI (for example `api://<app-id>` or a registered HTTPS URI) for the gateway app. Used as the v1 scope prefix, accepted as a token audience, and used with `/.default` for the auth-server's M2M token request. When unset, the M2M request uses `api://<ENTRA_CLIENT_ID>/.default`. An explicit `client_id` override for another app uses that app's `api://<client_id>/.default` unless the caller supplies `scope`. |
| Admin group id | `ENTRA_GROUP_ADMIN_ID` | — | `global.authProvider.entra.adminGroupId` | — |
| Users group id | `ENTRA_GROUP_USERS_ID` | — | — | — |

### 12d — Okta

| Parameter | Docker (`.env`) | Terraform (`.tfvars`) | Helm (`values.yaml`) | Purpose |
|-----------|-----------------|-----------------------|----------------------|---------|
| Enable | — (implicit via `AUTH_PROVIDER`) | `okta_enabled` | (set `global.authProvider.type: okta`) | Flag. |
| Domain | `OKTA_DOMAIN` | `okta_domain` | `auth-server.okta.domain` | — |
| Client ID | `OKTA_CLIENT_ID` | `okta_client_id` | `auth-server.okta.clientId` | — |
| Client secret **(secret)** | `OKTA_CLIENT_SECRET` | `okta_client_secret` | `auth-server.okta.clientSecret` | — |
| M2M client id | `OKTA_M2M_CLIENT_ID` | `okta_m2m_client_id` | `auth-server.okta.m2mClientId` | Defaults to web client. |
| M2M client secret **(secret)** | `OKTA_M2M_CLIENT_SECRET` | `okta_m2m_client_secret` | `auth-server.okta.m2mClientSecret` | — |
| API token **(secret)** | `OKTA_API_TOKEN` | `okta_api_token` | `auth-server.okta.apiToken` | For IAM operations. |
| Auth server id | `OKTA_AUTH_SERVER_ID` | `okta_auth_server_id` | `auth-server.okta.authServerId` | Custom authorization server for both the browser login and token validation: the last segment of its Issuer URI (`default` for the default server). Unset uses the Org authorization server. See [Okta setup, Step 2a](okta-setup.md#step-2a-custom-authorization-server-optional). |
| Allowed token audiences | `OKTA_M2M_ALLOWED_AUDIENCES` | `okta_m2m_allowed_audiences` | `auth-server.okta.m2mAllowedAudiences` | `aud` values accepted on Okta access tokens besides the client IDs; applies to user and M2M tokens. Set it to the custom authorization server's audience (for example `api://default`). Empty accepts only the client IDs. |

### 12e — Auth0

| Parameter | Docker (`.env`) | Terraform (`.tfvars`) | Helm (`values.yaml`) | Purpose |
|-----------|-----------------|-----------------------|----------------------|---------|
| Enable | — | `auth0_enabled` | (set `global.authProvider.type: auth0`) | Flag. |
| Domain | `AUTH0_DOMAIN` | `auth0_domain` | `auth-server.auth0.domain` | — |
| Client ID | `AUTH0_CLIENT_ID` | `auth0_client_id` | `auth-server.auth0.clientId` | — |
| Client secret **(secret)** | `AUTH0_CLIENT_SECRET` | `auth0_client_secret` | `auth-server.auth0.clientSecret` | — |
| API audience | `AUTH0_AUDIENCE` | `auth0_audience` | `auth-server.auth0.audience` | — |
| Groups claim URI | `AUTH0_GROUPS_CLAIM` | `auth0_groups_claim` | `auth-server.auth0.groupsClaim` | Default `https://mcp-gateway/groups`. |
| Enabled flag | `AUTH0_ENABLED` | — | — | — |
| M2M client id | `AUTH0_M2M_CLIENT_ID` | `auth0_m2m_client_id` | `auth-server.auth0.m2mClientId` | For IAM Management. |
| M2M client secret **(secret)** | `AUTH0_M2M_CLIENT_SECRET` | `auth0_m2m_client_secret` | `auth-server.auth0.m2mClientSecret` | — |
| Management API token **(secret)** | `AUTH0_MANAGEMENT_API_TOKEN` | `auth0_management_api_token` | `auth-server.auth0.managementApiToken` | Static alternative (24h expiry). |

### 12f — GitHub / Google OAuth Apps (login, not SKILL.md fetching)

| Parameter | Docker (`.env`) | Terraform (`.tfvars`) | Helm (`values.yaml`) | Purpose |
|-----------|-----------------|-----------------------|----------------------|---------|
| GitHub client ID | `GITHUB_CLIENT_ID` | — | — | OAuth App login. |
| GitHub client secret **(secret)** | `GITHUB_CLIENT_SECRET` | — | — | — |
| GitHub enabled | `GITHUB_ENABLED` | — | — | — |
| Google client ID | `GOOGLE_CLIENT_ID` | — | — | OAuth App login. |
| Google client secret **(secret)** | `GOOGLE_CLIENT_SECRET` | — | — | — |
| Google enabled | `GOOGLE_ENABLED` | — | — | — |

---

## Group 13 — Session Cookie Security

| Parameter | Docker (`.env`) | Terraform (`.tfvars`) | Helm (`values.yaml`) | Purpose |
|-----------|-----------------|-----------------------|----------------------|---------|
| Secure flag | `SESSION_COOKIE_SECURE` | `session_cookie_secure` | `global.sessionCookieSecure` (stack chart, default `true`, sets both services); on a standalone chart `auth-server.app.sessionCookieSecure` (default `true`) and, for the registry, `global.ingress.tls` | Default `true`. On an HTTPS request the session cookie is Secure exactly when this is `true`. On plain HTTP it is never Secure, whatever this says, except with `SESSION_COOKIE_HOST_PREFIX=true`, which always sets Secure. The login, its expiry of the host-only variant, the registry's logout and the registry's expiry of a refused duplicate all follow this rule, as does the egress consent cookie (without the prefix exception), so set the same value on both services. Plain-HTTP localhost works with either value. `auth_server/oauth2_providers.yml` no longer sets it: the auth server refuses to start when its `session` block has a `secure` key. The stack chart refuses an `auth-server.app.sessionCookieSecure` that differs from the global, and the charts' `__Host-` check uses the value that decided. Terraform and CDK (`session.cookieSecure`) give both task definitions the one value. The Docker Compose files do not pass it to the containers, so both run with the default `true`. Both services log a warning at every start while it is `false`. Earlier releases ignored this setting for the session cookie and took Secure from the yml's `session.secure: true`, so a value of `false` used to be harmless and now removes Secure on HTTPS: check any copy of `infra/config.yaml` (whose `session.cookieSecure` shipped as `false` until this release) and any `.env` or `extraEnv` that sets it. |
| Cookie domain | `SESSION_COOKIE_DOMAIN` | `session_cookie_domain` | `global.sessionCookieDomain` (stack chart, default empty, sets both services); `app.sessionCookieDomain` only on a standalone registry or auth-server chart | Leading dot for cross-subdomain; empty is safest. On Helm, empty renders `.<global.domain>`. The only source of the session cookie's Domain: the login sets the cookie on it and the registry's logout expires it there. With `OAUTH2_ALLOWED_REDIRECT_URIS` empty, the auth server's login and logout redirect check accepts hosts within this domain, read from the same setting (environment or `.env`). The auth server refuses to start when `session.domain` in `auth_server/oauth2_providers.yml` is anything other than the shipped `"${SESSION_COOKIE_DOMAIN}"` or empty. Set the same value on both services: with two domains a browser keeps two session cookies, which both services refuse, so every request is signed out. The stack chart refuses a non-empty `registry.app.sessionCookieDomain` or `auth-server.app.sessionCookieDomain` that differs from the domain it renders: the global, `.<global.domain>` when the global is empty, or none with the `__Host-` prefix. |
| Cookie name | `SESSION_COOKIE_NAME` | (none) | (none) | Name of the session cookie, default `mcp_gateway_session`. The auth server sets it at login and the registry reads it, so set the same value on both services or every browser login fails. Use letters, digits, underscores, hyphens and dots: both services refuse to start, naming the variable, when it is set but empty, starts with `__Host-` or `__Secure-` in any case (set `SESSION_COOKIE_HOST_PREFIX` instead), or contains a space, a control or non-ASCII character, or one of `()<>@,;:\"/[]?={}`. No chart, Terraform or CDK value sets it; use the extra environment variables of each surface (`extra_env/registry.env` and `extra_env/auth-server.env`, `registry_extra_env` and `auth_server_extra_env`, or `extraEnv` in both charts). |
| Session lifetime | `SESSION_MAX_AGE_SECONDS` | `session_max_age_seconds` | `global.sessionMaxAgeSeconds` (stack chart, default `28800`, sets both services); `app.sessionMaxAgeSeconds` only on a standalone registry or auth-server chart | Default `28800` (8 hours). The auth server stores each browser session for this many seconds and gives the session cookie this `Max-Age`; the registry and the auth server refuse a session cookie signed longer ago, and the registry's CSRF token lasts as long. Set the same value on both services. Both refuse to start when it is 0 or negative, and the auth server refuses to start when its `oauth2_providers.yml` `session` block has a `max_age_seconds` key. Every surface sets it once for both services: the Docker Compose files pass the `.env` value to the registry and the auth-server, Terraform puts it in both task definitions, CDK takes `session.maxAgeSeconds`, and the stack chart refuses a `registry.app.sessionMaxAgeSeconds` or `auth-server.app.sessionMaxAgeSeconds` that differs from the global. A standalone chart with neither the global nor the app key renders no value, and the service default applies. Terraform, CDK and the charts refuse a value that is not a positive whole number. `extra_env/*.env`, `registry_extra_env`, `auth_server_extra_env` and the charts' `extraEnv` refuse the name. Unrelated to the MCP access-token lifetime (`MCP_TOKEN_DEFAULT_TTL_HOURS`). |
| `__Host-` cookie prefix | `SESSION_COOKIE_HOST_PREFIX` | `session_cookie_host_prefix` | `global.sessionCookieHostPrefix` (stack chart, sets both services); `app.sessionCookieHostPrefix` only on a standalone registry or auth-server chart | Default `false`. When `true`, the session cookie is `__Host-<SESSION_COOKIE_NAME>`, Secure, `Path=/` and without `Domain`, so another subdomain cannot set or overwrite it. Needs `SESSION_COOKIE_SECURE=true` and an empty `SESSION_COOKIE_DOMAIN`; the registry and auth server refuse to start otherwise, `terraform plan` and `cdk synth` fail on a non-Secure cookie or a set domain, and the charts render the domain empty and refuse a configured one. Set the same value on both services; the stack chart does this from the one global and refuses a `registry.app.sessionCookieHostPrefix` or `auth-server.app.sessionCookieHostPrefix` that differs. Turning it on renames the cookie, so every user signs in again once. The old cookie stays in browsers until it expires; with the prefix on, both services sign the cookie with a salt that names it, so the old value is refused under the new name. CDK: `session.cookieHostPrefix`. See [Cookie Security Design](design/cookie-security-design.md#session-cookie-host-prefix). |
| OAuth redirect allowlist | `OAUTH2_ALLOWED_REDIRECT_URIS` | `oauth2_allowed_redirect_uris` | `auth-server.app.oauth2AllowedRedirectUris` | Comma-separated exact-match allowlist of login/logout redirect URIs (open-redirect hardening). When set, an absolute redirect_uri must exactly match an entry; relative paths always allowed. Empty falls back to the weaker cookie-domain heuristic (configuring the list is the hardened path). |
| CORS allowlist | `CORS_ALLOWED_ORIGINS` | `cors_allowed_origins` | `registry.app.corsAllowedOrigins` | Comma-separated exact origins for credentialed cross-origin API access. Registry's own origin is always trusted; empty means same-origin only (no wildcard fallback). |

---

## Group 13a — Tool-level Access Enforcement (Issue #1026)

Controls the per-user tool allowlist filter applied at the registry REST endpoints and the MCP `tools/list` JSON-RPC response. The allowlist is resolved from the `mcp-scopes` collection used by existing server-level access checks. All three values are non-sensitive.

| Parameter | Docker (`.env`) | Terraform (`.tfvars`) | Helm (`values.yaml`) | Purpose |
|-----------|-----------------|-----------------------|----------------------|---------|
| Enable MCP tools/list filter | `MCP_TOOLS_LIST_FILTER_ENABLED` | `mcp_tools_list_filter_enabled` | `auth-server.app.mcpToolsListFilterEnabled`, `registry.app.mcpToolsListFilterEnabled` | Master switch for the MCP protocol tools/list filter. Default `true`. REST endpoints always filter regardless of this flag. |
| MCP proxy max body bytes | `MCP_PROXY_MAX_BODY_BYTES` | `mcp_proxy_max_body_bytes` | `auth-server.app.mcpProxyMaxBodyBytes` | Upper bound (bytes) the auth-server proxy hop buffers when filtering tools/list; oversize returns HTTP 413. Default `2097152` (2 MiB). |
| MCP proxy timeout | `MCP_PROXY_TIMEOUT` | `mcp_proxy_timeout` | `auth-server.app.mcpProxyTimeout` | Timeout (seconds) for the auth-server proxy hop's upstream MCP request; raise for servers with long-running tools. It bounds the whole request, response included, so an upstream that keeps a response open (for example with SSE keep-alives) is cut with a 504 when it expires. Minimum `1`. Default `30`. The generated `/mcp-proxy/` nginx blocks derive their `proxy_read_timeout`/`proxy_send_timeout` from this value plus a 30s buffer (default `30` -> `60s`), so raising it lifts the whole proxy chain and no separate nginx change is needed. Terraform var `mcp_proxy_timeout`. |
| Backend trace propagation | `PROPAGATE_TRACE_CONTEXT_TO_BACKENDS` | `propagate_trace_context_to_backends` | `auth-server.app.propagateTraceContextToBackends` | Send the gateway's W3C trace context on requests the auth server proxies to a backend: MCP servers on `/mcp-proxy`, and skills, agents and custom entities on the generic proxy. On the MCP hop the client's `traceparent` and `tracestate` are replaced; `baggage` is not changed. The generic proxy sends the gateway's `traceparent` only. Default `false`: a trace id tells a third-party backend that the call exists in your tracing system. Calls the registry or auth server makes by itself (health checks, tool discovery, fetches) never send trace context. No effect without a tracer provider. See [Observability](OBSERVABILITY.md#trace-context-on-outbound-calls). |
| Tool-filter audit log level | `TOOL_FILTER_AUDIT_LOG_LEVEL` | `tool_filter_audit_log_level` | `auth-server.app.toolFilterAuditLogLevel`, `registry.app.toolFilterAuditLogLevel` | Launch-window log level for prune audit lines: `DEBUG`, `INFO`, or `WARNING`. Default `INFO`; flip to `DEBUG` after two quiet weeks in production. |
| Internal token TTL | `INTERNAL_TOKEN_TTL_SECONDS` | `internal_token_ttl_seconds` | `auth-server.app.internalTokenTtlSeconds`, `registry.app.internalTokenTtlSeconds` | Lifetime (seconds) of the `/validate`-minted internal hop tokens that harden the `/mcp-proxy` hop and the registry `/api/` hop; the replay-window cap. Minimum 5. Default `30`. (auth-server mints; the value is the same TTL on both surfaces.) |
| Internal token leeway | `INTERNAL_TOKEN_LEEWAY_SECONDS` | `internal_token_leeway_seconds` | `auth-server.app.internalTokenLeewaySeconds`, `registry.app.internalTokenLeewaySeconds` | Clock-skew leeway (seconds) on the internal hop tokens' `exp`/`iat` checks. Default `5`. Verification is always enforced (fail-closed); there is no opt-out. Reuses `SECRET_KEY` — no new secret. |

---

## Group 13a1: Health Checks and Tool List Refresh (Issue #2050)

How often the registry health-checks servers, and whether it fetches tools again from servers that stay healthy. The refresh period is at least `TOOL_REFRESH_EVERY_CYCLES` times `HEALTH_CHECK_INTERVAL_SECONDS`, because each cycle also includes the time the checks take. Each registry replica runs its own health loop, so with two replicas every upstream server sees two refreshes per period. All four values are non-sensitive. See [`docs/tool-list-refresh.md`](./tool-list-refresh.md).

| Parameter | Docker (`.env`) | Terraform (`.tfvars`) | Helm (`values.yaml`) | Purpose |
|-----------|-----------------|-----------------------|----------------------|---------|
| Health check interval | `HEALTH_CHECK_INTERVAL_SECONDS` | `health_check_interval_seconds` | `registry.app.healthCheckIntervalSeconds` | Seconds between health checks of every enabled server, and the length of one tool refresh cycle. The code default is `300`, which Terraform, Helm and CDK use; the Docker Compose files default it to `30`. |
| Tool refresh enabled | `TOOL_REFRESH_ENABLED` | `tool_refresh_enabled` | `registry.app.toolRefreshEnabled` | Fetch tools again from servers that stay healthy, on a schedule, so the stored tool list picks up description and input schema changes. With it on, virtual servers answer `tools/list` from the stored list instead of asking each backend (issue #2079). Default `false`. Per replica: refresh load grows with the replica count. |
| Tool refresh every N cycles | `TOOL_REFRESH_EVERY_CYCLES` | `tool_refresh_every_cycles` | `registry.app.toolRefreshEveryCycles` | Fetch each healthy server once every this many health cycles. Each server starts on a random cycle so fetches spread evenly. Range `1` to `1000`. Default `3` (15 minutes at a 300 s interval, 90 s at Compose's 30 s). |
| Max concurrent tool fetches | `TOOL_FETCH_MAX_CONCURRENCY` | `tool_fetch_max_concurrency` | `registry.app.toolFetchMaxConcurrency` | Most background tool fetches one registry process runs at once, across first checks, recoveries, refreshes and the UI refresh. Range `1` to `100`. Default `5`; raise to `10` for about a thousand servers or a short health interval. |
| Tool access owner view | `TOOL_ACCESS_OWNER_VIEW` | `tool_access_owner_view` | `registry.app.toolAccessOwnerView` | What a server owner who is not an admin sees on the Tool access page and `GET /api/tool-access`. `none` (default): nothing; only admins and read-only admins see which groups can use each tool. `owned`: the tools on the servers and virtual servers they registered. The registry refuses to start on any other value. See [Tool access listing](tool-access-listing.md). |
| Ownership id match mode | `OWNERSHIP_ID_MATCH_MODE` | `ownership_id_match_mode` | `registry.app.ownershipIdMatchMode` | How the registry matches records and ratings that have no `owner_id` (those created before account ids were recorded) to their owners. `legacy`: by the stored owner name, with no log. `warn` (default in 1.42.0): by the stored owner name, and every name match logs a WARNING and increments `registry_owner_name_match_total`. `strict` (planned default, no earlier than 1.43.0): only admins can change them, only admins and read-only admins see the private ones, and legacy ratings no longer change, until an admin sets an owner id. A record or rating with an `owner_id` is compared by account id in every mode. At startup the registry logs the mode and, when any remain, a WARNING with the count of records without an owner id per entity type; the `registry_records_without_owner_id` gauge carries the same counts. Any other value, an empty one included, stops the registry at startup, fails the Helm render and fails `terraform plan`. The registry accepts any letter case and surrounding spaces; Helm and Terraform take the lowercase values only. See [Asset ownership](asset-ownership.md) for the report and the backfill. |

---

## Group 13b — Custom Entity Types

Admin-defined, schema-driven catalog types (catalog-only; never proxied or executed). These are **registry-only** — the
auth-server does not read them. All three values are non-sensitive. When the Main switch is off (default) the dynamic
tabs and `/api/custom*` endpoints are not registered, so there is no behavior change.

| Parameter                  | Docker (`.env`)                 | Terraform (`.tfvars`)           | Helm (`values.yaml`)                     | Purpose                                                                                                 |
|----------------------------|---------------------------------|---------------------------------|------------------------------------------|---------------------------------------------------------------------------------------------------------|
| Enable custom entity types | `CUSTOM_ENTITY_TYPES_ENABLED`   | `custom_entity_types_enabled`   | `registry.app.customEntityTypesEnabled`  | Main switch for dynamic tabs + `/api/custom*` endpoints. Default `false`; off = routers not registered. |
| Descriptor cache TTL (s)   | `CUSTOM_TYPE_CACHE_TTL_SECONDS` | `custom_type_cache_ttl_seconds` | `registry.app.customTypeCacheTtlSeconds` | TTL for the in-process custom-type descriptor cache. Default `60`.                                      |
| Max records per type       | `MAX_CUSTOM_RECORDS_PER_TYPE`   | `max_custom_records_per_type`   | `registry.app.maxCustomRecordsPerType`   | Soft (best-effort) cap on records per type; create rejected at cap. Default `1000` (0 = unlimited).     |
| Max custom types           | `MAX_CUSTOM_TYPES`              | `max_custom_types`              | `registry.app.maxCustomTypes`            | Cap on number of custom types; type create rejected at limit. Default `50` (0 = unlimited).             |

---

## Group 13c — Update Check (Admin Banner, Issue #1218)

Background poll of the GitHub Releases API that surfaces a newer registry version in an admin-only banner
(`GET /api/system/update-check`). **Registry-only** and non-sensitive. Fail-silent (never affects registry
operation, so it is air-gap safe) and skipped on dev/local builds (a plain `docker compose up` has `BUILD_VERSION`
unset; `build_and_run.sh` sets it to a non-semver git-describe string that the version parser skips). Set the
enable flag to `false` for air-gapped clusters or to silence the banner.

| Parameter            | Docker (`.env`)               | Terraform (`.tfvars`)         | Helm (`values.yaml`)                     | Purpose                                                                                              |
|----------------------|-------------------------------|-------------------------------|------------------------------------------|------------------------------------------------------------------------------------------------------|
| Enable update check  | `UPDATE_CHECK_ENABLED`        | `update_check_enabled`        | `registry.app.updateCheck.enabled`       | Enable the background GitHub-release poll + admin banner. Default `true`. Set `false` for air-gapped. |
| Poll interval (hours)| `UPDATE_CHECK_INTERVAL_HOURS` | `update_check_interval_hours` | `registry.app.updateCheck.intervalHours` | Polling interval in hours (minimum 1). Default `24`.                                              |

---

## Group 13d - OpenAPI MCP Servers (Issue #2022)

REST APIs served as MCP servers by the `openapi-mcp` container. See [`docs/design/openapi-mcp-servers-design.md`](design/openapi-mcp-servers-design.md). Off by default, so there is no behavior change. The registry turns the feature off at startup in `registry-only` mode or when `REGISTRY_MODE` excludes MCP servers. The sync secret must be the same value for the registry and the container, and must differ from `SECRET_KEY`. On Helm, set `openapiMcp.enabled` (deploys the container), `registry.app.openapiMcpEnabled` (turns the registry side on) and `auth-server.app.openapiMcpEnabled` (turns the auth server side on) to the same value; the stack chart fails the render if they differ.

Registry settings:

| Parameter | Docker (`.env`) | Terraform (`.tfvars`) | Helm (`values.yaml`) | Purpose |
|-----------|-----------------|-----------------------|----------------------|---------|
| Enable OpenAPI MCP servers | `OPENAPI_MCP_ENABLED` | `openapi_mcp_enabled` | `registry.app.openapiMcpEnabled` and `openapiMcp.enabled` | Main switch: `/api/openapi-servers` routes, reconciler, SSRF identity, and the container. Default `false`. |
| Container URL | `OPENAPI_MCP_INTERNAL_URL` | | `registry.app.openapiMcpInternalUrl` | How the registry and nginx reach the container. Must use a hostname. Default `http://openapi-mcp:9876`. Terraform sets it from Service Connect. |
| Sync secret **(secret)** | `OPENAPI_MCP_SYNC_SECRET` | generated (`random_password` in Secrets Manager) | `openapiMcp.syncSecret.*` or `global.openapiMcp.existingSyncSecret` | Signs registry-to-container calls. At least 32 characters, not `SECRET_KEY`. |
| Max servers | `OPENAPI_MCP_MAX_SERVERS` | `openapi_mcp_max_servers` | `registry.app.openapiMcpMaxServers` | OpenAPI MCP servers per deployment (1 to 100). Default `10`. |
| Max targets per server | `OPENAPI_MCP_MAX_TARGETS_PER_SERVER` | `openapi_mcp_max_targets_per_server` | `registry.app.openapiMcpMaxTargetsPerServer` | REST targets per server (1 to 50). Default `10`. |
| Max tools per target | `OPENAPI_MCP_MAX_TOOLS_PER_TARGET` | `openapi_mcp_max_tools_per_target` | `registry.app.openapiMcpMaxToolsPerTarget` | Tools one target may produce after its include filters (1 to 500). Default `100`. |
| Max spec size (bytes) | `OPENAPI_MCP_SPEC_MAX_BYTES` | `openapi_mcp_spec_max_bytes` | `registry.app.openapiMcpSpecMaxBytes` | Largest spec the registry fetches or accepts in `spec_content` (1024 to 20971520). Default `5242880`. The gateway caps upload request bodies at 8 MiB, so above about 6 MiB give the spec by URL. |
| Reconcile interval (s) | `OPENAPI_MCP_RECONCILE_INTERVAL_SECONDS` | `openapi_mcp_reconcile_interval_seconds` | `registry.app.openapiMcpReconcileIntervalSeconds` | Seconds between full reconcile passes (10 to 3600). Default `60`. |

Auth server settings:

The auth server's mcp-proxy hop forwards calls for per-user credentials to the container, so the auth server also takes `OPENAPI_MCP_ENABLED` and `OPENAPI_MCP_INTERNAL_URL`, with the same values as the registry.
The auth server never receives `OPENAPI_MCP_SYNC_SECRET`, because the registry signs the per-user credential envelope.
On Helm, `OPENAPI_MCP_SYNC_SECRET` is a reserved name in the auth-server chart, so `auth-server.extraEnv` cannot set it.

| Parameter | Docker (`.env`) | Terraform (`.tfvars`) | Helm (`values.yaml`) | Purpose |
|-----------|-----------------|-----------------------|----------------------|---------|
| Enable OpenAPI MCP servers | `OPENAPI_MCP_ENABLED` | `openapi_mcp_enabled` | `auth-server.app.openapiMcpEnabled` | Same value as the registry's. Default `false`. The Helm chart renders both auth server variables only when this is `true`. |
| Container URL | `OPENAPI_MCP_INTERNAL_URL` | | `auth-server.app.openapiMcpInternalUrl` | How the auth server reaches the container. Same value as the registry's; the stack chart fails the render if they differ. Default `http://openapi-mcp:9876`. Terraform and CDK set it from Service Connect. |

The container accepts connections from the registry and the auth server only, on TCP 9876.
Terraform and CDK add a security group ingress rule from each of the two services.
The Helm NetworkPolicy admits the registry pods (`openapiMcp.networkPolicy.fromPodSelector`) and the auth-server pods (`openapiMcp.networkPolicy.authServerPodSelector`, default `app.kubernetes.io/name: auth-server`).

Container settings (the container also receives the registry's `SSRF_*`, `GATEWAY_PROXY_ALLOW_PRIVATE_TARGETS`, forward-proxy and `EGRESS_HTTP_POOL_*` values, so its SSRF guard applies the same policy):

| Parameter | Docker (`.env`) | Terraform (`.tfvars`) | Helm (`values.yaml`) | Purpose |
|-----------|-----------------|-----------------------|----------------------|---------|
| Image | compose `build` or `OPENAPI_MCP_VERSION` (prebuilt) | `openapi_mcp_image_uri` | `openapiMcp.image.*` | Pinned image; Terraform and CDK refuse `:latest`. |
| Replicas | | `openapi_mcp_replicas` | `openapiMcp.app.replicas` | Must be `1`: the registry pushes state to one address. |
| Backend timeout (s) | `OPENAPI_MCP_BACKEND_TIMEOUT_SECONDS` | `openapi_mcp_backend_timeout_seconds` | `openapiMcp.app.backendTimeoutSeconds` | Timeout for each backend REST call. Default `30`. |
| Max response size (bytes) | `OPENAPI_MCP_MAX_RESPONSE_BYTES` | `openapi_mcp_max_response_bytes` | `openapiMcp.app.maxResponseBytes` | Largest backend response passed to the agent; larger ones become a tool error. Default `2097152`. |
| Conversion timeout (s) | `OPENAPI_MCP_CONVERSION_TIMEOUT_SECONDS` | `openapi_mcp_conversion_timeout_seconds` | `openapiMcp.app.conversionTimeoutSeconds` | Longest one spec conversion may take. Default `10`. |
| Extra environment | `extra_env/openapi-mcp.env` | `openapi_mcp_extra_env` | `openapiMcp.extraEnv` | Extra variables for the container, checked against its reserved names. |

---

## Group 14 — GitHub Private Repo Access (for SKILL.md fetching)

Only the Helm `mcpgw` subchart and Docker expose these today.

| Parameter | Docker (`.env`) | Terraform (`.tfvars`) | Helm (`values.yaml`) | Purpose |
|-----------|-----------------|-----------------------|----------------------|---------|
| PAT **(secret)** | `GITHUB_PAT` | `github_pat` | `mcpgw.app.githubPat` / `mcpgw.app.githubPatExistingSecret` | Personal Access Token. |
| App ID | `GITHUB_APP_ID` | `github_app_id` | `mcpgw.app.githubAppId` | GitHub App alternative (preferred for orgs). |
| App installation ID | `GITHUB_APP_INSTALLATION_ID` | `github_app_installation_id` | `mcpgw.app.githubAppInstallationId` | — |
| App private key **(secret)** | `GITHUB_APP_PRIVATE_KEY` | `github_app_private_key` | `mcpgw.app.githubAppPrivateKey` / `mcpgw.app.githubAppPrivateKeyExistingSecret` | PEM. |
| Extra GitHub hosts | `GITHUB_EXTRA_HOSTS` | `github_extra_hosts` | `mcpgw.app.githubExtraHosts` | For GitHub Enterprise Server. |
| API base URL | `GITHUB_API_BASE_URL` | `github_api_base_url` | `mcpgw.app.githubApiBaseUrl` | GHES: `https://<ghes>/api/v3`. |

---

## Group 15 — Storage Backend

| Parameter | Docker (`.env`) | Terraform (`.tfvars`) | Helm (`values.yaml`) | Purpose |
|-----------|-----------------|-----------------------|----------------------|---------|
| Storage backend | `STORAGE_BACKEND` | `storage_backend` | `mongodb-configure.mongodb.storage_backend` | `documentdb`, `mongodb-ce` (default), `mongodb`, `mongodb-atlas`. The `file` backend was removed in v1.24.8. |
| Host | `DOCUMENTDB_HOST` | — (derived from module) | `mongodb-configure.mongodb.host` | — |
| Port | `DOCUMENTDB_PORT` | — | `mongodb-configure.mongodb.port` | Default 27017. |
| Database | `DOCUMENTDB_DATABASE` | — | `mongodb-configure.mongodb.database` | Default `mcp_registry`. |
| Username | `DOCUMENTDB_USERNAME` | `documentdb_admin_username` | `mongodb-configure.mongodb.username` / `mongodb.user` | — |
| Password **(secret)** | `DOCUMENTDB_PASSWORD` | `documentdb_admin_password` | `mongodb-configure.mongodb.password` / `mongodb.password` / `global.existingMongoCredentialsSecret` | — |
| TLS | `DOCUMENTDB_USE_TLS` | — | `mongodb-configure.mongodb.use_tls` | Set `true` for AWS DocumentDB. |
| TLS CA file | `DOCUMENTDB_TLS_CA_FILE` | — | — | For DocumentDB (`global-bundle.pem`). |
| IAM auth | `DOCUMENTDB_USE_IAM` | — | — | DocumentDB-only. |
| Replica set | `DOCUMENTDB_REPLICA_SET` | — | `mongodb-configure.mongodb.replica_set` | — |
| Read preference | `DOCUMENTDB_READ_PREFERENCE` | — | — | e.g. `secondaryPreferred`. |
| Namespace | `DOCUMENTDB_NAMESPACE` | — | `mongodb-configure.mongodb.namespace` | Multi-tenant segmentation. |
| Full connection string override **(secret)** | `MONGODB_CONNECTION_STRING` | `mongodb_connection_string` / `mongodb_connection_string_secret_arn` | `mongodb.connectionString` / `global.existingMongoCredentialsSecret` | Wins over discrete vars; required for Atlas / external MongoDB. |
| DocDB shard vCPU | — | `documentdb_shard_capacity` | — | AWS DocumentDB Elastic only. |
| DocDB shard count | — | `documentdb_shard_count` | — | — |

---

## Group 16 — AI / LLM

| Parameter | Docker (`.env`) | Terraform (`.tfvars`) | Helm (`values.yaml`) | Purpose |
|-----------|-----------------|-----------------------|----------------------|---------|
| Anthropic API key **(secret)** | `ANTHROPIC_API_KEY` | — | — | Required for Claude-backed agent functionality. |
| Smithery API key **(secret)** | `SMITHERY_API_KEY` | — | — | Access Smithery-hosted MCP servers. |

---

## Group 17 — MCP Server Security Scanning

| Parameter | Docker (`.env`) | Terraform (`.tfvars`) | Helm (`values.yaml`) | Purpose |
|-----------|-----------------|-----------------------|----------------------|---------|
| Enable scanning | `SECURITY_SCAN_ENABLED` | — | — | — |
| Scan on registration | `SECURITY_SCAN_ON_REGISTRATION` | — | — | — |
| Block unsafe | `SECURITY_BLOCK_UNSAFE_SERVERS` | — | — | — |
| Allow unsafe, block tools | `SECURITY_ALLOW_UNSAFE_SERVERS` | `security_allow_unsafe_servers` | — | Keep a failing server enabled with only its HIGH/CRITICAL tools blocked. Needs `SECURITY_BLOCK_UNSAFE_SERVERS=true`. |
| Block on scan failure | `SECURITY_BLOCK_ON_SCAN_FAILURE` | `security_block_on_scan_failure` | `registry.app.securityBlockOnScanFailure` | Treat a scan that could not complete as unsafe, for servers, agents and skills alike. Default `true`: the asset is disabled, as in earlier releases. `false` keeps it enabled and tagged `security-pending`; set it when endpoints cannot be scanned anonymously (e.g. per-user egress OAuth), since those fail on every registration. The per-type block settings still govern assets the scanner did reach a verdict on. |
| Analyzers | `SECURITY_ANALYZERS` | — | — | `yara`, `llm`, `api` (comma-separated). |
| Scan timeout | `SECURITY_SCAN_TIMEOUT` | — | — | Seconds. |
| Add pending tag | `SECURITY_ADD_PENDING_TAG` | — | — | Tag servers that fail scan. |
| LLM scanner API key **(secret)** | `MCP_SCANNER_LLM_API_KEY` | — | — | OpenAI for `llm` analyzer. |

---

## Group 18 — A2A Agent Security Scanning

| Parameter | Docker (`.env`) | Terraform (`.tfvars`) | Helm (`values.yaml`) | Purpose |
|-----------|-----------------|-----------------------|----------------------|---------|
| Enable scanning | `AGENT_SECURITY_SCAN_ENABLED` | — | — | — |
| Scan on registration | `AGENT_SECURITY_SCAN_ON_REGISTRATION` | — | — | — |
| Block unsafe | `AGENT_SECURITY_BLOCK_UNSAFE_AGENTS` | — | — | — |
| Analyzers | `AGENT_SECURITY_ANALYZERS` | — | — | `yara`, `spec`, `heuristic`, `llm`, `endpoint`. |
| Scan timeout | `AGENT_SECURITY_SCAN_TIMEOUT` | — | — | Seconds. |
| Add pending tag | `AGENT_SECURITY_ADD_PENDING_TAG` | — | — | — |
| LLM scanner API key **(secret)** | `A2A_SCANNER_LLM_API_KEY` | — | — | Azure OpenAI for `llm` analyzer. |

---

## Group 19 — Skill Security Scanning

| Parameter | Docker (`.env`) | Terraform (`.tfvars`) | Helm (`values.yaml`) | Purpose |
|-----------|-----------------|-----------------------|----------------------|---------|
| Enable skill scanning | — | — | `registry.app.skillSecurityScanEnabled` | — |
| Skill analyzers | — | — | `registry.app.skillSecurityAnalyzers` | `static`, `behavioral`, `llm`, `meta`, `virustotal`, `ai-defense`. |

---

## Group 20 — Embeddings / Vector Search

Used by `registry` and `mcpgw` services.

| Parameter | Docker (`.env`) | Terraform (`.tfvars`) | Helm (`values.yaml`) | Purpose |
|-----------|-----------------|-----------------------|----------------------|---------|
| Provider | `EMBEDDINGS_PROVIDER` | `embeddings_provider` | `mcpgw.app.embeddingsProvider` | `sentence-transformers` or `litellm`. |
| Model name | `EMBEDDINGS_MODEL_NAME` | `embeddings_model_name` | `mcpgw.app.embeddingsModelName` | — |
| Model dimensions | `EMBEDDINGS_MODEL_DIMENSIONS` | `embeddings_model_dimensions` | `mcpgw.app.embeddingsModelDimensions` | Must match model output. |
| API key **(secret)** | `EMBEDDINGS_API_KEY` | `embeddings_api_key` | `mcpgw.app.embeddingsApiKey` / `mcpgw.app.embeddingsApiKeyExistingSecret` | For `litellm` cloud providers. |
| Custom API base | `EMBEDDINGS_API_BASE` | — | `mcpgw.app.embeddingsApiBase` | — |
| Over-request multiplier | `VECTOR_SEARCH_OVERREQUEST` | `vector_search_overrequest` | via `extraEnv` | DocumentDB only. `k = max_results * this`, clamped to half of `efSearch`. Default 20, range 1-1000. Raise it if search logs warn that few candidates survived filtering. |
| HNSW queue size | `VECTOR_SEARCH_EF_SEARCH` | `vector_search_ef_search` | via `extraEnv` | DocumentDB only. Traversal queue, the analogue of Atlas `numCandidates`. Default 1000, range 1-1000 (the DocumentDB ceiling). |
| Encode concurrency | `EMBEDDINGS_ENCODE_CONCURRENCY` | `embeddings_encode_concurrency` | via `extraEnv` | Concurrent `model.encode()` calls process-wide. Default 2, range 1-64. |
| AWS region | `EMBEDDINGS_AWS_REGION` | `embeddings_aws_region` | `mcpgw.app.embeddingsAwsRegion` | Bedrock. |
| Auth mode | `EMBEDDINGS_AUTH_MODE` | `embeddings_auth_mode` | `registry.embeddings.authMode` | `static` (default) or `idp`. When `idp`, fetches bearer via OAuth2 client credentials. |
| IdP token endpoint | `EMBEDDINGS_IDP_TOKEN_ENDPOINT` | `embeddings_idp_token_endpoint` | `registry.embeddings.idpTokenEndpoint` | OAuth2 token URL (must be `https://`). Required when `idp`. |
| IdP client id | `EMBEDDINGS_IDP_CLIENT_ID` | `embeddings_idp_client_id` | `registry.embeddings.idpClientId` | Client-credentials client id. Required when `idp`. |
| IdP client secret **(secret)** | `EMBEDDINGS_IDP_CLIENT_SECRET` | `embeddings_idp_client_secret` | `registry.embeddings.idpClientSecretExistingSecret` / `...Key` | Client-credentials secret. Never logged. On Helm, reference a pre-created Secret. Required when `idp`. |
| IdP scope | `EMBEDDINGS_IDP_SCOPE` | `embeddings_idp_scope` | `registry.embeddings.idpScope` | OAuth2 scope (e.g. `api://<app-id>/.default`). Optional. |
| IdP timeout | `EMBEDDINGS_IDP_TIMEOUT_SECONDS` | `embeddings_idp_timeout_seconds` | `registry.embeddings.idpTimeoutSeconds` | Token request timeout (default 30s). |
| IdP allow insecure | `EMBEDDINGS_IDP_ALLOW_INSECURE` | `embeddings_idp_allow_insecure` | `registry.embeddings.idpAllowInsecure` | Allow `http://` loopback token endpoint (local dev only, default `false`). |
| Response format | `EMBEDDINGS_RESPONSE_FORMAT` | `embeddings_response_format` | `registry.embeddings.responseFormat` | `openai` (default envelope) or `raw_array` (endpoint returns a bare `[[float]]` array). Independent of auth mode. |
| Extra request headers (5 slots) | `EMBEDDINGS_EXTRA_HEADER_1` to `EMBEDDINGS_EXTRA_HEADER_5` | `embeddings_extra_headers` (map of name to value, at most 5) | `registry.embeddings.extraHeaders` (list of `"Name: value"` strings, at most 5) | One header per slot as `Name: value`, sent on every embeddings request (litellm only). Clear text and shown unmasked: never a credential. Startup fails on a malformed slot, a repeated name, or `Authorization`/`Content-Type`/`Accept`. |
| Request timeout | `EMBEDDINGS_REQUEST_TIMEOUT_SECONDS` | `embeddings_request_timeout_seconds` | `registry.embeddings.requestTimeoutSeconds` | Timeout for each remote embeddings request, 1 to 600 seconds (default 30). Remote provider only. |
| Max retries | `EMBEDDINGS_MAX_RETRIES` | `embeddings_max_retries` | `registry.embeddings.maxRetries` | Retries on HTTP 429, 5xx and connection errors with exponential backoff, 0 to 10 (default 2). On Amazon Bedrock it maps to botocore's standard retry mode. Remote provider only. |
| Retry trim target | `EMBEDDINGS_RETRY_MAX_INPUT_CHARS` | `embeddings_retry_max_input_chars` | `registry.embeddings.retryMaxInputChars` | Characters. Used only for the single retry after a failed embedding call: if the text is longer than this, the registry retries once with it trimmed (every tool or skill name kept, longest descriptions shortened first). Unset uses a per-model default: 2048 for Cohere on Amazon Bedrock, 28000 otherwise. 256 to 200000. Remote provider only. |
| Log raw search query | `SEARCH_LOG_QUERY_TEXT` | `search_log_query_text` | `registry.app.searchLogQueryText` / `mcpgw.app.searchLogQueryText` | Debug only, default `false`. Logs the raw user search query at INFO in both the registry and mcpgw. A query is free text a user typed and can carry PII, so leave it off outside of debugging; both services warn at startup while it is on. Supported values: `true`, `false`. |
| Exact term first | `SEARCH_EXACT_TERM_FIRST_ENABLED` | `search_exact_term_first_enabled` | `registry.app.searchExactTermFirstEnabled` | Default `true`. When a query contains a hyphenated or dotted term (`ABCASD-S1`), results holding that term as a whole word in their name, path, tags or metadata are listed first; other results keep their order and scores. `false` restores the previous ranking exactly. |
| MCP Skills extension | `MCPGW_SKILLS_EXTENSION_ENABLED` | `mcpgw_skills_extension_enabled` | `mcpgw.app.skillsExtensionEnabled` | Default `false`. When `true`, the AI Registry tools server (mcpgw) serves the MCP Skills extension (SEP-2640): `skills/list`, `skills/get`, and `skill://` resources. Run `scripts/backfill-skills-mcp-methods.py` and `scripts/backfill-skill-mcp-baselines.py` before turning it on, and leave it off with `REGISTRY_MODE=MCP_SERVERS_ONLY`. See [Skills over MCP](skills-over-mcp.md). Supported values: `true`, `false`. |

---

## Group 20a — Registration Deduplication

Advisory check that surfaces likely-duplicate servers, agents, and skills when a user registers a new one. Reuses the embedding model from Group 20 — the query embedder and the persisted-corpus embedder must be the same model for cosine scores to be meaningful. Used by the `registry` service only. The check never blocks registration.

The registration UI pre-flights this, and so does the CLI: `registry_management.py check-duplicates` runs it standalone, while `register`, `agent-register`, and `skill-register` pre-flight it and report what they find before submitting (`--fail-on-duplicate` gates CI, `--skip-duplicate-check` opts out). `POST /register` itself never consults it — the feature stays advisory.

Two independent checks run per call on `POST /api/{servers|agents|skills}/check-duplicates`: an exact identity-URL lookup (`collision_with`) and a similarity advisory (`advisory_matches`). The advisory is gated on the cosine similarity between the two texts, measured after catalog boilerplate (`mcp`, `server`, `tool`, `skill`, `agent`, `api`, `service`) is stripped from the query. A query left with fewer than two distinct tokens is not embedded at all.

| Parameter | Docker (`.env`) | Terraform (`.tfvars`) | Helm (`values.yaml`) | Purpose |
|-----------|-----------------|-----------------------|----------------------|---------|
| UI hint enabled | `DEDUP_REGISTRATION_HINT_ENABLED` | `dedup_registration_hint_enabled` | `registry.app.dedup.registrationHintEnabled` | Whether the registration form pre-flights the check and renders the hint modal. Default `true`. The endpoints stay available either way, so CLI, CI, and federation callers are unaffected. |
| Score threshold | `DEDUP_SCORE_THRESHOLD` | `dedup_score_threshold` | `registry.app.dedup.scoreThreshold` | Minimum cosine similarity (0.0..1.0) for a candidate to surface. **Leave unset** and the registry uses the default calibrated for `EMBEDDINGS_MODEL_NAME`: `all-MiniLM-L6-v2` → `0.45`, `text-embedding-ada-002` → `0.85`, anything else → `0.6` plus a startup warning. Cosine scales are model-specific and not comparable — measured on one corpus, MiniLM puts unrelated pairs at 0.00-0.25 and duplicates at 0.50-0.83, while ada-002 puts unrelated pairs at 0.73-0.78 (gibberish scores 0.736) and duplicates at 0.83-0.92. A value here overrides the per-model default; the registry logs which source it used. |
| Max suggestions | `DEDUP_MAX_SUGGESTIONS` | `dedup_max_suggestions` | `registry.app.dedup.maxSuggestions` | Cap on advisory suggestions returned per request, across all entity types. Default `3`. |

---

## Group 21 — ANS (Agent Naming Service)

| Parameter | Docker (`.env`) | Terraform (`.tfvars`) | Helm (`values.yaml`) | Purpose |
|-----------|-----------------|-----------------------|----------------------|---------|
| Enable integration | `ANS_INTEGRATION_ENABLED` | `ans_integration_enabled` | `registry.ans.enabled` | — |
| API endpoint | `ANS_API_ENDPOINT` | `ans_api_endpoint` | `registry.ans.apiEndpoint` | Default GoDaddy. |
| API key **(secret)** | `ANS_API_KEY` | `ans_api_key` | `registry.ans.apiKey` / `apiKeyExistingSecret` | — |
| API secret **(secret)** | `ANS_API_SECRET` | `ans_api_secret` | `registry.ans.apiSecret` / `apiSecretExistingSecret` | — |
| Timeout | `ANS_API_TIMEOUT_SECONDS` | `ans_api_timeout_seconds` | `registry.ans.apiTimeoutSeconds` | — |
| Sync interval | `ANS_SYNC_INTERVAL_HOURS` | `ans_sync_interval_hours` | `registry.ans.syncIntervalHours` | Re-verify cadence. |
| Cache TTL | `ANS_VERIFICATION_CACHE_TTL_SECONDS` | `ans_verification_cache_ttl_seconds` | `registry.ans.verificationCacheTtlSeconds` | — |

---

## Group 22 — External Registry Tags

| Parameter | Docker (`.env`) | Terraform (`.tfvars`) | Helm (`values.yaml`) | Purpose |
|-----------|-----------------|-----------------------|----------------------|---------|
| External registry tag list | `EXTERNAL_REGISTRY_TAGS` | — | — | Comma-separated tags shown under "External Registries". |

---

## Group 23 — MCPGW Server (MCP Gateway server component)

| Parameter | Docker (`.env`) | Terraform (`.tfvars`) | Helm (`values.yaml`) | Purpose |
|-----------|-----------------|-----------------------|----------------------|---------|
| Enable OIDC | `OIDC_ENABLED` | — | — | Blocked pending issue #895. |
| OIDC client id | `OIDC_CLIENT_ID` | — | — | — |
| OIDC client secret **(secret)** | `OIDC_CLIENT_SECRET` | — | — | — |
| Keycloak internal URL | `KEYCLOAK_INTERNAL_URL` | — | — | Container-network URL. |
| M2M client id | `M2M_CLIENT_ID` | — | — | For registry API calls. |
| M2M client secret **(secret)** | `M2M_CLIENT_SECRET` | — | — | — |
| MCPGW base URL | `MCPGW_BASE_URL` | — | — | OAuth redirect URIs. |
| Bind host | `HOST` | — | — | `127.0.0.1` vs `0.0.0.0`. |
| Registry URL | — | — | `mcpgw.app.registryUrl` | Where MCPGW talks to registry. |
| HTTP allowed hosts | `MCPGW_HTTP_ALLOWED_HOSTS` | via `mcpgw_extra_env` | via `mcpgw.extraEnv` | Host allowlist for FastMCP's DNS-rebinding protection on the streamable-http transport. Default `mcpgw-server` matches the service name the registry front door uses on every surface (Docker Compose service, ECS Service Connect `dns_name`, Kubernetes Service), so the built-in `airegistry-tools` server stays healthy with no config. Comma-separated to add hosts; `*` disables host/origin protection entirely (discouraged). No first-class Terraform/Helm parameter — inject via the generic extra-env mechanism (Group 29) only if you front mcpgw under a non-standard name. Not a reserved name, so `extraEnv`/`mcpgw_extra_env` accept it. Added in 1.27.1 (PR #1497). |
| Egress HTTP pool tuning | `EGRESS_HTTP_POOL_MAX_CONNECTIONS`, `EGRESS_HTTP_POOL_MAX_KEEPALIVE`, `EGRESS_HTTP_POOL_KEEPALIVE_EXPIRY_SECONDS`, `EGRESS_HTTP_POOL_CONNECT_RETRIES` | `egress_http_pool_max_connections`, `egress_http_pool_max_keepalive`, `egress_http_pool_keepalive_expiry_seconds`, `egress_http_pool_connect_retries` | `mcpgw.app.httpPoolMaxConnections`, `mcpgw.app.httpPoolMaxKeepalive`, `mcpgw.app.httpPoolKeepaliveExpirySeconds`, `mcpgw.app.httpPoolConnectRetries` | mcpgw's outbound calls (the 7 Registry API calls + the Keycloak M2M `client_credentials` token POST) share one process-lifetime pooled `httpx.AsyncClient`. Same four variables, defaults and bounds as the registry/auth-server. Full descriptions in **Group 31** below, operations guide in [`docs/egress-http-client-pooling.md`](./egress-http-client-pooling.md). The Terraform variables are shared across the three services; mcpgw parses the env vars itself in `servers/mcpgw/http_pool.py` (its image contains no `registry` package), so set them identically on registry, auth-server and mcpgw. |

---

## Group 24 — Audit & Application Logging

| Parameter | Docker (`.env`) | Terraform (`.tfvars`) | Helm (`values.yaml`) | Purpose |
|-----------|-----------------|-----------------------|----------------------|---------|
| Audit log enabled | `AUDIT_LOG_ENABLED` | `audit_log_enabled` | — | — |
| Audit TTL (days) | `AUDIT_LOG_MONGODB_TTL_DAYS` | `audit_log_ttl_days` | `mongodb-configure.mongodb.auditTtlDays` | TTL index on `audit_events`, default 7. Set it in Helm values rather than on the collection: the init Job re-runs on every `helm upgrade`, so an out-of-band value is not durable. |
| Allow shortening audit TTL | `AUDIT_LOG_MONGODB_TTL_ALLOW_SHRINK` | — | `mongodb-configure.mongodb.auditTtlAllowShrink` | Default `false`. Reducing the TTL makes the database delete every audit record older than the new window, so the init script refuses and keeps the longer retention unless this is true. |
| MongoDB wait timeout (s) | `MONGODB_WAIT_TIMEOUT_SECONDS` | — | `mongodb-configure.job.mongodbWaitTimeoutSeconds` | Default 300. How long the init script waits for MongoDB to accept connections and for its replica set to become ready before failing. |
| Replica-set initiate grace (s) | `MONGODB_REPLICA_SET_INITIATE_GRACE_SECONDS` | — | — | Default 30. How long the init script waits for a managed control plane (the MongoDB Kubernetes operator) to configure the replica set before initializing it itself. |
| Init Job deadline (s) | — | — | `mongodb-configure.job.activeDeadlineSeconds` | Default 1800. Whole-attempt ceiling for the init Job, covering the MongoDB wait plus index builds. Raise it for a large audit collection, and keep it inside `helm upgrade --timeout`. |
| Init Job retention (s) | — | — | `mongodb-configure.job.ttlSecondsAfterFinished` | Default 3600. Helm does not delete hook resources on `helm uninstall`, so the finished Job cleans itself up. |
| Audit require durable sink | `AUDIT_LOG_REQUIRE_DURABLE` | `audit_log_require_durable` | `registry.app.auditLogRequireDurable` / `auth-server.app.auditLogRequireDurable` | Fail closed (default `true`): refuse to start if audit logging is enabled but no durable sink (MongoDB/DocumentDB) is available, instead of degrading to non-durable log lines. Set `false` only in local/dev (emits a loud warning). |
| Audit instance id | `AUDIT_INSTANCE_ID` | — | — | Per-replica attribution label embedded in internal-token `sub` and audit records. Auto-detected per replica from `HOSTNAME` (set per-container by Docker, per-pod by Kubernetes); set explicitly only to override, so no Terraform/Helm column. |
| App log max bytes | `APP_LOG_MAX_BYTES` | — | `registry.app.appLogMaxBytes` / `auth-server.app.appLogMaxBytes` | Rotating file size. |
| App log backup count | `APP_LOG_BACKUP_COUNT` | — | `*.app.appLogBackupCount` | — |
| Centralized log enabled | `APP_LOG_CENTRALIZED_ENABLED` | `app_log_centralized_enabled` | `*.app.appLogCentralizedEnabled` | Write to MongoDB. |
| Centralized TTL (days) | `APP_LOG_CENTRALIZED_TTL_DAYS` | `app_log_centralized_ttl_days` | `*.app.appLogCentralizedTtlDays` | — |
| Mongo buffer size | `APP_LOG_MONGODB_BUFFER_SIZE` | — | `*.app.appLogMongodbBufferSize` | Records before flush. |
| Flush interval (s) | `APP_LOG_MONGODB_FLUSH_INTERVAL_SECONDS` | — | `*.app.appLogMongodbFlushIntervalSeconds` | — |
| App log level | `APP_LOG_LEVEL` | `app_log_level` | `*.app.appLogLevel` | `DEBUG`, `INFO`, etc. |
| Excluded loggers | `APP_LOG_EXCLUDED_LOGGERS` | `app_log_excluded_loggers` | `*.app.appLogExcludedLoggers` | Comma-separated. |
| App log dir | `APP_LOG_DIR` | `app_log_dir` | `*.app.appLogDir` | Absolute path; empty uses backend default. |
| File format | `APP_LOG_FILE_FORMAT` | `app_log_file_format` | `*.app.appLogFileFormat` | `json` (default, JSONL) or `text`. |
| Console format | `APP_LOG_CONSOLE_FORMAT` | `app_log_console_format` | `*.app.appLogConsoleFormat` | `json` (default, same JSONL schema as file format, ideal for log-agent scraping) or `text` (human-readable). |

---

## Group 25 — OTLP / OpenTelemetry Export

| Parameter | Docker (`.env`) | Terraform (`.tfvars`) | Helm (`values.yaml`) | Purpose |
|-----------|-----------------|-----------------------|----------------------|---------|
| OTLP endpoint | `OTEL_OTLP_ENDPOINT` | `otel_otlp_endpoint` | `registry.app.otelOtlpEndpoint` | Empty disables. |
| OTLP headers **(secret)** | `OTEL_EXPORTER_OTLP_HEADERS` | `otel_exporter_otlp_headers` | `registry.app.otelExporterOtlpHeaders` | API-key-bearing. Use Secrets Manager on ECS. |
| Export interval (ms) | `OTEL_OTLP_EXPORT_INTERVAL_MS` | `otel_otlp_export_interval_ms` | `registry.app.otelOtlpExportIntervalMs` | Default 30000. |
| Metrics temporality | `OTEL_EXPORTER_OTLP_METRICS_TEMPORALITY_PREFERENCE` | `otel_exporter_otlp_metrics_temporality_preference` | `registry.app.otelExporterOtlpMetricsTemporalityPreference` | `cumulative` (default) or `delta` (Datadog). |
| Native OTel emission: legacy POST (Issue #1122) | `METRICS_LEGACY_HTTP_POST` | (set in container env block, no top-level tfvar) | `registry.app.metricsLegacyHttpPost`, `auth-server.metrics.legacyHttpPost`, `mcpgw.metrics.legacyHttpPost` | One-release transition flag. `true` keeps the legacy `metrics-service:8890` HTTP POST active alongside native OTel. Default false. Removed in 1.26.0. |
| Native OTel emission: export interval (Issue #1122) | `OTEL_METRIC_EXPORT_INTERVAL_MS` | (set in container env block) | `registry.app.otelMetricExportIntervalMs`, `auth-server.metrics.otelExportIntervalMs`, `mcpgw.metrics.otelExportIntervalMs` | OTel SDK metric export push interval, ms. Default 15000. |
| Native OTel emission: Prometheus exporter host (Issue #1122) | `OTEL_EXPORTER_PROMETHEUS_HOST` | (set in container env block) | `registry.app.otelExporterPrometheusHost`, `auth-server.metrics.exporterPrometheusHost`, `mcpgw.metrics.exporterPrometheusHost` | Bind address for the OTel Prometheus exporter listener. EKS default `0.0.0.0` (NetworkPolicy gates access); Compose default `127.0.0.1`. |
| Native OTel emission: Prometheus exporter port (Issue #1122) | `OTEL_EXPORTER_PROMETHEUS_PORT` | (set in container env block) | `registry.app.otelExporterPrometheusPort`, `auth-server.metrics.exporterPrometheusPort`, `mcpgw.metrics.exporterPrometheusPort` | Port for the OTel Prometheus exporter. Default 9464. |
| Native OTel emission: bounded-label distinct-value cap (Issue #1735) | `METRICS_MAX_LABEL_CARDINALITY` | (set in container env block) | (set via `extraEnv`) | Max distinct values one attacker-influenced or per-entity Prometheus label may take per process before further values collapse to the `_other` bucket. Guards against a label-cardinality DoS. Default `150`. Read independently by the registry/auth-server limiter (`registry/observability/label_bounding.py`) and by the metrics-service processor, which must agree — tests pin both. A missing, non-integer, or non-positive value falls back to the default (fail-bounded). |
| Native OTel emission: bounded-label length cap (Issue #1735) | `METRICS_MAX_LABEL_LENGTH` | (set in container env block) | (set via `extraEnv`) | Max characters of a bounded label value before truncation. Default `96`, raised from `64` in 1.25.0: a gateway-proxied entity's authz key reaches exactly 64 characters on its own (`rest-endpoint/rest-endpoint/<uuid>`), and a truncated key matches no `server_access` rule, which defeats the purpose of the `server` label. Same fail-bounded fallback and same two-copy sync requirement as the cap above. |
| OTLP push endpoint (standard OTel SDK var, Issue #1122) | `OTEL_EXPORTER_OTLP_ENDPOINT` | Set conditionally in `ecs-services.tf` to `http://localhost:4317` when `var.enable_observability=true` (per-task ADOT sidecar). Else empty. | Operators inject via `extraEnv` per chart, or set on the chart's configmap | Activates the OTLP push exporter when set. SDK default empty (Compose pull-only mode). |
| OTLP push protocol (standard OTel SDK var, Issue #1122) | `OTEL_EXPORTER_OTLP_PROTOCOL` | (set in container env block) | (set via `extraEnv`) | `grpc` (default) or `http/protobuf`. Must match the receiver. |
| Service name for trace attribution (standard OTel SDK var, Issue #1122) | `OTEL_SERVICE_NAME` | Hardcoded per service in `ecs-services.tf` (e.g., `mcp-gateway-registry`) | (set via `extraEnv` per pod) | Without this, traces are tagged `unknown_service` in your tracing backend. Set per service. |

---

## Group 25a — Frontend RUM (Real User Monitoring) (Issue #1471)

| Parameter | Docker (`.env`) | Terraform (`.tfvars`) | Helm (`values.yaml`) | Purpose |
|-----------|-----------------|-----------------------|----------------------|---------|
| RUM snippet **(secret)** | `RUM_SNIPPET_B64` | `registry_rum_snippet_b64` (plaintext, token-free) / `registry_rum_snippet_secret_arn` (Secrets Manager, token-bearing) | `registry.rumSnippetB64` (plaintext) or `extraEnv` + `secretKeyRef` (token-bearing) | Base64-encoded HTML snippet served as `/rum.js` and injected into the frontend `<head>` for browser Real User Monitoring (Splunk, Datadog, New Relic, Grafana Faro, etc.). Empty disables RUM (default no-op stub). Operator/deploy-time trust boundary: the value runs as JavaScript in every user's browser, so it must never be set from user input or a non-admin API. See [docs/frontend-rum.md](frontend-rum.md). |
| RUM allowed script/beacon hosts | `RUM_ALLOWED_HOSTS` | `registry_rum_allowed_hosts` | `registry.rumAllowedHosts` | Comma-separated allowlist of hosts the RUM snippet may reference (script `src` and beacon endpoints). Startup validation fails closed (writes the empty stub, logs an error) if the decoded snippet references a host not on this list. Empty disables the check. Guardrail against misconfiguration/tampering, not a control against a trusted operator. |

---

## Group 25b - Runtime UI Branding

| Parameter | Docker (`.env`) | Terraform (`.tfvars`) | Helm (`values.yaml`) | Purpose |
|-----------|-----------------|-----------------------|----------------------|---------|
| Branding folder (host) | `MCP_BRANDING_DIR` | | | Compose only. Host folder bind-mounted read-only at `/app/branding` in the registry container. Default `./branding`, which ships empty, so the stock look applies. The folder holds `manifest.json`, `theme.css`, logos, favicon and `.woff2` fonts, flat with no subdirectories. Served publicly at `/branding/<name>`. See [docs/ui-branding.md](ui-branding.md). |
| Branding folder (container) | `UI_BRANDING_DIR` | | `registry.branding.mountPath` (the chart sets this variable from it) | Path inside the registry container the branding files are served from. Default `/app/branding`. Compose mounts `MCP_BRANDING_DIR` there, so it never needs setting; the Helm chart sets it when `branding.enabled` is `true`. Chart-reserved, so `extraEnv` and `extra_env/registry.env` reject it. |
| Branding archive | `UI_BRANDING_ARCHIVE_B64` | `ui_branding_archive_b64` | `registry.extraEnv` | Base64 of a `.tar.gz` of the branding folder, extracted into `UI_BRANDING_DIR` at container start. Meant for surfaces with no folder mount (ECS). Build it with `tar -czf - -C ./branding . \| base64 \| tr -d '\n'`. Empty (default) does nothing. Startup fails with an actionable message on an invalid archive, or when the target folder already holds files (for example a mounted ConfigMap). Terraform validates it is base64 and at most 49152 characters (48 KiB), because ECS caps a whole task definition at 64 KiB. Not a secret. |
| Branding ConfigMap enabled | | | `registry.branding.enabled` | Helm only. Default `false`. When `true`, mounts `branding.existingConfigMap` read-only as a directory at `branding.mountPath` (never `subPath`, so ConfigMap edits reach the pod without a restart) and sets `UI_BRANDING_DIR`. |
| Branding ConfigMap name | | | `registry.branding.existingConfigMap` | Helm only. ConfigMap you create from the branding folder (`kubectl create configmap registry-branding --from-file=./branding/`); binary files land in `binaryData`. Required when `branding.enabled` is `true`, otherwise rendering fails. Keep it under the 1 MiB Kubernetes object limit. |
| Branding mount path | | | `registry.branding.mountPath` | Helm only. Default `/app/branding`. Directory the ConfigMap is mounted at; also the value of `UI_BRANDING_DIR`. Must not be empty when enabled. |

---

## Group 26 — Grafana / Observability Pipeline

| Parameter | Docker (`.env`) | Terraform (`.tfvars`) | Helm (`values.yaml`) | Purpose |
|-----------|-----------------|-----------------------|----------------------|---------|
| Grafana admin password **(secret)** | `GRAFANA_ADMIN_PASSWORD` | `grafana_admin_password` | — | Required if observability is on. |
| Enable AMP/ADOT/Grafana pipeline | — | `enable_observability` | — | ECS-specific. |
| Metrics service image | — | `metrics_service_image_uri` | — | ECR URI. |
| Grafana image | — | `grafana_image_uri` | — | ECR URI. |
| Metrics-service API-key pepper **(secret)** | `METRICS_KEY_PEPPER` | auto-generated into Secrets Manager | — (metrics-service not in the Helm stack) | Per-deployment HMAC pepper for stored metrics API-key hashes. **The metrics-service refuses to start if unset/empty/weak/`< 32` chars** (fail closed). `build_and_run.sh` auto-generates it into `.env`; Terraform generates it into Secrets Manager. Distinct per deployment. |
| Metrics-service admin API key **(secret)** | `METRICS_ADMIN_API_KEY` | auto-generated into Secrets Manager (distinct from the ingest key) | — (metrics-service not in the Helm stack) | Privilege-separated credential gating the metrics-service `/admin/*` endpoints (retention policy changes, cleanup, database stats). Must be `>= 32` chars, not a known placeholder, and **distinct from any ingest key**. **`/admin/*` returns 503 until it is set** (ingest + the in-process daily cleanup are unaffected); a startup log announces the posture. docker-compose upgraders must add it to `.env`; Terraform/CDK generate it automatically. Introduced by PR #1539. |

> **Note (metrics-service surface):** the standalone metrics-service is deployed only on the docker-compose and Terraform/CDK (ECS) surfaces — it is **not** part of the Helm/EKS stack (core services emit metrics natively via OpenTelemetry there). Its `METRICS_*` secrets therefore have no Helm column. Full metrics-service configuration lives in [`metrics-service/docs/deployment.md`](../metrics-service/docs/deployment.md) and [`metrics-service/docs/data-retention.md`](../metrics-service/docs/data-retention.md). Note also that the metrics-service Prometheus-exporter vars (`OTEL_PROMETHEUS_ENABLED` / `OTEL_PROMETHEUS_PORT`) are named differently from the main app's exporter vars (`OTEL_EXPORTER_PROMETHEUS_PORT` / `_HOST`, Group 25) — they are separate settings on separate services.

---

## Group 27 — Anonymous Usage Telemetry

| Parameter | Docker (`.env`) | Terraform (`.tfvars`) | Helm (`values.yaml`) | Purpose |
|-----------|-----------------|-----------------------|----------------------|---------|
| Disable all telemetry | `MCP_TELEMETRY_DISABLED` | `mcp_telemetry_disabled` | `registry.app.mcpTelemetryDisabled` | `1` / `true` opts out. |
| Disable heartbeat only | `MCP_TELEMETRY_OPT_OUT` | `mcp_telemetry_opt_out` | `registry.app.mcpTelemetryOptOut` | Startup ping still sent. |
| Heartbeat interval (min) | `MCP_TELEMETRY_HEARTBEAT_INTERVAL_MINUTES` | `mcp_telemetry_heartbeat_interval_minutes` | `registry.app.telemetryHeartbeatIntervalMinutes` | Default 1440. |
| Collector endpoint | `MCP_TELEMETRY_ENDPOINT` | — | — | Self-hosted override. |
| Debug mode | `TELEMETRY_DEBUG` | `telemetry_debug` | `registry.app.telemetryDebug` | Log payloads instead of send. |
| Disable IMDS probe (cloud detection) | `MCP_TELEMETRY_IMDS_PROBE_DISABLED` | `mcp_telemetry_imds_probe_disabled` | `registry.app.mcpTelemetryImdsProbeDisabled` | Issue #986. Env/DMI/ECS/k8s tiers still run. |
| Cloud provider override | `MCP_CLOUD_PROVIDER` | `mcp_cloud_provider` | `registry.app.mcpCloudProvider` | Issue #1120. Allowed: aws\|azure\|gcp\|on_premises\|other. Suppresses admin-UI banner; the banner answer is the alternative when unset (#1911). |

---

## Group 28 — AgentCore Token Refresher

OAuth per-client-id secrets. These are dynamic and named after the client_id.

| Parameter | Docker (`.env`) | Terraform (`.tfvars`) | Helm (`values.yaml`) | Purpose |
|-----------|-----------------|-----------------------|----------------------|---------|
| Per-client secret **(secret)** | `OAUTH_CLIENT_SECRET_<client_id>` | — | — | Overrides Cognito auto-retrieval. Vendor-level fallbacks (`AUTH0_CLIENT_SECRET`, `OKTA_CLIENT_SECRET`, `ENTRA_CLIENT_SECRET`, `KEYCLOAK_CLIENT_SECRET`) live in the provider groups above. |

---

## Group 29 — Container Registry Credentials (CI only)

Used only by the publish workflow; not by the running registry.

| Parameter | Docker (`.env`) | Terraform (`.tfvars`) | Helm (`values.yaml`) | Purpose |
|-----------|-----------------|-----------------------|----------------------|---------|
| Docker Hub username | `DOCKERHUB_USERNAME` | — | — | — |
| Docker Hub token **(secret)** | `DOCKERHUB_TOKEN` | — | — | — |
| Docker Hub org | `DOCKERHUB_ORG` | — | — | — |
| GitHub username | `GITHUB_USERNAME` | — | — | — |
| GitHub token **(secret)** | `GITHUB_TOKEN` | — | — | — |
| GitHub org | `GITHUB_ORG` | — | — | — |

---

## Group 29 — Extra Environment Variable Injection (Issue #1000)

User-supplied environment variables passed to the registry, auth-server, and mcpgw containers *in addition to* the chart-managed variables. Each surface enforces a reserved-name list so users cannot override chart-managed values; the canonical list lives in `charts/<subchart>/reserved-env-names.txt` and is the shared source of truth across all three surfaces.

| Parameter | Docker (`.env` / extra_env) | Terraform (`.tfvars`) | Helm (`values.yaml`) | Purpose |
|-----------|-----------------------------|-----------------------|----------------------|---------|
| Registry extra env | File: `extra_env/registry.env` at the repo root (override with `$MCP_EXTRA_ENV_DIR`); key=value per line, picked up via `env_file:` with `required: false` | `registry_extra_env = [{ name, value }, ...]` **(sensitive)** | `registry.extraEnv: [{ name, value }]` / `registry.extraEnvFrom: [...]` | Inject custom env vars into the registry container. |
| Auth-server extra env | File: `extra_env/auth-server.env` (same directory as above) | `auth_server_extra_env = [{ name, value }, ...]` **(sensitive)** | `auth-server.extraEnv: [...]` / `auth-server.extraEnvFrom: [...]` | Inject custom env vars into the auth-server container. |
| mcpgw extra env | File: `extra_env/mcpgw.env` (same directory as above) | `mcpgw_extra_env = [{ name, value }, ...]` **(sensitive)** | `mcpgw.extraEnv: [...]` / `mcpgw.extraEnvFrom: [...]` | Inject custom env vars into the mcpgw container. |

**Reserved names (shared across all three surfaces):**
- `charts/registry/reserved-env-names.txt`
- `charts/auth-server/reserved-env-names.txt`
- `charts/mcpgw/reserved-env-names.txt`

**Collision enforcement per surface:**
- **Docker / Docker Compose**: `build_and_run.sh` runs `validate_extra_env` preflight on every start; rejects reserved-name collisions with the exact file and line number.
- **Terraform / ECS**: `terraform plan` uses a `validation` block on each `*_extra_env` variable that reads the same `reserved-env-names.txt` via `file()` and rejects reserved names with `contains()`.
- **Helm**: `registry.validateExtraEnv` / `auth-server.validateExtraEnv` / `mcpgw.validateExtraEnv` helpers in `_helpers.tpl` fail `helm template`/`install` with a clear error if a reserved name is supplied via `extraEnv`.

**Secret handling:** For production secrets, prefer Kubernetes `extraEnvFrom` (Helm) or AWS Secrets Manager ARNs wired into the task definition's `secrets` block (Terraform; see `mongodb_connection_string_secret_arn` as a reference pattern) rather than passing plaintext values via `*_extra_env`. The `extra_env/*.env` files on the Docker surface are plaintext on disk and should not be used for production secrets.

---

## Group 31 — Egress Credential Vault (third-party OBO)

Per-user egress OAuth: MCP servers act on a user's behalf with the user's own
third-party token (e.g. GitHub), brokered by the gateway's OAuth AS facade and
stored in a per-user vault. The registry owns the full set (secret store + OAuth
engine); the auth-server needs only the feature flag, the internal vend URL, and
the nginx marker secret. Backend: `secrets-manager` is the natural ECS choice;
`openbao` is the EKS/Helm choice (Kubernetes auth, no static token). Helm reads
non-secret vars from a discrete `registry-egress-config`
/ `auth-server-egress-config` ConfigMap; the marker secret is auto-generated and
shared in the stack `shared-secret`.

| Parameter | Docker (`.env`) | Terraform (`.tfvars`) | Helm (`values.yaml`) | Purpose                                                           |
|-----------|-----------------|-----------------------|----------------------|-------------------------------------------------------------------|
| Enable vault | `EGRESS_AUTH_ENABLED` | `egress_auth_enabled` | `registry.egressAuth.enabled` / `auth-server.egressAuth.enabled` | Switch for the per-user egress credential vault.                  |
| Secret store backend | `SECRET_STORE_BACKEND` | `egress_secret_store_backend` | `registry.egressAuth.secretStoreBackend` | `secrets-manager` \| `openbao`.                                   |
| OAuth callback base URL | `EGRESS_OAUTH_CALLBACK_BASE_URL` | `egress_oauth_callback_base_url` | `registry.egressAuth.oauthCallbackBaseUrl` | Public base for `{base}/oauth2/egress/callback`.                  |
| Consent prompt form | `EGRESS_CONSENT_USE_ELICITATION` | `egress_consent_use_elicitation` | not exposed (Docker Compose only) | `false` (default): the connect URL arrives as an `isError` tool result. `true`: for an MCP 2026-07-28 client that declares URL elicitation, an `input_required` result; for a 2026-07-28 client that does not, the `isError` result; for a 2025-11-25 client, a `-32042` URL elicitation whose message also carries the connect URL. See [egress-credential-vault.md](./egress-credential-vault.md). |
| Token refresh skew (s) | `EGRESS_TOKEN_REFRESH_SKEW_SECONDS` | `egress_token_refresh_skew_seconds` | `registry.egressAuth.tokenRefreshSkewSeconds` | Refresh a vaulted token this many seconds before expiry.          |
| Refresh worker interval (s) | `EGRESS_REFRESH_WORKER_INTERVAL_SECONDS` | — | `registry.egressAuth.refreshWorkerIntervalSeconds` | Background refresh sweep interval.                                |
| OAuth state TTL (s) | `EGRESS_STATE_TTL_SECONDS` | `egress_state_ttl_seconds` | `registry.egressAuth.stateTtlSeconds` | TTL for the AEAD-encrypted OAuth `state` blob.                    |
| PAT max lifetime (days) | `EGRESS_PAT_MAX_TTL_DAYS` | `egress_pat_max_ttl_days` | `registry.egressAuth.patMaxTtlDays` | Longest lifetime (1-365 days, default 30) a user may choose for a personal access token (`pat` mode). |
| HTTP pool max connections | `EGRESS_HTTP_POOL_MAX_CONNECTIONS` | `egress_http_pool_max_connections` | `registry.egressAuth.httpPoolMaxConnections` + `auth-server.egressAuth.httpPoolMaxConnections` + `mcpgw.app.httpPoolMaxConnections` | Max total connections per egress httpx client pool (shared by url_guard; mcpgw parses the same var itself in `servers/mcpgw/http_pool.py`). |
| HTTP pool max keepalive | `EGRESS_HTTP_POOL_MAX_KEEPALIVE` | `egress_http_pool_max_keepalive` | `registry.egressAuth.httpPoolMaxKeepalive` + `auth-server.egressAuth.httpPoolMaxKeepalive` + `mcpgw.app.httpPoolMaxKeepalive` | Max idle keepalive connections kept warm per egress httpx client pool. Clamped to max connections at startup. |
| HTTP pool keepalive expiry (s) | `EGRESS_HTTP_POOL_KEEPALIVE_EXPIRY_SECONDS` | `egress_http_pool_keepalive_expiry_seconds` | `registry.egressAuth.httpPoolKeepaliveExpirySeconds` + `auth-server.egressAuth.httpPoolKeepaliveExpirySeconds` + `mcpgw.app.httpPoolKeepaliveExpirySeconds` | Seconds an idle keepalive egress connection survives; keep below the shortest upstream/LB idle timeout. `0` disables keep-alive reuse (the runtime rollback lever for all three processes). |
| HTTP pool connect retries | `EGRESS_HTTP_POOL_CONNECT_RETRIES` | `egress_http_pool_connect_retries` | `registry.egressAuth.httpPoolConnectRetries` + `auth-server.egressAuth.httpPoolConnectRetries` + `mcpgw.app.httpPoolConnectRetries` | Connection-establishment retries for egress httpx clients on failure. |
| obo audience allowlist | `EGRESS_OBO_ALLOWED_AUDIENCES` | `egress_obo_allowed_audiences` | `registry.egressAuth.oboAllowedAudiences` | Whitespace-separated allowlist of `obo_exchange` `target_audience` values. When set, authoritative; when empty a shape rule applies (api:// App ID URI / bare client-id only, never an https host URL or GUID; with `AUTH_PROVIDER=oidc` an https resource URL with no query or fragment is also accepted) so shared first-party APIs (Graph/ARM/Key Vault) are rejected. |
| obo cache enabled | `EGRESS_OBO_CACHE_ENABLED` | `egress_obo_cache_enabled` | `registry.egressAuth.oboCacheEnabled` + `auth-server.egressAuth.oboCacheEnabled` | Opt-in (default `false`): cache exchanged OBO tokens in the per-user SecretStore so repeated calls by the same principal to the same audience reuse a still-valid token instead of re-exchanging. Default off preserves the stateless per-request exchange. Read by both the registry and the auth-server. |
| obo cache max TTL (s) | `EGRESS_OBO_CACHE_MAX_TTL_SECONDS` | `egress_obo_cache_max_ttl_seconds` | `registry.egressAuth.oboCacheMaxTtlSeconds` + `auth-server.egressAuth.oboCacheMaxTtlSeconds` | Hard cap (default `300`) on the OBO cache reuse window, applied below the token's real expiry. Bounds revocation / conditional-access re-evaluation latency on cache hits. Read by both the registry and the auth-server. |
| obo cache expiry skew (s) | `EGRESS_OBO_CACHE_EXPIRY_SKEW_SECONDS` | `egress_obo_cache_expiry_skew_seconds` | `registry.egressAuth.oboCacheExpirySkewSeconds` + `auth-server.egressAuth.oboCacheExpirySkewSeconds` | Never reuse a cached OBO token within this many seconds (default `30`) of its expiry. Must be `< EGRESS_OBO_CACHE_MAX_TTL_SECONDS`. Read by both the registry and the auth-server. |
| Trusted IdP hosts | `EGRESS_OAUTH_TRUSTED_IDP_HOSTS` | `egress_oauth_trusted_idp_hosts` | `registry.egressAuth.oauthTrustedIdpHosts` + `auth-server.egressAuth.oauthTrustedIdpHosts` | Comma-separated exact hostnames of operator-controlled OAuth/OIDC identity providers whose **token endpoints** may resolve to private addresses (e.g. `keycloak.internal.example.com`). Needed when the IdP backing per-user egress consent is self-hosted on an internal network, which the credentialed-OAuth SSRF profile blocks by default — consent otherwise fails with `token endpoint blocked by security policy`. Deliberately does **not** inherit `SSRF_ALLOWED_HOSTS` / `SSRF_ALLOWED_CIDRS`, since a token POST carries client secrets, refresh tokens or user assertions and must not be relaxed by a proxy-target bypass. Hosts only: no CIDRs, no wildcards. HTTPS is still required, answers are still resolved, classified and pinned, and cloud/workload credential, metadata and link-local addresses are never permitted. Empty (default) = only public token endpoints allowed. Consumed by **both** processes — the registry (3LO per-user egress consent) and the auth-server (OBO same-IdP token exchange) — so set it on both subcharts / services in a stack or Compose deploy. |
| Registry internal vend URL | `EGRESS_REGISTRY_INTERNAL_URL` | `egress_registry_internal_url` | `auth-server.egressAuth.registryInternalUrl` | Auth-server → registry's dedicated internal vend listener (default `http://registry:8091`); a ClusterIP-only port / unpublished Compose port, never routed by the public Ingress. |
| Egress internal listener port | — | — (hardcoded `8091` in the ECS Service Connect entry + SG rule) | `registry.egressAuth.internalPort` | Port of the registry's dedicated internal vend listener. Helm exposes it as a ClusterIP-only Service port; Compose leaves it unpublished; ECS advertises it via Service Connect (`registry:8091`). Topology value, not an app env var. |
| Egress internal NetworkPolicy | — | — (the `auth_internal` security-group rule: auth-server → registry:8091) | `registry.egressAuth.internalNetworkPolicy.{enabled,fromNamespaceSelector,fromPodSelector}` | K8s NetworkPolicy gating the internal vend port to the auth-server pod. The ECS analogue is the security-group rule; Compose relies on the port being unpublished. Topology value, not an app env var. |
| Credential encryption key **(secret)** | `EGRESS_CREDENTIAL_ENCRYPTION_KEY` | `egress_credential_encryption_key` | `registry.egressAuth.credentialEncryptionKey` + `auth-server.egressAuth.credentialEncryptionKey` | Application-layer AES-256-GCM root key (>= 32 chars). When set, `StoredToken`s are encrypted per-principal (HKDF-derived key) before reaching either backend; empty = plaintext at rest. Backend-independent; legacy plaintext entries re-encrypt on first read. Keep it **outside** the secret-store trust boundary it protects. Rotation is a destructive cutover today (single active key). The auth-server also receives it when `EGRESS_OBO_CACHE_ENABLED` is true, so cached OBO tokens are encrypted the same way: Terraform injects the same secret into the auth task, and on Helm set `auth-server.egressAuth.credentialEncryptionKey` to the registry's value. |
| Require encrypted (strict) | `EGRESS_CREDENTIAL_ENCRYPTION_REQUIRE_ENCRYPTED` | not wired (registry env) | not wired (registry `extraEnv`) | Terminal strict mode: once set (with the key), reads reject any lingering plaintext entry. Enable after migration. Compose passes it to the auth-server too, for the OBO token cache. |
| nginx marker secret **(secret)** | `AUTH_SERVER_NGINX_MARKER_SECRET` | `egress_nginx_marker_secret` | auto-generated in stack `shared-secret`; `*.egressAuth.markerSecret` (standalone) | Marker shared by registry + auth-server; required at startup (both refuse to start without it), at least 32 bytes after trimming surrounding whitespace, and made only of printable ASCII characters other than `$` (no spaces), because the registry renders it into the nginx config and nginx sends it as a header. The charts and Terraform reject any other value at render and plan time. The auth-server mints the registry API, mcp-proxy and generic-proxy tokens only when it matches. Rotate it on both services together: while the values differ, every registry API and UI request returns 401 and proxied MCP calls fail. |
| Secrets Manager KMS key **(secret)** | `SECRETS_MANAGER_KMS_KEY_ID` | `egress_secrets_manager_kms_key_id` | `registry.egressAuth.secretsManager.kmsKeyId` | Optional CMK for the vault secrets (secrets-manager backend).     |
| Secrets Manager path prefix | `SECRETS_MANAGER_PATH_PREFIX` | `egress_secrets_manager_path_prefix` | `registry.egressAuth.secretsManager.pathPrefix` | Secret name prefix; also scopes the ECS task IAM grant.           |
| OpenBao address | `OPENBAO_ADDR` | — | `registry.egressAuth.openbao.addr` | OpenBao server URL (openbao backend).                             |
| OpenBao namespace | `OPENBAO_NAMESPACE` | — | `registry.egressAuth.openbao.namespace` | Enterprise namespaces only.                                       |
| OpenBao KV mount | `OPENBAO_KV_MOUNT` | — | `registry.egressAuth.openbao.kvMount` | KV v2 mount point (default `secret`).                             |
| OpenBao auth method | `OPENBAO_AUTH_METHOD` | — | `registry.egressAuth.openbao.authMethod` | `token` \| `kubernetes` \| `approle`. EKS uses `kubernetes` (no static token). |
| OpenBao token **(secret)** | `OPENBAO_TOKEN` | — | via secret | Static OpenBao/Vault token, root access to all vaulted egress credentials. **Required when `SECRET_STORE_BACKEND=openbao` with `OPENBAO_AUTH_METHOD=token`** — docker-compose references it as `${OPENBAO_TOKEN:?}`, so the stack refuses to start if unset. Not needed with `authMethod=kubernetes` (EKS), which uses the ServiceAccount instead. |
| Auth-server OpenBao token **(secret)** | `AUTH_SERVER_OPENBAO_TOKEN` | not applicable | not applicable | Docker Compose only. Passed to the auth-server as `OPENBAO_TOKEN`, and needed only when `EGRESS_OBO_CACHE_ENABLED=true` with token auth. Empty (default) gives the auth-server no vault credential. Compose has no namespace scoping, so the token set here (normally the dev root token, the same value as `OPENBAO_TOKEN`) can read every stored egress credential, not only cached OBO tokens. Helm uses the scoped `auth-server-obo-cache` Kubernetes-auth role and ECS uses a scoped IAM policy instead. |
| OpenBao role | `OPENBAO_ROLE` | — | `registry.egressAuth.openbao.role` | Kubernetes-auth role bound to the registry ServiceAccount.        |
| OpenBao auth mount | `OPENBAO_AUTH_MOUNT` | — | `registry.egressAuth.openbao.authMount` | Mount path of the `kubernetes`/`approle` auth method; empty = its default path (`auth/kubernetes`, `auth/approle`). |
| OpenBao AppRole role id | `OPENBAO_ROLE_ID` | — | — | AppRole role id; required together with `OPENBAO_SECRET_ID` when `OPENBAO_AUTH_METHOD=approle`. Compose only (Helm uses `kubernetes`, ECS uses `secrets-manager`). |
| OpenBao AppRole secret id **(secret)** | `OPENBAO_SECRET_ID` | — | — | AppRole secret id; required together with `OPENBAO_ROLE_ID` when `OPENBAO_AUTH_METHOD=approle`. Compose only. |

**Backend by surface:** ECS wires only the `secrets-manager` knobs (`OPENBAO_*`
omitted); EKS/Helm defaults to `openbao` with `authMethod: kubernetes` and a
self-bootstrapping standalone OpenBao (init/unseal/bootstrap Job + unseal
sidecar, entirely Kubernetes-driven — no KMS, no Secrets Manager).

---

## Group 30 — Infrastructure-Only (Terraform and Helm) Parameters

These have no `.env` equivalent because they describe the infrastructure, not the running registry.

### Terraform / ECS infrastructure

| Terraform variable | Purpose |
|--------------------|---------|
| `ingress_cidr_blocks` | CIDRs allowed to reach the main ALB. |
| `auth_server_url` | Internal URL the registry/nginx use to reach the auth-server. Defaults to `http://auth-server:8888`; set to a Cloud Map / Service Connect FQDN for FQDN-only deployments. (Docker: `AUTH_SERVER_URL`; Helm: derived from the cluster service FQDN.) |
| `use_regional_domains` | Regional subdomain pattern. |
| `base_domain` | Root domain for regional pattern. |
| `keycloak_domain` | Custom Keycloak hostname. |
| `root_domain` | Custom root hostname. |
| `enable_cloudfront` | Create CloudFront distributions. |
| `enable_route53_dns` | Create Route53 + ACM. |
| `cloudfront_prefix_list_name` | Restrict ALB to CloudFront origin IPs. |
| `registry_image_uri` | ECR image for registry. |
| `auth_server_image_uri` | ECR image for auth-server. |
| `currenttime_image_uri`, `mcpgw_image_uri`, `realserverfaketools_image_uri` | ECR images for built-in MCP servers. |
| `flight_booking_agent_image_uri`, `travel_assistant_agent_image_uri` | ECR images for A2A demo agents. |
| `aws_region` | Deploy region. |
| `name` | Deployment name prefix. |
| `vpc_cidr` | VPC CIDR. |
| `use_existing_vpc` | Deploy into an existing VPC/subnets instead of creating a new VPC. Defaults to `false`. |
| `existing_vpc_id` | Existing VPC ID to use when `use_existing_vpc` is true. |
| `existing_public_subnet_ids` | Existing public subnet IDs for internet-facing ALBs (existing-VPC mode). |
| `existing_private_subnet_ids` | Existing private subnet IDs for ECS tasks, databases, Lambda, and EFS (existing-VPC mode). |
| `existing_private_route_table_ids` | Existing private route table IDs for VPC gateway endpoints, required when `use_existing_vpc` and `create_vpc_endpoints` are both true. |
| `existing_nat_public_ips` | Optional public egress IPs that private tasks use to reach the Keycloak public ALB (existing-VPC mode). |
| `create_vpc_endpoints` | Create STS and S3 VPC endpoints. Set false when the existing VPC already provides endpoint/egress routing. Defaults to `true`. |
| `enable_monitoring` | CloudWatch dashboards. |
| `alarm_email` | SNS destination. |
| `currenttime_replicas`, `mcpgw_replicas`, `realserverfaketools_replicas`, `flight_booking_agent_replicas`, `travel_assistant_agent_replicas` | ECS service desired counts. |

### Helm / chart-only

| Helm value | Purpose |
|------------|---------|
| `global.image.registry`, `tag`, `pullPolicy` | Image defaults shared across subcharts. |
| `global.chartVersion` | Chart version stamp (CI sets this). |
| `global.sharedSecretName`, `existingSharedSecret` | Naming of the stack-level shared secret. |
| `global.oauthProviderSecretName`, `existingOauthProviderSecret` | Naming of the OAuth-provider-secret. |
| `global.existingMongoCredentialsSecret` | External Mongo URI secret. |
| `global.generateSecrets` | Default `true`: the chart generates any secret value you leave empty on first install and reads it back with `lookup` on upgrade, so it stays the same. Set `false` under ArgoCD or any other `helm template` tool, which has no cluster access and would generate a new value on every sync. With `false`, an empty value fails rendering with the name of the value to set: `global.secretKey`, `global.authProvider.keycloak.clientSecret` and `.m2mClientSecret`, `keycloak.auth.adminPassword`, `keycloak.postgresql.auth.password` and `.postgresPassword`, `mongodb.password`, `global.federation.staticToken` and `.encryptionKey` (federation only), and `registry.egressAuth.markerSecret`. The `existing*Secret` values can supply them instead. |
| `global.ingress.className`, `tls`, `routingMode`, `paths.*`, `inboundCidrs` | ALB ingress shape. |
| `global.ingress.sslPolicy` | The stack defaults to `ELBSecurityPolicy-TLS13-1-3-2021-06`, so its ALB HTTPS listener requires TLS 1.3. Set `ELBSecurityPolicy-TLS13-1-2-2021-06` to also allow TLS 1.2 clients, or set `""` to use the AWS Load Balancer Controller's default policy. |
| `keycloak.create` | Deploy Keycloak in-chart vs external. |
| `keycloak.httpRelativePath` | Keycloak base path. |
| `keycloak.postgres.username`, `.database` | Dedicated PostgreSQL role and database, each defaulting to `keycloak`. Use the name rules in the Keycloak section above; pin both names before initialization and retain them on upgrades. |
| `keycloakIngress.enabled` | Create a Keycloak ingress. |
| `<subchart>.service.type`, `.service.port` | K8s service shape. |
| `<subchart>.resources.{requests,limits}` | Pod resource sizing. |
| `<subchart>.nodeSelector` | Pod scheduling. |
| `<subchart>.app.replicas` | Deployment replica count. |
| `<subchart>.ingress.*` | Per-subchart ingress overrides. |
| `mongodb-kubernetes.operator.*` | MongoDB Community operator knobs. |
| `mongodb-configure.*`, `keycloak-configure.*` | One-shot job configuration for the init jobs. |

---

## Group 31 — A2A Reverse-Proxy Mode

| Parameter | Docker (`.env`) | Terraform (`.tfvars`) | Helm (`values.yaml`) | Purpose |
|-----------|-----------------|-----------------------|----------------------|---------|
| Enable reverse-proxy | `A2A_REVERSE_PROXY_ENABLED` | `a2a_reverse_proxy_enabled` | `registry.app.a2aReverseProxyEnabled` | Opt-in. When `true`, each enabled agent gets nginx blocks that proxy its A2A traffic (agent card + JSON-RPC) through the gateway for centralized auth and per-agent access control. Default `false` = registry-only discovery, no proxy blocks. Also gated by `with-gateway` deployment mode; force-disabled in `registry-only`. See [A2A reverse-proxy mode](design/a2a-protocol-integration.md#reverse-proxy-mode-proxying-a2a-traffic). |
| SSRF allowed hosts | `SSRF_ALLOWED_HOSTS` | `ssrf_allowed_hosts` | `global.ssrfAllowedHosts` (stack chart; wins) or `app.ssrfAllowedHosts` (registry and auth-server standalone subcharts) | Comma-separated exact hostnames or literal IPs that the gateway is permitted to proxy/health-check even though they resolve to private/internal addresses. Needed when MCP-server or agent backends live on internal networks (Docker service names, ECS Service Connect names, in-cluster ClusterIPs), which the SSRF guard blocks by default. Read by the registry (registration and health check) and by the auth-server (the MCP proxy hop that carries every MCP tool call, direct and virtual, and the generic proxy). Both apply the same SSRF profile, so set the same value on both: a host listed only on the registry passes its health check and is then refused at the hop with `Upstream MCP server blocked by egress policy`. Docker Compose and Terraform pass one value to both services; the stack chart refuses to render if `registry.app.ssrfAllowedHosts` or `auth-server.app.ssrfAllowedHosts` differs from `global.ssrfAllowedHosts`. Credential-bearing paths (OAuth token endpoints, egress-credential-injected upstreams) ignore it. Least-privilege: prefer naming hosts here over widening CIDRs. Cloud metadata and workload-credential endpoints are never permitted. Empty = only public addresses allowed. |
| SSRF allowed CIDRs | `SSRF_ALLOWED_CIDRS` | `ssrf_allowed_cidrs` | `global.ssrfAllowedCidrs` (stack chart; wins) or `app.ssrfAllowedCidrs` (each standalone subchart) | Comma-separated CIDR ranges to allow whole internal subnets (e.g. `172.18.0.0/16` for a Docker network, or the cluster service CIDR on EKS). Use only when you cannot enumerate hosts. A listed range also admits the reserved IPv4 addresses it contains (never reserved IPv6 or `255.255.255.255`), such as `240.240.0.0/16` for Istio auto-allocated ServiceEntry addresses; `SSRF_ALLOWED_HOSTS` and the private-target flag never admit a reserved address. The auth-server reads it for the MCP proxy hop and the generic proxy, where a listed range admits private addresses as well as reserved IPv4 ones, the same targets the registry accepts at registration; its credential-bearing paths (OAuth token endpoints, egress-credential-injected upstreams) ignore it. mcpgw reads it for its own egress to the registry and Keycloak (mcpgw uses it only to admit reserved addresses, since it already allows private ones). Docker Compose, Terraform and the Helm stack chart (`global.ssrfAllowedCidrs`) each pass one value to all three services. `global.ssrfAllowedCidrs` wins over a subchart's `app.ssrfAllowedCidrs`, which remains for installing a subchart on its own. List the narrowest ranges you can: a broad entry such as `0.0.0.0/0` admits every private, loopback and CGNAT address (including each process's own `127.0.0.1` listeners) and all of `240.0.0.0/4` except broadcast. Cloud metadata/credential, link-local, unspecified and multicast addresses are never permitted. Empty = no internal subnets allowed. |
| Forward-proxy egress enabled | `EGRESS_FORWARD_PROXY_ENABLED` | `egress_forward_proxy_enabled` | `registry.app.egressForwardProxyEnabled` + `auth-server.app.egressForwardProxyEnabled` | Opt-in, default `false`. When `true`, the SSRF-guarded egress clients route a target through the forward proxy named in `HTTPS_PROXY` / `HTTP_PROXY`, but only when every address it resolves to is on the public internet. Needed where the registry has no direct internet egress and all outbound traffic must traverse a corporate proxy, which otherwise leaves every external MCP server permanently unhealthy and un-routable. An internal target stays direct and IP-pinned with no further configuration. Resolution and classification still run before any `CONNECT`, and cloud/workload credential, metadata, link-local, reserved and multicast addresses stay hard-denied, but a proxied request is dialed by hostname rather than a pinned IP, so DNS-rebinding protection is relaxed for public destinations. Credential-bearing egress (egress OAuth, federation, injected egress credential) accepts only `https` through a proxy. Requires the pod to resolve public DNS. Consumed by **both** processes, so set it on both: the registry runs the health probe and tool discovery, the auth-server runs the egress-credential-injected tool call and the OBO token exchange. See [Forward-proxy egress](forward-proxy-egress.md). |
| Forward-proxy CA bundle | `EGRESS_FORWARD_PROXY_CA_BUNDLE` | `egress_forward_proxy_ca_bundle` | `registry.caBundle` + `auth-server.caBundle` (the chart derives the path from `caBundle.mountPath` and `caBundle.key` rather than taking it literally) | Path **inside the container** to a PEM CA bundle the guarded egress clients trust in addition to the default roots. Needed when the forward proxy terminates TLS and re-signs it with an internal CA, which makes every proxied upstream certificate fail against public roots. Also verifies the connection to the proxy when the proxy endpoint is `https`. Empty (default) keeps the default trust store and changes nothing. A missing, unreadable or non-PEM path raises at startup rather than falling back, because a silent fallback surfaces as a certificate error on every proxied request. Deliberately not `SSL_CERT_FILE`, which **replaces** the trust store instead of adding to it. The file must be mounted into the container: bind-mount on Compose, a ConfigMap or Secret via the `caBundle` block on Helm, baked into the image or mounted from EFS on ECS. |
| AWS IMDS credential fallback | `AWS_EC2_METADATA_DISABLED` | managed by the module (`"true"`) | managed by the chart (`"true"`, unless `app.disableEc2ImdsFallback` is explicitly `false`) | Closes boto3's IMDS credential fallback. Helm and Terraform default to `"true"` because ECS task roles and EKS IRSA supply credentials there, so IMDS is only a fallback. Docker Compose defaults to `"false"`, because an EC2-hosted Compose deployment often uses the instance role as its real credential source for Amazon Bedrock and AgentCore, and `"true"` would break it with a `NoCredentialsError` at first use. botocore treats only the literal `"true"` as disabled, so `"false"` is exactly equivalent to unset. Interacts with the forward proxy: with `HTTP_PROXY` set the SDK sends its IMDS request to the proxy unless `NO_PROXY` excludes the metadata addresses, and this setting removes the request entirely rather than rerouting it. Note it covers `169.254.169.254` only; the ECS and EKS container-credential endpoints are not gated by it, which is why the `NO_PROXY` exclusions are mandatory regardless. |
| Forward proxy endpoint / exclusions | `HTTP_PROXY`, `HTTPS_PROXY`, `NO_PROXY` | `registry_extra_env`, `auth_server_extra_env` | `registry.extraEnv`, `auth-server.extraEnv` | Ecosystem-standard variables, not chart-managed, read straight from the environment when the flag above is on (both cases, upper case wins, as in curl). They ride each surface's existing arbitrary-environment pass-through, so no new plumbing exists for them, and they are deliberately **absent** from `charts/*/reserved-env-names.txt`: reserving them would make the charts reject the configuration this feature needs. `NO_PROXY` is an override for public addresses reachable directly, not the routing mechanism; a CIDR entry does not match, since neither curl nor httpx expands one. Not secrets as such, though a proxy URL may embed basic-auth credentials, which is why the proxy URL is redacted in logs and never shown on the System Config page. |
| Trusted egress OAuth IdP hosts | — | — | — | *(configured under Group 31 — Egress Credential Vault, not here.)* Neither SSRF setting above applies to the credential-bearing OAuth **token endpoints** used by per-user egress consent — those carry client secrets, refresh tokens or user assertions and must not inherit a proxy-target bypass. A self-hosted IdP on a private address is allowed separately, via `EGRESS_OAUTH_TRUSTED_IDP_HOSTS`. |
| CIMD publisher enabled | `CIMD_PUBLISHER_ENABLED` | `cimd_publisher_enabled` | `registry.app.cimdPublisherEnabled` | Serve the registry's CIMD at GET /oauth/client-metadata.json (describes the registry as an OAuth client for external CIMD-aware IdPs). Default off; 404 when off. |
| CIMD cache TTL | `CIMD_CACHE_TTL` | `cimd_cache_ttl` | `registry.app.cimdCacheTtl` | Public Cache-Control max-age (seconds) for the CIMD document. |
| CIMD client name | `CIMD_CLIENT_NAME` | `cimd_client_name` | `registry.app.cimdClientName` | Human-readable client_name in the CIMD document. |
| CIMD redirect URIs | `CIMD_REDIRECT_URIS` | `cimd_redirect_uris` | `registry.app.cimdRedirectUris` | CSV of allowed callback redirect URIs; default {EGRESS_OAUTH_CALLBACK_BASE_URL or REGISTRY_URL}/oauth2/egress/callback. |
| CIMD scope | `CIMD_SCOPE` | `cimd_scope` | `registry.app.cimdScope` | Space-separated OAuth scopes the client requests; default the advertised OIDC scopes. |
| CIMD logo URI | `CIMD_LOGO_URI` | `cimd_logo_uri` | `registry.app.cimdLogoUri` | Optional logo URI in the CIMD document; omitted when empty. |
| CIMD contacts | `CIMD_CONTACTS` | `cimd_contacts` | `registry.app.cimdContacts` | CSV of operator contact emails; optional; omitted when empty. |

---

## Group 32 — Rate Limiting

Application-level, identity/group/target-aware request limiting enforced at the auth-server `/validate` hop. This is complementary to (not a replacement for) the coarse per-IP nginx edge limiting. Off by default; limit **definitions** are managed at runtime via the admin API (`/api/rate-limits`) or `registry_management.py rate-limit-set`, not via these parameters. Applies to both the `registry` and `auth-server` services (both must agree). See [rate limiting design](design/rate-limiting.md).

| Parameter | Docker (`.env`) | Terraform (`.tfvars`) | Helm (`values.yaml`) | Purpose |
|-----------|-----------------|-----------------------|----------------------|---------|
| Enable rate limiting | `RATE_LIMITING_ENABLED` | `rate_limiting_enabled` | `registry.app.rateLimiting.enabled` / `auth-server.app.rateLimiting.enabled` | Master switch. Default `false` = no checks (no behavior change). |
| Counter backend | `RATE_LIMIT_BACKEND` | `rate_limit_backend` | `*.app.rateLimiting.backend` | Counter store. Only `documentdb` is implemented in v1 (no new infrastructure); the backend interface allows a future Redis. |
| Fail open on error | `RATE_LIMIT_FAIL_OPEN` | `rate_limit_fail_open` | `*.app.rateLimiting.failOpen` | Default `true`: on a counter-store error, allow rather than deny (availability guardrail). A per-limit `fail_closed` definition overrides to deny. |
| Quarantine fail closed | `RATE_LIMIT_QUARANTINE_FAIL_CLOSED` | `rate_limit_quarantine_fail_closed` | `*.app.rateLimiting.quarantineFailClosed` | Default `false`: on a backend error reading quarantine (kill-switch) membership, allow (fail open). Set `true` to deny instead (stricter block at the cost of denying data-plane traffic during a memberships-store outage). The `caller_target` axis and the quarantine groups themselves are runtime-managed via the admin API (no env var). |
| Definitions cache TTL | `RATE_LIMIT_DEFINITIONS_CACHE_TTL_SECONDS` | `rate_limit_definitions_cache_ttl_seconds` | `*.app.rateLimiting.definitionsCacheTtlSeconds` | In-process cache TTL (seconds) for definition reads; steady-state per-call cost is zero DB reads for definitions. Default `30`. |
| Backend op timeout | `RATE_LIMIT_BACKEND_TIMEOUT_MS` | `rate_limit_backend_timeout_ms` | `*.app.rateLimiting.backendTimeoutMs` | Hard per-op timeout (ms) for each counter operation; a slow store fails fast into the fail-open/closed policy, never hanging `/validate`. Default `250`. |
| User floor (per min) | `RATE_LIMIT_USER_FLOOR_PER_MIN` | `rate_limit_user_floor_per_min` | `registry.app.rateLimiting.userFloorPerMin` | Lockout safeguard read by the **registry** at group-definition config time: on windows `<= 60s` a group's `user_max_requests` must be `>=` this floor, else the PUT is rejected. Config-only (no API). Default `20`. |
| Agent floor (per min) | `RATE_LIMIT_AGENT_FLOOR_PER_MIN` | `rate_limit_agent_floor_per_min` | `registry.app.rateLimiting.agentFloorPerMin` | Same as above for a group's `agent_max_requests`. Config-only (no API). Default `10`. |

---

## Group 33 — Gateway Generic Proxy

Extends gateway reverse-proxying to non-MCP entities (skills, agents, custom entities) through a uniform auth-server hop. **Ships dark:** every flag defaults off/safe, so with `GATEWAY_GENERIC_PROXY_ENABLED=false` no generic-proxy nginx block is rendered, no generic token is minted, and zero extra per-tick DB queries are issued. Consumed by the `registry` (render + SSRF validation) and the `auth-server` (the `/proxy` hop). See [gateway generic proxy design](design/gateway-generic-proxy.md). The Terraform and Helm columns are blank pending the enabling slice that wires the runtime surfaces (this feature is dark today; a `.env` override is sufficient for Docker/local enablement and testing).

| Parameter | Docker (`.env`) | Terraform (`.tfvars`) | Helm (`values.yaml`) | Purpose |
|-----------|-----------------|-----------------------|----------------------|---------|
| Generic proxy enabled | `GATEWAY_GENERIC_PROXY_ENABLED` | — (not yet wired) | — (not yet wired) | Master switch for generic-proxy blocks. Default `false` (ships dark). |
| Canonical namespace enabled | `GATEWAY_CANONICAL_NAMESPACE_ENABLED` | — (not yet wired) | — (not yet wired) | Emit canonical `/entity_type/path` blocks alongside the legacy flat aliases. Placeholder for a later slice. Default `false`. |
| Allow private targets | `GATEWAY_PROXY_ALLOW_PRIVATE_TARGETS` | `gateway_proxy_allow_private_targets` | `global.gatewayProxyAllowPrivateTargets` | SSRF egress policy. `false` rejects loopback/private/reserved targets. Link-local/metadata/unspecified are denied regardless. Default `false`. Read by the registry and the auth-server; see the entry above. |
| Require Bearer for writes | `GATEWAY_GENERIC_REQUIRE_BEARER_FOR_WRITES` | — (not yet wired) | — (not yet wired) | CSRF defense: refuse a state-changing verb under ambient cookie auth (403 before any token mint). Default `true`. |
| Client max body size | `GATEWAY_GENERIC_CLIENT_MAX_BODY_SIZE` | — (not yet wired) | — (not yet wired) | nginx `client_max_body_size` for generic blocks (inbound request body). nginx size token. Default `1m`. |
| Upstream response max body | `GENERIC_PROXY_MAX_BODY_BYTES` | — (not yet wired) | — (not yet wired) | Bytes of upstream response the hop buffers before returning. Default `10485760` (10 MiB). |
| Max concurrency | `GATEWAY_GENERIC_MAX_CONCURRENCY` | — (not yet wired) | — (not yet wired) | Semaphore cap on in-flight generic-hop requests (OOM guard). Default `32`. |
| TLS verify | `GATEWAY_GENERIC_TLS_VERIFY` | — (not yet wired) | — (not yet wired) | Generic hop TLS verification: `true` / CA-bundle path / `false` (emits a startup WARNING). Default `true`. |
| Egress self-check enabled | `GATEWAY_EGRESS_SELFCHECK_ENABLED` | — (not yet wired) | — (not yet wired) | Probe metadata IPs at startup; if reachable, disable the feature for the process (not readiness). Default `true`. |

---

## Group 34 — Service Mesh (Helm / EKS only)

Optional Istio service mesh support for the Helm stack chart. Helm only: there is no Docker or Terraform surface, because the mesh is a Kubernetes construct. Off by default, so a non-mesh install is unchanged. The chart labels its pods for injection and renders mesh policy, but does not install the Istio control plane, and the namespace must be labeled `istio-injection=enabled`. See [service mesh deployment](service-mesh-deployment.md).

| Parameter | Docker (`.env`) | Terraform (`.tfvars`) | Helm (`values.yaml`) | Purpose                                                                                                                                                                                                  |
|-----------|-----------------|-----------------------|----------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Mesh enabled | — (n/a) | — (n/a) | `global.serviceMesh.enabled` | Main switch. `false` (default) renders no mesh objects and annotates no workloads.                                                                                                                         |
| Mesh type | — (n/a) | — (n/a) | `global.serviceMesh.type` | Mesh implementation. Only `istio` is implemented; any other value renders nothing (safe no-op). Default `istio`.                                                                                         |
| mTLS mode | — (n/a) | — (n/a) | `global.serviceMesh.mtls.mode` | Namespace `PeerAuthentication` mode: `STRICT` (default, rejects plaintext apart from the exceptions below) or `PERMISSIVE` (accepts mTLS and plaintext; for the first rollout or a rollback). |
| STRICT exception: registry entry point | — (n/a) | — (n/a) | `global.serviceMesh.mtls.strictExceptions.registryEntrypoint` | With STRICT, keep the registry's 8080 and 8443 PERMISSIVE for the load balancer. Default `true`; turn off once an ingress gateway fronts the registry.                                                   |
| STRICT exception: MongoDB operator webhook | — (n/a) | — (n/a) | `global.serviceMesh.mtls.strictExceptions.mongodbOperatorWebhook` | With STRICT, keep the MongoDB operator's webhook port PERMISSIVE for the Kubernetes API server. Default `true`.                                                                                          |
| MongoDB operator webhook port | — (n/a) | — (n/a) | `global.serviceMesh.mtls.strictExceptions.mongodbOperatorWebhookPort` | The operator's `MDB_WEBHOOK_PORT`. Default `1993`.                                                                                                                                                       |
| Hold app until proxy starts | — (n/a) | — (n/a) | `global.serviceMesh.istio.holdApplicationUntilProxyStarts` | Sets `proxy.istio.io/config` holdApplicationUntilProxyStarts on app pods. Avoids the startup race on classic sidecars; inert with native sidecars (K8s 1.29+). Default `true`.                           |
| Preserve client IP | — (n/a) | — (n/a) | `global.serviceMesh.istio.preserveClientIp` | Run the registry pods' sidecar in TPROXY mode so nginx and the audit log's `client_ip` see the real caller instead of `127.0.0.6`; required for `registry.app.trustedRealIpCidrs` under the mesh. Opt-in because it runs the registry's `istio-proxy` as root with `NET_ADMIN`, which the `baseline` and `restricted` Pod Security profiles reject. With it off, the end user is the entry left of `127.0.0.6` in `request.forwarded_for`. Default `false`. |
| Ingress gateway | — (n/a) | — (n/a) | `global.serviceMesh.ingressGateway.enabled` | Render an Istio ingress gateway in front of the registry from plain resources (no Gateway API CRDs). Traffic does not use it until `routeIngress`. Default `false`. |
| Route ingress through the gateway | — (n/a) | — (n/a) | `global.serviceMesh.ingressGateway.routeIngress` | Point the ALB Ingress at the gateway over HTTPS; admit only the load balancer's CIDRs to the gateway and only the gateway and mcpgw to the registry's HTTP port; close registry 8443; drop the registry STRICT exception. nginx does not trust the gateway's forwarded headers, so `client_ip` is `127.0.0.6` and all clients share one rate-limit bucket. Requires `enabled`, `authorizationPolicies.enabled: true`, `mtls.mode: STRICT` and `registry.app.trustedRealIpCidrs`; the render fails otherwise. Default `false`. |
| Ingress gateway name | — (n/a) | — (n/a) | `global.serviceMesh.ingressGateway.name` | Name of the gateway's Deployment, Service and ServiceAccount. Default `mcp-ingress-gateway`. |
| Ingress gateway replicas | — (n/a) | — (n/a) | `global.serviceMesh.ingressGateway.replicas` | Default `2`. |
| Ingress gateway resources | — (n/a) | — (n/a) | `global.serviceMesh.ingressGateway.resources` | Container resources for the gateway Envoy. Default `{}`. |
| Ingress gateway TLS Secret | — (n/a) | — (n/a) | `global.serviceMesh.ingressGateway.tls.existingSecret` | Kubernetes TLS Secret the gateway serves. Empty generates a self-signed certificate once and reuses it; required when `global.generateSecrets` is false. |
| Ingress gateway security groups | — (n/a) | — (n/a) | `global.serviceMesh.ingressGateway.securityGroupIds` | Security groups for the gateway pods, rendered as a `SecurityGroupPolicy`; use one admitting 8443 only from the load balancer's security group. Requires the VPC CNI with `ENABLE_POD_ENI=true`. Default `[]`. |
| AuthorizationPolicies enabled | — (n/a) | — (n/a) | `global.serviceMesh.authorizationPolicies.enabled` | Render the ALLOW `AuthorizationPolicy` set (one per destination workload). A selected workload denies any request that matches no rule, including plaintext from pods without a sidecar. Default `true`. |
| Trust domain | — (n/a) | — (n/a) | `global.serviceMesh.authorizationPolicies.trustDomain` | Istio trust domain used to build source principals (`<trustDomain>/ns/<ns>/sa/<sa>`). Default `cluster.local`.                                                                                           |

---

## Checklist for new parameters

When you add a new configuration parameter:

- [ ] Add to [`.env.example`](../.env.example) with description and default.
- [ ] Wire through `docker-compose.yml` (and `.podman.yml`, `.prebuilt.yml`, `.dhi.yml`) service env blocks.
- [ ] Add Terraform variable in [`terraform/aws-ecs/variables.tf`](../terraform/aws-ecs/variables.tf), pass through [`main.tf`](../terraform/aws-ecs/main.tf) and the module, map to ECS task env in [`modules/mcp-gateway/ecs-services.tf`](../terraform/aws-ecs/modules/mcp-gateway/ecs-services.tf), and document in [`terraform.tfvars.example`](../terraform/aws-ecs/terraform.tfvars.example).
- [ ] Add Helm values default in [`charts/<subchart>/values.yaml`](../charts) AND the stack [`charts/mcp-gateway-registry-stack/values.yaml`](../charts/mcp-gateway-registry-stack/values.yaml); wire into the subchart's `templates/deployment.yaml` and (if sensitive) `templates/secret.yaml`.
- [ ] Register the field in [`registry/api/config_routes.py`](../registry/api/config_routes.py) `CONFIG_GROUPS` so it appears on **Settings → System Config** and in `GET /api/config/full`. Mark sensitive values with `is_sensitive=True`.
- [ ] Add a new row to the appropriate group in **this file**. If it belongs in a brand-new group, add a new group section. Confirmed by reviewer before merge.

If one of the three surfaces legitimately does not apply, leave the cell blank and explain in the PR description — do not silently omit.
