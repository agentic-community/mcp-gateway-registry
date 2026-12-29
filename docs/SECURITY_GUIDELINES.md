# Security Guidelines

Security invariants and lessons for this codebase, distilled from remediating
security-review findings. **Read this before touching authentication,
authorization, outbound requests, credential handling, config generation, or
logging.** CLAUDE.md carries a compact always-loaded checklist; this doc is the
detailed, categorized reference behind it.

## How to use / extend this doc

- These are enforceable rules, not suggestions. Code review should reject changes
  that violate them.
- **When you find or fix a NEW category of security issue, add a lesson here**
  (one entry per pattern, not per individual finding): the mistake, why it
  happened, and the rule that prevents recurrence. Keep the always-loaded
  checklist in CLAUDE.md in sync when a new category is added.
- Prefer a single shared, hardened utility per concern (URL validation, secret
  validation, privileged-scope checks) over per-call-site reimplementations —
  the drift between copies is where the gaps live.

## Fail-closed principle

On any error, missing config, or ambiguous state, DENY. Never fall back to an
allow, a permissive default, or a "temporary" bypass. A check that can be
silently skipped (optional param, truthiness on a value that can be empty,
sanitizer that isn't called) is equivalent to no check.

## Secrets & signing keys

- **Validate a shared signing secret for MISSING *and* WEAK, at every entrypoint
  that signs.** Presence checks are insufficient (a long shipped placeholder
  passes a length check). Reject unset/empty/whitespace-only; reject `< 32` chars
  on the *stripped* value; reject a denylist of known-weak literals (e.g. the
  `.env.example` default, `development-secret-key`, `changeme`). Run the
  weak-value check BEFORE the length check so a known placeholder produces the
  right error. Normalize (strip) and reuse the same value everywhere so all
  services derive an identical key (avoids cross-replica signature mismatches).
  Wire the validator into EVERY signing entrypoint — grep for all of them.
- **Every credential that grants privilege must go through the ONE canonical
  signing-secret validator at its startup entrypoint — the legacy/backward-compat
  path is where this check gets skipped.** When a newer keyed scheme enforces a
  minimum length/weak-value bar but an older single-value credential is read raw
  (`os.environ.get("TOKEN", "")`) and then promoted to a privileged (often admin,
  unrestricted-scope) entry, that legacy credential is asymmetrically weaker than
  both the keyed entries and the app signing secret. Run it through the SAME
  `validate_signing_secret` helper (missing AND weak: unset/empty/whitespace,
  `< 32` stripped chars, known-weak literals, weak-check before length) at the
  point it is read/built, and fail closed. Presence may be optional (unset simply
  means the legacy entry is not created — that is the safe outcome), but a value
  that IS present must be strong; never silently accept a weak privilege-granting
  credential just because it predates the current key scheme. This applies to ALL
  sibling credential paths, not only the reported one — a federation/static bypass
  token, each per-key entry in a keyed scheme, and any other value that bypasses
  IdP validation must each run through the SAME validator. A `min_length`-only
  Pydantic constraint or a `logging.warning(...)` on a short value is NOT fail
  closed: a weak privilege-granting token that is merely warned about is still
  armed. Reject it — raise where a raise is safe, or (for an optional feature that
  degrades gracefully) disable the feature so the weak token is never armed —
  never merely warn.
- **Match placeholder markers as substrings ANYWHERE, not just as a prefix.** An
  operator rarely leaves the `.env.example` value verbatim — they prepend a
  prefix or edit the middle (`internal-CHANGE-ME-...`, `prod-generate-with-openssl-...`).
  A `startswith`-only check lets those through. Also test `marker in normalized`
  for a small set of narrow markers (`change-me`, `replace-me`,
  `generate-with-openssl`, …). Keep the markers hyphen/underscore-bearing or
  otherwise outside `[0-9a-f]`/base64 so a genuine `openssl rand -hex 32` secret
  can never collide with one (no false-positive on real high-entropy keys).
- **Never ship a vendor/default credential fallback in code.**
  `os.environ.get("PASS", "<default>")` is a silent foot-gun. Use one chokepoint
  that raises when unset, and denylist the known-weak value so an env var
  explicitly set to it is also rejected (fail closed even if compose passes
  `${PASS:-weak}`). A dev container's own provisioned password is deployment
  config; the application code must never supply it as a default.
- **Example credentials in help text/docs must be unmistakably fake** (`YOUR_*`,
  `EXAMPLE_*`). Do not alter functional lookup keys that merely resemble IDs.
- **An IdP setup hook must not rotate OAuth client secrets during an ordinary
  upgrade.** Pods read Kubernetes Secrets only at startup; rotating a Keycloak
  web-client secret after the auth-server rollout leaves live pods holding a
  stale credential, so browser code exchange fails with HTTP 401 while direct
  password-grant tests using the newly written Secret still pass. Read the
  existing IdP credential and synchronize the Kubernetes Secret without
  rotation; treat intentional rotation as a separate coordinated rollout.
  Never print bootstrap passwords in Job logs or pass them on kubectl argv —
  deliver Secret data through stdin instead.
- **Never log secrets, tokens, PII, or full credential/claim payloads.** Redact
  before logging; log identifiers/counts, not values. Watch: request-header
  dumps, `updates`/body dicts that contain tokens, decoded id_token claims. This
  includes setup/debug scripts in `VERBOSE`/`DEBUG` modes — never echo a password
  or bearer token (not even a prefix); those logs land in CI/CloudWatch/shell
  history. More sinks that recur: (a) a **JSON-RPC / request body dump** — a
  `tools/call` carries user-supplied tool arguments that may be credentials/PII;
  log the size + method/id, never the body. (b) **OAuth token-endpoint error
  bodies** (`response.text` / the full error JSON, logged OR raised) — they echo
  the `client_id` and partial credential context in `error_description`; log only
  the standard `error` code + status. One exception is recorded: Keycloak's
  token-exchange `invalid_request` covers both an expired subject token and
  configuration faults, and only its `error_description` tells them apart.
  `auth_server/egress_obo.py` logs that one field for that one code, through
  `_sanitize_idp_text` (non-printable characters replaced, 200-character cap),
  and never returns it to the caller. (c) **IdP group-name lists**: group names
  are organizational PII (org units, teams, cost centers); log the count, not the
  names. A "masked" token prefix is still a leak — a base64 JWT header/signature
  fragment is reconstructable; log `<token len=N>`, not `token[:10]`. (d) **A
  registrant/backend URL** (`proxy_pass_url`, an MCP/SSE endpoint, an agent
  `base_url`, an inbound `request.url`) can carry credentials in userinfo
  (`user:pass@host`) or a secret in the query (`?access_token=...`); route every
  such URL through `registry/common/log_redaction.py` `redact_url` (keeps
  `scheme://host[:port]/path`, drops userinfo/query/fragment, fails closed) at
  EVERY log site, not just the reported one. (e) **The caller's own authorization
  policy** (`user_scopes`, `scope_config`, `accessible_services`, `ui_permissions`)
  is sensitive and must never sit at INFO — especially on a hot per-request path
  (the `/validate` subrequest, list-servers): keep the verbose policy trace at
  DEBUG and emit exactly ONE INFO allow/deny audit line carrying only
  server/method/tool identifiers, at every return including the fail-closed
  exception branch. Watch for developer traces mislabeled by LEVEL, not just by
  content — a `logger.info(f"DEBUG: ...")` or `[TRACE]` line is still emitted at
  INFO in production; the `# TODO: replace with debug` marker means it was never
  meant to ship at that level. After fixing the reported site, grep the whole
  package for the same variable/pattern — these leaks travel in packs across
  health-check, connection, and registration code paths. (f) **User-supplied free
  text** (a search query, a description, a prompt) is not loggable by default at
  any level, DEBUG included. A search query holds whatever a person typed: a
  customer name, an email address, an account number, an unannounced project. A
  keyword denylist does not redact it, because the sensitive part is the value the
  user typed and no denylist word appears in `invoices for jane.doe@acme.com`. Nor
  does a partial mask (short queries are reconstructable) or a digest (a query
  carries little entropy, so an unsalted hash falls to a wordlist). Log the token
  count and the stage flag instead. Derived forms leak the same text: tokenized
  query lists and a `token_regex` built by joining those tokens ARE the query minus
  stopwords, so redacting `query` while logging either of them redacts nothing.
  When an operator genuinely needs the text to explain a result, put it behind a
  dangerous-toggle flag defaulting to off (`SEARCH_LOG_QUERY_TEXT`), on ONE guarded
  line per service rather than a conditional inside each existing log call, and
  warn at startup while it is enabled so it is not left on. Grep every service that
  handles the same input: one process silencing the query while a second still logs
  it leaves the text in the logs while an operator believes the flag stopped it.
  (g) **A parser's error about registrant content** quotes that content. A PyYAML `MarkedYAMLError` prints a snippet of
  the source around the failure, its `problem` text can name an anchor or an offending character, and a `Mark`'s `str()`
  includes the snippet too. A SKILL.md or an uploaded spec can be private, so `logger.debug(f"...: {e}")` on such an
  error writes it to the logs. Log the exception class and the mark's line and column (
  `registry/services/skill_frontmatter.py` `_error_location`), and give your own rejection exceptions fixed reasons that
  name no input.
- **Never reflect an exception/stack trace into a response the caller sees**
  (CWE-209, CodeQL `py/stack-trace-exposure`). `HTTPException(detail=str(e))`,
  `return {"error": str(e)}` from a route, and `HTMLResponse(f"...{exc}...")` all
  ship internal detail (issuer/audience/IdP config, decryption/`SECRET_KEY` hints,
  resolved internal hostnames, DB/stack context) to any client — worst on PUBLIC
  endpoints (`.well-known/*`). Log the specifics server-side (`logger.exception`)
  and return a **generic** message/marker. Classify on the raw message if you must
  (status-code mapping), but do not echo it. A user-supplied value already in the
  request (e.g. the URL they asked you to fetch) is fine to reflect; the wrapped
  exception is not.
- **A hardcoded/shipped hashing or HMAC key is equivalent to an unsalted hash.**
  If a stored-credential hash (e.g. an API-key `key_hash`) is HMAC'd with a
  compile-time constant, anyone with the DB or a hash can brute-force it offline,
  and it's identical across deployments. Read the pepper from a REQUIRED
  per-deployment secret, validated fail-closed (missing/weak/short/placeholder).
  A deployment-wide pepper keeps hashes deterministic for a `UNIQUE`-column lookup
  while defeating cross-deployment/offline attack. Changing it invalidates old
  hashes — document key re-issue.
- **Write-only credentials need a separate token-free response schema.** A
  bidirectional secret stored on a config object (e.g. a `federation_token`) must
  never serialize on a GET/list response. Use a dedicated response model (or
  `SecretStr`) that omits it and exposes only `has_<secret>: bool` — not `exclude`
  bolted onto the shared read/write model, which is easy to regress.
- **A short TTL limits but does not eliminate replay of internal tokens.** Mint
  every internal service token with a unique `jti` and enforce single-use via an
  atomic insert into a shared, replica-visible store (unique index + TTL index),
  fail closed on missing-jti / replay / store-error. BEFORE making a token
  single-use, confirm it isn't legitimately verified more than once per flow —
  e.g. a forwarded proxy token checked at two hops; that class must NOT be
  single-use (bind a nonce to the known hops or use mTLS instead).

## SSRF & outbound requests from user/registry-controlled input

- **One hardened URL guard, used by every outbound fetch.** Block RFC-1918,
  loopback, link-local, reserved, multicast, unspecified, and exact documented
  cloud/workload credential endpoints (including AWS IMDS/task/Pod Identity and
  Alibaba ECS `100.100.100.200` — never allowlistable); unwrap scoped,
  IPv4-mapped, NAT64, 6to4, and Teredo forms before classification; require
  http/https. Fail closed. Do not create per-call-site `_is_safe_url` variants.
- **Relax reserved space only for IPv4, and only from an operator range.** Istio
  auto-allocates ServiceEntry addresses from `240.240.0.0/16`, which Python
  classifies as reserved, so an operator `SSRF_ALLOWED_CIDRS` entry may admit a
  reserved IPv4 address inside it (#2018). Exclude limited broadcast
  `255.255.255.255`. Never relax reserved IPv6: IPv4-compatible `::a.b.c.d`, SIIT
  `::ffff:0:a.b.c.d` and RFC 8215 local-use NAT64 `64:ff9b:1::/48` carry an IPv4
  address the guard does not unwrap, so a broad `::/0` entry would reach IMDS
  (`64:ff9b:1::a9fe:a9fe`). Pass only the operator's CIDRs to this check, never
  the exact `/32` added for a trusted hostname, and never let `allow_private`
  stand in for it. Every process that runs the guard (registry, auth-server,
  mcpgw) must receive the same `SSRF_ALLOWED_CIDRS` value. Feed a value like this
  from one source per surface: in Helm, a `global.*` key the subcharts read first
  (`.Values.global.X | default .Values.app.X`), as `secretKey` does, so a
  per-subchart key cannot drift from it.
- **Compare reserved env names case-insensitively.** pydantic-settings reads the
  environment with `case_sensitive=False`, so a Helm `extraEnv` entry named
  `ssrf_allowed_cidrs` overrides the chart-managed `SSRF_ALLOWED_CIDRS` in the
  registry while mcpgw (`os.getenv`) ignores it. Each chart's `validateExtraEnv`
  compares names through `<chart>.envNameKey` (trimmed, upper-cased) for the
  reserved check. Keys inside an `extraEnvFrom` source or `app.existingSecret`
  cannot be checked at render time: a lowercase `ssrf_allowed_cidrs` there sits
  beside the chart's `SSRF_ALLOWED_CIDRS`, and which one pydantic keeps depends on
  the order the kubelet writes the container's environment, which the operator
  does not control. Never put a lowercase copy of a chart-managed name
  in those sources. The duplicate check stays exact, because `HTTPS_PROXY` and
  `https_proxy` are two variables and proxy setups set both. Feed a
  security-relevant chart value through `env:`, not a chart ConfigMap read via
  `envFrom`: a user `extraEnvFrom` source renders later and wins over `envFrom`,
  but never over `env:`.
- **Don't rely on the language runtime's `is_private` to cover reserved ranges —
  block them explicitly and pin the range in a test.** Ranges like CGNAT / shared
  address space (`100.64.0.0/10`, RFC 6598) are only classified private on newer
  runtimes; depending on interpreter semantics means a downgrade or a stdlib
  change silently re-opens an SSRF pivot. Add the range to the guard's explicit
  block list (treated like the other private ranges — operator-CIDR-allowlistable,
  never for metadata) and add a unit test asserting both a sample IP is blocked
  AND the exact network is pinned, so a semantics change fails loudly instead of
  quietly. Apply to every guard implementation, including any legacy one still in
  use.
- **Validate at registration (structural) AND pin the resolved IP at fetch
  time.** A pre-fetch check followed by a separate client call re-resolves DNS =
  TOCTOU / DNS-rebinding. Pin the validated public IP into the transport
  (preserve Host header + TLS SNI) and re-validate on every redirect hop.
- **A delegated Microsoft Graph token needs a Graph-specific egress profile.**
  The bearer fetch must require HTTPS and use the pinned guarded transport,
  not a peer-federation policy whose name hides a different trust boundary.
  When an operator sets `ENTRA_GRAPH_BASE_URL` to a private reverse proxy,
  allow only that exact hostname to resolve private; never inherit server
  proxy CIDRs or OAuth IdP allowlists. Check every DNS answer, refuse cloud
  metadata and link-local addresses, and keep Graph page links on the same
  HTTPS origin and path. Obtain the token for the login cloud's Graph resource,
  not the private proxy hostname.
- **Re-validate the destination through the SSRF guard at the moment a stored
  credential is attached.** Registration-time validation is not enough when the
  destination is mutable — a `proxy_pass_url`/endpoint changed after registration
  (or a registration-time bypass) could point a stored credential at a
  private/metadata address. Every site that decrypts a stored credential and
  hands it to an outbound request (including an external scanner or SDK client
  that opens its own connection, which the pinned guarded transport cannot
  protect) must re-run `validate_url` with the proxy profile first and fail
  closed: no valid destination, no credential. Grep every `decrypt_credential` /
  credential-attach site, not just the reported one; a single guarded helper
  they all call is ideal. Make the header/credential builder SELF-GUARD on the
  destination it is handed rather than trusting each caller to have validated
  first — a builder that decrypts a secret only because the caller "should have"
  checked leaks that secret the first time a caller forgets. Pass the destination
  into the builder and have it withhold the decrypted secret (return only
  non-secret headers) when the destination is missing or fails validation.
- **A public backend URL can still be an unsafe self-proxy.** An agent's
  gateway-facing `url` identifies its nginx route, while `proxy_pass_url` is the
  backend. A remote A2A card may echo that advertised route; Pull Card must treat
  only a raw-path-equivalent echo on the advertised listener as no backend change,
  not save it to `proxy_pass_url`. Reject aliases, child routes, and query variants
  on the same gateway (including its alternate HTTP/HTTPS listener) before
  preview or apply. Compare canonical URL host/default-port identities with
  `normalize_url_identity`, and compare route paths after
  `normalize_request_path` has decoded escapes, collapsed repeated slashes, and
  resolved dot segments. Classify on a segment boundary; do not conflate an
  unrelated host or nonstandard port with the gateway. Public-IP SSRF checks
  alone cannot detect this loop. Preserve genuinely different backends.
- **Never build or attach credentials for a target that fails validation.**
  Validate the URL before decrypting/attaching stored credentials, so a
  malicious registered URL cannot exfiltrate them.
- **Every fetch path uses the guarded client** — grep for raw `httpx`/SDK clients
  and third-party SDKs that own their own client. Internal targets are opt-in via
  an explicit allowlist (`SSRF_ALLOWED_HOSTS`/`SSRF_ALLOWED_CIDRS`), default deny.
- **A transport-level egress relaxation must be opt-in, default off, and must
  keep resolution and classification.** Reachability sometimes requires giving up
  one SSRF control, as forward-proxy support does: a `CONNECT` tunnel takes its
  TLS `server_hostname` from the request URL and ignores the SNI override that
  pinning sets, so a pinned request through a tunnel verifies the certificate
  against an IP and fails. Four rules make such a trade safe. Gate it behind an
  explicit flag that defaults off, so exporting an unrelated environment variable
  (`HTTP_PROXY`) can never change the posture. Keep resolving and classifying
  every DNS answer before the connection, so the metadata/credential, link-local,
  reserved and multicast hard-denies still run and one blocked answer denies the
  request. Derive the scope of the relaxation from the classification rather than
  from an operator-maintained exclusion list, so a forgotten entry cannot silently
  drop the control for an internal target. Refuse cleartext on any path that
  carries a secret, because a plain forward request hands the full URL and the
  `Authorization` header to the intermediary. Record what was given up in the
  module docstring, the setting description, and the feature's docs page.
  (`EGRESS_FORWARD_PROXY_ENABLED`, `registry/utils/url_guard.py`, issue #1832.)
- **Setting `HTTP_PROXY` re-points every proxy-aware SDK in the process, not just
  your own client.** The AWS SDK honors it independently, so once it is set
  botocore's instance-metadata credential provider sends IAM credential requests
  to the proxy. Verified on a test deployment: the proxy established connections
  to `169.254.169.254`, the SDK read the role name from
  `/latest/meta-data/iam/security-credentials/`, and used the resulting
  credentials. A proxy operator must never see a credential request, and a proxy
  that can itself reach a metadata endpoint answers from its own network position
  rather than the caller's. Two controls, and ship both: set
  `AWS_EC2_METADATA_DISABLED=true` wherever the deployment does not need an
  instance role (Helm and Terraform already do; Compose does not, because an
  EC2-hosted Compose deployment may use the instance role for Amazon Bedrock),
  and put every metadata address in the recommended `NO_PROXY`
  (`169.254.169.254`, `169.254.170.2`, `169.254.170.23`). A `NO_PROXY` listing
  only hostnames does not cover them, which is how this was missed. When adding a
  proxy feature, enumerate the OTHER libraries in the process that read the same
  variables before documenting a recommended value.
- **Implement a proxy inside the guarded transport, never on the client.** Passing
  `proxy=` to `httpx.AsyncClient` makes `_get_proxy_map` return `{"all://": proxy}`
  and mount a plain transport that `_transport_for_url` prefers over the custom
  one. Every request then skips the guard: no validation, no classification, no
  metadata deny, no per-redirect re-check, while the factory is still called
  `guarded_async_client`. The one-line fix is the dangerous one.
- **A CA bundle setting must ADD to the trust store, not replace it.** httpx reads
  `SSL_CERT_FILE`, so pointing it at a corporate CA looks like it works, but
  `ssl.create_default_context(cafile=...)` replaces the certifi store rather than
  extending it, breaking TLS to every other target. Take an explicit path, seed the
  context from `certifi.where()` (httpx does not read the OS trust store), then
  `load_verify_locations` the operator's bundle on top. Fail closed at startup on a
  missing or malformed file: a silent fallback surfaces later as a certificate
  error on every request and reads like a bug in the feature.
- **A feature merged in parallel with a hardening PR is the classic gap.** When a
  hardening PR routes "every outbound URL" through the guard, its diff only covers
  files that existed on its branch. A feature developed concurrently (its own new
  handlers/clients) is invisible to that PR and ships an unguarded sink. After a
  hardening wave, re-audit any feature that landed alongside it: grep the
  feature's own files for raw clients/URL fields, don't trust "the SSRF PR handled
  it." (This is exactly how the egress OAuth `custom_token_url` — carrying the
  client_secret and user refresh_token — reached a bare `httpx` POST after the
  SSRF PR shipped.)
- **An OAuth token endpoint IS an outbound sink carrying secrets.** A per-provider
  `token_url` (especially a registrant-supplied "custom" one) receives the client
  secret and, on refresh, the user's refresh_token — treat it exactly like a
  proxy_pass/agent URL: validate at registration (`require_https=True`) and pin at
  fetch time. The authorize URL is a browser redirect — bound it too, but the
  token URL is where credential exfiltration happens. A blank-secret edit never keeps a stored secret across a change to it.
- **A stricter security context must not inherit a looser guard's allowlist
  bypass — and the fix belongs on the transport, not in a pre-check.** A URL
  guard shared with a lower-risk path may have a trusted-domain allowlist that
  skips the IP check; on a credentialed egress path (e.g. federation sync
  attaching a bearer token) that bypass is a hole. Give the sensitive path its
  own **dedicated profile with an empty allowlist** and build its client from the
  **pinned guarded transport** with that profile. A pre-fetch "resolves only to
  public IPs" check layered on top of a plain client is NOT enough: the plain
  client re-resolves at connect time, so a host that passed the check can still
  rebind to a private/metadata address before the credential-bearing socket
  opens. Write-time and fetch-time must share one allowlist (both empty for the
  credential path) so a validated-then-rebound endpoint cannot slip through.
- **Keep TLS verification ON by default for privileged outbound calls.** Never
  ship `verify=False` on an admin-API client. Trust a private/self-signed cert
  via an explicit CA bundle env var (fail closed if the configured bundle is
  missing); any insecure escape hatch must be explicit opt-in, logged, default
  off.
- **The same TLS-verify rule applies to nginx reverse-proxy hops, not just Python
  clients.** An `nginx` `location` that reverse-proxies an IdP front-channel
  (token exchange, JWKS, OIDC discovery) over https MUST carry `proxy_ssl_verify
  on` plus `proxy_ssl_trusted_certificate <CA bundle>` and hostname pinning
  (`proxy_ssl_server_name on` + `proxy_ssl_name <upstream host>`). `proxy_ssl_verify
  off` there is a MITM/auth-bypass hole: an on-path attacker can substitute JWKS
  (forge tokens) or intercept the token exchange. nginx does NOT consult a system
  trust store for `proxy_ssl`, so a CA bundle is always required — drive the path
  from an operator env var (e.g. `PINGFEDERATE_CA_BUNDLE`), fail closed (verify
  stays on; a missing bundle makes nginx reject the cert). When the same block is
  duplicated across templates (http-only vs http+https, per-listener copies), fix
  and guard EVERY copy — a grep-based test asserting no PingFederate/IdP location
  contains `proxy_ssl_verify off` keeps the two files from drifting. Note that
  OMITTING `proxy_ssl_verify` is just as dangerous as `off`: nginx's default is
  OFF, so a location that reverse-proxies an https IdP without the directive (as
  the Keycloak `/keycloak/`, `/realms/`, `/resources/` blocks did) has the
  identical hole even though no `off` literal appears. Render the directive from
  the same fail-closed helper for every IdP upstream (PingFederate via
  `PINGFEDERATE_CA_BUNDLE`, Keycloak via `KEYCLOAK_CA_BUNDLE`) — verify on for
  https, comment-only for a plaintext in-cluster default, never `off`.
- **Every alternate/override URL field is a bypass — validate the whole family,
  not just the primary field.** A server record often carries a main backend URL
  (`proxy_pass_url`) plus optional override endpoints (`mcp_endpoint`,
  `sse_endpoint`) that are fetched and interpolated into config exactly like the
  main URL. If only the primary field goes through the canonical guard, the
  override field is an unguarded SSRF / config-injection sink. At EVERY write path
  (register, edit, internal-register, version-add), run each present override
  field through the SAME `validate_proxy_pass_url()` as the primary; empty/unset
  is fine, present-but-invalid is rejected. Then RE-validate the resolved URL at
  fetch time (`resolve=True`) on each fetch path (health check, tool discovery,
  and especially before handing the URL to an external subprocess the pinned
  guarded client cannot protect — e.g. a scanner CLI) so a value that was rebound
  after registration, or that reached the connect through the override field, is
  still blocked before any credential is attached or process spawned.
- **A pre-connection check is not a pin, and a bare client on "trusted" traffic is not a carve-out.** Three paths validated a registrant's backend URL once and then connected with something that resolved the name again: the MCP SDK connections in `registry/core/mcp_client.py` (the SDK runs on `httpx2`, so `guarded_async_client` cannot be mounted), the gateway's ordinary `mcp_proxy` hop in the auth server, which kept a bare client because "internal upstreams are private", and the nginx `proxy_pass` behind each non-egress virtual-server backend. A hostname that passes the health check on a public address and then rebinds reaches a private or metadata address, and the hop returns the response body. Re-validating when `/validate` mints the hop token does not close this, because the connect still resolves the name again. Keep the early check, because it stops a credential being built for a blocked target, but run the connection itself on a pinned transport. For an `httpx2` client use `GuardedHttpx2AsyncTransport` from `registry/utils/url_guard_httpx2.py` (same validate-resolve-pin logic as `GuardedAsyncTransport`, per request and per redirect hop). Route every MCP backend request, virtual ones included, through `/mcp-proxy`, so nginx never connects to a registrant URL itself. Pin the hop under the profile the health check uses for the same registration (`proxy_profile_for_mcp_hop`, a wrapper of `proxy_profile_for_entity_target`): `PROXY_PROFILE`, which admits a private address only through the operator allowlist, or the exact built-in profile. Do not use a profile that admits private addresses by design (`EGRESS_UPSTREAM_PROFILE` stops metadata but not a `10.x` target); that profile is only for the credential-injected hop. Then every process that builds the profile needs the same allowlist (`SSRF_ALLOWED_HOSTS`, `SSRF_ALLOWED_CIDRS`, `GATEWAY_PROXY_ALLOW_PRIVATE_TARGETS`) on every deployment surface, or an upstream passes the check in one service and fails the hop in another. Select the profile in one function per process (`_mcp_guard_profile` in the registry) so the early check and the transport cannot disagree. An SDK call with no way to inject a client or transport is a finding in its own right: pass the factory or `http_client` the SDK offers rather than leaving its default client in place.

- **A built-in private identity follows the entity, not the host.** The guard admits two first-party private targets: the bundled airegistry-tools server (`mcpgw-server`) and the openapi-mcp container (issue #2022). Each is admitted only when the entity type, the registered path and the full target URL all match, and the selected profile may reach only that entity's URLs: three exact URLs for airegistry-tools, and `<container>/s/<slug>/mcp` by pattern for each OpenAPI MCP server, so a health check or tool refresh can never reach the container's `/internal/*` control API. Both hostnames stay reserved in every other profile, even when the feature is off, so an `SSRF_ALLOWED_HOSTS` entry cannot admit them for an ordinary server. Read feature flags with `is True` and URLs with `isinstance(str)`, so a partial or mocked settings object fails closed. Name the container by hostname: an IP literal is classified before the reserved-host check runs.
- **A bridge that copies inbound headers onto outbound calls must strip them to an allowlist first.** FastMCP's OpenAPI tools copy every inbound HTTP header onto the backend request except a short exclusion list, so behind the gateway they would send the caller's identity headers, forwarding addresses and internal routing headers to a third-party API. The openapi-mcp dispatcher keeps only the MCP headers a hub needs (`content-type`, `accept`, `mcp-protocol-version`, `mcp-session-id`, `mcp-method`, `mcp-name`, `last-event-id`, `content-length`) before the library sees the request. Apply the same allowlist at the ASGI boundary of any library that forwards headers on its own.

- **A record that a feature service owns must be written only through that service, and a credential vend must check the destination it would send to.** An OpenAPI MCP server (issue #2022) owns an ordinary `ServerInfo`, and the egress vend packs every caller's per-user keys into an envelope that is signed but not encrypted. The generic `POST /api/servers/edit` route let anyone with a `modify` grant change that record's `proxy_pass_url`, and the vend compared the upstream only with the current `proxy_pass_url`, so a repointed record would have received every caller's keys. The fix enforces ownership where the data is written: `check_openapi_ownership` (`registry/services/openapi_ownership.py`), called from every `server_service` write that sets a target, refuses a managed record that points anywhere but `<container>/s/<slug>/mcp`, and refuses any other record that points at the container. The generic routes return 409 for managed records, and the vend refuses unless the record still points at its own hub. Check ownership in the write path, not only in the routes you know about, and bind a vend to a destination the vend itself derives.
- **Sign forwarded user credentials where they are vended, and verify them where they are used.** OpenAPI MCP per-user keys (issue #2022) pass through the auth server's mcp-proxy hop on their way to the openapi-mcp container. The registry vend signs them into one envelope with a key the hop never holds, valid for 60 seconds and once, bound to one server, with each key bound to its target's base URL. The container verifies all of that before using a key, and drops the header before the library that forwards headers can see it. A hop that only relays a credential should never be able to forge one, and a missing key must fail the call, never fall back to a shared credential.

- **Turn off HTTP client request logging where a URL can carry a credential.** httpx and httpx2 log every request's full URL at INFO. In the openapi-mcp container a target whose shared key is a query parameter (`api_key_query`) put that key into the console and `openapi-mcp.log` on every tool call, and tool arguments sent as query parameters can hold personal data. The container now sets the `httpx` and `httpx2` loggers to WARNING at startup (`servers/openapi-mcp/logging_setup.py`), with a test that a logged request URL never reaches the file. The registry's `_QueryStringFilter` covers only the `httpx` logger in the registry process. Check every process that sends credentialed requests, and every HTTP library it uses, not only the one the filter names.
- **Redact the credential you attached from what the backend sends back.** A REST API may echo the caller's key in its response: api.nasa.gov repeats `api_key=<key>` in the `links` URLs of its JSON, which put a per-user key into the agent's context on the first live call (issue #2022). A shared key echoed the same way would reach every caller. The openapi-mcp transport attached the credential, so it knows the exact value, and it replaces every likely echo of it (the raw value, both URL encodings, its JSON-escaped forms, and for basic auth the base64 `user:password`) with `[REDACTED]` in the response body and header values before the library sees them. Redact by exact value, never by pattern: a pattern misses a key in an unexpected field and corrupts data that only looks like one. Apply the same rule to any bridge that adds a credential to an outbound call and returns the response to a model or a user.

- **A reserved hostname is not an identity.** The guard reserved the openapi-mcp container's hostname, but the same container answered on its ClusterIP or task IP, so an ordinary registration pointed at that address (on a deployment whose `SSRF_ALLOWED_CIDRS` admits it) made the gateway forward calls into another server's hub, which then spent that server's shared key (issue #2022, security review 2026-11-18). Network policy cannot help: the call comes from an allowed hop. The fix makes the backend check who routed the call. Every route that serves a slug sends a per-slug HMAC marker derived from a secret the backend shares with the registry (`admission_marker` in `registry/auth/openapi_mcp_sync.py`): the slug's own nginx location, virtual-server backend locations for it, and the registry's own probes through `admission_headers`. Every other MCP location sends the header empty, and the container refuses a missing or wrong marker before it looks up the hub. When a backend trusts its callers by network position, give it a check of its own that only the right routes can pass.
- **A pooled HTTP client shared by many callers must not keep cookies.** Each openapi-mcp target had one long-lived client, and its cookie jar stored a backend's `Set-Cookie` from one user's call and sent it on the next user's call, beside that user's own key (issue #2022, security review 2026-11-18). A backend that prefers the session cookie then answers as the first user. Give the client a jar that stores nothing (`url_guard.NoStoreCookieJar`) and drop `Set-Cookie` in the transport. Never clear a shared jar between calls instead: two concurrent calls race on it.
- **Check the final outbound URL against the approved base, not only the configured one.** A credential bound to a base URL was compared with the target's configured base, while the request URL came from a spec path. A path such as `/../../other/collect`, or its percent-encoded form, which httpx2 does not resolve, sent the key to another path on the same origin. Refuse dot segments and backslashes in spec paths at admission, and in the transport refuse any URL whose origin differs from the base or whose path leaves the base path, before a credential is attached. Compare on a segment boundary, so `/v10` is not inside `/v1`. Require HTTPS for a credentialed call unless the operator allowlisted the host by name or IP literal.
- **Refuse a compressed response before reading it when a size cap matters.** httpx decodes a gzip chunk in full before `aiter_bytes()` yields it, so a body of 8 KB became an 8 MB allocation before the 2 MiB cap could see it. Asking for `Accept-Encoding: identity` is not enough, because a server may ignore it: also refuse any `Content-Encoding` other than identity, before the first read. The spec fetch and the openapi-mcp transport both do this; `registry/health/service.py`'s discover reader still has the pattern.
- **Refuse a reply the redactor cannot decode.** A hop that attached a stored credential reads the reply decoded, so the redactor can strip an echoed copy. httpx decodes only the codings it has a decoder for (`gzip` and `deflate` in the auth-server image, no Brotli), and passes any other coding through still compressed. The generic proxy then scanned compressed bytes, missed the credential, and dropped `Content-Encoding`, so a client could decompress the body and read the credential a backend echoed. #2204 refused such a reply on the `/mcp-proxy` hop; the generic proxy now does the same with `_generic_undecodable_reply`, on the buffered and the streaming path, before the body is read. Any hop that redacts a reply must check `_unsupported_content_encodings` first. A hop that attached no credential can forward the body as it came.
- **A service that keeps a mirrored record in step must write only the fields it owns.** The OpenAPI MCP service read the whole `ServerInfo`, merged its own fields and wrote the snapshot back. An admin's disable or tool block that landed between the read and the write was undone. Use `server_service.update_server(..., updated_fields=[...])`, and treat a `False` return as a failed write.
- **Refuse external references in an admitted document; do not rely on a library to ignore them.** An OpenAPI spec can carry `$ref` values that name a URL or a local file. FastMCP and openapi-core refuse them today (probed 2026-11-14: no request was made at conversion, listing or call), but that is library behavior a later version could change into an unguarded fetch or a file read. The registry's spec checks therefore refuse every `$ref` that is not a local `#/...` pointer before the spec is stored or converted, with a test that does not depend on the library. Apply the same rule to any document format with includes or references (JSON Schema, YAML includes, XML entities).

- **Send no trace context to a registered server unless the operator opts in.** With tracing on, OpenTelemetry writes the gateway's trace id into every outgoing request: the httpx instrumentation adds a `traceparent` header, and the MCP SDK adds one to each JSON-RPC request's `params._meta`. A trace id tells a third party that the call exists in the operator's tracing system. #2193 stopped this on the `/mcp-proxy` hop, and a packet capture then found it on the registry's health checks and tool discovery, in the request body as well as the headers, and from the `mcp-scanner` subprocess, which inherits the registry's `opentelemetry-instrument` environment. The rule now lives in `registry/utils/outbound_trace_context.py`: the guarded transports block injection by default, the registry's MCP discovery session is blocked as a whole, scanner subprocesses run with `OTEL_SDK_DISABLED=true`, and only a proxy hop with `PROPAGATE_TRACE_CONTEXT_TO_BACKENDS=true` sends trace context, the `traceparent` alone. A new outbound path to a registrant URL inherits the block by using the guarded clients. A new subprocess that calls one must get `disable_tracing_for_subprocess`. Never pass the client's `tracestate` or `baggage` to a backend from a hop that forwards no client headers.

- **Confine the path, not only the host.** The generic proxy hop appends the caller's sub-path to an entity's pinned upstream URL. Its two path checks refused only a literal `..` segment. nginx decodes the client path once and, on a `proxy_pass` with a URI part, re-escapes `%` before forwarding; uvicorn then decodes once more. A client that sends `%252e%252e` therefore reaches the handler with the text `%2e%2e`, which passes a literal check, and a backend that decodes the path resolves it as `..` while the request still carries the entity's stored upstream headers. The host check after the build compared scheme, host and port only, so nothing looked at the path. A `?` or `#` in the sub-path (sent as `%3F` or `%23`) also landed in the outbound path unescaped, which moved caller text into the query or pushed the registered query into a fragment. Check the caller's part of the path, never the registered prefix, with `decoded_subpath_reject_reason`: it refuses any `%` left after the one decode, `.` and `..` segments in plain and encoded form, backslashes, control characters, `?` and `#`. After building the URL, parse it as httpx will send it and check its path against the base path on a segment boundary (`_assert_outbound_path_confined` in `auth_server/server.py`). Keep one definition of a dot segment: `DOT_SEGMENT_RE` and `path_escapes_base` in `registry/utils/url_guard.py`, which the openapi-mcp transport and the OpenAPI spec check use too.

## Injection (nginx config generation, NoSQL/regex)

- **Sanitize at EVERY interpolation site AND validate at the source.** A
  sanitizer that exists but isn't called is worthless. Apply the nginx-value
  sanitizer to every user/registry value entering a generated directive
  (`proxy_pass_url`, backend, host, path), and reject metacharacters + non-http(s)
  schemes at registration.
- **Escape user input used in `$regex`/regex-match queries** (`re.escape`), and
  never fall back to a raw user string when tokenization yields nothing. Escape
  at the SINK (the repository method that builds the query), not at the caller —
  a caller-escape contract silently breaks the moment a new caller forgets it.
- **A user-supplied value interpolated into an outbound URL PATH segment must be
  validated against a strict identifier allowlist — mirror the resource's own
  canonical name rule (e.g. `^[a-z0-9]+(-[a-z0-9]+)*\Z`) rather than a looser
  superset — BEFORE building the URL.** Otherwise a value like
  `../../api/management/iam/users` normalizes (via the HTTP client) to a
  DIFFERENT endpoint after the request is issued, and if the client carries a
  privileged credential (M2M / API token) the traversed request inherits that
  privilege. A non-empty `.strip()` check is not sufficient. Anchor the pattern
  with `\Z`, not `$`: Python's `$` also matches just before a trailing newline,
  so `^...+$` would accept `"validname\n"`. Validate at the interpolation site —
  do not trust the downstream service to reject the traversed path. Fail closed:
  return the handler's error shape, do not raise. Query parameters are lower risk
  (they don't traverse the path), but still reject absolute (`/`-leading) and
  `..`-containing values as defense-in-depth.
- **Neutralize spreadsheet formulas in every CSV export, including CSV the browser builds.** Audit records and registry data hold caller-authored strings (request paths, usernames, upstream error text). A cell that starts with `=`, `+`, `-`, `@`, tab or CR, also after leading whitespace, runs as a formula when an admin opens the file in Excel, Calc or Sheets (`=HYPERLINK` exfiltration, DDE prompts). The server export applies `_csv_safe` in `registry/audit/routes.py`; a client-side export (AG Grid `exportDataAsCsv`) bypasses it and must apply `frontend/src/utils/csvSafe.ts` through `processCellCallback`. AG Grid's default CSV output does not neutralize anything. Keep the two implementations' prefix rules identical.

## Authorization & ownership

- **Every route that mutates a resource enforces scope AND ownership, the legacy ones included.** A route the web UI uses is held to the same rule as the documented API, and an ownership check belongs on every route that writes the record, not only the newest ones. For servers the shared helper is `_require_server_owner_or_admin` (`registry/api/server_routes.py`), called after the grant and access checks on the edit form and every toggle route. The server list returns `can_edit` / `can_toggle` computed from the same helpers, so the UI cannot drift from the routes. When an endpoint family gets an ownership change, list every route that writes the same record, older and UI-only ones first, and give each the same check.
- **A stored credential must not follow a change to any outbound URL.** A backend credential, a backend OAuth config and an admin-approved OBO egress config are each entered or approved for one destination. Every outbound URL counts, including an explicit `mcp_endpoint` or `sse_endpoint`, because that is the URL the registry calls. `ServerService._clear_credentials_on_repoint` (with `clear_backend_credentials_on_repoint` in `registry/schemas/proxy_mixin.py`) compares every outbound URL by normalized identity and, on any change, clears custom headers, `auth_credential_encrypted` and `backend_oauth`, resets `obo_exchange` egress to `none`, and evicts the cached token, whoever makes the change, unless the same request supplies a new credential. Put the rule in the shared write path, not in one route. Never treat "supplied in this update" as fresh when a route refills blank values from storage (the edit form does that for custom headers), and treat an approval granted for one destination as a credential in this sense. Work that runs after a write, such as the registration security scan, reads the stored record, never the route's pre-write copy. An OAuth client's token and authorize URLs are outbound URLs too. A route that keeps a stored client secret when the request leaves it blank must first check that the client is unchanged: the same provider and client ID, and the same endpoints by normalized identity. Otherwise it refuses and asks for the secret (`_apply_backend_oauth_secret` in `registry/api/server_routes.py`, `_reusable_prior_secret` in `registry/api/egress_auth_routes.py`). A `client_credentials` config also binds its scopes and resource, because nobody consents to that token. This check sits at the copy, not in `update_server`, because the write path cannot tell a secret the caller typed from one the route copied; any new route that refills a blank secret from storage must call one of these two helpers.
- **A grant that widens what a user can SEE must stay off every path that lets
  them USE or CHANGE something.** `view_all` (issue #2099) lets a read-only admin
  skip per-asset visibility, and it is checked only on read paths, through
  `can_skip_read_visibility` / `can_view_all` / `user_can_discover_asset`, each
  read site named explicitly. It must never be added to a helper that also serves
  writes or token binding. Two such helpers exist: `user_has_asset_permission`
  (several routes pass it a variable `action`) and the `accessible_*` lists, which
  token binding (`registry/auth/resource_binding.py`) reads.
  Teaching either about `view_all` would let a holder bind tokens to, or act on,
  assets they can only look at. Where one helper serves reads and writes, split it
  (`_filter_agents_for_read` / `_filter_agents_by_access`) or give it an opt-in
  flag that defaults to off (`honor_view_all=False`), so a new write caller cannot
  inherit the bypass. Redaction keys on `is_admin`, never on the read bypass.
  "GET" is not the same as "read": a GET that returns decrypted credentials
  (`connect-config`), sends a stored credential upstream (a live tool-list fetch,
  skill content), or writes state (skill health and drift) stays on the old rule,
  and a holder gets the stored copy or nothing. The shared visibility helpers take
  `honor_view_all` defaulting to False, and each read caller opts in by name.
  The tool access listing (`GET /api/tool-access`, issue #2102) is one such named
  read site: `view_all` there shows group names and grants nothing.
- **Deny by default; never treat a broad or execute scope as admin.** A helper
  meant for "can edit my own resource" must not gate admin-only operations.
  Require explicit `is_admin` or a named admin group/scope from centralized
  privileged constants.
- **Enforce ownership server-side before EVERY mutation — across the whole
  endpoint family, not just the reported one.** If register-overwrite needs an
  ownership check, so do the version, rename, auth-credential, and delete
  siblings. Add CSRF (or non-cookie auth) to all state-changing endpoints. The
  member that gets forgotten is usually delete/remove — a family whose update
  handlers require permission-AND-ownership but whose delete handler checks only
  permission lets a user with a delete grant destroy someone else's resource.
  Combine permission and ownership (defense in depth) uniformly, and fail closed
  when ownership cannot be established (a missing `registered_by` denies a
  non-admin).
- **`getattr(a_dict, "key", None)` always returns None** (dicts don't expose keys
  as attributes) — the guard becomes dead code that never denies. Use
  `dict.get("key")`; watch for dict-vs-Pydantic-model confusion.
- **Normalize JSON `null` after Lua-cjson decoding before trusting a mapping field's type.** `cjson.null` is a truthy
  userdata value, not Lua `nil`; `value or ""` does not clear it. A nullable backend version flowing into a version
  selector or session key can crash on `#value` or be forwarded as an invalid header. Check `type(value) == "string"`
  and require a non-empty value for a pinned version; otherwise use the unpinned path. Test the real JSON file
  round-trip (`cjson.decode`), not a handwritten Lua table with `nil`.
- **No substring matching for privilege decisions** (`"unrestricted" in scope`
  accepted access scopes as admin). Match exact, centralized constants.
- **A wildcard in one grant dimension must not grant another.** A scope entry
  has `methods` and `tools`. `validate_server_tool_access` had a
  backward-compatibility branch that allowed any non-`tools/call` method found
  in `tools`, and it also accepted `tools: ["*"]` there, so every wildcard-tool
  scope allowed every MCP method and its `methods` list restricted nothing. The
  same branch did `method in allowed_tools` on a string-valued `tools`, a
  substring test. Rule: a wildcard grants only within its own dimension (`*` in
  `tools` means every tool for `tools/call`); cross-dimension compatibility is
  limited to exact, explicitly named entries in a list. When closing such a
  fallback, first find what it was quietly allowing (here, the URL-derived
  `sse`/`mcp`/`messages` names body-less HTTP+SSE requests are authorized as)
  and keep exactly those cases explicitly, or the fix breaks a transport.
- **Reserve the wildcard/sentinel names at every write that turns user input
  into an authorization key.** If a resolver treats a magic value (`all`, `*`)
  as a cross-cutting wildcard, then any name derived from user input — a server
  registration `path` normalized (`lstrip("/")`) into a scope `server` value —
  that equals that sentinel silently escalates to "all resources". Reject the
  reserved names at the registration/validation chokepoint (fail closed, exact
  set — do not over-strip so adjacent names like `all-tools` stay valid) AND at
  the deepest write sink as defense-in-depth. Enumerate ALL write sinks: a
  direct-write path that skips the canonical `add_*` helper (e.g. a bulk
  `import_group` that persists the rule list verbatim via `replace_one`) bypasses
  the sink guard and needs its own check. Make the scan flatten/normalize/coerce
  IDENTICALLY to the resolver's read path (share the flatten helper; `str()`-
  coerce exactly as the resolver does) so the guard can never be blind to a shape
  or type the resolver would still honor as a wildcard. Keep the read-side
  sentinel set and the write-side reject set cross-referenced so they stay in
  lockstep. Existing rows written before the fix are a separate data-cleanup
  concern (audit `{"server": {"$in": ["all","*"]}}`), not covered by a code guard.
- **Canonicalize a path before any deny-list / classifier decision.** A path
  that drives an authorization decision (a resource-token deny-list, a route
  classifier) arrives from an attacker-controlled raw request URI, typically
  percent-encoded (nginx forwards `$request_uri`). Percent-decode ONCE and
  resolve `.`/`..` segments to a canonical absolute path BEFORE matching — an
  encoded traversal like `/api/agents/%2e%2e/tokens/generate` must classify
  identically to its canonical `/api/tokens/generate`, or it bypasses the
  byte-exact deny-list. Decode exactly once (a doubly-encoded `%252e` stays
  literal and fails closed), clamp traversal at root, and put the normalization
  inside the single shared entrypoint so every consumer benefits.
- **A virtual MCP server must inherit each mapped backend tool's block state at
  the execution boundary AND on discovery, including cached lists.** A mapping
  file and a 60-second enriched-tools cache contain tool metadata, not the
  backend's current `tool_overrides`. Checking only the direct MCP proxy allows
  the virtual router to execute a tool an admin or scanner has blocked; hiding
  it only from discovery still leaves `tools/call` exploitable. Bind the lookup
  to the exact backend server path and original tool name, read the persisted
  override for each request through an internal authenticated route, and deny
  when the lookup or mapping identity is unavailable. Scope cached metadata by
  backend location as well as original tool name: two backends can advertise
  the same name without authorizing duplicate or cross-backend results.
- **Attach a shared/global credential only on explicit opt-in.** Make the
  privileged code path default to not attaching it and gate its use behind an
  admin check.
- **A static, long-lived, non-expiring token must be least-privilege.** Never
  bundle a management/write scope onto a token whose purpose is read/data-sync.
  A token meant for federation (or any) data sync should grant only the read
  scope (`.../read`); create/update/delete of peers or config is a management
  operation that must stay behind a real admin credential, not the shared static
  token. The blast radius of a leaked never-expiring token is exactly the union
  of the scopes it carries, so keep that union minimal and audit any grant that
  couples a read scope with a management scope on the same static token.
- **Never forward the caller's inbound credential to a proxied/untrusted
  destination.** When the gateway proxies to a registrant-controlled upstream (or
  an agent calls a discovered remote agent), strip every caller and gateway
  credential from the forwarded request. The upstream is authenticated by the
  gateway's own mechanism, not by relaying the caller's registry token. Clearing
  only `Authorization`/`Cookie` is not enough: this gateway's clients carry the
  bearer in `X-Authorization`, and `Proxy-Authorization` and the signed
  `X-Internal-Token*` headers are credentials too. nginx subrequests inherit the
  parent request's headers, so each one must be cleared explicitly
  (`proxy_set_header ... "";`) on any location that proxies directly to a
  registrant-controlled backend. Derive that list from
  `RESERVED_CUSTOM_HEADER_NAMES` rather than writing it by hand, so a newly
  reserved header is stripped automatically (see `_VS_BACKEND_STRIPPED_HEADERS`
  in `registry/core/nginx_service.py`). For outbound service-to-service calls,
  mint an audience-restricted, short-lived delegation token rather than
  re-sending the inbound one.
- **An IdP-minted delegation token must not also be a gateway credential.** When
  the gateway asks its own IdP to mint a token for an upstream (OBO token
  exchange), the IdP decides what lands in `aud`, and default client scopes can
  add an audience this gateway accepts (Keycloak's legacy exchange copies the
  realm's `mcp-gateway` audience mapper). The upstream could then replay the token
  against the gateway as the user. Verify the minted token (signature, issuer,
  expiry, target audience, and a `sub` equal to the `sub` of the user's ingress token it was exchanged from), intersect
  its `aud` with the exact list the gateway's own validation accepts, and refuse
  to forward it on any overlap. Read that list from the same method validation
  uses (`accepted_audiences()`), so a new way to accept a token also widens the
  refusal; a test pins any audience source the check does not cover.
- **A virtual server must not route around a backend's enable state.** The
  direct route only exists for an enabled server that is healthy or not yet
  checked (a failed health check removes it), and a failed security scan
  disables the server. Any other path to the same backend (virtual-server
  locations and tool mappings) must apply at least the same gate, or disabling a
  server leaves it reachable through every virtual server that maps it. Virtual
  servers apply a stricter health gate on purpose: they leave out a backend until
  its health check passes.
- **Never accept a credential as a URL query parameter.** Query strings land in
  access logs, the audit trail, and browser history. Take secrets via a request
  header or POST body; a credential that arrives in the query string should be
  ignored, not honored. Keep audit masking as defense-in-depth (substring match
  on token/secret/credential/auth/key/password, not an exact-name allowlist).
- **LLM-emitted tool calls need a fail-closed enforcement boundary, not prompt
  guidance.** Any autonomous agent loop that can run shell commands or mutating
  actions must gate them at the execution point: a mandatory human-confirmation
  step for destructive/mutating calls plus a deny-by-default executable
  allowlist, with a scrubbed environment. System-prompt "be careful" text is not
  enforcement — the LLM can be steered past it. Agent/A2A endpoints that drive
  such a loop must require authentication (validate the bearer JWT against the
  IdP JWKS) and must not bind `0.0.0.0` by default.
- **Verify externally-supplied JWTs** (signature/issuer/audience/expiry) against
  the IdP JWKS before trusting any claim. Never `verify_signature=False` on a
  token whose claims drive identity or authorization.
- **Never derive a verification decision from an unverified claim.** Decoding a
  token unverified to read `aud`/`cid` and then setting `verify_aud=False` (or
  picking the issuer/algorithm) from that value defeats the check — any
  genuinely-signed token from the same issuer, even one minted for a different
  resource in the tenant, is then accepted (confused deputy). Enforce audience
  against a config-driven allowlist with `verify_aud=True`; fail closed (reject)
  when the allowlist is unconfigured rather than accepting any audience.
- **A request header never selects how the request is authenticated.** `/validate` had a fallback, for a provider without `validate_token`, that checked the bearer against the Cognito user pool and app client named by the request's own `X-User-Pool-Id` and `X-Client-Id` headers (and `X-Region`), and nginx forwarded the client's values for all three. A caller could then name a pool it controls, sign a token there, and have it verified against that pool. The branch never ran only because every provider implements `validate_token`. Everything that decides how a credential is verified (provider, issuer, pool, client, JWKS, algorithm, audience) comes from server configuration; a request may carry the credential, never the parameters that verify it. Remove such a branch rather than guard it, fail closed when the configured provider cannot validate, and blank those headers at every nginx location that proxies to `/validate` so an older auth server cannot read them either. Sweep for request headers, query parameters or body fields that reach a validator's constructor or `get_auth_provider`.
- **Never auto-grant groups/roles/admin from a code-shipped mapping.** A
  hardcoded `client_id → [groups]` (or default-admin) table in an M2M/SSO sync
  path silently confers privilege. Drive the mapping from config, fail closed to
  no groups when unset/malformed, and grep every provider's sync sibling (okta,
  auth0, …) for the same pattern.
- **Never mint privilege (groups/scopes/roles) from an unverified request
  body.** A token-mint endpoint that stamps the groups/scopes carried in its
  POST body into the issued token trusts the caller to be honest about identity.
  Reconcile against an authoritative source — resolve the session id from the
  session store and mint only the intersection of requested and session-held
  groups, rejecting any privileged group the session does not hold. Where no
  session-backed source exists (pure service-to-service), keep the subset check
  but make the trust boundary explicit and fail closed on a missing/malformed
  context (a `groups: "admin"` string must be rejected, not iterated
  character-by-character). Note the residual: a caller holding the internal
  signing key can bypass the endpoint entirely, so this is defense in depth
  pending asymmetric signing.
- **Group enrichment from a mutable store must be strictly gated and audited.**
  When empty-group tokens are enriched from a DB collection, gate it to exactly
  the token class it is designed for (machine/M2M) — a check of "has some
  client_id" is not "is an M2M client"; a self-signed user token can carry a
  client_id and would otherwise be escalated from the M2M table. Gate by an
  explicit token-type marker AND the sentinel value, fail closed if either is
  missing, honor the record's disabled flag in the query AND on the returned doc,
  and emit a WARNING-level audit line whenever enrichment adds a privileged
  group so a write to the collection is attributable.
- **Keep delegated-user group recovery ahead of machine-client enrichment.**
  Entra access tokens can omit `groups` with or without an overage marker.
  Recover user membership only after signature, issuer and audience checks,
  using a delegated Graph token for `/me/transitiveMemberOf`. On a confirmed
  empty Graph result, keep verified app roles but never restore stale inline
  groups, and never consult `idp_m2m_clients` for a user token with signed
  `scp` or legacy `scope`, even if the token also has a `client_id`. Use the
  same validated scope classifier for token projection and user detection.
  When the user has groups, derive registry scopes only from group mappings:
  never add signed delegated `scp` values on top, because an app registration
  names those and users grant them by consent, outside administrator control.
  On any lookup or consent failure, stop authorization instead of using partial
  groups. Filter recovered groups before writing the login session or minting
  the registry token, and deny an oversized group set rather than truncating grants.
- **Group recovery controls must not resurrect stale grants.** When Entra
  Graph recovery is disabled, discard overage-marked inline groups and keep
  only verified roles. Bound the positive group cache TTL because it delays
  revocation. A retry-suppression cache may store only a short denial for
  proven consent, configuration, or Graph 403 failures, keyed by the exact
  incoming token's digest plus tenant, object and Graph resource. New tokens
  must bypass stale denials; transient failures must retry. Never turn a
  cached failure into an empty membership result or retain token bytes.
- **An authoritative group result cannot be enriched from stale local data.**
  A successful Entra Graph lookup, including an empty list, outranks local
  `idp_user_groups` fallback at callback, bearer validation and later cookie
  validation. When a session mints a user token, derive its Graph provenance
  from the resolved server-side session, sign it into the token and honor it
  at later validation. Ignore client-supplied provenance without a resolved
  session; do not infer authority from an empty list alone.
- **Do not share an OBO exchange across different assertions.** A process-local
  single-flight key must include the exact incoming token's digest, even when
  the successful membership cache is keyed by tenant and object ID. A new
  token must never inherit another token's failed consent or successful Graph
  result before its own exchange. Check token-specific denials and require a
  successful exchange for the exact token before using warm memberships. A
  browser lookup or a different bearer token can populate group IDs, but
  neither proves this token has Graph consent. Bound proof entries by the
  membership cache expiry and capacity. Entra browser login requires a
  verified ID token; reject a missing one instead of falling back to userinfo.
  Any other Entra Graph userinfo bearer fetch must use the guarded Graph client
  with connect-time DNS pinning, not a plain HTTP client.
- **Guard every Entra token POST that carries a client secret or assertion.**
  Browser code exchange, provider M2M, refresh, and device token requests
  use the HTTPS-only credentialed OAuth profile with connect-time DNS pinning.
  Reject invalid endpoints before attaching credentials; do not log tokens or
  raw provider error bodies.
- **A Graph fetch proxy is not a Graph OAuth audience.** Entra OBO must request
  `User.Read` for a validated native Graph resource, separate from the HTTPS
  fetch proxy. An unknown login host needs an explicit Graph fetch URL, and
  enabled group recovery or a browser `User.Read` request also needs an explicit
  native resource. With both controls off, no Graph audience is requested.
  Never infer public Graph or request a token for the proxy. Bind cache entries
  and pagination rewrites to that resource. Reject cross-cloud endpoints and
  keep native Graph hostnames public-only under the outbound URL guard. nginx
  may identify a group-lookup outage only from the auth-server's `/validate`
  response status and marker, never from an inbound client header.
- **Protect the admin population from lockout and self-harm.** Admin user-mgmt
  must refuse self-deletion, refuse removing/demoting the LAST admin (count
  remaining admins first, fail closed if the population can't be enumerated),
  and emit a distinct audit event on any admin-tier grant, on every route that
  sets a principal's groups (users, all M2M routes, user-group records), through
  the shared `registry/api/_admin_grant_audit.py`. Derive "who is admin" from
  the SAME rule the request-time check uses (`_user_is_admin`), not the broader
  privileged-write predicate and not a separate notion. Guard EVERY route that
  can remove admin status: user delete and group update, M2M client delete and
  group/enabled PATCH (generic, Okta and Auth0), user-group fallback-store PATCH
  and DELETE, and every scope write that can drop an admin-conferring
  `ui_permissions` grant or mapping: PATCH, delete (both routes, `force`
  included), and create and import, which upsert over an existing scope.
  Deleting the IdP group too removes its name from every member, so count it as
  dropped from other scopes' mappings. Fail closed when the scope catalogue
  shows no admin-conferring scope at all: the repository returns `{}` on a read
  error, and an empty "before" set makes every change look harmless. A PATCH
  over a whole-document replace must re-read and carry forward every omitted
  field, or a description-only edit wipes the grants. A sink guard on that
  replace must then accept a carried-forward value the document already holds
  (compare it to the stored rule, never just its name), or every partial edit of
  such a document fails. Count every group source the auth server reads
  (`idp_m2m_clients`, `idp_user_groups`) and skip disabled records.
- **A config/secrets export must be deny-by-default for sensitive values.** An
  admin "export configuration" endpoint that can emit secrets (SECRET_KEY, IdP
  client secrets, DB passwords, API keys) concentrates the whole system's
  credentials into one response — a single over-broad export is a full compromise.
  One `include_sensitive` flag is not enough: it is easily set by habit, a copied
  script, or a CSRF/confused-deputy request. Gate the sensitive payload behind a
  SEPARATE explicit acknowledgement (e.g. `confirm_sensitive_export`) in addition
  to `include_sensitive`, reject (fail closed) when the acknowledgement is absent,
  and redact the sensitive values otherwise. Audit every sensitive export.
- **Don't disclose deployment topology / feature surface to anonymous callers —
  it's reconnaissance.** A config/topology read (deployment mode, registry mode,
  active auth provider, enabled feature flags, proxy-update state) tells an
  attacker how the system is wired before they authenticate. Gate it behind an
  authenticated session and fail closed (401) for anonymous callers. Serve the
  genuinely pre-login needs (app title, available OAuth providers, auth-server
  URL) from dedicated MINIMAL anonymous endpoints, not a broad config dump — so
  gating the config endpoint doesn't break the login page. Then sweep the OTHER
  anonymous endpoints for the same fields: a load-balancer `/health` probe, a
  `/status`, or an OpenAPI/schema dump commonly re-leaks the exact topology you
  just gated — trim them to a liveness signal (probes rely on the HTTP status,
  not the body). RFC-mandated anonymous surfaces (OAuth `.well-known` discovery)
  are the deliberate exception.
- **Honor the disabled/inactive flag everywhere access is derived, on EVERY
  request.** A user/group/client marked disabled must contribute no
  groups/scopes and be denied — enforce it at the group→scope enrichment / session
  resolve / validate point (which runs per request), not only at login, and add
  it to the DB query filter AND re-check the returned doc (defense in depth).
  Fail closed if the flag can't be read. Grep every group-source sibling (user
  groups, M2M-client groups) — the sync path may actively write `enabled: false`.
  **Treat only an explicit "active" value as active; anything else is disabled.**
  A schemaless store (MongoDB/DocumentDB) does not enforce field types, so an
  `enabled` field can hold `False`, `null`, `0`, `""`, or the string `"false"`.
  A truthiness/identity re-check like `enabled is not False` passes every one of
  those non-`False` values (`0 is not False` is `True`) — the wrong direction.
  The re-check must be `enabled is True` (with a missing field treated as active
  only for documented backward-compat), and the query filter (`{"$ne": False}`)
  is a pre-filter, not the authority. Prefer widening the deny set: anything that
  is not provably active is disabled.
- **Trust forwarded request metadata only from the proxy hop, never the client.**
  For audit client-IP, take `X-Real-IP` or the rightmost/trusted `X-Forwarded-For`
  entry (configurable proxy-hop count), and fall back to the direct peer when the
  chain is shorter than expected — never the spoofable leftmost entry. Validate
  the inbound `Host` against an allowlist (or a configured external URL) before
  using it to build an OAuth `redirect_uri` or any external URL; fail closed to
  the configured host on an unexpected `Host`.
- **Validate an OAuth login/logout `redirect_uri` against an EXACT-MATCH
  allowlist of registered callbacks, not a domain-suffix / subdomain match.** A
  "same-origin OR within `SESSION_COOKIE_DOMAIN`" check admits any host inside
  the cookie domain — including an attacker-controlled subdomain
  (`evil.example.com` under `.example.com`) — which is an open redirect. Read a
  configured allowlist of full absolute URIs (normalize scheme+host+port+path)
  and, when it is set, permit an absolute redirect ONLY if it exactly matches an
  entry; check it BEFORE any suffix fallback. Relative-path redirects (no
  scheme/host) are same-origin by construction and stay allowed. Keep the
  suffix behavior only as an unset-allowlist fallback for backward compat, and
  document the allowlist as the hardened path. Apply the same check to BOTH the
  login-success redirect and the logout `redirect_uri`. Fail closed: an absolute
  URI that is neither relative nor allowlisted nor (fallback) within-domain is
  rejected to a safe default (`/login` or `/`).
- **The session cookie's `SameSite` must stay `Lax` for OAuth login to work.**
  The cookie is set on the OAuth callback response, which is reached via a
  top-level cross-site navigation from the IdP; a `Strict` cookie is not sent on
  that navigation, so the browser drops it and login silently fails. `Strict` is
  NOT a valid "hardening" here — CSRF is defended separately by the CSRF token,
  not by `SameSite=Strict`. Leave a comment at the `set_cookie` site so a future
  reader does not "tighten" it and break login.
- **A session cookie without the `__Host-` prefix can be tossed from a sibling
  subdomain.** Any other host under the parent domain can set a cookie with the
  session cookie's name. Beside the real one, the browser sends both, in an
  order the tossing host controls, and two readers that pick differently act as
  two sessions on one request. Refuse a duplicated session cookie in every
  reader of both services through one parser that matches the exact name, and
  make a read that bypasses it fail closed. A tossed cookie with the real
  cookie's Domain and Path replaces it instead, putting the browser in the
  attacker's session: only the `__Host-` prefix stops that, so turn it on
  wherever the deployment needs no shared cookie domain. Never record the
  `Cookie` header, including through OpenTelemetry header capture ([Cookie
  Security Design](design/cookie-security-design.md#duplicate-session-cookies)).
- **Renaming or rescoping a credential cookie leaves the old copy live.** Turning
  on the `__Host-` prefix renamed the session cookie, but the old one, still on
  the parent `Domain`, kept reaching every sibling host until it expired, and its
  value was a signed id for a session that stayed live. The value alone was
  enough: replayed under the new name, it passed the signature check. When a
  change renames or narrows a credential cookie, bind the signature to the
  cookie's name (`session_cookie_signing_salt`), so a value signed for one name
  fails under another, and tell operators to end the old sessions on the server
  ([Cookie Security Design](design/cookie-security-design.md#session-cookie-host-prefix)).
- **Bind the OAuth2/OIDC authorization-code flow to the specific login.** A valid
  signature is necessary but not sufficient — a correctly-signed id_token minted
  for a different login can be replayed/injected. Send a per-login `nonce` on the
  authorization request, persist it with the flow's transient state (server-side
  store or a signed integrity-protected cookie), and after signature verification
  assert `claims["nonce"] == stored_nonce`. Add PKCE (`code_challenge=S256`;
  `code_verifier` on token exchange) and fail closed if the verifier is missing on
  callback. Route every provider branch through one verification chokepoint —
  never a userInfo fallback that skips nonce binding. **Validate the CSRF `state`
  at the actual token-exchange point, not a post-hoc check** — if the callback
  handler exchanges the code inline, a `state` comparison that runs later in the
  calling flow is dead code; gate the exchange itself and fail closed when
  `state` is missing/absent/mismatched or no authorization request is in flight.
- **Bind an OAuth consent to the browser that started it, and burn its state on
  every exit.** A check that the finishing browser is signed in as the state's
  principal does not stop account injection: whoever holds a state bound to user
  V (an agent with V's bearer, V's browser history) finishes the provider step
  with their own account and sends V's browser to the callback, and V's vault
  then holds that account. PKCE does not help, because the verifier rides in the
  state. Set a per-consent HttpOnly, `SameSite=Lax` cookie where the consent
  starts, put its hash in the state, and refuse the callback before the code
  exchange unless the browser presents the matching cookie. Name the cookie per
  consent so parallel tabs all complete, and start a consent only for the
  browser's own session cookie: a bearer skips CSRF and would get the state
  together with its secret. A refusal that leaves the nonce live leaves a usable
  `?code=...&state=...` in the refusing browser's history, which the minting
  user's own browser can later complete, so consume the nonce once, right after
  the state decodes and before the `code` check (RFC 9700 section 4.7, RFC 6749
  section 10.12; `EgressAuthService.begin_callback`,
  `registry/egress_auth/browser_binding.py`, `browser_session_context` in
  `registry/auth/dependencies.py`).
- **A reserved key prefix is a namespace only if no input can carry it.**
  Prefixing username-fallback vault keys with `name:` keeps them apart from
  account ids only while no account id starts with `name:`. A provider whose
  `subject_claim` names a user-chosen value can return one, and that user then
  reads the fallback user's bucket. Refuse the prefix wherever an outside value
  becomes a key: the login (`_require_login_subject`), an IdP bearer's account
  id (`_canonical_egress_user`) and a mint request that names no session
  (`_reconcile_context_against_session`), all through one predicate
  (`is_fallback_shaped` in `registry/egress_auth/fallback_key.py`). Exempt only
  values the gateway wrote: a session's stored key, and the `egress_user` the
  session-backed mint stamps on a `self_signed` token.
- **Cross-resource permission confusion: one entity type's access grant must
  never gate a different entity type.** A skill-listing fast-path keyed on
  `accessible_agents` (an agent grant) let a broad agent grant expose private
  skills. Filter each resource by ITS OWN access check (skill access for skills,
  server access for servers); the only universal bypass is real admin. Fail
  closed (omit) when access is unclear.
- **A dynamically-minted permission name must not collide with a
  privilege-derivation rule.** Admin here is derived from holding any
  `ui_permission` whose action starts with a mutating prefix
  (`create_/modify_/delete_/...`) granted for `["all"]`. Minting a per-type scope
  named `create_<type>_entity` would therefore SILENTLY PROMOTE anyone granted it
  to full admin. When you add a new family of dynamic scopes that reuse the
  system's `{action}_{resource}` convention: (a) put the admin-derivation rule
  behind ONE shared predicate (`is_admin_conferring_action`) in the dependency-free
  constants module, and make EVERY consumer (`_user_is_admin`, the privileged-write
  `_grants_admin`) call it — grep for stray `.startswith(PREFIXES)` checks that
  bypass it; (b) exclude the new dynamic family from admin-derivation there
  (exact regex, e.g. `^(create|modify|delete)_.+_entity$`), and keep the minted
  action set EXACTLY equal to the excluded set (add a runtime `assert not
  is_admin_conferring_action(x)` invariant so they can't drift); (c) constrain the
  `<type>`/resource name charset at the source (`^[a-z0-9_-]+$`) so the minted key
  is safe to use as a Mongo `$set` dotted field path (no `.`/`$` injection) and no
  crafted name can slip a real admin action past the exclusion. NOTE the drift
  trap: a *separate* privileged-WRITE guard that flags "any `["all"]` grant" (not
  routed through the shared predicate) will disagree with the admin-derivation
  rule about the excluded family — that disagreement is safe only if it fails
  CLOSED (over-restrictive), and any admin-population counter that consumes it will
  over-count; audit both directions.
- **Bring a new first-class asset to authorization parity across its WHOLE
  surface, not just the reported gap.** A custom/extensible entity type that has
  per-record ownership but no per-type permission layer is missing create-gating
  AND type-scoped discovery. Fixing only the ungated CREATE leaves enumeration
  open; gate list/get/create/modify/delete/rate uniformly (view gate hides
  existence with 404, mutate gate denies with 403), layer the per-type scope ON
  TOP of the existing per-record owner/visibility checks (defense-in-depth, don't
  replace them), and wire the SAME type-level gate into every discovery projection
  (search, catalog) BEFORE per-record filtering so a caller with no list scope
  sees zero records — including public ones — exactly as the equivalent
  server/agent list scope behaves.
- **Resolve every per-asset permission through one canonical `(family, action)`
  map — never pass a raw scope string to a gate.** Each asset family's gate must
  enforce its OWN family's scope; a hand-typed scope-name argument lets a sibling
  family's scope be substituted by accident, and admins mask it (their `["all"]`
  grants + is_admin bypass satisfy any name), so the bleed sits latent. Keep the
  scope-name convention in ONE typed table keyed by `(family, action)`
  (`registry/auth/asset_permissions.py`: `asset_scope_name` /
  `user_has_asset_permission`), and have call sites pass a logical ACTION
  ("modify", "toggle") — not a scope string — so the family is fixed by the call
  and the map picks the name. Preserve the EXACT on-disk names in the map
  (persisted `ui_permissions` keys — do not "normalize" `list_service` vs
  `list_agents` pluralization; renaming a persisted key is a breaking data
  migration, not a refactor). After adding a family, grep for gates that bypass
  the map (a raw `user_has_ui_permission_for_service("..._<otherfamily>"`, an
  inline `ui_permissions.get("<scope>")`) and confirm each enforces its own
  family. When a gate starts enforcing a scope that was previously unenforced,
  provision that scope on EVERY seed surface at once (seed JSONs, the Helm
  `mongodb-configure` configmap, the IAM UI permission keys) and ship a dry-run
  backfill — otherwise existing non-admins lose the access on upgrade.
- **Authorize the exact bytes you act on — never a separately-captured copy.** If
  one component captures a request body for the authz decision and another
  forwards a different copy to the sink, they can diverge (size-triggered
  spill-to-file where the capture is empty, whitespace/newline normalization,
  content-length games) and the sink executes what the authorizer never saw.
  Re-run the scope/tool check inline on the forwarded bytes immediately before the
  outbound call; when the scope-relevant body can't be captured/parsed, FAIL
  CLOSED — do not default to an unprivileged method.
- **Redaction and access checks on reads must be uniform across the whole entity
  family — and write responses/webhooks must use the same token-free projection.**
  A register/update handler often holds the encrypted storage record in memory;
  never serialize that object directly in the success response, registration
  webhook, lifecycle event, or other export. Project a fresh recursive token-free
  copy at every outward boundary.
  The same internal fields (backend URLs, authz config) leak through the
  read sibling that forgot the guard — `/versions`, bulk `/all`, discovery
  projections that re-project the field under a new name, search-result shaping,
  admin-config reads. Use one shared redaction-decision helper + field-stripper;
  gate authz-model reads behind the same admin check as their writes; for an
  unauthenticated public surface fail closed to the derived URL and never emit a
  stored internal override. **This applies to per-caller LIST PRUNING, not just
  field redaction:** a nested collection whose visibility is scoped per user
  (e.g. a server's `tool_list`, filtered by the caller's tool allowlist) must be
  pruned by the SAME shared filter on every endpoint that returns it — the
  listing, the single-item GET, the detail/`server.json`/catalog/search
  projections. The single-item GET is the one most often missed after the list
  endpoint is fixed (this was the `get_server` / `get_server_details` tool-name
  leak that survived the catalog fix). Keep any derived count (`num_tools`)
  consistent with the pruned list so the count can't become an enumeration
  oracle. Fail closed (empty) on a missing/empty allowlist; admin/wildcard pass
  through.
- **Redact the DERIVED field, not just the raw source field.** Nulling
  `proxy_pass_url`/`mcp_endpoint` on a response is not enough if a *computed*
  field (a "connect URL", `endpoint_url`, `transport.url`) is built from that
  same internal value and returned alongside — the URL-builder often echoes an
  explicit endpoint override verbatim as its top-priority branch. Make the
  builder itself redaction-aware (pass the redaction decision in; when set,
  return only the public/gateway form or None), and assert in tests that the
  internal host is absent from the derived field, not only from the raw one.
  (This is exactly the leak that survived the first pass on semantic search's
  `endpoint_url` while the raw fields were already nulled.)
- **Snapshot what the user approves when the approval BEGINS, not when it
  completes.** An OAuth consent round trip spans minutes at a third party. If the
  callback re-reads the server record to decide which destinations (or which
  token endpoint) the returned credential is bound to, anything an operator added
  or repointed meanwhile inherits an approval the user never saw, and a repointed
  token endpoint receives the code and client secret. Put the approved
  destination set and token endpoint in the AEAD consent `state`; bind the stored
  credential to the snapshot; refuse the callback if the live token endpoint
  differs; refuse a state that carries no snapshot.
- **A check made on one read says nothing about the next read.** When a code
  path reads a credential, validates its bindings, then re-reads it (a refresh
  single-flight's post-lease double-check, a lease-busy fallback), a concurrent
  writer can replace the entry between reads. Put the full validation in one
  gate applied to EVERY read whose result is used, returned, or refreshed --
  never to the first read only.
- **An authorization binding must mirror the routing decision, not re-derive
  it.** When nginx has already chosen a location, the auth layer must bind to
  what that location asserted (location-`set` variables, which the
  `auth_request` subrequest shares), checked with the SAME match semantics as the
  location (prefix `location /a/` -> prefix check), never a narrower or broader
  re-parse of the URL. Per-registration selection (e.g. versions) belongs inside
  the registration's own location; a global `map` keyed on `$uri` re-derives
  routing with regex prefixes (matches nested registrations), aliases when keys
  come from a lossy encoding, and evaluates against `$uri=/validate` when first
  read inside the auth subrequest. Internal names derived from registry values
  must be injective encodings; nginx `map` string keys are case-insensitive and
  duplicate keys are a fatal config error, so they are not a safe identity index.
- **A header a new nginx template clears is still forgeable behind an old one.**
  auth-server and nginx roll independently, so a new auth-server must assume an
  older template may forward the client's own copy of any header only the new
  template sets or clears. Honor such headers only alongside proof that a current
  template sent them -- the marker secret under a header name older templates
  never set (`X-Validate-Binding-Secret`) -- and treat them as absent otherwise.
  The existing marker proves "came through nginx", not "came through this
  version of the template".
- **Every internal token `/validate` mints needs the nginx marker, not just its
  routing header.** `X-Resolved-Upstream`, `X-Resolved-Generic-Upstream` and
  `X-Registry-Api-Auth` choose which token `/validate` mints, and each is a plain
  header a direct auth-server caller can send. Gate every mint on the matching
  `X-Validate-Source-Secret`, including a token that only asserts the caller's
  own identity: a later consumer may come to trust it for more.
- **Validate the type of any claim that drives authorization, and reject rather
  than coerce.** A `groups` claim arrives as a JSON array of strings. Six
  readings of it had each guessed differently at what to do with other shapes:
  one wrapped a bare string into a single-element list, so a token asserting
  `"groups": "mcp-registry-admin"` became membership in that group; others
  passed a dict or a list of booleans through to the mapping query. The rule is
  one shared validator (`normalize_groups_claim` in
  `auth_server/providers/base.py`), accepting only a list of strings, treating
  absent and null as the empty list, and raising on anything else. Coercion
  guesses at intent on a value the caller controls, and the guess runs in the
  authorization path. Apply it in every provider, including the self-signed and
  userinfo paths, because a validator that one reading skips is the reading an
  attacker uses.
- Validate a primary authorization claim before using its emptiness to select a fallback. Falsy malformed values such as
  `{}`, `""`, `false` and `0` must not skip validation and acquire permissions or roles from another claim. Test bearer
  and login readers together; preserve only the documented absent/null/empty-array fallback.
- **A relaxed check for a name the gateway invents is safe only if the gateway answers that name on every path and never forwards it.** Issue #1860 added a synthetic `connect_mcpgw_<server>` tool that `tools/list` returns before egress consent. It is authorized like `tools/list`, so a user with access to the server can call it without a grant for that tool. If the gateway answered it only while consent was pending and forwarded it afterwards, a backend tool with the same name would run with the user's vaulted credential under the weaker check. The rule has three parts. Answer the invented name at the gateway in every state: `_connect_tool_local_result` in `auth_server/server.py` covers the connected, OBO and non-egress cases. Match on the one exact name derived for the server. Grant the relaxed check only on routes where every request reaches the answering hop: direct routes, which nginx always sends to `/mcp-proxy` (pinned by `test_direct_route_location_only_proxies_to_mcp_proxy`). Virtual routes get no exemption. Their backend locations now also go through `/mcp-proxy`, but a virtual tool name is the aggregate's alias rather than the backend's, so nothing guarantees the exact name match the relaxation depends on. A hop token that lacks the route claim gets none either.
- **A cache in front of a token exchange must re-establish what the exchange checked.** Without the cache, the IdP
  verifies the subject token on every exchange, so the gateway never needed to: on a cookie-authenticated
  request `/validate` verifies the cookie and never the bearer header, and the OBO hop compared only the
  bearer's unverified `sub`. When a cache or shortcut replaces a call to another party, list everything
  that party checked (signature, expiry, revocation, conditional access) and either re-check it locally
  or prove the caller already did. Here `/validate` signs a digest of the exact bearer it verified with
  an OBO-capable IdP into the hop token, and the hop serves from the cache only when its subject token
  matches; every other request still exchanges. Bound what the skipped checks can miss with a short
  reuse window (`EGRESS_OBO_CACHE_MAX_TTL_SECONDS`). A data-plane service that starts caching credentials also gets the
  narrowest store access that works: an in-process handle clamped to its own namespace, plus a backend policy scoped to
  that namespace's path, created only when the feature is on.
- **Key per-user secrets on the IdP's immutable account id, derived the same way
  on every path.** The egress vault keyed Cognito browser sessions on the Cognito
  username, which Cognito frees for reuse when the user is deleted, so a new user
  created under the old name inherited the old user's vaulted provider tokens. A
  raw Okta access token keyed on its `sub`, the user's editable login, while the
  browser session keyed on the immutable user id; moving a login to another user
  moved the connections with it. Key a stored secret on the value the IdP never
  reassigns (`sub` for most OIDC providers, `uid` on an Okta access token), and
  give each path one named function: the login computes and stores a session's
  key (`_login_vault_user_id`), every session reader takes it from there
  (`session_vault_user_id`), a bearer's comes from `_canonical_egress_user`, and
  the registry routes and the vend address the vault through `vault_principal`.
  Refuse an OIDC login that yields no such id, since a fallback to a name
  reopens the hole. Test the
  derivation as properties over generated accounts: two accounts with distinct
  ids never share a key even when every other claim matches, one account keeps
  its key when its profile changes, and every path agrees.

## Identity-provider self-registration (DCR)

RFC 7591 Dynamic Client Registration lets an MCP client create its own IdP
client with no operator involvement, and anonymous DCR needs no credential at
all. It does not let anyone authenticate as someone else: a user still logs in
at the IdP with their own credentials. What it does decide is what the token
that login produces asserts, so the registration surface is an authorization
surface.

- **Restrict both ends: which scopes a self-registered client may request, and
  whether it may define protocol mappers.** The scope restriction alone is not
  enough. A mapper chooses what a claim contains, so a client permitted to
  attach a hardcoded-claim mapper can stamp a `groups` value regardless of the
  user's real membership, and the gateway derives access from that claim. In
  Keycloak terms, both the "Allowed Client Scopes" and "Allowed Protocol Mapper
  Types" registration policies are load-bearing, for the `anonymous` and
  `authenticated` subtypes alike, since Keycloak picks the subtype by whether
  the request carried a registration token.
- **Derive the withheld set from the list that creates the scopes, never from a
  naming convention.** The first version of this filter excluded any scope whose
  name contained a `/`, which covered the four `<group>/<action>` scopes it was
  written against. The Helm surface also created `mcp-registry-admin` and
  `registry-admins`, whose names carry no slash and which are the `_id` of scope
  documents granting `server: "*"` with every action, so both stayed requestable
  there. A convention nothing enforces is not a boundary. Name the privileged
  set explicitly, build the DCR exclusion from that same list so a scope added
  in one place cannot stay requestable in the other, and keep a shape-based rule
  only as a second filter.
- **Report what the allowlist resolved to.** Setup scripts that compute a policy
  from live realm state should print the resulting allowlist and flag anything
  excluded only by the weaker rule. The failure mode of a computed allowlist is
  silent widening, which no amount of reading the script reveals.
- **A provider that passes the IdP's discovery document through inherits that
  IdP's DCR policy.** Of six providers here, `keycloak` and `pingfederate`
  return the upstream `openid-configuration`, so whatever `registration_endpoint`
  the IdP publishes is advertised to clients; `entra`, `okta`, `auth0` and
  `cognito` build a static document with no such field. Okta and Auth0 support
  DCR natively, so those two are unexposed only because of what the static
  document omits. Switching any provider to passthrough therefore adds a
  registration surface, and the restrictions above have to exist on that IdP
  before the switch.
- **A privileged scope name and an authorization identifier are the same string.**
  `resolve_scope_access` looks up each scope in the token by name as a scope
  document, so any scope name that matches a document resolves to that
  document's grants. Creating an IdP client scope named after an admin scope
  document is therefore equivalent to creating a requestable admin credential,
  which is how the two slash-free names above came to matter.
- Enforce effective scopes at every registration path, including CIMD, inherited realm defaults, historical assignments
  and refresh. Keycloak's DCR allowlist checks submitted fields and exempts existing assignments; its CIMD persistence
  does not run DCR registration policies. A vendor-selected scope must never become a gateway grant through empty-group
  fallback. Preserve trusted operator machine scopes through explicit client ownership, not registrant-controlled
  metadata.
- Verify native policy behavior with an issued token, not only HTTP success and configuration readback. Keycloak accepts
  the unsupported scope type `any`, then its condition never matches; the supported enum is `Any`. Preserve exact
  provider enum values and test an actual denied grant alongside the valid login/refresh path.
- Reject server-side destination URLs from OIDC DCR at creation and update: request objects, JWKS, sector identifiers,
  backchannel logout, and the CIBA client notification endpoint. Keep the CIBA endpoint blocked even when the feature is disabled so a later feature toggle cannot activate a stored destination. Callback host checks omit these fields. On Keycloak 26.8.2, `secure-client-uris-pattern` rejects
  CIMD REGISTER/UPDATE context types even when metadata omits the URLs. The official-image deployment must keep DCR and
  CIMD mutually exclusive. During DCR-to-CIMD switching, close DCR and deny CIMD before removing the DCR URI guard;
  restore CIMD only after metadata policy readback. During CIMD-to-DCR switching, deny and disable CIMD clients before
  installing the DCR guard and reopening DCR. Preserve disabled records for review; do not re-enable them on a switch
  back. Recheck native executor behavior on image upgrades.
- A stored URL is not proof of a Keycloak server fetch. Probe each URL family with a harmless internal target and
  observe Keycloak's request: sector identifiers fetch during registration, while JWKS fetches during signed client
  assertion validation. Frontchannel logout and post-logout redirects go to the browser; logo, policy, and terms links
  are displayed to users. Review these for unsafe browser navigation separately. Without an egress policy, a native
  CIMD-only deployment retains its documented outbound risk.
- Do not infer Keycloak service-account identity from `azp`, which user tokens also carry. Machine group enrichment from `idp_m2m_clients` runs only for a verified service-account token: the `client_id` claim equals `azp`, no `sid` is present, and `preferred_username` is `service-account-<azp>`. Any other Keycloak token relies on its signed group claims.
- Restrict the grant types a self-registered client may hold, not only its scopes and mappers. Keycloak's OIDC registration accepts `implicit` and `password` grants and the hybrid response types, and stores the matching client flags. Reject them with the native `reject-implicit-grant` and `reject-ropc-grant` executors, which act at registration, update and runtime. Exclude bearer-token writes with a negated `client-updater-context` condition for `ByAuthenticatedUser`: the executors throw a NullPointerException when an Admin API create omits `implicitFlowEnabled`, which broke the registry's service-account creation. Keycloak reports an authenticated registration as `ByAuthenticatedUser` too, so those registrations are checked only at the authorization and token endpoints. Leave the policy `mode` unset, because STRICT skips a policy whose condition abstains and this condition abstains at the authorization and token endpoints.
- Install and retain runtime deny before removing metadata enforcement or starting a disable sweep. Removing a CIMD
  metadata policy leaves saved clients usable through ordinary login and refresh. The native deny policy must cover
  saved and late-arriving clients at authorization, code exchange and refresh, including cleanup failures and CIMD-off.
  Review and acknowledge existing enabled targets before disabling them. Run CIMD cleanup independently of DCR and
  keep-lists, preserve unrelated policies, and never revive a disabled client without administrator review. The gateway
  can accept already issued JWT access tokens until expiry.
- Deny all CIMD during lifecycle changes. Restore exact-host allowance only after verifying the metadata profile and
  policy; allowing surviving hosts before that check can bypass metadata enforcement after a failed enable. Failed
  setup must leave CIMD denied until a full setup run succeeds. `--reconcile-registration` alone must retain denial.
  This maintenance denial also closes DCR while switching modes; the setup may reopen only the selected registration path after its guards are ready.
- Scope runtime denial to OAuth events so administrators can still inspect and disable clients. Keycloak's attribute condition also matches Admin API views; combine it with a grant-type condition in STRICT mode, which skips administrative events. Verify a direct Admin API read under denial alongside rejected code and refresh grants.
- A client-controlled cache-expiry attribute cannot prove registration provenance. Native Keycloak DCR can write
  `cimd.cache.expiry.time.in.sec` and choose a vendor-shaped client ID, causing CIMD to skip metadata fetching.
  Disable unrestricted native DCR and retain OIDC DCR. CIMD has never been enabled in these deployments; first enable
  must refuse unexpected persisted cache-marked records for administrator review without deleting them or recording a
  migration receipt. Runtime detection depends on the pinned official Keycloak 26.8.2 source generating
  `display.on.consent.screen` and `consent.screen.text`, which vendor metadata cannot control. Reassess that contract
  before changing the image. Require exact vendor hosts and refuse wildcards so runtime trust matches metadata trust.
- Enforce S256 on the authorization server for public code flows, rather than relying on clients to send it. A
  metadata-fetch policy runs at pre-authorization and does not by itself enforce PKCE on the authorization and token
  events. Test missing/plain challenges and missing verifiers, plus normal registration and refresh.
- Separate loopback callback permission from server-side fetching. CIMD validates `jwks_uri` against the same host list
  as callbacks, and Keycloak also fetches sector identifiers, request objects and logout URLs later. Apply the public
  HTTPS transport at connection time to every fetched URL, with redirects disabled; a check of the initial metadata
  client ID does not secure these later requests.
- Known accepted exception for native Keycloak 26.8.2 CIMD: the official image has no setting that separates loopback
  callbacks from JWKS fetch destinations or pins public DNS results for later client URL fetches. CIMD remains opt-in
  with this risk documented in `docs/keycloak-mcp-clients.md`; do not claim that native host filtering closes it. Custom
  Java/image builds are outside this deployment model. Reassess this exception when upstream adds the missing controls.

## Frontend (React) URL / href handling

- **One shared URL-scheme guard, applied to every dynamic href / `window.open` /
  markdown link.** React does not block `javascript:` (or `data:`/`vbscript:`) in
  `href`. Any dynamic URL rendered from server-registration or federation data is
  a stored-XSS vector that runs in the viewer's authenticated session on click.
  Allowlist `http`/`https`/`mailto`; strip control chars + whitespace before
  scheme extraction and lowercase it (defeats `Java\tScript:`, leading-space, NUL,
  mixed case); render unsafe schemes as inert text. Enforce with the
  `react/jsx-no-script-url` lint rule so regressions are caught. (Server-side
  template `innerHTML`/inline-`onclick` is a separate sink — guard it too.)

## Files served from, or unpacked into, a configurable folder

- **Check and read a served file through one descriptor.** Resolving a path, checking it, and then handing the path to `FileResponse` leaves a window in which a writer can swap the file or a parent directory for a symlink to anything the process can read, such as `/proc/self/environ`. Open the final component with `O_NOFOLLOW | O_NONBLOCK`, `fstat` the descriptor, read from it, then resolve the name again and require the same `(st_dev, st_ino)` inside the folder. `read_branding_file` in `registry/utils/branding_files.py` is the worked example; it still follows Kubernetes ConfigMap `..data` symlinks because they resolve inside the folder.
- **Bound everything an archive makes you do, not just the files you keep.** Count every tar header, including entries you skip (archive root, macOS `._*` metadata), and cap the decoded input and the decompressed stream before `tarfile` parses a header: a gzip bomb or a huge pax or long-name record is otherwise read in full. Log skipped entries as one count, not one line each. Never use `extractall`; write accepted regular files yourself with `O_EXCL | O_NOFOLLOW`. `registry/utils/branding_writer.py` is the worked example.

## Deployment surface & insecure-by-default config

- Database image migrations require explicit bootstrap intent and a verified snapshot of a stopped source. Database reachability and `PG_VERSION` do not establish restore completion. Commit the restore receipt with the restored data before admitting traffic, retain interrupted data, and refuse a changed intent until an operator resolves the interruption.
- For a reused PVC on SELinux nodes, allow kubelet to relabel the volume and enforce read-only access at the consuming container's volume mount. Setting the PVC source itself read-only can preserve another pod's security label and deny access despite correct Unix permissions. Verify both checksum stability and read-only container access after transfer.
- Recheck retained database-directory permissions after a Kubernetes volume mount. `fsGroup` may add group-write bits that PostgreSQL rejects. Narrow only the owned, non-symlink data directory before startup; never use recursive permissive chmod or weaken the database's ownership checks.
- Treat configured database and role names as data at every boundary. Validate their supported format before initialization, preserve their exact spelling, pass them through quoted environment arguments, and use identifier-aware SQL formatting. A successful bootstrap receipt does not authorize changing the database identity on retained storage; verify the configured owner and role before startup. Migration overlays must not override an operator's chosen names with example defaults.
- Verify initializer authentication without a terminal on the shipped image. A piped password does not prove that a CLI reads stdin. Run administrator reconciliation separately from server readiness so stale bootstrap credentials cannot restart healthy pods.
- Pin the IdP's public URL across server hostname settings, nginx headers and issuer validation. Keep internal signing-key transport separate from public issuer identity, and exercise HTTP/HTTPS listeners and path-prefixed deployments together.
- Change the signed claim name when changing authorization-claim semantics. New Keycloak full paths use `mcpgw_group_paths`; readers select it by presence and normalize exactly one slash, while old `groups` strings keep their meaning. Never normalize an old flat token as a new path token: a literal `/registry-admins` name would become privileged. Empty or malformed new claims must not fall back to legacy data. Check all mapper writers and inherited claim emitters, and refuse colliding group paths before conversion.
- Verify realm-policy provider support before writing configuration and read back required controls. Apply DCR scope, protocol-mapper and privileged-default-role limits to anonymous and authenticated registration. A DCR-off sweep disables unlisted clients by default; use an exact-ID keep-list and set the acknowledgement to false to stop for review; invalidate non-built-in registration tokens and document that existing access tokens survive until expiry.
- Keep CIMD metadata client-ID hosts separate from callback hosts. Require public HTTPS fetches for metadata, JWKS and subsequent client URLs; loopback callback entries never authorize a server-side fetch. Enable the server feature and realm policy separately. On disable or vendor withdrawal, revoke persisted clients before removing the gateway-owned CIMD policy/profile, while preserving unrelated policy configuration.
- **Publish sensitive ports on loopback, not `0.0.0.0`.** In compose/dev stacks,
  bind datastores, vaults, IdP admin ports, and backend services to `127.0.0.1:`;
  only the intended front door (nginx 80/443) listens on all interfaces.
- **Never ship a working default for a required secret.** Use `${VAR:?message}`
  so the stack fails fast, and reject known-weak literals in a preflight
  validator. An active `PASSWORD=admin` in `.env.example` (vs a blank/commented
  placeholder) seeds real deployments with the weak value.
- **Harden a shared secret on EVERY reference, not just the container that owns
  it.** A vault's root token and every client that authenticates with the same
  token must both be `${VAR:?}` — if the owning service fails fast but a client
  env still says `${VAR:-dev-root-token}`, the weak literal is back (and the
  client silently can't reach the strong-token service). Grep every occurrence of
  the variable across all compose files when you harden one.
- **A fail-fast `${VAR:?}` needs a matching generator, or the standard entrypoint
  dead-ends.** If `build_and_run.sh` (or equivalent) doesn't auto-generate the
  now-required secret into `.env`, a fresh run aborts at compose-up. Add a
  generator block (idempotent: only when missing/empty; never clobber an
  operator value) for every secret you make required.
- **A non-empty `.env.example` placeholder passes `${VAR:?}` presence but is still
  a known credential.** Either ship the placeholder BLANK (so `:?` catches the
  copy-verbatim deploy) or add the exact placeholder string to the preflight
  denylist. Match the denylist CASE-INSENSITIVELY — an exact-match check is
  trivially dodged by a case-mutated copy (`Change-Me-...`).
- **No secrets as Docker build `ARG`s** — they persist in image history. Inject at
  runtime.
- **A credential reaches a container through a secret reference, never as a plain environment value.** A plain value is stored in the workload definition, which far more principals can read than the secret itself. On ECS, an `environment` entry sits in the task definition, readable by anyone with `ecs:DescribeTaskDefinition`; use `secrets` with `valueFrom` pointing at Secrets Manager or an SSM `SecureString`, so the task definition holds only the ARN. On Kubernetes, use `valueFrom.secretKeyRef`, never `value:`, because the Deployment spec is readable more widely than Secrets. In CDK, a value written into a template's `SecretString` or container env is also readable through `cloudformation:GetTemplate`. An empty optional credential injects nothing, rather than an empty secret. To audit a surface, list every variable marked `sensitive` (Terraform) or every secret-like value (Helm) and confirm none feeds a plain env entry: #2069 found 14 that did in Terraform.
- **Don't bind-mount broad credential dirs** (e.g. `~/.aws`) into a
  network-facing container by default; mount the single needed file or use a
  scoped role.
- **Pin image tags; never `:latest`.** And raise dependency floors above known
  CVEs even when a lockfile currently mitigates — off-lock installs are exposed;
  prefer consolidating on one library over carrying a redundant vulnerable one.
- **Sweep EVERY manifest for a floor, not just the one in the finding.** The same
  dependency is often declared in the root project, each sub-project, and the
  Lambda/ops `requirements.txt` — a floor patched in one can stay vulnerable in
  another (e.g. `aiohttp>=3.14.0` in auth_server while the root still says
  `>=3.8.0`). Grep the dependency name across all manifests and raise every
  occurrence. Floor to the *first patched release* that clears the CVE, not the
  newest version — a floor bump is a security minimum, not a version chase.
- **A removed vulnerable dependency needs a regression guard that covers every
  manifest AND lockfile.** A test that only asserts absence in one sub-project
  lets the library reappear via the root or another sub-project uncaught.
  Parametrize the guard over all `pyproject.toml`/`requirements.txt` and all
  `uv.lock` files, and scan every source tree for the import.
- **Regenerate lockfiles with the project's own tooling, not a bare `uv lock`.**
  This repo uses `make uv-update-locks`, which stamps the `[options] exclude-newer`
  quarantine header on every lock; a raw `uv lock` drops that header (and bumps
  the revision format), producing an inconsistent, non-reproducible lockfile. Do
  not run `uv run` between relock and commit — it re-resolves the root lock against
  the older committed cutoff and silently strips the freshly-written header.
- **Pass the release cutoff to npm and validate the generated lockfiles.** `make npm-update-locks` passes the seven-day
  cutoff to `npm update` through `--before` and checks each lockfile with a dry run of `npm ci`. If an npm update or
  check fails, the weekly workflow discards the npm batch and can still publish the uv updates.
- **A dangerous operational toggle** (disabling TLS, wiping data) must require an
  explicit acknowledgement flag AND a fail-closed environment guard (e.g.
  localhost-only). Setup scripts must force credential rotation (`temporary:
  true`) and never grant privileged scopes to anonymous dynamic client
  registration.
- **IAM policies: least privilege, no wildcard Action or Resource.** Scope
  `Action` to the exact operations the code actually calls (grep the client) and
  `Resource` to specific ARNs (or an account/region-pinned pattern), never `*`.
  Gate cross-account `sts:AssumeRole` behind an explicit configured role-ARN list
  that defaults empty (fail closed — no trust when unset). Keep IaC surfaces
  (Terraform + CDK) in parity.

## Availability (DoS) & audit

- **Rate-limit at the inbound edge, not the shared internal dependency.** When
  many authenticated locations fan out to one internal subrequest (e.g. nginx
  `auth_request /validate`), bound the request rate on the inbound edge locations
  — never on the internal target (that throttles legitimate auth). Cover exact-
  match locations that don't fall through to a prefix, and any dynamically-
  generated location blocks. Apply it at the layer common to ALL deployment modes
  (nginx `limit_req`/`limit_conn`), since infra WAFs are topology-specific and
  often default-off. Rate-limit-classifier maps key off the normalized `$uri`
  with a fail-safe empty default (a miss only broadens coverage). Choose generous
  defaults + burst so normal bursty clients aren't broken.
- **Audit must be durable by default and attributable.** If audit is enabled but
  no durable sink is available, fail closed at startup (loud opt-out for dev), and
  emit a distinct CRITICAL log if a record is dropped at runtime (don't fail the
  request — that's a self-DoS). Internal-service actions must be attributable to a
  specific actor (per-instance/per-purpose `sub`), not a shared service identity.
  Tamper-evidence (append-only / HMAC chain) is best served by an immutable
  external store — infra, deferrable. **Run the durable-sink guard in EVERY
  process that initializes an audit logger, not just the main app's startup.** A
  multi-process deployment (registry + auth-server) can have a second process
  that builds its own audit sink lazily (e.g. the auth-server token-mint logger)
  — if that path swallows the sink-init exception and degrades to a
  drop-everything logger, the most forensically critical records (token issuance)
  vanish silently while the main process looks healthy. Call the same
  fail-closed guard where each logger is constructed, re-raise past any generic
  `except`, and prime it at that process's startup so it fails to boot rather
  than lazily on first use.
- **Client IP for audit/attribution: derive from a non-spoofable source, and
  scope the ASGI proxy-header trust to the real peer.** The left-most
  `X-Forwarded-For` entry is fully client-controlled — never use it. Resolve via
  the shared `get_client_ip()` (`registry/utils/request_utils.py`): prefer nginx's
  `X-Real-IP`, else the `TRUSTED_PROXY_HOPS`-th entry counted from the RIGHT (the
  hop a trusted proxy appended), else the direct socket peer; validate every
  candidate as a well-formed IP and fail toward the peer. `X-Real-IP` is
  trustworthy only because nginx overwrites it: on a route nginx never proxies
  (the auth server's `POST /admin/federation-token`, reached directly on its
  own port) it holds whatever the caller sent, so attribute those calls by the
  socket peer (`request.client.host`) instead. Separately, the ASGI
  server's own forwarded-header trust must be scoped to the actual upstream:
  launch uvicorn with `--forwarded-allow-ips` set to the real peer (loopback
  `127.0.0.1,::1` when nginx sits in the same pod/container), **never `*`**. With
  `*`, uvicorn's `ProxyHeadersMiddleware` overwrites `request.client` with the
  left-most (spoofable) XFF entry, poisoning the direct-peer fallback in
  `get_client_ip()` and any other code that reads `request.client`. This is
  defense-in-depth for the resolver above (which already ignores the left-most
  entry) — but the two must agree, or a code path that falls through to
  `request.client` silently trusts a forged value. Scoping to loopback is safe:
  the real client IP still arrives via `X-Real-IP`, and scheme/HTTPS detection
  reads the `X-Forwarded-Proto` header directly (not uvicorn's scheme rewrite), so
  OAuth redirect construction is unaffected.
- **Generated internal auth locations must render their marker secret at the final interpolation site.** A template
  placeholder replacement performed before dynamic location blocks are appended does not expand placeholders inside
  those later blocks. If an internal `/validate` hop sends the literal marker instead of the configured
  `AUTH_SERVER_NGINX_MARKER_SECRET`, auth-server correctly refuses to mint a backend-bound token and every virtual
  backend call fails after ingress authentication. Render the validated config value when constructing the dynamic
  block, and verify the fully rendered nginx config contains no marker placeholder in any `/validate` caller. Do not
  disable the marker check to make routing work.
- **Virtual backend authorization must preserve the ingress resource binding while checking a separate backing grant.**
  An internal Lua subrequest to `/validate` rewrites the requested URL and JSON-RPC body to the selected backing server;
  a token bound to the virtual resource cannot be reclassified as a backing-server token. Carry the original virtual URI
  only in an nginx-generated header from the internal backend-auth location, clear any client-supplied copy in every
  normal `/validate` location, and require the configured nginx marker and resolved upstream before honoring it. Check
  the real rewritten backing method/tool against the user's backing scopes independently. A direct backing request with
  a virtual-bound token must still fail.
- **A registered MCP path is not a transport suffix, and an origin is not a credential destination.** A valid server may
  be named `/peer/mcp`; stripping `mcp` after `/validate` has resolved that registered path makes the token and vend
  point at `/peer` instead. Sign the exact registered path and route mode from nginx-controlled values, and force-set
  them separately on both `/validate` and `/mcp-proxy` hops. For pinned versions, sign the selected stored version ID
  and exact outbound endpoint; resolve the same active/version document when vending, and compare against exact
  write-time credential bindings. An origin-only comparison can silently put the active version's token on another path.
  Version selection lives in each registration's own nginx location, never in a shared map (see "An authorization binding must mirror the routing decision").
- **An nginx `auth_request` subrequest does NOT inherit the parent location's
  `proxy_set_header` directives.** Headers the outer location sets for its own
  `proxy_pass` (e.g. `X-Real-IP $remote_addr`, a sanitized `X-Forwarded-For`) are
  absent on the `/validate`-style subrequest unless set again INSIDE the
  subrequest's own `location` block. A subrequest with `proxy_pass_request_headers
  on` therefore forwards the raw, client-supplied headers verbatim to the auth
  backend — so the backend can see a spoofed `X-Forwarded-For` even when the outer
  location "sanitized" it. When an auth/validate backend derives a client IP or
  any trusted value from headers, set (and overwrite) those headers explicitly in
  the subrequest's `location` block; do not assume outer-block sanitization
  reaches it. Corollary for reviewers: a `1.2.3.4:0` line in the ASGI *access log*
  proves `request.client` was set from a forged header, but says NOTHING about the
  *audit* value — those come from two different resolvers; check the durable audit
  record before concluding a spoof succeeded.

## Canonical helpers — use these, never reinvent or copy-paste

There is exactly ONE blessed implementation per concern. Before writing a new
outbound HTTP call, auth gate, redaction, or secret check, use the helper below.
A hand-rolled or copy-pasted variant is how these vulnerabilities get reopened —
the drift between copies is the hole.

- **Outbound HTTP from any user/registry/federation-controlled URL →
  `registry/utils/url_guard.py`.** Never construct a bare `httpx.Client` /
  `httpx.AsyncClient` (or a third-party SDK client) for such fetches. Use
  `guarded_client(profile=...)` / `guarded_async_client(profile=...)` — they
  validate + pin the resolved public IP inside the transport (rebinding-safe,
  re-validated per redirect). IP category policy plus literal/tunnel unwrapping
  live in `registry/utils/url_guard.py`; URL identity uses
  `normalize_url_identity()`, and safe URL logging uses
  `registry.common.log_redaction.redact_url()`. A credential the gateway
  attached is scrubbed from the response with
  `registry/common/response_redaction.py` (`secret_forms`, `redact`,
  `StreamRedactor` for streamed bodies). Dot segments in a URL path go
  through `path_escapes_base()`, and a caller sub-path appended to a pinned
  upstream goes through `decoded_subpath_reject_reason()`. Pick the profile:
  `SKILL_PROFILE` (skill/doc fetches), `PROXY_PROFILE` (server/agent targets,
  including the auth server's MCP proxy hop via `proxy_profile_for_mcp_hop`),
  `FEDERATION_PROFILE` (credentialed federation), or the HTTPS-only empty-
  allowlist `CREDENTIALED_OAUTH_PROFILE` (client-secret/refresh/assertion token
  endpoints). An `httpx2` client (the MCP SDK) takes `GuardedHttpx2AsyncTransport`
  from `registry/utils/url_guard_httpx2.py`. Validate at
  registration with `validate_proxy_pass_url()` / `validate_agent_url()` /
  `validate_server_path()`; reject nginx metacharacters with
  `contains_nginx_metacharacters()`. Internal targets are opt-in via
  `SSRF_ALLOWED_HOSTS` / `SSRF_ALLOWED_CIDRS`, default deny. (Legacy
  `ard_net_guard.py` is only an ARD HTTPS/same-root-domain policy wrapper and
  delegates all URL/IP/DNS classification to `url_guard`; actual ARD fetches use
  `guarded_client`. Do not add independent DNS/IP classifiers or ad-hoc
  `_is_safe_url` variants.)
- **Pooled egress clients carry no request state →
  `shared_guarded_async_client()` / `shared_plain_async_client()` in
  `registry/utils/url_guard.py`.** One pooled client serves every request and
  user in the process, so a header, `auth`, cookie, event hook or base URL
  stored on it would be sent on another user's request. The pooled class
  (`_PooledAsyncClient`) refuses those assignments, refuses in-place edits to
  its default headers, never stores a cookie and cannot have its cookie jar
  replaced, and raises on `async with`, because leaving the block would close
  the pool for every other caller. Pass credentials and the timeout per
  request (`client.get(url, headers=..., auth=..., timeout=...)`). A caller
  that needs its own defaults builds a dedicated client; it never changes a
  pooled one.
- **Outbound HTTP to an operator-configured target →
  `shared_plain_async_client(verify=...)`, or `shared_plain_client(verify=...)`
  from synchronous code, in `registry/utils/url_guard.py`.** For targets that
  come from deployment config and may be in-cluster or private (the auth
  server, Keycloak, the metrics service, a hosted IdP's admin API), where the
  SSRF guard would deny the address by design. Never use them for a URL a user,
  registrant or federation peer supplied. They route public targets through
  the forward proxy when `EGRESS_FORWARD_PROXY_ENABLED` is on and dial
  everything else direct. Pass a private CA as an `ssl.SSLContext` built once
  per process, because the pool is keyed by the `verify` value. Do not
  construct a bare `httpx.Client`/`httpx.AsyncClient` or call `requests` for
  these targets. Catch errors and annotate with the names `url_guard`
  re-exports (`HTTPError`, `HTTPStatusError`, `RequestError`,
  `TimeoutException`, `ConnectError`, `TransportError`, `InvalidURL`,
  `HTTPResponse`, and the annotation-only `AsyncHTTPClient`/`HTTPClient`), so
  the calling module needs no httpx import of its own.
- **Cloud instance and task metadata → `instance_metadata_client()` /
  `instance_metadata_async_client()` in `registry/utils/url_guard.py`.** They
  dial direct and never read the proxy environment, because the metadata
  addresses are link-local and the AWS endpoints return credentials over plain
  HTTP. They refuse any host other than the metadata services, store no
  cookies, and follow no redirects.
- **Credential/header builders → self-guard on the exact destination.** Validate
  with the entity-bound profile before reading/decrypting any configured header;
  on missing or rejected destinations return protocol/session headers only.
- **State-changing endpoint CSRF → `registry/auth/csrf.py`.** Add
  `Depends(verify_csrf_token_flexible)` (or `verify_csrf_token_header_only`) to
  every mutating route. Don't invent per-router CSRF logic; match the dependency
  every other router uses. **Apply it UNIFORMLY across the ENTIRE session-auth
  mutation family, not just the reported route** — a per-route dependency is
  trivial to forget on a new endpoint, so grep the whole family (every
  `@router.(post|put|patch|delete)` handler that depends on the session-cookie
  auth dependency — `enhanced_auth` AND `nginx_proxied_auth`, which falls back to
  the cookie — and mutates state) and close every gap. `verify_csrf_token_flexible`
  correctly NO-OPS for a caller with no session cookie at all (Bearer/CLI), so it
  is safe to add to a route even if some callers are non-browser. A request that
  carries the session cookie, even a duplicated one or one that does not
  resolve, gets a 403 unless it presents the token of the session it resolves
  to: skipping CSRF because the registry could not read a session rests on
  `/validate` agreeing, and a transient store error breaks that. It reads the
  token from the `X-CSRF-Token` header OR a `csrf_token` form field, so a
  JSON-body route works fine via the header. Skip only routes authed purely by
  `validate_internal_auth` / internal-token (not browser/cookie surfaces).
- **Cookie-authenticated proxy requests → `registry/common/request_origin.py`.** A browser attaches the session cookie to a request any site makes, and an MCP client cannot send a CSRF token. So every MCP, virtual, agent and proxy request authenticated by the cookie goes through `origin_refusal()` at `/validate` (`_refuse_cross_origin_cookie_request` in `auth_server/server.py`), before any scope check or token mint. Trusted origins come only from configuration (`AUTH_SERVER_EXTERNAL_URL`, `REGISTRY_URL`), never from `Host` or `X-Forwarded-*`. A missing `Origin` passes only on GET/HEAD/OPTIONS; `null`, malformed and foreign values always fail. Parse an origin with `normalize_origin()`, the same parser the CORS allowlist uses (#1996).
- **Internal service-to-service auth → `registry/auth/internal.py`.**
  `generate_internal_token()` to mint, `validate_internal_auth` /
  `validate_internal_session_secret` as the route dependency. Internal tokens are
  a distinct trust class from user tokens — do not hand-roll JWT checks that
  accept both.
- **Signing-secret validation → `registry/common/secret_key.py`**
  (`validate_secret_key` / `validate_signing_secret`). Any new secret that signs
  or seals must go through it (fail-closed: missing/weak/short). *(Arrives with
  the secret-key-hardening change; until merged, that module lives on that
  branch.)*
- **Backend-URL / authz-config redaction on reads →
  `registry/services/visibility.py`.** Use the shared access check
  (`user_can_access_*_from_doc`) and the shared redaction decision + field
  stripper for every read that serializes a server/agent entity — not a
  per-endpoint reimplementation. *(The redaction helpers arrive with the
  readonly-info-disclosure change; the access helpers are already on main.)*
- **Frontend dynamic URLs → the shared `isSafeUrl` / `SafeLink`
  (`frontend/src/utils/safeUrl.ts`, `frontend/src/components/SafeLink.tsx`).**
  Never bind a server/federation-supplied value straight into `href` /
  `window.open` / a markdown link. *(Arrives with the frontend-xss-hrefs change.)*
- **Privileged outbound TLS →** trust private certs via an explicit CA-bundle env
  var, never `verify=False`. `guarded_client`/`guarded_async_client` take
  `verify=` and default it to `True`.
- **Log redaction → `registry/common/log_redaction.py`** (`redact_headers`,
  `redact_mapping`, `redact_url` for a single URL string) and, for OIDC identity,
  `safe_identity_summary()` in
  `auth_server/server.py`. NEVER log a raw header dict, a request/response body
  dict, a `user_context`, `updates`, or decoded id_token claims — route it
  through the redactor (masks any `*token*`/`*secret*`/`*credential*`/auth/cookie
  key) or log identifiers/counts only. This is the exact pattern that gets
  re-introduced by a casual `logger.info(request.headers)` — reuse the helper.
  *(Arrives with the sensitive-logging change; the header redactor also has a
  sibling in `registry/utils/request_utils.py::redact_sensitive_headers`.)*
- **Writing a credential to a file → create it owner-only and atomically:**
  `os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)` then `fdopen`.
  Never `open()`-then-`chmod` (a readable window), never the process umask,
  never print a minted secret (even a prefix) to stdout — write it to a 0600
  file and print the path. *(Applied in the cli-secret-hygiene change; candidate
  for a shared `write_secret_file()` helper.)*
- **Never pass a secret as a subprocess command-line argument.** argv is
  world-readable via `ps` / `/proc/<pid>/cmdline` to any local user for the life
  of the child. Hand it to the child via `env=` (a name-only reference like
  `MCP_SCANNER_LLM_API_KEY`) or stdin. When an unavoidable third-party tool only
  accepts the secret on argv, keep it off every hop you control and record the
  external constraint as a scoped residual (see FOLLOWUPS F-19/F-20).
- **CSV export → neutralize formulas with the shared helper.** Server: `_csv_safe` in `registry/audit/routes.py`. Browser: `csvSafe` / `processCsvCell` in `frontend/src/utils/csvSafe.ts`, passed as AG Grid's `processCellCallback`.
- **Serving a file from an operator-supplied folder → `read_branding_file` pattern** in `registry/utils/branding_files.py` (single descriptor, `O_NOFOLLOW`, post-open inode check). Do not return a path for `FileResponse` to open later.

When you add a NEW canonical helper, list it here so the next agent reaches for
it instead of rebuilding it.

## Cross-cutting habit

**When you fix a finding, grep for the same pattern repo-wide before closing.**
Almost every finding has siblings the report didn't list — extra fetch sinks,
extra unowned endpoints, extra log sites. The root-cause fix plus a repo-wide
sweep beats patching the single reported line.
