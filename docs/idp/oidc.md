# Generic OpenID Connect Setup Guide

`AUTH_PROVIDER=oidc` connects the registry to any identity provider that implements [OpenID Connect Discovery 1.0](https://openid.net/specs/openid-connect-discovery-1_0.html) and has no dedicated provider here. You give it an issuer and a client; every endpoint, the signing keys and the token endpoint client authentication method come from the issuer's discovery document.

Use a dedicated provider (Keycloak, Entra ID, Okta, Auth0, Cognito, PingFederate) when there is one for your IdP. They manage users and groups from the IAM pages and know each IdP's quirks. The generic provider does neither: it signs people in, validates their tokens, maps their groups to registry scopes and performs `obo_exchange` token exchange. Users and groups are managed in the IdP itself.

## What the IdP must provide

- A discovery document at `<issuer>/.well-known/openid-configuration` whose `issuer` is exactly the issuer you configure, over https.
- `authorization_endpoint`, `token_endpoint`, `jwks_uri` and `userinfo_endpoint`. `end_session_endpoint` is optional; without it, logout is local only.
- Token endpoint client authentication with `client_secret_basic` or `client_secret_post`. If `token_endpoint_auth_methods_supported` is absent, `client_secret_basic` is used, as RFC 8414 specifies. `private_key_jwt` and mutual TLS are not supported.
- Asymmetric token signatures (RS256, ES256 or PS256 by default).
- Access tokens as JWTs whose `aud` names the gateway (see [Audiences](#audiences)). Opaque access tokens cannot be validated.
- A groups claim that is a JSON array of strings (or one string for a single group), in the id_token, the UserInfo response, or the access token for API callers.
- For `obo_exchange`: the RFC 8693 token exchange grant at the token endpoint.

## Variable reference

| What it is | `.env` (Docker Compose) | Helm value | Default |
|---|---|---|---|
| Active provider switch | `AUTH_PROVIDER=oidc` | `global.authProvider.type: oidc` | |
| Show login button | `OIDC_ENABLED=true` | set by the chart | `false` |
| Issuer | `OIDC_ISSUER` | `auth-server.oidc.issuer`, `registry.oidc.issuer` | required |
| Client id | `OIDC_CLIENT_ID` | `auth-server.oidc.clientId`, `registry.oidc.clientId` | required |
| Client secret (**secret**) | `OIDC_CLIENT_SECRET` | `auth-server.oidc.clientSecret` or `auth-server.oidc.clientSecretExistingSecret` | required |
| M2M client id | `OIDC_M2M_CLIENT_ID` | `auth-server.oidc.m2mClientId` | unset (M2M off) |
| M2M client secret (**secret**) | `OIDC_M2M_CLIENT_SECRET` | `auth-server.oidc.m2mClientSecret` or `auth-server.oidc.m2mClientSecretExistingSecret` | unset |
| Allowed audiences | `OIDC_ALLOWED_AUDIENCES` | `auth-server.oidc.allowedAudiences`, `registry.oidc.allowedAudiences` | the gateway's canonical resource URL |
| Groups claim | `OIDC_GROUPS_CLAIM` | `auth-server.oidc.groupsClaim` | `groups` |
| Username claim | `OIDC_USERNAME_CLAIM` | `auth-server.oidc.usernameClaim` | `preferred_username` (then `sub`) |
| Email claim | `OIDC_EMAIL_CLAIM` | `auth-server.oidc.emailClaim` | `email` |
| Login scopes | `OIDC_SCOPES` | `auth-server.oidc.scopes` | `openid profile email` |
| Signing algorithms | `OIDC_ALLOWED_ALGS` | `auth-server.oidc.allowedAlgs` | `RS256 ES256 PS256` |

Terraform/ECS and CDK do not wire these variables yet. On those surfaces, set them as extra environment on the registry and auth-server tasks until they do.

In the umbrella Helm chart, the client secrets you set under `auth-server.oidc` are written to the shared `oauth-provider-secret`, which both pods read. Prefer `clientSecretExistingSecret` in production so the secret is not in your values file.

## Setting up the client at the IdP

Register one confidential client for the gateway:

- Grant type: authorization code, with PKCE (the gateway always sends an S256 challenge).
- Redirect URI: `https://<gateway-host>/oauth2/callback/oidc`.
- Post-logout redirect URI: `https://<gateway-host>/login` (only if the IdP supports RP-initiated logout).
- Scopes: those in `OIDC_SCOPES`, plus whatever your IdP needs to emit the groups claim.
- Access token format: JWT, with the gateway's audience in `aud`.
- If you use `obo_exchange`, allow this client the token exchange grant, and allow it to request tokens for each MCP server's resource or audience.

For headless callers (agents, CI), register a separate client-credentials client and set `OIDC_M2M_CLIENT_ID` and `OIDC_M2M_CLIENT_SECRET`. The web client's credentials are never used for client credentials.

## Audiences

The gateway accepts an access token only when its `aud` contains one of `OIDC_ALLOWED_AUDIENCES`. When that is empty it accepts the gateway's canonical resource URL: the `resource` the registry publishes at `/.well-known/oauth-protected-resource`, built from `AUTH_SERVER_EXTERNAL_URL` or `REGISTRY_URL` with no trailing slash. An MCP client that follows the MCP authorization spec requests a token for that resource (RFC 8707), so an IdP that honours the `resource` parameter issues a token the gateway accepts with no extra configuration.

The trailing-slash form of that URL is accepted too. The gateway-wide resource is a bare origin, and a client that parses it as a URL (the MCP TypeScript SDK, used by Claude Code, among them) sends `resource=https://gateway.example.com/`. An IdP that matches resource names exactly needs an API registered under the name the client sends; register both forms if you are not sure which your clients use.

Every server uses the gateway-wide resource under this provider, `obo_exchange` servers included. Other providers give an `obo_exchange` server its own protected resource metadata with a per-server resource, but this provider accepts only the gateway's own audience, so the user signs in once for the gateway and the exchange names the backend. `PER_SERVER_PRM_ALL_PROVIDERS` is not supported with this provider.

If your IdP names APIs by an identifier instead (an API name, a client id), configure the IdP to put the gateway's identifier in `aud`, and list that identifier in `OIDC_ALLOWED_AUDIENCES`.

Keep this list to values that mean "this gateway". A token whose audience is a different API at the same IdP is refused, and `obo_exchange` refuses to forward a token that carries any of these audiences.

## Groups and scopes

Groups reach the registry only through the token. On browser login, the groups come from the verified id_token. If the id_token does not carry `OIDC_GROUPS_CLAIM`, the auth server reads it from the UserInfo response, and only when UserInfo's `sub` equals the id_token's. For API callers, the groups come from the access token.

The claim is a JSON array of strings. Many IdPs emit a claim with one value as a plain string and only use an array when there are several, so a plain string is accepted as one group name. It is never split on spaces or commas. Any other shape (a number, an object, an array holding something other than strings) denies the login.

Map group names to registry permissions in **IAM > Groups** by creating each group with "Create in identity provider" unchecked (a local-only group), named exactly as the IdP emits it. Creating a group "in the identity provider" fails with HTTP 501 because this provider does not manage the IdP.

## What the IAM pages do

The generic provider has no admin API to call, so it fails closed:

- The Users tab lists no IdP users. Users exist only in the IdP.
- The Groups tab lists the registry's own groups.
- Creating users, creating groups in the IdP, changing a user's groups and creating service accounts all return HTTP 501 and change nothing.
- Deleting or editing a group changes the registry's copy only; the IdP never held it.
- The last-admin safety check counts admins from the registry's own records, as it does for PingFederate.

## Token exchange for MCP servers (`obo_exchange`)

With `egress_auth_mode: obo_exchange`, the gateway exchanges the caller's access token at the IdP for a token audienced to the MCP server, and forwards that token instead. The request is RFC 8693:

- `grant_type=urn:ietf:params:oauth:grant-type:token-exchange`
- `subject_token` is the caller's access token, `subject_token_type` and `requested_token_type` are `urn:ietf:params:oauth:token-type:access_token`.
- When `egress_oauth.target_audience` is an https URL, it is sent as `resource` (RFC 8707). Use the MCP server's own resource URL, the `resource` from its protected resource metadata. When the target is a bare identifier, it is sent as `audience`.
- `scope` is sent only when `egress_oauth.scopes` is set. With this provider, plain scope names such as `orders.read` are allowed, because the target is carried in `resource` or `audience`.
- The gateway authenticates with `OIDC_CLIENT_ID` and `OIDC_CLIENT_SECRET`, using the method from discovery.

Before forwarding, the gateway verifies the returned token against the IdP's JWKS (allowed algorithms, exact issuer, expiry) and requires that:

- its `aud` contains the target;
- its `sub` equals the caller's `sub`, so a token for another user is refused;
- its `aud` contains none of `OIDC_ALLOWED_AUDIENCES`, so the MCP server cannot replay it against the gateway.

Registration rejects a target that is the gateway's own client id, the registry URL or one of `OIDC_ALLOWED_AUDIENCES`, an `http://` URL, or an https URL with a query, fragment or user info. Microsoft Graph, ARM and Key Vault are always rejected. `EGRESS_OBO_ALLOWED_AUDIENCES`, when set, is the complete list of allowed targets.

## Security properties

- The signature is verified before any claim is read. `none` and HMAC algorithms are refused even if listed in `OIDC_ALLOWED_ALGS`, since the key comes from a public JWKS.
- `iss` must equal `OIDC_ISSUER` exactly. A trailing slash counts.
- id_tokens are checked for audience (the client id), nonce, expiry and, when they have several audiences, `azp`.
- Discovery and the JWKS are cached per issuer. An unknown `kid` triggers at most one JWKS refetch a minute, so a key rotation is picked up without letting forged `kid` values cause a fetch per request.
- No secret, token or group name is written to the log.

## Troubleshooting

| Symptom | Likely cause |
|---|---|
| Auth server exits at startup with `OIDC discovery issuer does not match OIDC_ISSUER` | `OIDC_ISSUER` differs from the discovery document's `issuer`, often by a trailing slash. |
| Login fails with "Invalid OIDC groups claim" | The groups claim is neither a string nor a JSON array of strings (a number, an object, or an array holding something else). |
| API calls get 401 with a valid token | The token's `aud` is not in `OIDC_ALLOWED_AUDIENCES`, or the token is signed with an algorithm outside `OIDC_ALLOWED_ALGS`. |
| `obo_exchange` fails with "client authentication method is not supported" | The IdP lists only methods other than `client_secret_basic` and `client_secret_post`. |
| `obo_exchange` fails with "this gateway itself would accept" | The IdP added a gateway audience to the exchanged token. Restrict the token exchange so it issues only the requested resource. |
