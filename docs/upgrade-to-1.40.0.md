# Upgrading to 1.40.0: Keycloak Client Registration

Start here if your deployment uses Keycloak (`AUTH_PROVIDER=keycloak`) and runs a release before 1.40.0. Release 1.40.0 changes how MCP clients register with Keycloak. Read this page before you run the Keycloak setup scripts or run `helm upgrade`, because those steps disable clients and a disabled client does not come back on its own.

If you use Cognito, Entra ID, Okta, Auth0 or PingFederate, only the [group-claim fixes for other identity providers](#other-identity-providers) apply to you.

## What changes

| Change | When it takes effect | What you notice |
|---|---|---|
| Keycloak moves from 25.0 to 26.8.2 | First start of the new Keycloak container | Keycloak migrates its database once, and the migration cannot be undone. |
| On ECS, Terraform creates Keycloak only when it is the login provider | The first `terraform apply` of 1.40.0 | If ECS signs users in through Cognito, Entra ID, Okta, Auth0 or PingFederate, the apply deletes the Keycloak service, load balancer and CloudFront distribution. The Keycloak database stays. |
| Dynamic Client Registration (DCR) is off by default | The next setup run (on Helm, every `helm upgrade`) | MCP clients can no longer register themselves with Keycloak. |
| Setup disables clients it does not recognize | The next setup run with DCR off | Claude Code, Cursor, VS Code and similar tools that registered earlier stop working when their current token expires. |
| Setup invalidates registration access tokens | The next setup run | A client can no longer use its old registration token to update itself. |
| Setup removes Keycloak's stock `address`, `phone` and `microprofile-jwt` scopes from clients | The next setup run | Nothing, unless an application read those claims. |
| Setup stops for review on clients with gateway scopes | The next setup run | The run fails and lists clients holding scopes such as `mcp-servers-unrestricted/read`. |
| Group memberships move to a new token claim, `mcpgw_group_paths` | The next setup run | Users in a subgroup lose access granted by the subgroup's short name (details below). |
| Setup adds the `sub` mapper to the `basic` scope when it is missing | The next setup run | Realms created before Keycloak 25 can lack it. Without `sub` in tokens, the gateway cannot find a user's saved API keys, and per-user tools fail with "No API key". Users signed in before the fix must sign in again. |
| Password login on `mcp-gateway-web` is turned off | The next setup run | Scripts that log in with a username and password through `mcp-gateway-web` fail. |
| Public clients must use PKCE with `S256` | The next setup run | Clients that send no PKCE challenge, or a plain one, are refused. |
| The implicit flow, hybrid flows and the password grant are refused for every client in the realm | The next setup run | A client registered with those flows can no longer use them, and a custom client that signs in users with the password grant fails. Move user sign-in to the authorization code flow and scripts to a service account with client credentials. For a one-off user token, sign in to the registry UI and use **Get JWT Token**. |
| Client ID Metadata Documents (CIMD) are available, off by default | When you turn them on | MCP clients from trusted hosts can sign in without registering. |
| DocumentDB group lookup on Keycloak covers only service-account tokens | As soon as the new auth server starts | A user token never receives the groups of an `idp_m2m_clients` record. |

### Group names in subgroups

Before 1.40.0, Keycloak sent a user in `/team/registry-admins` as `registry-admins`, the same as a top-level member. From 1.40.0 that user arrives as `team/registry-admins`. A group mapping for `registry-admins` matches top-level members only. If you grant access through subgroups, add mappings for the full path (`team/registry-admins`) before you run setup.

## What happens if you do nothing

On Docker Compose, Podman Compose and Amazon ECS, the realm stays as it is until someone runs `init-keycloak.sh` or `upgrade-realm-for-dcr.sh`. Existing clients and DCR keep working. The new Keycloak version and the auth-server change still apply on restart.

On Helm, the `keycloak-configure` Job runs setup after every `helm upgrade`. Upgrading with the default values turns DCR off and disables unrecognized clients during the upgrade itself. Set your values before you upgrade (see [Helm](#kubernetes-helm)).

The registry prints a notice at startup on every Keycloak deployment, pointing to this page.

## Decide how MCP clients will sign in

Choose one of these before you upgrade:

- **CIMD.** The MCP client presents an HTTPS URL that describes it, and Keycloak accepts clients only from the hosts you list in `CIMD_TRUSTED_DOMAINS`. Nothing is stored per client, so leftover registrations cannot pile up. The default hosts are `vscode.dev`, `code.visualstudio.com`, `claude.ai`, `127.0.0.1` and `localhost`.
- **DCR.** Clients register themselves and Keycloak stores each one. Release 1.40.0 limits which scopes and claim mappers a registration can request.
- **Neither.** Only clients you create yourself (the web client, service accounts, `mcp-gateway-ide`) can sign in.

Keycloak 26.8.2 cannot run DCR and CIMD together, and setup refuses that combination. Turning on CIMD means turning off DCR in the same run.

| Choice | `ENABLE_DCR_CONFIG` | `ENABLE_CIMD_CONFIG` |
|---|---|---|
| CIMD | `false` | `true` |
| DCR | `true` | `false` |
| Neither (default) | `false` | `false` |

## Docker Compose and Podman Compose

These steps use Docker. On rootless Podman, use `podman` in place of `docker`, `docker-compose.podman.yml` as the compose file, and `KEYCLOAK_ADMIN_URL=http://localhost:18080`.

### 1. Back up the Keycloak database

Keep the backup outside the repository's tracked files. It holds client secrets and password hashes, so make it readable by you only.

```bash
BACKUP_DIR=".scratchpad/keycloak-backup-$(date +%Y%m%d_%H%M%S)"
mkdir -p "$BACKUP_DIR" && chmod 700 "$BACKUP_DIR"
(umask 077; docker exec mcp-gateway-registry-keycloak-db-1 \
  pg_dump -U keycloak -d keycloak --clean --if-exists > "$BACKUP_DIR/keycloak.sql")
ls -la "$BACKUP_DIR"
```

### 2. Upgrade the stack

Pull 1.40.0 and rebuild with `./build_and_run.sh`. Do not pass `-v` to `docker compose down`, which deletes the Keycloak database volume. Keycloak migrates its database from 25.0 to 26.8.2 on first start. See [Upgrading an existing Keycloak 25.0 deployment](complete-setup-guide.md#upgrading-an-existing-keycloak-250-deployment-to-2682) for that step on its own.

Upgrade the auth server and registry before step 5. The new auth server reads both the old `groups` claim and the new `mcpgw_group_paths` claim. An older auth server reads only `groups`, and setup removes that claim.

### 3. Choose the sign-in mode in `.env`

For CIMD:

```dotenv
ENABLE_DCR_CONFIG=false
ENABLE_CIMD_CONFIG=true
CIMD_TRUSTED_DOMAINS='["vscode.dev","code.visualstudio.com","claude.ai","127.0.0.1","localhost"]'
```

Keep the setting in `.env`. A later setup run without it falls back to the default, which removes the CIMD policy.

If you use a `docker-compose.override.yml` that sets `KC_FEATURES`, add `cimd` to that list and run `docker compose up -d keycloak`. Check that Keycloak reports CIMD support:

```bash
curl -s http://localhost:8080/realms/mcp-gateway/.well-known/openid-configuration \
  | jq '{client_id_metadata_document_supported}'
```

### 4. Preview what setup will change

The preflight lists every enabled client and what setup will do to it. It changes nothing.

```bash
bash keycloak/setup/upgrade-realm-for-dcr.sh --preflight
```

Each line shows an action, the client's internal ID and its client ID:

| Action | Meaning |
|---|---|
| `builtin` | A Keycloak internal client. Setup leaves it alone. |
| `keep` | Kept by name: `mcp-gateway-web` or an entry in `DCR_KEEP_CLIENTS`. |
| `shape` | Kept because it is a service account that authenticates with a client secret. |
| `ide` | Kept as the loopback IDE client. |
| `disable` | Setup will disable this client. |

Clients whose client ID is a long random string are self-registered (DCR) clients. Add any client you want to keep to `DCR_KEEP_CLIENTS` in `.env`, separated by commas. If you created `mcp-gateway-ide` with `setup/idp/keycloak/setup-ide-public-client.sh`, add it:

```dotenv
DCR_KEEP_CLIENTS=mcp-gateway-ide
```

To make setup stop instead of disabling anything, set `DCR_SWEEP_ACKNOWLEDGED=false`.

### 5. Run setup

```bash
bash keycloak/setup/upgrade-realm-for-dcr.sh
```

The run can stop with `Scope reconciliation cannot establish registration provenance for <client>`. Setup lists every such client in one run. Each one holds a gateway scope, such as `mcp-servers-unrestricted/read`, and setup cannot tell whether a person granted it on purpose. For each client:

- If you created it, for example an agent service account from `setup-agent-service-account.sh`, add its exact client ID to `REGISTRATION_TRUSTED_CLIENT_IDS` in `.env`:

  ```dotenv
  REGISTRATION_TRUSTED_CLIENT_IDS='["agent-my-agent-m2m"]'
  ```

- If you do not recognize it, remove the scope in the Keycloak admin console (Clients, then the client, then Client scopes), or delete the client.

Then run setup again. A successful run ends with `Realm configuration complete.`

### 6. Check the result

```bash
# CIMD supported (when enabled)
curl -s http://localhost/.well-known/oauth-authorization-server \
  | jq '{client_id_metadata_document_supported}'

# Keycloak's native registration endpoint is gone (expect 404)
curl -s -o /dev/null -w '%{http_code}\n' -X POST -H 'Content-Type: application/json' \
  -d '{}' http://localhost:8080/realms/mcp-gateway/clients-registrations/default
```

Sign in to the registry web UI and confirm your groups still give you the access you expect.

### 7. Reconnect MCP clients

Every MCP client that registered with DCR is now disabled. Remove the server from the client and add it again so the client signs in fresh. With CIMD on, clients from the trusted hosts sign in without registering. Setup never re-enables a disabled client. To bring one back, enable it in the Keycloak admin console.

### Rolling back

Stop Keycloak, restore the dump in one transaction, and start Keycloak again:

```bash
docker compose stop keycloak
docker exec -i mcp-gateway-registry-keycloak-db-1 \
  psql -q -v ON_ERROR_STOP=1 -1 -U keycloak -d keycloak < "$BACKUP_DIR/keycloak.sql"
docker compose start keycloak
```

This restores the realm, clients and users as they were at the backup. If the backup came from Keycloak 25.0, Keycloak 26.8.2 migrates it again on start. To go back to Keycloak 25.0 as well, follow the rollback step in the [25.0 upgrade section](complete-setup-guide.md#upgrading-an-existing-keycloak-250-deployment-to-2682).

## Kubernetes (Helm)

The `keycloak-configure` Job runs setup after every `helm install`, `helm upgrade` and `helm rollback`. Set your values before you upgrade.

1. Back up the Keycloak database. If you still run the legacy Bitnami Keycloak chart, follow the [Keycloak database cutover runbook](../charts/mcp-gateway-registry-stack/README.md#keycloak-database-cutover), which includes the backup. Otherwise, dump the database from the Postgres pod:

   ```bash
   kubectl exec -n <namespace> <release>-keycloak-postgres-0 -- \
     pg_dump -U keycloak -d keycloak --clean --if-exists > keycloak.sql
   chmod 600 keycloak.sql
   ```

2. Set the sign-in mode. For CIMD:

   ```yaml
   keycloak:
     features: "cimd"
   keycloak-configure:
     dcr:
       enabled: false
     cimd:
       enabled: true
   ```

   To keep DCR as it was before 1.40.0, set `keycloak-configure.dcr.enabled: true` instead. The default changed from `true` to `false` in 1.40.0.

3. Decide what the Job may disable. To review first, set `keycloak-configure.dcr.sweepAcknowledged: false`. The Job then stops and lists the clients it would disable, and the upgrade reports a failed hook. Add the clients you want to keep to `keycloak-configure.dcr.keepClients`, add your own service accounts that hold gateway scopes to `keycloak-configure.registrationTrustedClientIds`, set `sweepAcknowledged` back to `true`, and upgrade again.

4. Read the Job's log:

   ```bash
   kubectl logs -n <namespace> job/setup-keycloak
   ```

5. Reconnect MCP clients as in [step 7](#7-reconnect-mcp-clients) above.

## Amazon ECS (Terraform)

> **Warning: a non-Keycloak deployment loses its Keycloak stack.** From 1.40.0, Terraform creates the Keycloak ECS service, task definition, load balancer, CloudFront distribution, security groups and autoscaling only when Keycloak is the login provider. If `cognito_enabled`, `entra_enabled`, `okta_enabled`, `auth0_enabled` or `pingfederate_enabled` is `true`, the first `terraform apply` of 1.40.0 deletes all of them, and the Keycloak URL stops answering. The Aurora cluster `keycloak` and its data stay. Logins are unaffected, because they never went through Keycloak. To keep Keycloak running, switch the login provider to Keycloak before you apply. Run `terraform plan` first and look for `aws_ecs_service.keycloak` among the deletions.

The steps below apply when Keycloak is the login provider. Setup runs only when you run `terraform/aws-ecs/scripts/init-keycloak.sh`. Terraform does not take these settings as variables. Export them in the shell that runs the script.

1. Snapshot the Keycloak Aurora cluster:

   ```bash
   aws rds create-db-cluster-snapshot \
     --db-cluster-identifier keycloak \
     --db-cluster-snapshot-identifier keycloak-before-1-40-0
   ```

2. Run `terraform apply` to deploy 1.40.0. The new task definition starts Keycloak 26.8.2 with the `cimd` feature turned on.

3. Export the sign-in mode and any keep or trust lists, then run setup:

   ```bash
   export ENABLE_DCR_CONFIG=false
   export ENABLE_CIMD_CONFIG=true
   export DCR_KEEP_CLIENTS="mcp-gateway-ide"
   export REGISTRATION_TRUSTED_CLIENT_IDS='["agent-my-agent-m2m"]'
   cd terraform/aws-ecs && ./scripts/init-keycloak.sh
   ```

   To review the client list without changing anything, run the preflight from the repository root first. Export both `KEYCLOAK_ADMIN_URL` (the private admin URL) and `KEYCLOAK_ADMIN_PASSWORD`; with both set, the script ignores your local `.env`.

   ```bash
   bash keycloak/setup/upgrade-realm-for-dcr.sh --preflight
   ```

4. Reconnect MCP clients as in [step 7](#7-reconnect-mcp-clients) above.

To roll back, restore the snapshot to a new cluster with `aws rds restore-db-cluster-from-snapshot` and point the Keycloak service at it.

## Other identity providers

Release 1.40.0 also tightens group-claim handling on the other providers:

- **Auth0.** If the group claim is present but malformed, login is refused. Before, an empty malformed claim fell through to the `permissions` claim.
- **Entra ID.** The same rule applies to `groups` and `roles`. A machine token request now uses the configured Application ID URI.
- **PingFederate.** Groups map to registry scopes the same way as on the other providers.

On these providers, DocumentDB group lookup for machine clients is unchanged in 1.40.0. Issue [#2145](https://github.com/agentic-community/mcp-gateway-registry/issues/2145) tracks limiting it to verified machine tokens.

## Settings reference

Every setting on this page, with its Helm equivalent and default, is in the [unified parameter reference](unified-parameter-reference.md). For how DCR and CIMD work in detail, see [Keycloak: MCP Client Guide](keycloak-mcp-clients.md).
