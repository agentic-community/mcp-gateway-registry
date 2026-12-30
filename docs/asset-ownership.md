# Asset ownership

The registry records who owns each server, agent, skill, custom entity and virtual server by the identity provider's account id. This page explains the rule, the `OWNERSHIP_ID_MATCH_MODE` setting, and how an admin gives an owner id to records created before the registry recorded one.

## The rule

Every new record stores two fields beside the creator's username:

- `owner_id` holds the creator's account id from the identity provider, the same value the egress credential vault keys on.
- `owner_provider` names the login provider that issued it. The registry shows it in reports and never compares it.

The username stays in its usual field (`registered_by` for servers and agents, `owner` for skills and custom entities, `created_by` for virtual servers).

When a record has an `owner_id`, only the account with that id owns it, in every mode. A later account that signs in with the same username has a different id, so the record is not theirs. A caller with no account id, such as a static API key, owns no record that has an id. An ordinary edit, overwrite or update never changes the owner fields. Records copied from a peer registry or an outside catalog have no local owner.

Admins can change any record. Ownership decides what everyone else may do: edit, toggle, delete, see a private record, and bind a token to it. [Scopes management](scopes-mgmt.md) describes how ownership combines with scopes.

## Records without an owner id

Records created before the registry recorded account ids have only a username. `OWNERSHIP_ID_MATCH_MODE` decides who owns them:

| Mode | Records without an `owner_id` |
| --- | --- |
| `legacy` | The stored username matches, as in 1.41.0, with no log. |
| `warn` (default in 1.42.0) | The stored username matches, and each match logs a WARNING and increments `registry_owner_name_match_total`. |
| `strict` (planned default, no earlier than 1.43.0) | Only admins can change them, and only admins and read-only admins see the private ones, until an admin sets an owner id. |

A username match never writes an `owner_id`. Only the admin tools below do.

In `warn` mode the registry logs one WARNING per record, user and action per hour in each process. A deployment with three registry replicas can log the same match three times an hour, once per replica.

At startup the registry logs the mode and, when any remain, a WARNING with the count of records without an owner id per entity type. The `registry_records_without_owner_id` gauge carries the same counts. The parameter itself is described in the [parameter reference](unified-parameter-reference.md).

### Upgrading, and the planned `strict` default

Upgrading to 1.42.0 changes nothing for existing records: the default `warn` keeps matching them by username, as 1.41.0 does, and only adds the log line and the counter. Nothing changes until `OWNERSHIP_ID_MATCH_MODE` is set to `strict`.

The default is planned to become `strict` no earlier than 1.43.0, and the release notes of that release will say so at the top. A deployment that has not given its older records an owner id by then would see their owners lose the ability to change them. Start now: use the report and the backfill below, then set `strict` yourself when no records are left. To keep the 1.42.0 behavior after the default changes, set `OWNERSHIP_ID_MATCH_MODE=warn` explicitly.

## Where a user finds their account id

The account id appears in the web UI's profile menu (the username at the top right) under "Your account id", with the provider and a copy button. It is not a password. An admin asks for it to confirm that someone owns older records. On Entra ID this menu is the only place a user can see the value. `GET /api/auth/me` returns it too, as `owner_id`.

## The Ownership page

Admins manage owner ids in the web UI under Settings, IAM, Ownership (`/settings/iam/ownership`). The page calls the same admin-only API as the command line below, so every change it makes needs a reason and lands in the audit log. A read-only admin cannot use it: the API refuses every request with 403.

![The Ownership page, filtered to legacy virtual servers, with the Set owner id panel open on one record](img/ownership-page-set-owner-id.png)

From top to bottom, the page shows:

- The current `OWNERSHIP_ID_MATCH_MODE`, the number of records without an owner id, and what the mode does with them. A note reminds you that a username does not say which identity provider issued it.
- "Set an owner id by owner name", the bulk form described in [Set owner ids in bulk](#set-owner-ids-in-bulk). Preview lists the records first, and Apply writes exactly those records.
- The ownership report. Filter it by entity type and state, and tick "Check users in the identity provider" to run the [optional user check](#the-optional-user-check). Each row shows the record, its owner name and owner id, its state, why it is ranked where it is, and the user check result.
- Two actions on each row. "Set owner id" appears only on records without an owner id, and keeps their username. "Change owner" appears on every local record and writes a new username and account id. Peer and catalog copies have neither action.

Clicking either action opens a panel under the row. Enter the account id, optionally the provider, and a reason, then Save. The account id comes from the identity provider: on Keycloak it is the user's ID in the admin console, on Cognito the user's `sub`, and every user can read their own from the profile menu. The registry does not look the id up, so confirm it belongs to the right person before you save.

## Find records without an owner id

The ownership report lists every record with its ownership state: `verified` (has an `owner_id`), `legacy` (username only), `federated` (a peer or catalog copy) or `unowned` (neither). It sorts legacy records by how likely their username is to belong to someone else later:

1. The optional user check found no user with that name in the identity provider.
2. A plain login name without `@`. A later account can take it.
3. An email-shaped name on Cognito, where a user may be able to change their own email.
4. Any other email-shaped name.

In the web UI, use [the Ownership page](#the-ownership-page). From the command line:

```bash
uv run python api/registry_management.py --registry-url "$REGISTRY_URL" --token-file "$TOKEN_FILE" \
  ownership-report --state legacy --output report.json
```

The API route is `GET /api/admin/ownership/report`, with optional `entity_type`, `state`, `check_users`, `limit` (at most 500) and `offset`.

### The optional user check

With `--check-users` (or `check_users=true`), the registry reads the identity provider's user list once and marks each legacy row `present`, `missing` or `unavailable`. This is the only time the registry calls the identity provider for ownership, and it only reads. It never disables, deletes or reassigns anything because of the result.

Treat `missing` as a hint. A renamed account also looks missing, and the check reads only the directory named by `AUTH_PROVIDER`, so a user who signs in through another provider looks missing too. The check is `unavailable` on PingFederate and on GitHub, Google or custom logins, which have no user listing, when the call fails, and when the provider returns 5,000 users, the most one check reads.

## Set owner ids in bulk

To give every legacy record of one username to one account, preview first and then apply that exact preview.

```bash
uv run python api/registry_management.py --registry-url "$REGISTRY_URL" --token-file "$TOKEN_FILE" \
  ownership-bulk-preview --owner-name alice --owner-id 00000000-0000-4000-8000-000000000001 \
  --owner-provider keycloak --registered-before 2026-11-30T00:00:00Z --output preview.json

uv run python api/registry_management.py --registry-url "$REGISTRY_URL" --token-file "$TOKEN_FILE" \
  ownership-bulk-apply --preview preview.json --reason "Confirmed with alice"
```

The preview lists every record without an owner id whose username equals `--owner-name` exactly. It writes nothing. If the name may have belonged to someone else before the current account existed, set `--registered-before` to the date that account was created. Newer records, and records with no registration time, are then listed apart and left alone.

Apply recomputes the list. If it differs from the preview, apply returns 409 and writes nothing, and you preview again. Otherwise it writes each record only while that record still has no owner id and the same username, and reports `applied` or `skipped_changed` for each. One request covers at most 1,000 records. The username on the records does not change, and ratings are not touched.

The API routes are `POST /api/admin/ownership/bulk/preview` and `POST /api/admin/ownership/bulk/apply`. Apply takes the preview body plus the preview's `digest` and a required `reason`.

## Set or change one record's owner

To set the owner id of one record that has none, keeping its username:

```bash
uv run python api/registry_management.py --registry-url "$REGISTRY_URL" --token-file "$TOKEN_FILE" \
  ownership-set-id --entity-type skill --path /skills/pdf-tools \
  --owner-id 00000000-0000-4000-8000-000000000001 --owner-provider keycloak --reason "Confirmed"
```

This returns 409 when the record already has an owner id. To give a record to another account, whether or not it has an owner id, change its owner. That writes the account id, the provider and the username:

```bash
uv run python api/registry_management.py --registry-url "$REGISTRY_URL" --token-file "$TOKEN_FILE" \
  ownership-change --entity-type server --path /team-tools \
  --owner-id 00000000-0000-4000-8000-000000000002 --owner-provider keycloak --owner-name bob --reason "Team transfer"
```

The API routes are `PUT /api/admin/ownership/{entity_type}/{path}/owner-id` and `PUT /api/admin/ownership/{entity_type}/{path}`. Both return 404 for an unknown record and 409 for a peer or catalog copy.

Every ownership route is admin-only; a read-only admin cannot use them. The audit log records each write with the account id set, the previous one and the reason. Changing an owner changes nothing about where a record points, so its stored credentials stay in place and nothing is re-embedded.

## Signing in through a different identity provider

The account id comes from the provider the user signed in with, so the same person has a different id on each provider. A record created through a Keycloak login does not belong to that person's Entra ID login. When a deployment moves to another provider, or a user starts signing in through a second one, an admin changes the owner of their records to the new account id. `owner_provider` shows which provider issued each stored id.

When the identity provider renames an account and gives the old name to someone else, the records with an owner id stay with the original account. A row for the old name in the `idp_user_groups` collection still grants its groups to whoever signs in with that name, so update or delete that row on a rename.

## Ratings

Each rating stores the rater's account id next to the username. Rating again changes the rater's own entry, found by account id. A rating saved before account ids were recorded follows the mode: the rater can still change it by username in `legacy` and `warn`, and in `strict` it can no longer change, so rating again adds a new entry. Every rating counts in the average in every mode, and the registry never gives older ratings an account id. In `strict` a caller with no account id cannot rate and gets 403 "Rating needs an account id".

## Deleting a user

Deleting a user (`DELETE /api/management/iam/users/{username}`, or `user-delete` in the CLI) removes the account from the identity provider. The records it owned stay in the registry, enabled or disabled as they were. The response lists those records in `owned_assets`, each with its state and `owner_id`. Records with an owner id appear in every mode. Records without one appear only in `legacy` and `warn`, where the username still owns them. On Auth0, where two live accounts can share a nickname, the list can include the other account's records; compare the `owner_id` values to tell them apart.

The delete also removes the user's row from `idp_user_groups`, so a later account with the same name does not inherit its groups, and reports whether it did in `group_store_row_removed`. On PingFederate, whose user directory the registry cannot change, the delete removes the registry's own rows and leaves the PingFederate account in place.

Records with an owner id keep the deleted account's id, so a later account with the same username does not get them. Records without one still match that username outside `strict`, so give them an owner id or change their owner before someone else signs in with the name.
