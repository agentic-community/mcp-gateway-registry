/**
 * Who owns a registry asset, decided the way the registry decides it
 * (registry/auth/ownership.py). The registry is the one that enforces this;
 * the UI uses it only to show the owner's buttons on the same rule.
 *
 * - A record with an owner_id belongs to the user whose account id equals it.
 *   A user with only the same name does not own it.
 * - A record with no owner_id matches by its stored owner name while
 *   OWNERSHIP_ID_MATCH_MODE is legacy or warn. In strict, and for any other
 *   mode value, nobody owns it by name.
 * - A copy from a peer registry or an outside catalog has no local owner.
 */

/** OWNERSHIP_ID_MATCH_MODE values that still match records by owner name. */
const NAME_MATCH_MODES: ReadonlySet<string> = new Set(['legacy', 'warn']);

/** source values of records copied from an outside catalog. */
const EXTERNAL_SOURCES: ReadonlySet<string> = new Set(['anthropic', 'agentcore', 'asor']);

/** Owner names the registry writes for itself, never a person. */
const SYSTEM_OWNER_NAMES: ReadonlySet<string> = new Set(['asor-federation']);

/** The owner fields a server, agent, skill or custom entity record may carry. */
export interface OwnedRecord {
  owner_id?: string | null;
  registered_by?: string | null;
  owner?: string | null;
  created_by?: string | null;
  sync_metadata?: unknown;
  source?: string | null;
}

/** The parts of the signed-in user that ownership reads (from /api/auth/me). */
export interface OwnershipUser {
  username?: string | null;
  owner_id?: string | null;
  id_match_mode?: string | null;
}

function _isNonEmptyString(value: unknown): value is string {
  return typeof value === 'string' && value.length > 0;
}

function _legacyOwnerName(record: OwnedRecord): string | null {
  for (const name of [record.registered_by, record.owner, record.created_by]) {
    if (_isNonEmptyString(name)) {
      return name;
    }
  }
  return null;
}

/** True for a peer copy, a catalog copy, or an ASOR agent. */
export function isExternalRecord(record: OwnedRecord): boolean {
  if (record.sync_metadata) {
    return true;
  }
  if (_isNonEmptyString(record.source) && EXTERNAL_SOURCES.has(record.source)) {
    return true;
  }
  return _isNonEmptyString(record.registered_by) && SYSTEM_OWNER_NAMES.has(record.registered_by);
}

/** True when the user owns the record. Admins are not special here. */
export function isOwner(
  record: OwnedRecord | null | undefined,
  user: OwnershipUser | null | undefined,
): boolean {
  if (!record || !user || isExternalRecord(record)) {
    return false;
  }
  if (record.owner_id !== undefined && record.owner_id !== null) {
    return _isNonEmptyString(record.owner_id) && record.owner_id === user.owner_id;
  }
  if (!_isNonEmptyString(user.id_match_mode) || !NAME_MATCH_MODES.has(user.id_match_mode)) {
    return false;
  }
  const ownerName = _legacyOwnerName(record);
  if (ownerName === null || SYSTEM_OWNER_NAMES.has(ownerName)) {
    return false;
  }
  return _isNonEmptyString(user.username) && ownerName === user.username;
}

/** One entry of a record's rating_details list. */
export interface RatingEntry {
  user?: string | null;
  owner_id?: string | null;
  rating: number;
}

/**
 * Return the user's own rating entry, on the registry's rule for ratings
 * (registry/auth/ownership.py find_own_rating_index).
 *
 * An entry with an owner_id is the user's only when the ids are equal. An
 * entry without one (saved before account ids were recorded) is the user's
 * by username while OWNERSHIP_ID_MATCH_MODE is legacy or warn, and nobody's
 * in strict. Entries found by id come first.
 */
export function findOwnRating<T extends RatingEntry>(
  ratingDetails: T[] | null | undefined,
  user: OwnershipUser | null | undefined,
): T | undefined {
  if (!ratingDetails || !user) {
    return undefined;
  }
  if (_isNonEmptyString(user.owner_id)) {
    const byId = ratingDetails.find((entry) => entry.owner_id === user.owner_id);
    if (byId) {
      return byId;
    }
  }
  if (!_isNonEmptyString(user.id_match_mode) || !NAME_MATCH_MODES.has(user.id_match_mode)) {
    return undefined;
  }
  if (!_isNonEmptyString(user.username)) {
    return undefined;
  }
  return ratingDetails.find(
    (entry) =>
      (entry.owner_id === undefined || entry.owner_id === null) && entry.user === user.username,
  );
}
