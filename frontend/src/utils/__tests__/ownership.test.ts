import { findOwnRating, isExternalRecord, isOwner } from '../ownership';

const DANA_ID = 'kc-sub-dana-original';
const OTHER_DANA_ID = 'kc-sub-dana-different-person';

function user(mode: string | null, ownerId: string | null = DANA_ID, username = 'dana') {
  return { username, owner_id: ownerId, id_match_mode: mode };
}

/** The UI shows owner controls on the registry's rule (registry/auth/ownership.py). */
describe('isOwner', () => {
  describe.each(['legacy', 'warn', 'strict'])('mode %s', (mode) => {
    it('matches a record with an owner id by account id', () => {
      expect(isOwner({ owner_id: DANA_ID, registered_by: 'dana' }, user(mode))).toBe(true);
    });

    it('keeps ownership after a rename', () => {
      const renamed = user(mode, DANA_ID, 'dana.smith');
      expect(isOwner({ owner_id: DANA_ID, registered_by: 'dana' }, renamed)).toBe(true);
    });

    it('refuses another account with the same name', () => {
      const other = user(mode, OTHER_DANA_ID);
      expect(isOwner({ owner_id: DANA_ID, registered_by: 'dana' }, other)).toBe(false);
    });

    it('refuses a user with no account id on a record that has one', () => {
      expect(isOwner({ owner_id: DANA_ID, registered_by: 'dana' }, user(mode, null))).toBe(false);
    });

    it('refuses a peer copy', () => {
      const record = { owner_id: DANA_ID, registered_by: 'dana', sync_metadata: { is_federated: true } };
      expect(isOwner(record, user(mode))).toBe(false);
    });
  });

  it.each(['legacy', 'warn'])('matches a legacy record by name in %s', (mode) => {
    expect(isOwner({ registered_by: 'dana' }, user(mode))).toBe(true);
    expect(isOwner({ owner: 'dana', owner_id: null }, user(mode))).toBe(true);
  });

  it.each(['strict', 'stric', '', null])('refuses a legacy record by name in mode %p', (mode) => {
    expect(isOwner({ registered_by: 'dana' }, user(mode))).toBe(false);
  });

  it('refuses a legacy record with another name or none', () => {
    expect(isOwner({ registered_by: 'bob' }, user('warn'))).toBe(false);
    expect(isOwner({}, user('warn'))).toBe(false);
    expect(isOwner({ registered_by: 'dana' }, user('warn', DANA_ID, ''))).toBe(false);
  });

  it('refuses a malformed owner id', () => {
    expect(isOwner({ owner_id: '', registered_by: 'dana' }, user('warn', ''))).toBe(false);
  });

  it('refuses without a record or a user', () => {
    expect(isOwner(null, user('warn'))).toBe(false);
    expect(isOwner({ registered_by: 'dana' }, null)).toBe(false);
  });
});

describe('isExternalRecord', () => {
  it('flags peer, catalog and ASOR records', () => {
    expect(isExternalRecord({ sync_metadata: { is_federated: true } })).toBe(true);
    expect(isExternalRecord({ source: 'agentcore' })).toBe(true);
    expect(isExternalRecord({ registered_by: 'asor-federation' })).toBe(true);
    expect(isExternalRecord({ registered_by: 'dana' })).toBe(false);
  });
});

/** The star widget finds the user's own rating on the registry's rule. */
describe('findOwnRating', () => {
  const idEntry = { user: 'dana', owner_id: DANA_ID, rating: 4 };
  const legacyEntry = { user: 'dana', rating: 2 };

  it.each(['legacy', 'warn', 'strict'])('finds an entry by account id in %s', (mode) => {
    expect(findOwnRating([idEntry], user(mode, DANA_ID, 'dana.smith'))).toBe(idEntry);
  });

  it.each(['legacy', 'warn', 'strict'])('refuses a namesake entry in %s', (mode) => {
    expect(findOwnRating([idEntry], user(mode, OTHER_DANA_ID))).toBeUndefined();
  });

  it.each(['legacy', 'warn'])('finds a legacy entry by name in %s', (mode) => {
    expect(findOwnRating([legacyEntry], user(mode))).toBe(legacyEntry);
    expect(findOwnRating([{ ...legacyEntry, owner_id: null }], user(mode))).toEqual({
      ...legacyEntry,
      owner_id: null,
    });
  });

  it.each(['strict', 'stric', null])('ignores a legacy entry in mode %p', (mode) => {
    expect(findOwnRating([legacyEntry], user(mode))).toBeUndefined();
  });

  it('prefers the id entry over a legacy entry', () => {
    expect(findOwnRating([legacyEntry, idEntry], user('warn'))).toBe(idEntry);
  });

  it('returns nothing without a list or a user', () => {
    expect(findOwnRating(undefined, user('warn'))).toBeUndefined();
    expect(findOwnRating([legacyEntry], null)).toBeUndefined();
    expect(findOwnRating([legacyEntry], user('warn', null, ''))).toBeUndefined();
  });
});
