import {
  consumePostLoginRedirect,
  POST_LOGIN_REDIRECT_TTL_MS,
  savePostLoginRedirect,
} from '../postLoginRedirect';

describe('postLoginRedirect', () => {
  beforeEach(() => {
    sessionStorage.clear();
  });

  it('returns the saved in-app path once', () => {
    savePostLoginRedirect('/connected-accounts?server=/gitlab', 1000);

    expect(consumePostLoginRedirect(2000)).toBe('/connected-accounts?server=/gitlab');
    expect(consumePostLoginRedirect(2000)).toBeNull();
  });

  it('returns null when nothing was saved', () => {
    expect(consumePostLoginRedirect()).toBeNull();
  });

  it('drops an expired target', () => {
    savePostLoginRedirect('/settings', 0);

    expect(consumePostLoginRedirect(POST_LOGIN_REDIRECT_TTL_MS + 1)).toBeNull();
  });

  it.each(['//evil.example/x', 'https://evil.example/x', '/\\evil.example', 'settings'])(
    'never saves a non in-app target (%s)',
    (target) => {
      savePostLoginRedirect(target, 0);

      expect(consumePostLoginRedirect(1)).toBeNull();
    },
  );

  it.each(['/', '/login', '/logout', '/login?next=x'])('ignores the root and auth pages (%s)', (target) => {
    savePostLoginRedirect(target, 0);

    expect(consumePostLoginRedirect(1)).toBeNull();
  });

  it('rejects a tampered stored value', () => {
    sessionStorage.setItem(
      'mcpgw.postLoginRedirect',
      JSON.stringify({ path: '//evil.example', savedAt: 0 }),
    );

    expect(consumePostLoginRedirect(1)).toBeNull();
  });
});
