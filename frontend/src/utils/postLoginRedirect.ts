// Remembers the page a signed-out visitor asked for, so the app can return to
// it once the OAuth login completes.
//
// ProtectedRoute sends a signed-out visitor to /login, and the OAuth flow then
// comes back to the app root (its redirect_uri is the app base, which keeps
// working with an exact-match OAUTH2_ALLOWED_REDIRECT_URIS allowlist). Without
// this, a link to a deep page (for example /connected-accounts?server=/gitlab)
// always ends on the dashboard after login.
//
// The target is kept in sessionStorage (per tab, gone when the tab closes) and
// expires quickly. Only an in-app path is ever returned: never an absolute,
// scheme-relative ("//host") or backslash URL, so this cannot become an open
// redirect.

const STORAGE_KEY = 'mcpgw.postLoginRedirect';
export const POST_LOGIN_REDIRECT_TTL_MS = 10 * 60 * 1000;

// Paths that must never be a return target (they would loop or log out).
const EXCLUDED_PREFIXES = ['/login', '/logout', '/auth'];

function isInAppPath(path: unknown): path is string {
  if (typeof path !== 'string' || path.length === 0 || path.length > 2048) {
    return false;
  }
  if (!path.startsWith('/') || path.startsWith('//') || path.includes('\\')) {
    return false;
  }
  return true;
}

function isExcluded(path: string): boolean {
  const pathname = path.split(/[?#]/, 1)[0];
  if (pathname === '/') {
    return true;
  }
  return EXCLUDED_PREFIXES.some(
    (prefix) => pathname === prefix || pathname.startsWith(`${prefix}/`),
  );
}

/** Remember `path` (router-relative: pathname + search + hash) as the post-login target. */
export function savePostLoginRedirect(path: string, now: number = Date.now()): void {
  if (!isInAppPath(path) || isExcluded(path)) {
    return;
  }
  try {
    sessionStorage.setItem(STORAGE_KEY, JSON.stringify({ path, savedAt: now }));
  } catch {
    // Storage unavailable (private mode, quota): fall back to the dashboard.
  }
}

/** Return the remembered in-app path once (it is cleared), or null if none or expired. */
export function consumePostLoginRedirect(now: number = Date.now()): string | null {
  let raw: string | null = null;
  try {
    raw = sessionStorage.getItem(STORAGE_KEY);
    sessionStorage.removeItem(STORAGE_KEY);
  } catch {
    return null;
  }
  if (!raw) {
    return null;
  }
  try {
    const { path, savedAt } = JSON.parse(raw) as { path?: unknown; savedAt?: unknown };
    if (typeof savedAt !== 'number' || now - savedAt > POST_LOGIN_REDIRECT_TTL_MS || now < savedAt) {
      return null;
    }
    if (!isInAppPath(path) || isExcluded(path)) {
      return null;
    }
    return path;
  } catch {
    return null;
  }
}
