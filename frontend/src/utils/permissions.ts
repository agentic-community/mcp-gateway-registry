/**
 * Settings page access control utility.
 *
 * All Settings categories (Audit, Federation, IAM) require admin access.
 * The backend enforces this on every endpoint. The frontend mirrors it
 * as a UX convenience layer.
 *
 * The ui_permissions from scopes.yml control server/agent access
 * (e.g., list_service, toggle_service, list_agents, publish_agent)
 */

interface SettingsUser {
  is_admin?: boolean;
}

/**
 * Check if a user can access the Settings page.
 * Returns true only when is_admin === true.
 */
export function canAccessSettings(user: SettingsUser | null): boolean {
  if (!user) return false;
  return user.is_admin === true;
}


/**
 * Return true if a per-agent grant list covers the agent at `agentPath`.
 *
 * Mirrors the backend rule (`grant_list_allows` in
 * registry/auth/asset_permissions.py, issue #2180): "all" covers every agent,
 * otherwise a grant must name the agent path, with or without leading or
 * trailing slashes. The agent's display name never matches. Anything that is
 * not an array covers nothing.
 */
export function agentGrantsCoverPath(grants: unknown, agentPath: string): boolean {
  if (!Array.isArray(grants)) return false;
  if (grants.includes('all')) return true;
  const target = _pathKey(agentPath);
  if (!target) return false;
  return grants.some((grant) => typeof grant === 'string' && _pathKey(grant) === target);
}


function _pathKey(value: string): string {
  return value.trim().replace(/^\/+|\/+$/g, '');
}
