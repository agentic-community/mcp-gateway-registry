import { useEffect, useState } from 'react';
import axios from 'axios';

/**
 * Whether the registry serves a skill to MCP apps (SEP-2640 skills/list and
 * skills/get on the AI Registry tools server) and, if not, why.
 */
export interface SkillMcpStatus {
  served: boolean;
  reason: string | null;
}


function _toSkillMcpStatus(data: unknown): SkillMcpStatus | null {
  if (data === null || typeof data !== 'object') {
    return null;
  }
  const record = data as { served?: unknown; reason?: unknown };
  if (typeof record.served !== 'boolean') {
    return null;
  }
  const reason = typeof record.reason === 'string' ? record.reason : null;
  return { served: record.served, reason };
}


/**
 * Fetches GET /api/skills{skillApiPath}/mcp-status once per path (or token)
 * change.
 *
 * Returns null while loading and on any error (404 when the caller cannot read
 * the skill, 403, a network failure, or an older registry without the route),
 * so the caller renders nothing. Errors are deliberately not logged: a missing
 * status is not something the user can act on.
 *
 * @param skillApiPath - The skill path without the /skills prefix, e.g. "/pdf-tools".
 * @param authToken - Optional bearer token, sent the same way as other skill calls.
 */
const useSkillMcpStatus = (
  skillApiPath: string,
  authToken?: string | null,
): SkillMcpStatus | null => {
  const [status, setStatus] = useState<SkillMcpStatus | null>(null);

  useEffect(() => {
    let cancelled = false;
    setStatus(null);
    const headers = authToken ? { Authorization: `Bearer ${authToken}` } : undefined;
    axios
      .get(`/api/skills${skillApiPath}/mcp-status`, headers ? { headers } : undefined)
      .then((response) => {
        if (!cancelled) {
          setStatus(_toSkillMcpStatus(response?.data));
        }
      })
      .catch(() => {
        if (!cancelled) {
          setStatus(null);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [skillApiPath, authToken]);

  return status;
};

export default useSkillMcpStatus;
