import React from 'react';
import useSkillMcpStatus from '../hooks/useSkillMcpStatus';

const BADGE = 'px-2 py-0.5 text-xs font-semibold rounded-full flex-shrink-0';
const SERVED_COLOR =
  'bg-success-100 text-success-800 dark:bg-success-900/30 dark:text-success-400 border border-success-200 dark:border-success-700';
const NOT_SERVED_COLOR =
  'bg-gray-100 text-gray-800 dark:bg-gray-700 dark:text-gray-300 border border-gray-200 dark:border-gray-600';


interface SkillMcpStatusBadgeProps {
  /** The skill path without the /skills prefix, e.g. "/pdf-tools". */
  skillApiPath: string;
  authToken?: string | null;
}


/**
 * Shows whether the registry serves this skill over MCP. Renders nothing until
 * the status arrives, and nothing at all if the status cannot be read. The
 * reason is rendered as React text only, never as HTML.
 */
const SkillMcpStatusBadge: React.FC<SkillMcpStatusBadgeProps> = ({ skillApiPath, authToken }) => {
  const status = useSkillMcpStatus(skillApiPath, authToken);
  if (!status) {
    return null;
  }
  if (status.served) {
    return <span className={`${BADGE} ${SERVED_COLOR}`}>Served over MCP</span>;
  }
  return (
    <span className={`${BADGE} ${NOT_SERVED_COLOR}`} title={status.reason ?? undefined}>
      Not served over MCP
      {status.reason && <span className="sr-only">: {status.reason}</span>}
    </span>
  );
};

export default SkillMcpStatusBadge;
