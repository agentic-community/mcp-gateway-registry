import React, { useState, useCallback, useEffect } from 'react';
import axios from 'axios';
import {
  SparklesIcon,
  PencilIcon,
  TrashIcon,
  GlobeAltIcon,
  LockClosedIcon,
  UserGroupIcon,
  InformationCircleIcon,
  ArrowTopRightOnSquareIcon,
  WrenchScrewdriverIcon,
  CheckCircleIcon,
  XCircleIcon,
  ArrowPathIcon,
  ClockIcon,
  ClipboardIcon,
  ArrowDownTrayIcon,
  ShieldCheckIcon,
  ShieldExclamationIcon,
} from '@heroicons/react/24/outline';
import { Skill, SkillMdContentResponse, SkillResourceManifest } from '../types/skill';
import StatusBadge from './StatusBadge';
import StarRatingWidget from './StarRatingWidget';
import SecurityScanModal from './SecurityScanModal';
import useEscapeKey from '../hooks/useEscapeKey';
import ResourceBoundTokenButton from './ResourceBoundTokenButton';
import SkillResources from './SkillResources';
import SkillMdView from './SkillMdView';
import SkillMcpStatusBadge from './SkillMcpStatusBadge';
import ProxyConnectButton from './ProxyConnectButton';
import { SafeLink } from './SafeLink';
import { toScanSummary } from '../utils/securityScan';
import { readOnlyAdminDenial } from '../utils/readOnlyAdmin';
import { SkillMdDocument, toSkillMdDocument } from '../utils/skillMdDocument';

/**
 * Props for the SkillCard component.
 */
// Why the content route returned 409 for a skill (issue #2200).
type ContentHold = 'drifted' | 'scan_pending' | 'scan_failed' | 'unfingerprinted';

const contentHoldFromDetail = (detail: string): ContentHold => {
  if (detail.includes('waiting for its security scan')) return 'scan_pending';
  if (detail.includes('did not pass its security scan')) return 'scan_failed';
  if (detail.includes('has no fingerprint')) return 'unfingerprinted';
  return 'drifted';
};

const CONTENT_HOLD_TITLES: Record<ContentHold, string> = {
  drifted: 'Content changed at the source',
  scan_pending: 'Waiting for the security scan',
  scan_failed: 'Security scan failed',
  unfingerprinted: 'File not approved',
};

const contentHoldMessage = (
  hold: ContentHold,
  detail: string,
  canAccept: boolean,
): string => {
  const lines = [`> **${CONTENT_HOLD_TITLES[hold]}**`, '>', `> ${detail}`];
  if (hold === 'scan_pending') {
    lines.push('>', '> The content is served once the scan passes, usually within a few seconds.');
  } else if (canAccept) {
    lines.push(
      '>',
      '> Review the change at the source. To approve what is there now, choose ' +
        '**Accept new content**: the registry fetches it again, scans every file, ' +
        'and serves it once the scan passes.'
    );
  } else {
    lines.push('>', "> Ask the skill's owner or an administrator to accept the new content.");
  }
  return lines.join('\n');
};

interface SkillCardProps {
  skill: Skill & { [key: string]: any };
  onToggle: (path: string, enabled: boolean) => void;
  onEdit?: (skill: Skill) => void;
  onDelete?: (path: string) => void;
  canModify?: boolean;
  // Admins may release content that failed its scan after reviewing the findings.
  isAdmin?: boolean;
  canToggle?: boolean;
  canHealthCheck?: boolean;
  onRefreshSuccess?: () => void;
  onShowToast?: (message: string, type: 'success' | 'error') => void;
  onSkillUpdate?: (path: string, updates: Partial<Skill>) => void;
  authToken?: string | null;
}

// Helper function to format time since last checked
const formatTimeSince = (timestamp: string | null | undefined): string | null => {
  if (!timestamp) {
    return null;
  }

  try {
    const now = new Date();
    const lastChecked = new Date(timestamp);

    if (isNaN(lastChecked.getTime())) {
      return null;
    }

    const diffMs = now.getTime() - lastChecked.getTime();
    const diffSeconds = Math.floor(diffMs / 1000);
    const diffMinutes = Math.floor(diffSeconds / 60);
    const diffHours = Math.floor(diffMinutes / 60);
    const diffDays = Math.floor(diffHours / 24);

    if (diffDays > 0) {
      return `${diffDays}d ago`;
    } else if (diffHours > 0) {
      return `${diffHours}h ago`;
    } else if (diffMinutes > 0) {
      return `${diffMinutes}m ago`;
    } else {
      return `${diffSeconds}s ago`;
    }
  } catch (error) {
    console.error('formatTimeSince error:', error, 'for timestamp:', timestamp);
    return null;
  }
};

/**
 * SkillCard component for displaying Agent Skills.
 *
 * Uses amber/orange tones to distinguish from servers (purple) and agents (cyan).
 */
const SkillCard: React.FC<SkillCardProps> = React.memo(({
  skill,
  onToggle,
  onEdit,
  onDelete,
  canModify,
  isAdmin = false,
  canToggle = true,
  canHealthCheck = true,
  onRefreshSuccess,
  onShowToast,
  onSkillUpdate,
  authToken
}) => {
  const [showDetails, setShowDetails] = useState(false);
  const [loadingDetails, setLoadingDetails] = useState(false);
  // The registry splits and parses the frontmatter; see utils/skillMdDocument.
  const [skillMd, setSkillMd] = useState<SkillMdDocument | null>(null);
  const skillMdContent = skillMd?.content || null;
  // resource_manifest is exposed by /content but NOT by the listing schema
  // (SkillInfo). Capture it from the same /content fetch the modal already
  // makes so the Resources section can render against the modal-scoped data.
  const [resourceManifest, setResourceManifest] = useState<SkillResourceManifest | null>(null);
  // Why the registry withheld this skill's content (issue #2200), or null when it was served.
  const [contentHold, setContentHold] = useState<ContentHold | null>(null);
  const [acceptingContent, setAcceptingContent] = useState(false);
  const [releasingContent, setReleasingContent] = useState(false);

  useEscapeKey(() => setShowDetails(false), showDetails);
  const [loadingToolCheck, setLoadingToolCheck] = useState(false);
  const [toolCheckResult, setToolCheckResult] = useState<any>(null);
  const [loadingHealthCheck, setLoadingHealthCheck] = useState(false);
  const toSkillHealth = (raw: string | undefined): 'healthy' | 'unhealthy' | 'unknown' => {
    if (raw === 'healthy' || raw === 'unhealthy' || raw === 'unknown') return raw;
    return 'unknown';
  };
  const [healthStatus, setHealthStatus] = useState<'healthy' | 'unhealthy' | 'unknown'>(
    toSkillHealth(skill.health_status)
  );
  const [lastCheckedTime, setLastCheckedTime] = useState<string | null>(
    skill.last_checked_time || null
  );
  const [showSecurityScan, setShowSecurityScan] = useState(false);
  // Seed from the list payload's lightweight scan summary so the shield icon
  // colours correctly with no per-card fetch. The on-click handler upgrades this
  // to the full scan document for the modal.
  const [securityScanResult, setSecurityScanResult] = useState<any>(skill.security_scan ?? null);
  const [loadingSecurityScan, setLoadingSecurityScan] = useState(false);

  // Sync health status from props when skill changes
  useEffect(() => {
    setHealthStatus(toSkillHealth(skill.health_status));
    setLastCheckedTime(skill.last_checked_time || null);
  }, [skill.health_status, skill.last_checked_time]);

  // Extract skill name from path for API calls
  // skill.path is like "/skills/doc-coauthoring", API routes already have /skills prefix
  // so we need just "/doc-coauthoring" for the path parameter
  const getSkillApiPath = (path: string) => {
    if (path.startsWith('/skills/')) {
      return path.replace('/skills/', '/');
    }
    return path;
  };
  const skillApiPath = getSkillApiPath(skill.path);

  // Check if this is an ARD discovery-only import. The public ai-catalog.json
  // gives metadata only, so these are read-only. Skills have no sync_metadata in
  // their type, so detection uses the 'ard' tag, the read-only marker, or a
  // non-local registry_name (an externally-sourced skill).
  const isArdDiscovery =
    (skill.tags || []).includes('ard') ||
    skill.is_read_only === true ||
    (!!skill.registry_name && skill.registry_name !== 'local');
  // Link back to the source registry's descriptor, if present. Skills already
  // carry the original source URL in skill_md_url.
  const ardSourceUrl = skill.ard_source_url || skill.skill_md_url;

  // Keep the icon in sync with the list payload's scan summary. No fetch: the
  // summary (scan_failed + severity counts) arrives inline on /api/skills, so a
  // page of cards costs zero extra requests instead of one /security-scan each.
  // Skip when the user has already opened the full detail (a richer object).
  //
  // Invariant: handleRescan MUST update the parent (onSkillUpdate) synchronously
  // so skill.security_scan is fresh by the time the modal closes and this effect
  // re-syncs. React 18 batches the rescan's state updates, so the prop is current
  // on the next render; wrapping the modal close in setTimeout would break this.
  useEffect(() => {
    if (!showSecurityScan) {
      setSecurityScanResult(skill.security_scan ?? null);
    }
  }, [skill.security_scan, showSecurityScan]);

  const getVisibilityIcon = () => {
    switch (skill.visibility) {
      case 'public':
        return <GlobeAltIcon className="h-3 w-3" />;
      case 'group':
        return <UserGroupIcon className="h-3 w-3" />;
      default:
        return <LockClosedIcon className="h-3 w-3" />;
    }
  };

  const getVisibilityColor = () => {
    switch (skill.visibility) {
      case 'public':
        return 'bg-success-100 text-success-800 dark:bg-success-900/30 dark:text-success-400 border border-success-200 dark:border-success-700';
      case 'group':
        return 'bg-info-100 text-info-800 dark:bg-info-900/30 dark:text-info-400 border border-info-200 dark:border-info-700';
      default:
        return 'bg-gray-100 text-gray-800 dark:bg-gray-700 dark:text-gray-300 border border-gray-200 dark:border-gray-600';
    }
  };

  const handleViewDetails = useCallback(async () => {
    setShowDetails(true);
    setLoadingDetails(true);
    setSkillMd(null);
    setResourceManifest(null);
    setContentHold(null);

    try {
      // Fetch SKILL.md content via backend proxy to avoid CORS issues
      const headers = authToken ? { Authorization: `Bearer ${authToken}` } : undefined;
      const response = await axios.get<SkillMdContentResponse>(
        `/api/skills${skillApiPath}/content`,
        { params: { include_frontmatter: true }, ...(headers ? { headers } : {}) }
      );
      setSkillMd(toSkillMdDocument(response.data));
      setResourceManifest(response.data.resource_manifest ?? null);
    } catch (error: any) {
      console.error('Failed to fetch SKILL.md content:', error);
      const detail = error.response?.data?.detail;
      const readOnlyAdminNote = readOnlyAdminDenial(error);
      if (readOnlyAdminNote) {
        setSkillMd(toSkillMdDocument({ content: `> **SKILL.md not shown**\n>\n> ${readOnlyAdminNote}` }));
      } else if (error.response?.status === 409 && detail) {
        const hold = contentHoldFromDetail(String(detail));
        setContentHold(hold);
        setSkillMd(toSkillMdDocument({ content: contentHoldMessage(hold, String(detail), Boolean(canModify)) }));
      } else if (onShowToast) {
        onShowToast(detail || 'Failed to load SKILL.md content', 'error');
      }
    } finally {
      setLoadingDetails(false);
    }
  }, [skillApiPath, authToken, onShowToast, canModify]);

  // Accept the content now at the skill's source (issue #2200). The registry
  // fetches every file again, records them as the new baseline and withholds
  // them until a security scan of those exact bytes passes.
  const handleAcceptNewContent = useCallback(async () => {
    if (acceptingContent) return;
    setAcceptingContent(true);
    try {
      const headers = authToken ? { Authorization: `Bearer ${authToken}` } : undefined;
      await axios.put(
        `/api/skills${skillApiPath}`,
        {
          name: skill.name,
          description: skill.description,
          skill_md_url: skill.skill_md_url,
          accept_new_content: true,
        },
        headers ? { headers } : undefined
      );
      onSkillUpdate?.(skill.path, {
        tags: (skill.tags || []).filter((tag) => tag !== 'content-drifted'),
      });
      setContentHold('scan_pending');
      setSkillMd(toSkillMdDocument({
        content: contentHoldMessage(
          'scan_pending',
          'New content accepted. The registry is scanning every file of the skill.',
          true
        ),
      }));
      onShowToast?.('New content accepted; it is served once its security scan passes', 'success');
      onRefreshSuccess?.();
    } catch (error: any) {
      const detail = error.response?.data?.detail;
      onShowToast?.(
        typeof detail === 'string' ? detail : 'Could not accept the new content',
        'error'
      );
    } finally {
      setAcceptingContent(false);
    }
  }, [
    acceptingContent,
    authToken,
    skillApiPath,
    skill.name,
    skill.description,
    skill.skill_md_url,
    skill.path,
    skill.tags,
    onSkillUpdate,
    onShowToast,
    onRefreshSuccess,
  ]);

  // Release content that failed its scan, after an admin reviewed the findings
  // (issue #2200). The registry records who released it and why.
  const handleReleaseAfterReview = useCallback(async () => {
    if (releasingContent) return;
    const reason = window.prompt(
      'Why do the scan findings not block this content? This is recorded in the audit log (10 to 500 characters).'
    );
    if (reason === null) return;
    if (reason.trim().length < 10) {
      onShowToast?.('Give a reason of at least 10 characters', 'error');
      return;
    }
    setReleasingContent(true);
    try {
      const headers = authToken ? { Authorization: `Bearer ${authToken}` } : undefined;
      await axios.post(
        `/api/skills${skillApiPath}/release-reviewed`,
        { reason: reason.trim() },
        headers ? { headers } : undefined
      );
      onSkillUpdate?.(skill.path, {
        is_enabled: true,
        tags: (skill.tags || []).filter((tag) => tag !== 'security-pending'),
      });
      onShowToast?.('Content released after review', 'success');
      onRefreshSuccess?.();
      handleViewDetails();
    } catch (error: any) {
      const detail = error.response?.data?.detail;
      onShowToast?.(
        typeof detail === 'string' ? detail : 'Could not release the content',
        'error'
      );
    } finally {
      setReleasingContent(false);
    }
  }, [
    releasingContent,
    authToken,
    skillApiPath,
    skill.path,
    skill.tags,
    onSkillUpdate,
    onShowToast,
    onRefreshSuccess,
    handleViewDetails,
  ]);

  const handleCheckTools = useCallback(async () => {
    if (loadingToolCheck) return;

    setLoadingToolCheck(true);
    try {
      const headers = authToken ? { Authorization: `Bearer ${authToken}` } : undefined;
      const response = await axios.get(
        `/api/skills${skillApiPath}/tools`,
        headers ? { headers } : undefined
      );
      setToolCheckResult(response.data);
      if (onShowToast) {
        const result = response.data;
        if (result.all_available) {
          onShowToast('All required tools are available', 'success');
        } else {
          onShowToast(`Missing tools: ${result.missing_tools?.join(', ') || 'Unknown'}`, 'error');
        }
      }
    } catch (error: any) {
      console.error('Failed to check tool availability:', error);
      if (onShowToast) {
        onShowToast('Failed to check tool availability', 'error');
      }
    } finally {
      setLoadingToolCheck(false);
    }
  }, [skill.path, authToken, loadingToolCheck, onShowToast]);

  const handleRefreshHealth = useCallback(async () => {
    if (loadingHealthCheck) return;

    setLoadingHealthCheck(true);
    try {
      const headers = authToken ? { Authorization: `Bearer ${authToken}` } : undefined;
      const response = await axios.get(
        `/api/skills${skillApiPath}/health`,
        headers ? { headers } : undefined
      );

      const newStatus = response.data.healthy ? 'healthy' : 'unhealthy';
      setHealthStatus(newStatus);
      setLastCheckedTime(new Date().toISOString());

      // Update parent if callback provided
      if (onSkillUpdate) {
        onSkillUpdate(skill.path, {
          health_status: newStatus,
          last_checked_time: new Date().toISOString()
        } as any);
      }

      if (onShowToast) {
        onShowToast(
          response.data.healthy
            ? 'SKILL.md is accessible'
            : `SKILL.md check failed: ${response.data.error || 'Unknown error'}`,
          response.data.healthy ? 'success' : 'error'
        );
      }
    } catch (error: any) {
      console.error('Failed to check skill health:', error);
      setHealthStatus('unhealthy');
      if (onShowToast) {
        onShowToast('Failed to check skill health', 'error');
      }
    } finally {
      setLoadingHealthCheck(false);
    }
  }, [skill.path, authToken, loadingHealthCheck, onShowToast, onSkillUpdate]);

  const handleViewSecurityScan = useCallback(async () => {
    if (loadingSecurityScan) return;

    setShowSecurityScan(true);
    setLoadingSecurityScan(true);
    try {
      const headers = authToken ? { Authorization: `Bearer ${authToken}` } : undefined;
      const response = await axios.get(
        `/api/skills${skillApiPath}/security-scan`,
        headers ? { headers } : undefined
      );
      setSecurityScanResult(response.data);
    } catch (error: any) {
      if (error.response?.status !== 404) {
        if (onShowToast) {
          onShowToast('Failed to load security scan results', 'error');
        }
      }
      setSecurityScanResult(null);
    } finally {
      setLoadingSecurityScan(false);
    }
  }, [skillApiPath, authToken, loadingSecurityScan, onShowToast]);

  const handleRescan = useCallback(async () => {
    const headers = authToken ? { Authorization: `Bearer ${authToken}` } : undefined;
    const response = await axios.post(
      `/api/skills${skillApiPath}/rescan`,
      undefined,
      headers ? { headers } : undefined
    );
    // Show the full result in the open modal, and push the lightweight summary
    // up so skill.security_scan (the list entry) reflects the new scan. Without
    // this the prop-sync effect would revert the badge to the stale list value
    // when the modal closes.
    setSecurityScanResult(response.data);
    onSkillUpdate?.(skill.path, { security_scan: toScanSummary(response.data) });
  }, [skillApiPath, skill.path, authToken, onSkillUpdate]);

  const getSecurityIconState = () => {
    if (!securityScanResult) {
      return { Icon: ShieldCheckIcon, color: 'text-gray-400 dark:text-gray-500', title: 'View security scan results' };
    }
    if (securityScanResult.scan_failed) {
      return { Icon: ShieldExclamationIcon, color: 'text-danger-500 dark:text-danger-400', title: 'Security scan failed' };
    }
    const hasVulnerabilities = securityScanResult.critical_issues > 0 ||
      securityScanResult.high_severity > 0 ||
      securityScanResult.medium_severity > 0 ||
      securityScanResult.low_severity > 0;
    if (hasVulnerabilities) {
      return { Icon: ShieldExclamationIcon, color: 'text-danger-500 dark:text-danger-400', title: 'Security issues found' };
    }
    return { Icon: ShieldCheckIcon, color: 'text-success-500 dark:text-success-400', title: 'Security scan passed' };
  };

  return (
    <>
      <div className="group rounded-2xl shadow-sm hover:shadow-xl transition-all duration-300 h-full flex flex-col bg-gradient-to-br from-skill-50 to-skill-50 dark:from-skill-900/20 dark:to-skill-900/20 border-2 border-skill-200 dark:border-skill-700 hover:border-skill-300 dark:hover:border-skill-600">
        {/* Header */}
        <div className="p-5 pb-4">
          <div className="flex items-start justify-between mb-4">
            <div className="flex-1 min-w-0">
              <div className="flex items-center gap-2 mb-3 flex-wrap">
                <h3 className="text-lg font-bold text-gray-900 dark:text-white truncate">
                  {skill.name}
                </h3>
                <span className="px-2 py-0.5 text-xs font-semibold bg-gradient-to-r from-skill-100 to-skill-100 text-skill-700 dark:from-skill-900/30 dark:to-skill-900/30 dark:text-skill-300 rounded-full flex-shrink-0 border border-skill-200 dark:border-skill-600">
                  SKILL
                </span>
                <span className={`px-2 py-0.5 text-xs font-semibold rounded-full flex-shrink-0 flex items-center gap-1 ${getVisibilityColor()}`}>
                  {getVisibilityIcon()}
                  {skill.visibility.toUpperCase()}
                </span>
                {skill.status && skill.status !== 'active' && (
                  <StatusBadge status={skill.status} />
                )}
                {/* Discovery badge - ARD discovery-only import (metadata only) */}
                {isArdDiscovery && (
                  <span className="px-2 py-0.5 text-xs font-semibold bg-gradient-to-r from-gray-100 to-gray-100 text-gray-700 dark:from-gray-900/30 dark:to-gray-900/30 dark:text-gray-300 rounded-full flex-shrink-0 border border-gray-200 dark:border-gray-600" title="Discovery-only import — resolve and connect at the source registry">
                    Discovery
                  </span>
                )}
                {/* Proxied badge - served through the gateway generic hop */}
                {skill.is_proxied && (
                  <span
                    className="px-2 py-0.5 text-xs font-semibold bg-info-100 text-info-700 dark:bg-info-900/30 dark:text-info-300 rounded-full flex-shrink-0 border border-info-200 dark:border-info-600"
                    title={
                      skill.proxy_client_url
                        ? `Clients connect at ${skill.proxy_client_url}` +
                          (skill.proxy_target_url ? ` (forwards to ${skill.proxy_target_url})` : '')
                        : 'Served through the gateway proxy'
                    }
                  >
                    Proxied
                  </span>
                )}
              </div>

              <code className="text-xs text-fg-muted bg-gray-500/10 px-2 py-1 rounded font-mono">
                {skill.path}
              </code>
              {skill.version && (
                <span className="ml-2 text-xs text-gray-500 dark:text-gray-400">
                  v{skill.version}
                </span>
              )}
              {skill.author && (
                <span className="ml-2 text-xs text-gray-500 dark:text-gray-400">
                  by {skill.author}
                </span>
              )}
            </div>

            {/* Interactive actions — hidden entirely for ARD discovery-only
                imports so the card is fully read-only. */}
            {!isArdDiscovery && (
              <div className="flex items-center gap-1">
                {canModify && (
                  <>
                    <button
                      className="p-2 text-gray-400 hover:text-gray-600 dark:hover:text-gray-300 hover:bg-gray-50 dark:hover:bg-gray-700/50 rounded-lg transition-all duration-200 flex-shrink-0"
                      onClick={() => onEdit?.(skill)}
                      title="Edit skill"
                    >
                      <PencilIcon className="h-4 w-4" />
                    </button>
                    <button
                      className="p-2 text-gray-400 hover:text-danger-600 dark:hover:text-danger-400 hover:bg-danger-50 dark:hover:bg-danger-900/30 rounded-lg transition-all duration-200 flex-shrink-0"
                      onClick={() => onDelete?.(skillApiPath)}
                      title="Delete skill"
                    >
                      <TrashIcon className="h-4 w-4" />
                    </button>
                  </>
                )}

                {/* Tool Check Button */}
                {skill.allowed_tools && skill.allowed_tools.length > 0 && (
                  <button
                    onClick={handleCheckTools}
                    disabled={loadingToolCheck}
                    className={`p-2 hover:bg-gray-50 dark:hover:bg-gray-700/50 rounded-lg transition-all duration-200 flex-shrink-0 ${
                      toolCheckResult?.all_available === true
                        ? 'text-success-500 dark:text-success-400'
                        : toolCheckResult?.all_available === false
                        ? 'text-danger-500 dark:text-danger-400'
                        : 'text-gray-400 dark:text-gray-500'
                    }`}
                    title="Check tool availability"
                  >
                    <WrenchScrewdriverIcon className={`h-4 w-4 ${loadingToolCheck ? 'animate-spin' : ''}`} />
                  </button>
                )}

                {/* Security Scan Button */}
                <button
                  onClick={handleViewSecurityScan}
                  className={`p-2 hover:bg-gray-50 dark:hover:bg-gray-700/50 rounded-lg transition-all duration-200 flex-shrink-0 ${getSecurityIconState().color}`}
                  title={getSecurityIconState().title}
                  aria-label={getSecurityIconState().title}
                >
                  {React.createElement(getSecurityIconState().Icon, { className: `h-4 w-4 ${loadingSecurityScan ? 'animate-pulse' : ''}` })}
                </button>

                {/* Connect Button — always rendered so its absence never has to
                    be interpreted; disabled, with the reason as a tooltip, when
                    the skill is not routed through the gateway. */}
                <ProxyConnectButton
                  clientUrl={skill.proxy_client_url}
                  targetUrl={skill.proxy_target_url}
                />

                {/* Details Button */}
                <button
                  onClick={handleViewDetails}
                  className="p-2 text-gray-400 hover:text-skill-600 dark:hover:text-skill-300 hover:bg-skill-50 dark:hover:bg-skill-700/50 rounded-lg transition-all duration-200 flex-shrink-0"
                  title="View SKILL.md content"
                >
                  <InformationCircleIcon className="h-4 w-4" />
                </button>
              </div>
            )}
          </div>

          {/* Description */}
          <p className="text-gray-600 dark:text-gray-300 text-sm leading-relaxed line-clamp-2 mb-4">
            {skill.description || 'No description available'}
          </p>

          {/* Tags */}
          {skill.tags && skill.tags.length > 0 && (
            <div className="flex flex-wrap gap-1.5 mb-4">
              {skill.tags.slice(0, 3).map((tag) => (
                <span
                  key={tag}
                  className={`px-2 py-1 text-xs font-medium rounded ${
                    tag === 'security-pending' || tag === 'content-drifted'
                      ? 'bg-danger-50 dark:bg-danger-900/30 text-danger-700 dark:text-danger-300 border border-danger-200 dark:border-danger-700'
                      : 'bg-skill-50 dark:bg-skill-900/30 text-skill-700 dark:text-skill-300'
                  }`}
                >
                  #{tag}
                </span>
              ))}
              {skill.tags.length > 3 && (
                <span className="px-2 py-1 text-xs font-medium bg-gray-500/10 text-fg-muted rounded">
                  +{skill.tags.length - 3}
                </span>
              )}
            </div>
          )}

          {/* Target Agents */}
          {skill.target_agents && skill.target_agents.length > 0 && (
            <div className="mb-4">
              <span className="text-xs text-gray-500 dark:text-gray-400">Target agents: </span>
              <span className="text-xs text-skill-700 dark:text-skill-300">
                {skill.target_agents.join(', ')}
              </span>
            </div>
          )}

          {/* Tools Count — hidden entirely for ARD discovery-only imports
              (no tools published by source). */}
          {!isArdDiscovery && skill.allowed_tools && skill.allowed_tools.length > 0 && (
            <div className="flex items-center gap-2 mb-4">
              <WrenchScrewdriverIcon className="h-4 w-4 text-skill-600 dark:text-skill-400" />
              <span className="text-xs text-gray-600 dark:text-gray-300">
                {skill.allowed_tools.length} tool{skill.allowed_tools.length !== 1 ? 's' : ''} required
              </span>
              {toolCheckResult && (
                toolCheckResult.all_available ? (
                  <CheckCircleIcon className="h-4 w-4 text-success-500" title="All tools available" />
                ) : (
                  <XCircleIcon className="h-4 w-4 text-danger-500" title="Some tools missing" />
                )
              )}
            </div>
          )}
        </div>

        {/* Stats */}
        <div className="px-5 pb-4">
          <div className="flex items-center gap-4">
            <div className="flex items-center gap-2">
              <div className="p-1.5 bg-skill-50 dark:bg-skill-900/30 rounded">
                <SparklesIcon className="h-4 w-4 text-skill-600 dark:text-skill-400" />
              </div>
              <div>
                <div className="text-xs text-gray-500 dark:text-gray-400">Registry</div>
                <div className="text-sm font-semibold text-gray-900 dark:text-white">
                  {skill.registry_name || 'local'}
                </div>
              </div>
            </div>

            {/* Rating Widget — hidden for ARD discovery-only imports (read-only). */}
            {!isArdDiscovery && (
              <StarRatingWidget
                resourceType="skills"
                path={skillApiPath}
                initialRating={skill.num_stars || 0}
                initialCount={skill.rating_details?.length || 0}
                ratingDetails={skill.rating_details}
                authToken={authToken}
                onShowToast={onShowToast}
              />
            )}

            {/* ARD discovery-only: link back to the source registry's descriptor,
                if present (ard_source_url / skill_md_url). */}
            {isArdDiscovery && ardSourceUrl && (
              <SafeLink
                href={ardSourceUrl}
                target="_blank"
                rel="noopener noreferrer"
                className="flex items-center gap-1 text-xs text-skill-700 dark:text-skill-300 hover:underline"
              >
                <ArrowTopRightOnSquareIcon className="h-3 w-3" />
                View at source ↗
              </SafeLink>
            )}

            {/* SKILL.md Link — non-discovery only (discovery shows "View at source"). */}
            {!isArdDiscovery && skill.skill_md_url && (
              <SafeLink
                href={skill.skill_md_url}
                target="_blank"
                rel="noopener noreferrer"
                className="flex items-center gap-1 text-xs text-skill-700 dark:text-skill-300 hover:underline"
              >
                <ArrowTopRightOnSquareIcon className="h-3 w-3" />
                SKILL.md
              </SafeLink>
            )}
          </div>
        </div>

        {/* Footer */}
        <div className="mt-auto px-5 py-4 border-t border-skill-100 dark:border-skill-700 bg-skill-50/50 dark:bg-skill-900/30 rounded-b-2xl">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-4">
              {/* Status indicators — entirely hidden for ARD discovery-only imports:
                  they are always enabled and read-only (so the "Enabled" dot is
                  pointless), and have no health check. */}
              {!isArdDiscovery && (
                <>
                  {/* Status Indicator */}
                  <div className="flex items-center gap-2">
                    <div className={`w-3 h-3 rounded-full ${
                      skill.is_enabled
                        ? 'bg-success-400 shadow-lg shadow-success-400/30'
                        : 'bg-gray-300 dark:bg-gray-600'
                    }`} />
                    <span className="text-sm font-medium text-gray-700 dark:text-gray-300">
                      {skill.is_enabled ? 'Enabled' : 'Disabled'}
                    </span>
                    {skill.tags?.includes('content-drifted') && (
                      <span className="text-xs text-danger-600 dark:text-danger-400 font-medium" title="The skill's content changed at the source since it was approved, so it is not served. Open the skill and accept the new content.">
                        — content drifted
                      </span>
                    )}
                    {!skill.is_enabled && skill.tags?.includes('security-pending') && !skill.tags?.includes('content-drifted') && (
                      <span className="text-xs text-danger-600 dark:text-danger-400 font-medium">
                        — security review pending
                      </span>
                    )}
                  </div>

                  <div className="w-px h-4 bg-skill-200 dark:bg-skill-600" />

                  {/* Health Status */}
                  <div className="flex items-center gap-2">
                    <div className={`w-3 h-3 rounded-full ${
                      healthStatus === 'healthy'
                        ? 'bg-success-400 shadow-lg shadow-success-400/30'
                        : healthStatus === 'unhealthy'
                        ? 'bg-danger-400 shadow-lg shadow-danger-400/30'
                        : 'bg-warning-400 shadow-lg shadow-warning-400/30'
                    }`} />
                    <span className="text-sm font-medium text-gray-700 dark:text-gray-300">
                      {healthStatus === 'healthy' ? 'Healthy' :
                       healthStatus === 'unhealthy' ? 'Unhealthy' : 'Unknown'}
                    </span>
                  </div>
                </>
              )}
            </div>

            {/* Controls */}
            <div className="flex items-center gap-3">
              {/* Last Checked */}
              {(() => {
                const timeText = formatTimeSince(lastCheckedTime);
                return lastCheckedTime && timeText ? (
                  <div className="text-xs text-gray-500 dark:text-gray-300 flex items-center gap-1.5">
                    <ClockIcon className="h-3.5 w-3.5" />
                    <span>{timeText}</span>
                  </div>
                ) : null;
              })()}

              {/* Refresh Health Button — hidden for ARD discovery-only imports
                  (no health check). */}
              {canHealthCheck && !isArdDiscovery && (
                <button
                  onClick={handleRefreshHealth}
                  disabled={loadingHealthCheck}
                  className="p-2.5 text-fg-subtle hover:text-skill-600 dark:hover:text-skill-400 hover:bg-skill-50 dark:hover:bg-skill-900/20 rounded-lg transition-all duration-200 disabled:opacity-50"
                  title="Check SKILL.md accessibility"
                  aria-label={`Check health for ${skill.name}`}
                >
                  <ArrowPathIcon className={`h-4 w-4 ${loadingHealthCheck ? 'animate-spin' : ''}`} />
                </button>
              )}

              {/* Toggle Switch — hidden for ARD discovery-only imports (read-only). */}
              {canToggle && !isArdDiscovery && (
                <label className="relative inline-flex items-center cursor-pointer" onClick={(e) => e.stopPropagation()}>
                  <input
                    type="checkbox"
                    checked={skill.is_enabled}
                    onChange={(e) => {
                      e.stopPropagation();
                      onToggle(skill.path, e.target.checked);
                    }}
                    className="sr-only peer"
                  />
                  <div className={`relative w-12 h-6 rounded-full transition-colors duration-200 ease-in-out peer-focus-visible:outline peer-focus-visible:outline-2 peer-focus-visible:outline-offset-2 peer-focus-visible:outline-focus ${
                    skill.is_enabled
                      ? 'bg-skill-600'
                      : 'bg-gray-300 dark:bg-gray-600'
                  }`}>
                    <div className={`absolute top-0.5 left-0.5 w-5 h-5 bg-white rounded-full transition-transform duration-200 ease-in-out ${
                      skill.is_enabled ? 'translate-x-6' : 'translate-x-0'
                    }`} />
                  </div>
                </label>
              )}
            </div>
          </div>
        </div>
      </div>

      {/* Skill Details Modal */}
      {showDetails && (
        <div className="fixed inset-0 bg-black/50 flex items-center justify-center p-4 z-50">
          <div className="bg-surface-overlay border border-line shadow-xl rounded-lg p-6 w-full max-w-4xl max-h-[90vh] overflow-y-auto">
            <div className="flex items-center justify-between mb-4">
              <div className="flex items-center gap-2 flex-wrap min-w-0">
                <h3 className="text-lg font-semibold text-fg">
                  {skill.name}
                </h3>
                <SkillMcpStatusBadge skillApiPath={skillApiPath} authToken={authToken} />
              </div>
              <button
                onClick={() => setShowDetails(false)}
                className="btn-icon"
              >
                <svg className="h-6 w-6" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M6 18L18 6M6 6l12 12" />
                </svg>
              </button>
            </div>

            {skill.path && (
              <div className="mb-4">
                <ResourceBoundTokenButton
                  resourceType="skill"
                  resourceId={skill.path}
                  resourceName={skill.name}
                />
              </div>
            )}

            {/* Action buttons */}
            <div className="flex items-center gap-4 mb-4 pb-4 border-b border-gray-200 dark:border-gray-700">
              <ProxyConnectButton
                label="Connect"
                clientUrl={skill.proxy_client_url}
                targetUrl={skill.proxy_target_url}
              />
              {skill.skill_md_url && (
                <SafeLink
                  href={skill.skill_md_url}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="flex items-center gap-1 text-sm text-skill-700 dark:text-skill-300 hover:underline"
                >
                  <ArrowTopRightOnSquareIcon className="h-4 w-4" />
                  View Skill
                </SafeLink>
              )}
              {skill.repository_url && (
                <SafeLink
                  href={skill.repository_url}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="flex items-center gap-1 text-sm text-skill-700 dark:text-skill-300 hover:underline"
                >
                  <ArrowTopRightOnSquareIcon className="h-4 w-4" />
                  View Repo
                </SafeLink>
              )}
              {skillMdContent && (
                <>
                  <button
                    onClick={() => {
                      navigator.clipboard.writeText(skillMdContent);
                      if (onShowToast) {
                        onShowToast('SKILL.md copied to clipboard', 'success');
                      }
                    }}
                    className="flex items-center gap-1 text-sm text-gray-600 dark:text-gray-400 hover:text-skill-700 dark:hover:text-skill-300 transition-colors"
                    title="Copy to clipboard"
                  >
                    <ClipboardIcon className="h-4 w-4" />
                    Copy
                  </button>
                  <button
                    onClick={() => {
                      const blob = new Blob([skillMdContent], { type: 'text/markdown' });
                      const url = URL.createObjectURL(blob);
                      const a = document.createElement('a');
                      a.href = url;
                      a.download = `${skill.name || 'skill'}.md`;
                      document.body.appendChild(a);
                      a.click();
                      document.body.removeChild(a);
                      URL.revokeObjectURL(url);
                    }}
                    className="flex items-center gap-1 text-sm text-gray-600 dark:text-gray-400 hover:text-skill-700 dark:hover:text-skill-300 transition-colors"
                    title="Download SKILL.md"
                  >
                    <ArrowDownTrayIcon className="h-4 w-4" />
                    Download
                  </button>
                </>
              )}
            </div>

            {loadingDetails ? (
              <div className="flex items-center justify-center py-12">
                <div className="animate-spin rounded-full h-8 w-8 border-b-2 border-skill-600"></div>
              </div>
            ) : skillMd && skillMdContent ? (
              <SkillMdView skillMd={skillMd}>
                {contentHold && (
                  <div className="mt-4 flex flex-wrap items-center gap-3">
                    {canModify && contentHold !== 'scan_pending' && (
                      <button
                        type="button"
                        onClick={handleAcceptNewContent}
                        disabled={acceptingContent}
                        className="px-4 py-2 text-sm font-medium rounded-lg bg-skill-600 text-white hover:bg-skill-700 disabled:opacity-50 transition-colors"
                      >
                        {acceptingContent ? 'Accepting...' : 'Accept new content'}
                      </button>
                    )}
                    {isAdmin && contentHold === 'scan_failed' && (
                      <button
                        type="button"
                        onClick={handleReleaseAfterReview}
                        disabled={releasingContent}
                        className="px-4 py-2 text-sm font-medium rounded-lg border border-danger-400 text-danger-700 dark:text-danger-300 hover:bg-danger-50 dark:hover:bg-danger-900/30 disabled:opacity-50 transition-colors"
                        title="Serve this exact content although its scan failed. Review the scan findings first."
                      >
                        {releasingContent ? 'Releasing...' : 'Release after review'}
                      </button>
                    )}
                    <button
                      type="button"
                      onClick={handleViewDetails}
                      className="px-4 py-2 text-sm font-medium rounded-lg border border-skill-300 dark:border-skill-600 text-gray-700 dark:text-gray-300 hover:bg-skill-50 dark:hover:bg-skill-900/30 transition-colors"
                    >
                      Check again
                    </button>
                  </div>
                )}
                {/* Resources section (self-gated: hidden for federated skills,
                    empty manifests, and skills without manifests).

                    The manifest is sourced from the /content fetch above
                    because the listing schema (SkillInfo) intentionally
                    omits resource_manifest to keep the listing payload
                    small; only the full SkillCard exposes it. */}
                <SkillResources
                  skill={skill}
                  skillApiPath={skillApiPath}
                  authToken={authToken}
                  skillMdContent={skillMdContent}
                  resourceManifest={resourceManifest}
                />
              </SkillMdView>
            ) : (
              <div className="text-center py-12 text-fg-muted">
                <p>Could not load SKILL.md content.</p>
                <p className="mt-2 text-sm">
                  Try visiting the{' '}
                  <SafeLink
                    href={skill.skill_md_url}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="text-skill-600 hover:underline"
                  >
                    source URL
                  </SafeLink>{' '}
                  directly.
                </p>
              </div>
            )}
          </div>
        </div>
      )}
      {/* Security Scan Modal */}
      <SecurityScanModal
        resourceName={skill.name}
        resourceType="skill"
        isOpen={showSecurityScan}
        onClose={() => setShowSecurityScan(false)}
        loading={loadingSecurityScan}
        scanResult={securityScanResult}
        onRescan={canModify ? handleRescan : undefined}
        canRescan={canModify}
        onShowToast={onShowToast}
      />
    </>
  );
});

SkillCard.displayName = 'SkillCard';

export default SkillCard;
