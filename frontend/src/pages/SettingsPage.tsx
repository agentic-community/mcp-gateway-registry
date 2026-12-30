import React, { Suspense, lazy, useState, useEffect } from 'react';
import clsx from 'clsx';
import { useNavigate, useLocation } from 'react-router-dom';
import {
  ChevronDownIcon,
  ChevronRightIcon,
  UsersIcon,
  GlobeAltIcon,
  ArrowLeftIcon,
  ClipboardDocumentListIcon,
  CogIcon,
  ServerStackIcon,
  IdentificationIcon,
  DocumentTextIcon,
  ArrowDownTrayIcon,
  AdjustmentsHorizontalIcon,
} from '@heroicons/react/24/outline';
import FederationPeers from '../components/FederationPeers';
import FederationPeerForm from '../components/FederationPeerForm';
import ConfigPanel from '../components/ConfigPanel';
import VirtualServerList from '../components/VirtualServerList';
import PageFallback from '../components/PageFallback';
import IAMGroups from '../components/IAMGroups';
import IAMUsers from '../components/IAMUsers';
import IAMM2M from '../components/IAMM2M';
import IAMRateLimits from '../components/IAMRateLimits';
import IAMUserGroups from '../components/IAMUserGroups';
import RegistryCardSettings from '../components/RegistryCardSettings';
import ApplicationLogs from '../components/ApplicationLogs';
import ExternalRegistries from '../components/ExternalRegistries';
import DataExport from '../components/DataExport';
import { useAuth } from '../contexts/AuthContext';
import { canAccessSettings } from '../utils/permissions';
import { useRegistryConfig } from '../hooks/useRegistryConfig';

// The audit grid (AG Grid) is the heaviest settings panel; load it on demand
// so the other settings panels do not download it.
const AuditLogsPage = lazy(() => import('./AuditLogsPage'));
const OwnershipAdmin = lazy(() => import('./OwnershipAdmin'));


interface ToastState {
  show: boolean;
  message: string;
  type: 'success' | 'error' | 'info';
}

interface SettingsItem {
  id: string;
  label: string;
  path: string;
}

interface SettingsCategory {
  id: string;
  label: string;
  icon: React.ReactNode;
  items: SettingsItem[];
  disabled?: boolean; // Greyed out, not clickable -- for future categories
  adminOnly?: boolean; // Visible only to admins
}

/**
 * Settings categories configuration.
 * All active categories require admin access -- gated at the page level.
 * Disabled categories are shown greyed out as a preview of upcoming features.
 *
 * Known issue: Hard-refreshing or directly navigating to a sub-path like
 * /settings/iam/groups causes a blank page because Create React App
 * (homepage: ".") generates relative asset paths. The browser resolves
 * ./static/js/main.xxx.js relative to the current URL, requesting
 * /settings/iam/static/js/main.xxx.js which returns HTML from the SPA
 * catch-all instead of JavaScript.
 * Root fix: inject <base href="/"> in registry/main.py _build_cached_index_html().
 */
const SETTINGS_CATEGORIES: SettingsCategory[] = [
  {
    id: 'registry',
    label: 'Registry',
    icon: <IdentificationIcon className="h-5 w-5" />,
    items: [
      { id: 'card', label: 'Registry Card', path: '/settings/registry/card' },
    ],
  },
  {
    id: 'audit',
    label: 'Audit',
    icon: <ClipboardDocumentListIcon className="h-5 w-5" />,
    items: [
      { id: 'logs', label: 'Audit Logs', path: '/settings/audit/logs' },
    ],
  },
  {
    id: 'app-logs',
    label: 'Application Logs',
    icon: <DocumentTextIcon className="h-5 w-5" />,
    items: [
      { id: 'viewer', label: 'Log Viewer', path: '/settings/app-logs/viewer' },
    ],
  },
  {
    id: 'federation',
    label: 'Federation',
    icon: <GlobeAltIcon className="h-5 w-5" />,
    items: [
      { id: 'peers', label: 'Peers', path: '/settings/federation/peers' },
      { id: 'external-registries', label: 'External Registries', path: '/settings/federation/external-registries' },
    ],
  },
  {
    id: 'virtual-mcp',
    label: 'Virtual MCP',
    icon: <ServerStackIcon className="h-5 w-5" />,
    items: [
      { id: 'servers', label: 'Virtual Servers', path: '/settings/virtual-mcp/servers' },
    ],
  },
  {
    id: 'iam',
    label: 'IAM',
    icon: <UsersIcon className="h-5 w-5" />,
    items: [
      { id: 'groups', label: 'Groups', path: '/settings/iam/groups' },
      { id: 'users', label: 'Users', path: '/settings/iam/users' },
      { id: 'm2m', label: 'M2M Accounts', path: '/settings/iam/m2m' },
      { id: 'user-groups', label: 'User Groups', path: '/settings/iam/user-groups' },
      { id: 'ownership', label: 'Ownership', path: '/settings/iam/ownership' },
    ],
  },
  {
    id: 'traffic-management',
    label: 'Traffic Management',
    icon: <AdjustmentsHorizontalIcon className="h-5 w-5" />,
    items: [
      { id: 'rate-limits', label: 'Rate Limits', path: '/settings/traffic/rate-limits' },
    ],
  },
  {
    id: 'notifications',
    label: 'Notifications',
    icon: <ClipboardDocumentListIcon className="h-5 w-5" />,
    items: [],
    disabled: true,
  },
  {
    id: 'system-config',
    label: 'System Config',
    icon: <CogIcon className="h-5 w-5" />,
    items: [
      { id: 'configuration', label: 'Configuration', path: '/settings/system-config/configuration' },
    ],
    adminOnly: true,
  },
  {
    id: 'data-export',
    label: 'Data Export',
    icon: <ArrowDownTrayIcon className="h-5 w-5" />,
    items: [
      { id: 'export', label: 'Export', path: '/settings/data-export/export' },
    ],
    adminOnly: true,
  },
];


/**
 * SettingsPage component provides a VS Code-style settings interface.
 *
 * Features a collapsible sidebar with categories and a main content area
 * that renders the appropriate component based on the current route.
 */
const SettingsPage: React.FC = () => {
  const navigate = useNavigate();
  const location = useLocation();
  const { user, loading } = useAuth();
  const { config } = useRegistryConfig();

  // Issue #1127: the User Groups tab is only useful when the active auth
  // provider is in the IDP fallback allowlist (e.g. PingFederate). For
  // Keycloak/Okta/Entra/etc. JWTs already carry groups, so the tab does
  // nothing useful. Backend exposes `user_group_management_enabled` to gate
  // this from a single source of truth.
  const userGroupsEnabled = config?.user_group_management_enabled ?? false;

  // All settings categories require admin -- no per-category filtering.
  // Within the IAM category we additionally drop the User Groups entry when
  // the backend has it disabled, so the tab disappears from the nav.
  const visibleCategories = canAccessSettings(user)
    ? SETTINGS_CATEGORIES.map((category) => {
        if (category.id !== 'iam') return category;
        return {
          ...category,
          items: category.items.filter(
            (item) => item.id !== 'user-groups' || userGroupsEnabled
          ),
        };
      })
    : [];

  // Track which categories are expanded - auto-expand based on current path
  const [expandedCategories, setExpandedCategories] = useState<Set<string>>(() => {
    const initial = new Set(['registry']);
    // Auto-expand the category matching the current route
    for (const category of SETTINGS_CATEGORIES) {
      for (const item of category.items) {
        if (location.pathname.startsWith(item.path) || location.pathname.startsWith(`/settings/${category.id}`)) {
          initial.add(category.id);
        }
      }
    }
    return initial;
  });

  // Toast notification state
  const [toast, setToast] = useState<ToastState>({
    show: false,
    message: '',
    type: 'success',
  });

  // Redirect non-admin users to home (only after auth has loaded)
  useEffect(() => {
    if (!loading && !canAccessSettings(user)) {
      navigate('/', { replace: true });
    }
  }, [user, loading, navigate]);

  // Auto-dismiss toast after 4 seconds
  useEffect(() => {
    if (toast.show) {
      const timer = setTimeout(() => {
        setToast((prev) => ({ ...prev, show: false }));
      }, 4000);
      return () => clearTimeout(timer);
    }
  }, [toast.show]);

  // Show spinner while auth is loading.
  // Must return a valid element (not null) because Layout uses cloneElement.
  if (loading) {
    return (
      <div className="flex justify-center items-center py-20">
        <div className="animate-spin rounded-full h-8 w-8 border-b-2 border-purple-600"></div>
      </div>
    );
  }

  /**
   * Show a toast notification.
   */
  const showToast = (message: string, type: 'success' | 'error' | 'info' = 'success') => {
    setToast({ show: true, message, type });
  };

  /**
   * Toggle category expansion.
   */
  const toggleCategory = (categoryId: string) => {
    setExpandedCategories((prev) => {
      const next = new Set(prev);
      if (next.has(categoryId)) next.delete(categoryId);
      else next.add(categoryId);
      return next;
    });
  };

  /**
   * Check if a path is currently active.
   */
  const isActivePath = (path: string): boolean => {
    return location.pathname.startsWith(path);
  };

  /**
   * Get the current active item ID.
   */
  const getActiveItemId = (): string | null => {
    for (const category of SETTINGS_CATEGORIES) {
      for (const item of category.items) {
        if (isActivePath(item.path)) {
          return item.id;
        }
      }
    }
    return null;
  };

  /**
   * Render the content area based on current route.
   */
  const renderContent = () => {
    const path = location.pathname;

    // Audit > Logs
    if (path === '/settings/audit/logs' || path === '/settings/audit') {
      return <AuditLogsPage />;
    }

    // Application Logs > Viewer
    if (path === '/settings/app-logs/viewer' || path === '/settings/app-logs') {
      return <ApplicationLogs onShowToast={showToast} />;
    }

    // Registry > Card
    if (path === '/settings/registry/card' || path === '/settings/registry') {
      return <RegistryCardSettings onShowToast={showToast} />;
    }

    // Federation > External Registries
    if (path === '/settings/federation/external-registries') {
      return <ExternalRegistries onShowToast={showToast} />;
    }

    // Federation > Peers list
    if (path === '/settings/federation/peers' || path === '/settings/federation') {
      return <FederationPeers onShowToast={showToast} />;
    }

    // Federation > Add peer
    if (path === '/settings/federation/peers/add') {
      return <FederationPeerForm onShowToast={showToast} />;
    }

    // Federation > Edit peer
    const editMatch = path.match(/^\/settings\/federation\/peers\/([^/]+)\/edit$/);
    if (editMatch) {
      return <FederationPeerForm peerId={editMatch[1]} onShowToast={showToast} />;
    }

    // Virtual MCP > Servers
    if (path === '/settings/virtual-mcp/servers' || path === '/settings/virtual-mcp') {
      return <VirtualServerList onShowToast={showToast} />;
    }

    // System Config > Configuration
    if (path === '/settings/system-config/configuration' || path === '/settings/system-config') {
      return <ConfigPanel showToast={showToast} />;
    }

    // Data Export > Export
    if (path === '/settings/data-export/export' || path === '/settings/data-export') {
      return <DataExport onShowToast={showToast} />;
    }

    // IAM > Groups
    if (path === '/settings/iam/groups' || path === '/settings/iam') {
      return <IAMGroups onShowToast={showToast} />;
    }

    // IAM > Users
    if (path === '/settings/iam/users') {
      return <IAMUsers onShowToast={showToast} />;
    }

    // IAM > Ownership (owner account ids, report and backfill)
    if (path === '/settings/iam/ownership') {
      return <OwnershipAdmin onShowToast={showToast} />;
    }

    // IAM > M2M Accounts
    if (path === '/settings/iam/m2m') {
      return <IAMM2M onShowToast={showToast} />;
    }

    // Traffic Management > Rate Limits (definitions CRUD; issue #295). The legacy
    // /settings/iam/rate-limits path is kept as an alias so old bookmarks/deep
    // links still resolve after the move out of IAM.
    if (
      path === '/settings/traffic/rate-limits' ||
      path === '/settings/traffic' ||
      path === '/settings/iam/rate-limits'
    ) {
      return <IAMRateLimits onShowToast={showToast} />;
    }

    // IAM > User Groups (idp_user_groups fallback records).
    // Issue #1127: gated by the backend's user_group_management_enabled flag.
    // When disabled, surface an inline empty state instead of the component so
    // a deep link or stale bookmark does not yield a tab-less broken view.
    if (path === '/settings/iam/user-groups') {
      if (!userGroupsEnabled) {
        return (
          <div className="py-12 text-center text-sm text-gray-500 dark:text-gray-400">
            User Groups management is not available for the active auth provider.
          </div>
        );
      }
      return <IAMUserGroups onShowToast={showToast} />;
    }

    // Default to Audit Logs (all settings require admin)
    return <AuditLogsPage />;
  };

  const activeItemId = getActiveItemId();


  return (
    <div className="flex h-full flex-col">
      {/* Header with back button */}
      <div className="mb-6 flex items-center gap-3">
        <button
          type="button"
          onClick={() => navigate('/')}
          className="btn-icon"
          title="Back to Dashboard"
          aria-label="Back to Dashboard"
        >
          <ArrowLeftIcon className="h-5 w-5" />
        </button>
        <h1 className="text-2xl font-semibold tracking-tight text-fg">Settings</h1>
      </div>

      {/* Main content area with sidebar */}
      <div className="flex flex-1 items-start gap-6">
        {/* Sidebar */}
        <div className="sticky top-0 w-60 flex-shrink-0">
          <div className="card p-2">
            <nav className="space-y-0.5" aria-label="Settings sections">
              {visibleCategories.map((category) => (
                <div key={category.id}>
                  {/* Category header */}
                  <button
                    type="button"
                    onClick={() => !category.disabled && toggleCategory(category.id)}
                    disabled={category.disabled}
                    aria-expanded={!category.disabled && expandedCategories.has(category.id)}
                    className={clsx(
                      'flex w-full items-center justify-between rounded-lg px-3 py-2 text-sm font-medium transition-colors',
                      category.disabled
                        ? 'cursor-not-allowed text-fg-subtle opacity-60'
                        : 'text-fg hover:bg-surface-hover',
                    )}
                  >
                    <div className="flex items-center gap-3">
                      <span className={clsx('text-fg-subtle', category.disabled && 'opacity-40')}>
                        {category.icon}
                      </span>
                      <span>{category.label}</span>
                    </div>
                    {!category.disabled && (
                      expandedCategories.has(category.id) ? (
                        <ChevronDownIcon className="h-4 w-4" />
                      ) : (
                        <ChevronRightIcon className="h-4 w-4" />
                      )
                    )}
                  </button>

                  {/* Category items */}
                  {!category.disabled && expandedCategories.has(category.id) && (
                    <div className="mb-1 ml-5 mt-0.5 space-y-0.5 border-l border-line pl-3">
                      {category.items.map((item) => (
                        <button
                          key={item.id}
                          type="button"
                          onClick={() => navigate(item.path)}
                          aria-current={activeItemId === item.id ? 'page' : undefined}
                          className={clsx(
                            'w-full rounded-lg px-3 py-1.5 text-left text-sm transition-colors',
                            activeItemId === item.id
                              ? 'bg-accent-soft font-medium text-accent-soft-fg'
                              : 'text-fg-muted hover:bg-surface-hover hover:text-fg',
                          )}
                        >
                          {item.label}
                        </button>
                      ))}
                    </div>
                  )}
                </div>
              ))}
            </nav>
          </div>
        </div>

        {/* Content area */}
        <div className="min-w-0 flex-1">
          <div className="card p-6">
            <Suspense fallback={<PageFallback />}>{renderContent()}</Suspense>
          </div>
        </div>
      </div>

      {/* Toast notification */}
      {toast.show && (
        <div
          role="status"
          className={clsx(
            'fixed bottom-4 right-4 z-50 rounded-lg px-4 py-3 text-sm font-medium text-white shadow-lg transition-all duration-300',
            toast.type === 'success' ? 'bg-success-600' : toast.type === 'error' ? 'bg-danger-600' : 'bg-info-600',
          )}
        >
          {toast.message}
        </div>
      )}
    </div>
  );
};

export default SettingsPage;
