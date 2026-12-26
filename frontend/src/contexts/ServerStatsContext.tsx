import React, { createContext, useContext, useState, useEffect, useCallback, useRef, ReactNode } from 'react';
import axios from 'axios';
import { useRegistryConfig } from '../hooks/useRegistryConfig';
import type { LocalRuntime } from '../types/server';
import type { CustomEntityRecord, CustomTypeDescriptor } from '../types/customEntity';
import {
  CUSTOM_ENTITY_PAGE_SIZE,
  fetchAllPages,
} from '../utils/fetchAllPages';

interface ServerVersion {
  version: string;
  proxy_pass_url: string;
  status: string;
  is_default: boolean;
}

interface SyncMetadata {
  is_federated?: boolean;
  source_peer_id?: string;
  upstream_path?: string;
  last_synced_at?: string;
  is_read_only?: boolean;
}

interface Server {
  name: string;
  path: string;
  description?: string;
  official?: boolean;
  enabled: boolean;
  tags?: string[];
  last_checked_time?: string;
  usersCount?: number;
  rating?: number;
  rating_details?: Array<{ user: string; rating: number }>;
  // Lightweight scan summary from the list payload, used to colour the shield
  // icon without a per-card /security-scan fetch. Undefined if not yet scanned.
  security_scan_pending?: boolean;
  security_scan?: {
    scan_failed?: boolean;
    critical_issues?: number;
    high_severity?: number;
    medium_severity?: number;
    low_severity?: number;
  } | null;
  status?: 'healthy' | 'healthy-auth-expired' | 'unhealthy' | 'unknown' | 'local';
  num_tools?: number;
  // MCP Apps: tools that open an interactive page in the chat client.
  num_mcp_app_tools?: number;
  // Issue #2022: set from metadata.openapi_server.slug for OpenAPI MCP servers.
  openapi_server_slug?: string;
  type: 'server' | 'agent';
  proxy_pass_url?: string;
  // ARD discovery imports (#1296): URL to the source registry's server.json
  // descriptor, and the record-kind marker for ingested entries.
  ard_source_url?: string;
  record_kind?: string;
  // Local-server fields
  deployment?: 'remote' | 'local';
  local_runtime?: LocalRuntime;
  version?: string;
  versions?: ServerVersion[];
  default_version?: string;
  mcp_server_version?: string;
  mcp_server_version_previous?: string;
  mcp_server_version_updated_at?: string;
  sync_metadata?: SyncMetadata;
  ans_metadata?: {
    ans_agent_id: string;
    status: 'verified' | 'expired' | 'revoked' | 'not_found' | 'pending';
    domain?: string;
    organization?: string;
    certificate?: {
      not_after?: string;
      subject_dn?: string;
      issuer_dn?: string;
    };
    last_verified?: string;
  };
  registered_by?: string | null;
  trust_level?: string;
  visibility?: string;
  supported_protocol?: string | null;
  lifecycle_status?: 'active' | 'draft' | 'deprecated' | 'beta';
  // Gateway-proxy opt-in. proxy_client_url is the read-only, auto-derived
  // client path; proxy_target_url is the origin/backend URL.
  is_proxied?: boolean;
  proxy_target_url?: string;
  proxy_client_url?: string;
  // Servers only: whether the current user may edit or toggle this server,
  // computed by the registry with the same checks the routes run.
  can_edit?: boolean;
  can_toggle?: boolean;
}

interface ServerStats {
  total: number;
  enabled: number;
  disabled: number;
  withIssues: number;
}

/** Records for one custom type, shared by the tabs, Discover counts, and sidebar. */
export interface CustomTypeRecords {
  name: string;
  displayName: string;
  /** Schema descriptor, needed to render record cards outside the dedicated tab. */
  descriptor: CustomTypeDescriptor | null;
  records: CustomEntityRecord[];
}

interface ServerStatsContextType {
  stats: ServerStats;
  servers: Server[];
  agents: Server[];
  customRecordsByType: CustomTypeRecords[];
  setServers: React.Dispatch<React.SetStateAction<Server[]>>;
  setAgents: React.Dispatch<React.SetStateAction<Server[]>>;
  activeFilter: string;
  setActiveFilter: (filter: string) => void;
  loading: boolean;
  error: string | null;
  refreshData: () => Promise<void>;
}

const ServerStatsContext = createContext<ServerStatsContextType | undefined>(undefined);


/** The OpenAPI MCP server slug from a server's metadata, if it has one (issue #2022). */
const _openApiServerSlug = (metadata: unknown): string | undefined => {
  const openapi = (metadata as { openapi_server?: { slug?: unknown } } | null)?.openapi_server;
  return typeof openapi?.slug === 'string' ? openapi.slug : undefined;
};

// Helper function to map backend health status to frontend status
const mapHealthStatus = (healthStatus: string): 'healthy' | 'unhealthy' | 'unknown' | 'local' => {
  if (!healthStatus || healthStatus === 'unknown') return 'unknown';
  if (healthStatus === 'healthy') return 'healthy';
  if (healthStatus === 'local') return 'local';
  if (healthStatus.includes('unhealthy') || healthStatus.includes('error') || healthStatus.includes('timeout')) return 'unhealthy';
  return 'unknown';
};

interface ServerStatsProviderProps {
  children: ReactNode;
}

export const ServerStatsProvider: React.FC<ServerStatsProviderProps> = ({ children }) => {
  const [stats, setStats] = useState<ServerStats>({
    total: 0,
    enabled: 0,
    disabled: 0,
    withIssues: 0,
  });
  const [servers, setServers] = useState<Server[]>([]);
  const [agents, setAgents] = useState<Server[]>([]);
  const [customRecordsByType, setCustomRecordsByType] = useState<CustomTypeRecords[]>([]);
  const [activeFilter, setActiveFilter] = useState<string>('all');
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  // Get registry config to determine which features are enabled
  const { config: registryConfig } = useRegistryConfig();

  // Invalidate reads that started before a mutation. All callers await the
  // trailing read so cards and sidebar counts use the same fresh snapshot.
  const inFlightRef = useRef<Promise<void> | null>(null);
  const requestedRef = useRef(0);
  const mountedRef = useRef(false);
  const configRef = useRef(registryConfig);
  configRef.current = registryConfig;
  const configReadyRef = useRef<(() => void) | null>(null);
  const controllerRef = useRef<AbortController | null>(null);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      requestedRef.current += 1;
      configReadyRef.current?.();
      controllerRef.current?.abort();
    };
  }, []);

  const _fetchDataImpl = useCallback(async (revision: number, signal: AbortSignal) => {
    const isCurrent = () => mountedRef.current
      && requestedRef.current === revision
      && configRef.current === registryConfig
      && !signal.aborted;
    try {
      setLoading(true);
      setError(null);

      // Check which features are enabled based on registry mode
      const serversEnabled = registryConfig?.features.mcp_servers !== false;
      const agentsEnabled = registryConfig?.features.agents !== false;
      const skillsEnabled = registryConfig?.features.skills !== false;

      // Issue #880: page through list APIs (max page size 2000/1000) so the UI
      // is not hard-capped to a single request's limit.
      const fetchPromises: Promise<any[]>[] = [];

      if (serversEnabled) {
        // include_tools=false: the dashboard only needs num_tools for the card
        // badge, not the full per-server tool_list. Omitting it shrinks the
        // payload and skips per-server tool filtering on the backend.
        fetchPromises.push(
          fetchAllPages({
            url: '/api/servers',
            itemsKey: 'servers',
            params: { include_tools: false },
            axiosConfig: { signal },
          }).catch(() => [] as any[]),
        );
      } else {
        fetchPromises.push(Promise.resolve([]));
      }

      if (agentsEnabled) {
        fetchPromises.push(
          fetchAllPages({
            url: '/api/agents',
            itemsKey: 'agents',
            axiosConfig: { signal },
          }).catch(() => [] as any[]),
        );
      } else {
        fetchPromises.push(Promise.resolve([]));
      }

      // Fetch skills for stats if skills are enabled
      if (skillsEnabled) {
        fetchPromises.push(
          fetchAllPages({
            url: '/api/skills',
            itemsKey: 'skills',
            params: { include_disabled: true },
            axiosConfig: { signal },
          }).catch(() => [] as any[]),
        );
      } else {
        fetchPromises.push(Promise.resolve([]));
      }

      // Fetch custom entity records (one call per type) alongside the core
      // entities so every count lands in the SAME stats update — no visible
      // jump from a core-only total to the full total. Each type 404s only if
      // deleted mid-session. Custom list API uses skip/limit (max 1000).
      const customTypes = registryConfig?.features.custom_types
        ? (registryConfig.custom_types ?? [])
        : [];
      const customPromises = customTypes.map((t) =>
        fetchAllPages({
          url: `/api/custom/${t.name}`,
          itemsKey: 'records',
          pageSize: CUSTOM_ENTITY_PAGE_SIZE,
          offsetParam: 'skip',
          axiosConfig: { signal },
        }).catch((err) => {
          if (signal.aborted) return [] as CustomEntityRecord[];
          // Treat as zero records so one stale type doesn't blank the sidebar.
          // Log so a real failure (auth, 422, 5xx) is visible rather than
          // silently zeroed out.
          console.error(`Failed to fetch custom records for "${t.name}":`, err);
          return [] as CustomEntityRecord[];
        }),
      );
      // One bulk fetch of every descriptor so Discover can render record cards
      // (which need the schema) without a per-type round-trip. Falls back to an
      // empty list — sections then render via the per-tab descriptor fetch.
      const descriptorsPromise = customTypes.length
        ? axios
            .get('/api/custom-types', { signal })
            .catch((err) => {
              if (signal.aborted) return { data: { custom_types: [] } };
              console.error('Failed to fetch custom type descriptors:', err);
              return { data: { custom_types: [] } };
            })
        : Promise.resolve({ data: { custom_types: [] } });

      const [coreLists, customLists, descriptorsResponse] = await Promise.all([
        Promise.all(fetchPromises),
        Promise.all(customPromises),
        descriptorsPromise,
      ]);
      if (!isCurrent()) return;
      const [serversList, agentsList, skillsList] = coreLists;

      const descriptorsByName = new Map<string, CustomTypeDescriptor>(
        ((descriptorsResponse.data?.custom_types ?? []) as CustomTypeDescriptor[]).map(
          (d) => [d.name, d],
        ),
      );
      const customByType: CustomTypeRecords[] = customTypes.map((t, i) => ({
        name: t.name,
        displayName: t.display_name,
        descriptor: descriptorsByName.get(t.name) ?? null,
        records: (customLists[i] ?? []) as CustomEntityRecord[],
      }));
      setCustomRecordsByType(customByType);
      const customRecords = customByType.flatMap((ct) => ct.records);

      // Transform server data from backend format to frontend format
      const transformedServers: Server[] = serversList.map((serverInfo: any) => {
        const transformed = {
          name: serverInfo.display_name || 'Unknown Server',
          path: serverInfo.path,
          description: serverInfo.description || '',
          official: serverInfo.is_official || false,
          enabled: serverInfo.is_enabled !== undefined ? serverInfo.is_enabled : false,
          tags: serverInfo.tags || [],
          last_checked_time: serverInfo.last_checked_iso,  // Fixed field mapping
          usersCount: 0, // Not available in backend
          rating: serverInfo.num_stars || 0,
          rating_details: serverInfo.rating_details || [],
          security_scan_pending: serverInfo.security_scan_pending ?? false,
          security_scan: serverInfo.security_scan ?? null,
          status: mapHealthStatus(serverInfo.health_status || 'unknown'),
          num_tools: serverInfo.num_tools || 0,
          num_mcp_app_tools: serverInfo.num_mcp_app_tools || 0,
          openapi_server_slug: _openApiServerSlug(serverInfo.metadata),
          type: 'server' as const,
          proxy_pass_url: serverInfo.proxy_pass_url || '',
          version: serverInfo.version,
          versions: serverInfo.versions,
          default_version: serverInfo.default_version,
          mcp_server_version: serverInfo.mcp_server_version,
          mcp_server_version_previous: serverInfo.mcp_server_version_previous,
          mcp_server_version_updated_at: serverInfo.mcp_server_version_updated_at,
          sync_metadata: serverInfo.sync_metadata,
          ans_metadata: serverInfo.ans_metadata || serverInfo.ansMetadata,
          auth_scheme: serverInfo.auth_scheme,
          auth_header_name: serverInfo.auth_header_name,
          // ARD discovery imports (#1296): link to the source's server.json.
          ard_source_url: serverInfo.ard_source_url,
          record_kind: serverInfo.record_kind,
          lifecycle_status: serverInfo.status || 'active',
          // Local-server fields
          deployment: serverInfo.deployment || 'remote',
          local_runtime: serverInfo.local_runtime,
          registered_by: serverInfo.registered_by ?? null,
          // Computed by the registry for this user; a missing flag means no.
          can_edit: serverInfo.can_edit === true,
          can_toggle: serverInfo.can_toggle === true,
        };
        return transformed;
      });

      // Transform agent data from backend format to frontend format
      const transformedAgents: Server[] = agentsList.map((agentInfo: any) => {
        const transformed = {
          name: agentInfo.name || 'Unknown Agent',
          path: agentInfo.path,
          description: agentInfo.description || '',
          official: false, // Agents don't have official flag
          enabled: agentInfo.is_enabled !== undefined ? agentInfo.is_enabled : false,
          tags: agentInfo.tags || [],
          last_checked_time: agentInfo.last_health_check || agentInfo.lastHealthCheck || undefined,
          usersCount: 0,
          rating: agentInfo.num_stars || 0,
          rating_details: agentInfo.rating_details || agentInfo.ratingDetails || [],
          security_scan: agentInfo.security_scan ?? agentInfo.securityScan ?? null,
          status: mapHealthStatus(agentInfo.health_status || agentInfo.healthStatus || 'unknown'),
          num_tools: agentInfo.num_skills || 0, // Use num_skills for agents
          type: 'agent' as const,
          ard_source_url: agentInfo.ard_source_url,
          record_kind: agentInfo.record_kind,
          sync_metadata: agentInfo.sync_metadata,
          ans_metadata: agentInfo.ans_metadata || agentInfo.ansMetadata,
          registered_by: agentInfo.registered_by || agentInfo.registeredBy || null,
          trust_level: agentInfo.trust_level || agentInfo.trustLevel || 'community',
          visibility: agentInfo.visibility || 'public',
          supported_protocol: agentInfo.supported_protocol || agentInfo.supportedProtocol || null,
          lifecycle_status: agentInfo.status || 'active',
          // Gateway-proxy opt-in (snake_case only; the mixin has no camelCase alias).
          is_proxied: agentInfo.is_proxied ?? false,
          proxy_target_url: agentInfo.proxy_target_url ?? undefined,
          proxy_client_url: agentInfo.proxy_client_url ?? undefined,
        };
        return transformed;
      });

      // Store servers and agents separately
      setServers(transformedServers);
      setAgents(transformedAgents);

      // Calculate stats based on what features are enabled
      let total = 0;
      let enabled = 0;
      let disabled = 0;
      let withIssues = 0;

      // Include servers in stats if enabled
      if (serversEnabled) {
        transformedServers.forEach((service) => {
          total++;
          if (service.enabled) {
            enabled++;
          } else {
            disabled++;
          }
          if (service.status === 'unhealthy') {
            withIssues++;
          }
        });
      }

      // Include agents in stats if enabled
      if (agentsEnabled) {
        transformedAgents.forEach((service) => {
          total++;
          if (service.enabled) {
            enabled++;
          } else {
            disabled++;
          }
          if (service.status === 'unhealthy') {
            withIssues++;
          }
        });
      }

      // Include skills in stats if enabled (and servers/agents are not)
      // This ensures skills-only mode shows skill stats
      if (skillsEnabled) {
        skillsList.forEach((skill: any) => {
          total++;
          if (skill.is_enabled !== false) {
            enabled++;
          } else {
            disabled++;
          }
          // Skills don't have health status, so no withIssues increment
        });
      }

      // Include custom entity records. They have no health status and no
      // disable toggle in the UI, so each record counts as enabled.
      customRecords.forEach((record: CustomEntityRecord) => {
        total++;
        if (record.is_enabled !== false) {
          enabled++;
        } else {
          disabled++;
        }
      });

      const newStats = {
        total,
        enabled,
        disabled,
        withIssues,
      };
      setStats(newStats);
    } catch (err: any) {
      if (!isCurrent()) return;
      console.error('Failed to fetch data:', err);
      setError(err.response?.data?.detail || 'Failed to fetch data');
      setServers([]);
      setAgents([]);
      setCustomRecordsByType([]);
      setStats({ total: 0, enabled: 0, disabled: 0, withIssues: 0 });
    }
  }, [registryConfig]);

  const fetchImplRef = useRef(_fetchDataImpl);
  fetchImplRef.current = _fetchDataImpl;

  const fetchData = useCallback((): Promise<void> => {
    requestedRef.current += 1;
    controllerRef.current?.abort();
    if (!mountedRef.current) return Promise.resolve();
    if (inFlightRef.current) return inFlightRef.current;

    // Install the promise before starting requests. Synchronous invalidations
    // share this microtask and require only one read.
    const run = Promise.resolve().then(async () => {
      try {
        while (mountedRef.current) {
          if (!configRef.current) {
            await new Promise<void>((resolve) => { configReadyRef.current = resolve; });
            configReadyRef.current = null;
            continue;
          }
          const revision = requestedRef.current;
          const config = configRef.current;
          const controller = new AbortController();
          controllerRef.current = controller;
          await fetchImplRef.current(revision, controller.signal);
          controllerRef.current = null;
          if (requestedRef.current === revision && configRef.current === config) break;
        }
      } finally {
        inFlightRef.current = null;
        if (mountedRef.current && configRef.current) setLoading(false);
      }
    });
    inFlightRef.current = run;
    return run;
  }, []);

  useEffect(() => {
    if (!registryConfig) setLoading(true);
    configReadyRef.current?.();
    void fetchData();
    return () => controllerRef.current?.abort();
  }, [registryConfig, fetchData]);

  // Scan completion happens after the registration response. Refresh while
  // a card is waiting, and stop as soon as the last hold clears.
  useEffect(() => {
    if (!servers.some(server => server.security_scan_pending)) return;
    const timer = window.setTimeout(() => { void fetchData(); }, 10000);
    return () => window.clearTimeout(timer);
  }, [servers, fetchData]);

  // Keep the shared stats/servers/agents/custom-records in sync after ANY
  // mutation. Several flows (notably skill create/edit/delete/toggle) refresh
  // only their own sibling data source and never this context, so the sidebar
  // counts and any list derived from here would otherwise stay stale until a
  // manual page refresh. Every mutation handler already dispatches the
  // 'registry-data-changed' event (the same signal Layout uses to refresh the
  // tag list), so listening for it here is the single place that keeps this
  // shared source consistent. Early events wait for registryConfig, avoiding
  // a core-only count flash.
  useEffect(() => {
    const handleDataChanged = () => {
      void fetchData();
    };
    window.addEventListener('registry-data-changed', handleDataChanged);
    return () => window.removeEventListener('registry-data-changed', handleDataChanged);
  }, [fetchData]);

  const value: ServerStatsContextType = {
    stats,
    servers,
    agents,
    customRecordsByType,
    setServers,
    setAgents,
    activeFilter,
    setActiveFilter,
    loading,
    error,
    refreshData: fetchData,
  };

  return <ServerStatsContext.Provider value={value}>{children}</ServerStatsContext.Provider>;
};

export const useServerStats = (): ServerStatsContextType => {
  const context = useContext(ServerStatsContext);
  if (context === undefined) {
    throw new Error('useServerStats must be used within a ServerStatsProvider');
  }
  return context;
};
