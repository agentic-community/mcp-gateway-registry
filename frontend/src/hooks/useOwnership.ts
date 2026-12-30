/**
 * Calls to the admin ownership API (/api/admin/ownership). See
 * docs/asset-ownership.md for what each one does.
 */
import axios from 'axios';

export type OwnershipEntityType = 'server' | 'agent' | 'skill' | 'custom_entity' | 'virtual_server';

export type OwnershipState = 'verified' | 'legacy' | 'federated' | 'unowned';

export const OWNERSHIP_ENTITY_TYPES: OwnershipEntityType[] = [
  'server',
  'agent',
  'skill',
  'custom_entity',
  'virtual_server',
];

export interface OwnershipReportRow {
  entity_type: OwnershipEntityType | 'agent_batch_job';
  path: string;
  display_name: string | null;
  owner_name: string | null;
  owner_id: string | null;
  owner_provider: string | null;
  registered_at: string | null;
  state: OwnershipState;
  risk_rank: number;
  risk_reason: string;
  user_check: 'not_checked' | 'present' | 'missing' | 'unavailable';
  is_enabled: boolean | null;
}

export interface OwnershipReport {
  id_match_mode: string;
  records_without_owner_id: number | null;
  mode_note: string;
  auth_provider: string;
  user_check_provider_supported: boolean;
  notes: string[];
  total: number;
  limit: number;
  offset: number;
  items: OwnershipReportRow[];
}

export interface ReportQuery {
  entity_type?: string;
  state?: string;
  check_users: boolean;
  limit: number;
  offset: number;
}

export interface BulkOwnerBody {
  owner_name: string;
  owner_id: string;
  owner_provider?: string | null;
  registered_before?: string | null;
  entity_types?: OwnershipEntityType[] | null;
}

export interface PreviewRecord {
  entity_type: OwnershipEntityType;
  path: string;
  registered_at: string | null;
}

export interface BulkPreview {
  owner_name: string;
  owner_id: string;
  owner_provider: string | null;
  registered_before: string | null;
  records: PreviewRecord[];
  excluded_newer: PreviewRecord[];
  excluded_no_timestamp: PreviewRecord[];
  digest: string;
  warning: string;
}

export interface BulkApplyResult {
  applied: number;
  skipped_changed: number;
  results: Array<{ entity_type: OwnershipEntityType; path: string; result: string }>;
}

export interface OwnerChangeBody {
  owner_id: string;
  owner_provider?: string | null;
  owner_name?: string;
  reason: string;
}

const BASE_URL = '/api/admin/ownership';

/** Build the URL of one record: each path segment encoded on its own. */
function _recordUrl(entityType: OwnershipEntityType, path: string): string {
  const segments = path.replace(/^\/+/, '').split('/').map(encodeURIComponent);
  return `${BASE_URL}/${entityType}/${segments.join('/')}`;
}

export async function fetchOwnershipReport(query: ReportQuery): Promise<OwnershipReport> {
  const params: Record<string, string | number | boolean> = {
    check_users: query.check_users,
    limit: query.limit,
    offset: query.offset,
  };
  if (query.entity_type) params.entity_type = query.entity_type;
  if (query.state) params.state = query.state;
  const response = await axios.get<OwnershipReport>(`${BASE_URL}/report`, { params });
  return response.data;
}

export async function previewBulkOwner(body: BulkOwnerBody): Promise<BulkPreview> {
  const response = await axios.post<BulkPreview>(`${BASE_URL}/bulk/preview`, body);
  return response.data;
}

export async function applyBulkOwner(
  body: BulkOwnerBody & { digest: string; reason: string },
): Promise<BulkApplyResult> {
  const response = await axios.post<BulkApplyResult>(`${BASE_URL}/bulk/apply`, body);
  return response.data;
}

export async function setRecordOwnerId(
  entityType: OwnershipEntityType,
  path: string,
  body: OwnerChangeBody,
): Promise<void> {
  await axios.put(`${_recordUrl(entityType, path)}/owner-id`, body);
}

export async function changeRecordOwner(
  entityType: OwnershipEntityType,
  path: string,
  body: OwnerChangeBody,
): Promise<void> {
  await axios.put(_recordUrl(entityType, path), body);
}
