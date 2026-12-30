import React, { useCallback, useEffect, useState } from 'react';
import { ArrowPathIcon } from '@heroicons/react/24/outline';
import {
  BulkPreview,
  OWNERSHIP_ENTITY_TYPES,
  OwnershipEntityType,
  OwnershipReport,
  OwnershipReportRow,
  PreviewRecord,
  applyBulkOwner,
  changeRecordOwner,
  fetchOwnershipReport,
  previewBulkOwner,
  setRecordOwnerId,
} from '../hooks/useOwnership';
import { extractErrorDetail } from '../utils/apiError';

/**
 * Admin page "Ownership": which records have no owner account id, ranked by
 * how likely their owner name is to be reused, and the tools to set one.
 * See docs/asset-ownership.md.
 */

interface OwnershipAdminProps {
  onShowToast: (message: string, type: 'success' | 'error' | 'info') => void;
}

type RecordAction = 'set-id' | 'change';

const PAGE_SIZE = 100;

const STATE_OPTIONS = ['legacy', 'verified', 'federated', 'unowned'];

const STATE_STYLES: Record<string, string> = {
  legacy: 'bg-warning-100 text-warning-700 dark:bg-warning-900/30 dark:text-warning-300',
  verified: 'bg-success-100 text-success-700 dark:bg-success-900/30 dark:text-success-300',
  federated: 'bg-info-100 text-info-700 dark:bg-info-900/30 dark:text-info-300',
  unowned: 'bg-gray-100 text-gray-700 dark:bg-gray-800 dark:text-gray-300',
};


/** Turn a datetime-local value (read as UTC) into an ISO time with a zone. */
function _utcIso(localValue: string): string | null {
  if (!localValue) return null;
  return localValue.length === 16 ? `${localValue}:00Z` : `${localValue}Z`;
}


const PreviewList: React.FC<{ title: string; records: PreviewRecord[] }> = ({ title, records }) => (
  <div className="mt-3">
    <p className="text-sm font-medium text-fg">
      {title} ({records.length})
    </p>
    {records.length > 0 && (
      <ul className="mt-1 max-h-40 overflow-y-auto text-xs font-mono text-fg-muted">
        {records.map((record) => (
          <li key={`${record.entity_type}:${record.path}`}>
            {record.entity_type} {record.path} {record.registered_at ? `(${record.registered_at})` : ''}
          </li>
        ))}
      </ul>
    )}
  </div>
);


const BulkOwnerPanel: React.FC<{
  onDone: () => void;
  onShowToast: OwnershipAdminProps['onShowToast'];
}> = ({ onDone, onShowToast }) => {
  const [ownerName, setOwnerName] = useState('');
  const [ownerId, setOwnerId] = useState('');
  const [ownerProvider, setOwnerProvider] = useState('');
  const [cutoff, setCutoff] = useState('');
  const [entityTypes, setEntityTypes] = useState<Set<OwnershipEntityType>>(new Set(OWNERSHIP_ENTITY_TYPES));
  const [reason, setReason] = useState('');
  const [preview, setPreview] = useState<BulkPreview | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const body = () => ({
    owner_name: ownerName,
    owner_id: ownerId.trim(),
    owner_provider: ownerProvider.trim() || null,
    registered_before: _utcIso(cutoff),
    entity_types: Array.from(entityTypes),
  });

  const toggleType = (entityType: OwnershipEntityType) => {
    setPreview(null);
    setEntityTypes((previous) => {
      const next = new Set(previous);
      if (next.has(entityType)) next.delete(entityType);
      else next.add(entityType);
      return next;
    });
  };

  const handlePreview = async () => {
    setBusy(true);
    setError(null);
    try {
      setPreview(await previewBulkOwner(body()));
    } catch (err: any) {
      setPreview(null);
      setError(extractErrorDetail(err, 'Preview failed'));
    } finally {
      setBusy(false);
    }
  };

  const handleApply = async () => {
    if (!preview) return;
    setBusy(true);
    setError(null);
    try {
      const result = await applyBulkOwner({ ...body(), digest: preview.digest, reason });
      onShowToast(`Owner id set on ${result.applied} records (${result.skipped_changed} skipped)`, 'success');
      setPreview(null);
      setReason('');
      onDone();
    } catch (err: any) {
      if (err?.response?.status === 409) setPreview(null);
      setError(extractErrorDetail(err, 'Apply failed'));
    } finally {
      setBusy(false);
    }
  };

  // Any change to the request invalidates the preview it was made from.
  const edit = (setter: (value: string) => void) => (event: React.ChangeEvent<HTMLInputElement>) => {
    setPreview(null);
    setter(event.target.value);
  };

  return (
    <div className="mb-6 rounded-lg border border-line p-4">
      <h3 className="text-sm font-semibold text-fg">Set an owner id by owner name</h3>
      <p className="mt-1 text-xs text-fg-subtle">
        Covers every record without an owner id whose owner name matches exactly. Preview first; apply writes exactly the previewed records.
      </p>
      <div className="mt-3 grid grid-cols-1 gap-3 md:grid-cols-2">
        <label className="text-xs text-fg-muted">
          Owner name
          <input className="input mt-1" value={ownerName} onChange={edit(setOwnerName)} />
        </label>
        <label className="text-xs text-fg-muted">
          Account id
          <input className="input mt-1 font-mono" value={ownerId} onChange={edit(setOwnerId)} />
        </label>
        <label className="text-xs text-fg-muted">
          Provider (display only)
          <input className="input mt-1" value={ownerProvider} onChange={edit(setOwnerProvider)} />
        </label>
        <label className="text-xs text-fg-muted">
          Registered before (UTC, optional)
          <input type="datetime-local" className="input mt-1" value={cutoff} onChange={edit(setCutoff)} />
        </label>
      </div>
      <div className="mt-3 flex flex-wrap gap-3">
        {OWNERSHIP_ENTITY_TYPES.map((entityType) => (
          <label key={entityType} className="flex items-center gap-1 text-xs text-fg-muted">
            <input type="checkbox" checked={entityTypes.has(entityType)} onChange={() => toggleType(entityType)} />
            {entityType}
          </label>
        ))}
      </div>
      <div className="mt-3">
        <button
          type="button"
          className="btn-secondary"
          disabled={busy || !ownerName || !ownerId.trim() || entityTypes.size === 0}
          onClick={handlePreview}
        >
          Preview
        </button>
      </div>
      {preview && (
        <div className="mt-3 rounded-md bg-surface-hover p-3">
          <PreviewList title="Records that will be assigned" records={preview.records} />
          <PreviewList title="Excluded: registered at or after the cutoff" records={preview.excluded_newer} />
          <PreviewList title="Excluded: no registration time" records={preview.excluded_no_timestamp} />
          <p className="mt-3 text-xs text-warning-700 dark:text-warning-300">{preview.warning}</p>
          <label className="mt-3 block text-xs text-fg-muted">
            Reason (kept in the audit log)
            <input className="input mt-1" value={reason} onChange={(event) => setReason(event.target.value)} />
          </label>
          <button
            type="button"
            className="btn-primary mt-3"
            disabled={busy || !reason.trim() || preview.records.length === 0}
            onClick={handleApply}
          >
            Apply to {preview.records.length} records
          </button>
        </div>
      )}
      {error && <p className="mt-3 text-sm text-danger-600 dark:text-danger-400">{error}</p>}
    </div>
  );
};


const RecordOwnerPanel: React.FC<{
  row: OwnershipReportRow;
  action: RecordAction;
  onClose: () => void;
  onDone: () => void;
  onShowToast: OwnershipAdminProps['onShowToast'];
}> = ({ row, action, onClose, onDone, onShowToast }) => {
  const [ownerId, setOwnerId] = useState('');
  const [ownerProvider, setOwnerProvider] = useState('');
  const [ownerName, setOwnerName] = useState(row.owner_name || '');
  const [reason, setReason] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const entityType = row.entity_type as OwnershipEntityType;

  const handleSave = async () => {
    setBusy(true);
    setError(null);
    const body = { owner_id: ownerId.trim(), owner_provider: ownerProvider.trim() || null, reason };
    try {
      if (action === 'set-id') {
        await setRecordOwnerId(entityType, row.path, body);
      } else {
        await changeRecordOwner(entityType, row.path, { ...body, owner_name: ownerName });
      }
      onShowToast(action === 'set-id' ? 'Owner id set' : 'Owner changed', 'success');
      onDone();
    } catch (err: any) {
      setError(extractErrorDetail(err, 'Update failed'));
    } finally {
      setBusy(false);
    }
  };

  const canSave = ownerId.trim() && reason.trim() && (action === 'set-id' || ownerName.trim());

  return (
    <div className="rounded-lg border border-line bg-surface-hover p-3">
      <p className="text-sm font-medium text-fg">
        {action === 'set-id' ? 'Set owner id' : 'Change owner'}: {row.path}
      </p>
      <div className="mt-2 grid grid-cols-1 gap-2 md:grid-cols-2">
        <input className="input font-mono" placeholder="Account id" aria-label="Account id" value={ownerId} onChange={(e) => setOwnerId(e.target.value)} />
        <input className="input" placeholder="Provider (display only)" aria-label="Provider" value={ownerProvider} onChange={(e) => setOwnerProvider(e.target.value)} />
        {action === 'change' && (
          <input className="input" placeholder="New owner name" aria-label="New owner name" value={ownerName} onChange={(e) => setOwnerName(e.target.value)} />
        )}
        <input className="input" placeholder="Reason (kept in the audit log)" aria-label="Reason" value={reason} onChange={(e) => setReason(e.target.value)} />
      </div>
      {error && <p className="mt-2 text-sm text-danger-600 dark:text-danger-400">{error}</p>}
      <div className="mt-2 flex justify-end gap-2">
        <button type="button" className="btn-secondary" onClick={onClose} disabled={busy}>
          Cancel
        </button>
        <button type="button" className="btn-primary" onClick={handleSave} disabled={busy || !canSave}>
          Save
        </button>
      </div>
    </div>
  );
};


const OwnershipAdmin: React.FC<OwnershipAdminProps> = ({ onShowToast }) => {
  const [entityType, setEntityType] = useState('');
  const [state, setState] = useState('legacy');
  const [checkUsers, setCheckUsers] = useState(false);
  const [offset, setOffset] = useState(0);
  const [report, setReport] = useState<OwnershipReport | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [openRecord, setOpenRecord] = useState<{ key: string; action: RecordAction } | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      setReport(
        await fetchOwnershipReport({
          entity_type: entityType || undefined,
          state: state || undefined,
          check_users: checkUsers,
          limit: PAGE_SIZE,
          offset,
        }),
      );
    } catch (err: any) {
      setError(extractErrorDetail(err, 'Failed to load the ownership report'));
    } finally {
      setLoading(false);
    }
  }, [entityType, state, checkUsers, offset]);

  useEffect(() => {
    load();
  }, [load]);

  const afterWrite = () => {
    setOpenRecord(null);
    load();
  };

  const rowKey = (row: OwnershipReportRow) => `${row.entity_type}:${row.path}`;
  const writable = (row: OwnershipReportRow) => row.entity_type !== 'agent_batch_job' && row.state !== 'federated';

  return (
    <div>
      <div className="mb-4 flex items-center justify-between">
        <h2 className="text-lg font-semibold text-fg">Ownership</h2>
        <button type="button" className="btn-secondary gap-1 px-3" onClick={load} disabled={loading}>
          <ArrowPathIcon className="h-4 w-4" /> Refresh
        </button>
      </div>

      {report && (
        <div className="mb-4 rounded-lg border border-line p-3 text-sm">
          <p className="text-fg">
            OWNERSHIP_ID_MATCH_MODE: <span className="font-mono">{report.id_match_mode}</span>
            {' '}| Records without an owner id: {report.records_without_owner_id ?? 'unknown'}
          </p>
          <p className="mt-1 text-fg-muted">{report.mode_note}</p>
          {report.notes.map((note) => (
            <p key={note} className="mt-1 text-xs text-fg-subtle">{note}</p>
          ))}
        </div>
      )}

      <BulkOwnerPanel onDone={load} onShowToast={onShowToast} />

      <div className="mb-3 flex flex-wrap items-center gap-3 text-sm">
        <select className="input w-auto" aria-label="Entity type" value={entityType} onChange={(e) => { setOffset(0); setEntityType(e.target.value); }}>
          <option value="">All types</option>
          {[...OWNERSHIP_ENTITY_TYPES, 'agent_batch_job'].map((type) => (
            <option key={type} value={type}>{type}</option>
          ))}
        </select>
        <select className="input w-auto" aria-label="State" value={state} onChange={(e) => { setOffset(0); setState(e.target.value); }}>
          <option value="">All states</option>
          {STATE_OPTIONS.map((option) => (
            <option key={option} value={option}>{option}</option>
          ))}
        </select>
        <label className="flex items-center gap-1 text-fg-muted">
          <input type="checkbox" checked={checkUsers} onChange={(e) => setCheckUsers(e.target.checked)} />
          Check users in the identity provider (read-only)
        </label>
      </div>

      {error && <p className="mb-3 text-sm text-danger-600 dark:text-danger-400">{error}</p>}

      <div className="overflow-x-auto">
        <table className="w-full text-sm">
          <thead>
            <tr className="border-b border-line">
              <th className="px-3 py-2 text-left font-medium text-fg-subtle">Record</th>
              <th className="px-3 py-2 text-left font-medium text-fg-subtle">Owner</th>
              <th className="px-3 py-2 text-left font-medium text-fg-subtle">State</th>
              <th className="px-3 py-2 text-left font-medium text-fg-subtle">Why it is ranked here</th>
              <th className="px-3 py-2 text-left font-medium text-fg-subtle">User check</th>
              <th className="px-3 py-2 text-right font-medium text-fg-subtle">Action</th>
            </tr>
          </thead>
          <tbody>
            {(report?.items || []).map((row) => (
              <React.Fragment key={rowKey(row)}>
                <tr className="border-b border-line align-top">
                  <td className="px-3 py-2">
                    <div className="text-fg">{row.display_name || row.path}</div>
                    <div className="font-mono text-xs text-fg-subtle">{row.entity_type} {row.path}</div>
                    {row.registered_at && <div className="text-xs text-fg-subtle">Registered {row.registered_at}</div>}
                  </td>
                  <td className="px-3 py-2">
                    <div className="text-fg">{row.owner_name || '-'}</div>
                    {row.owner_id && <div className="font-mono text-xs text-fg-subtle">{row.owner_id}</div>}
                    {row.owner_provider && <div className="text-xs text-fg-subtle">{row.owner_provider}</div>}
                  </td>
                  <td className="px-3 py-2">
                    <span className={`rounded-full px-2 py-0.5 text-xs ${STATE_STYLES[row.state] || ''}`}>{row.state}</span>
                  </td>
                  <td className="px-3 py-2 text-xs text-fg-muted">{row.risk_reason}</td>
                  <td className="px-3 py-2 text-xs text-fg-muted">{row.user_check.replace('_', ' ')}</td>
                  <td className="px-3 py-2 text-right">
                    {writable(row) && (
                      <div className="flex justify-end gap-2">
                        {row.state !== 'verified' && (
                          <button type="button" className="btn-ghost px-2 py-1 text-xs" onClick={() => setOpenRecord({ key: rowKey(row), action: 'set-id' })}>
                            Set owner id
                          </button>
                        )}
                        <button type="button" className="btn-ghost px-2 py-1 text-xs" onClick={() => setOpenRecord({ key: rowKey(row), action: 'change' })}>
                          Change owner
                        </button>
                      </div>
                    )}
                  </td>
                </tr>
                {openRecord?.key === rowKey(row) && (
                  <tr>
                    <td colSpan={6} className="p-2">
                      <RecordOwnerPanel
                        row={row}
                        action={openRecord.action}
                        onClose={() => setOpenRecord(null)}
                        onDone={afterWrite}
                        onShowToast={onShowToast}
                      />
                    </td>
                  </tr>
                )}
              </React.Fragment>
            ))}
          </tbody>
        </table>
        {report && report.items.length === 0 && (
          <p className="py-6 text-center text-sm text-fg-subtle">No records match these filters.</p>
        )}
      </div>

      {report && report.total > PAGE_SIZE && (
        <div className="mt-3 flex items-center justify-end gap-2 text-sm">
          <button type="button" className="btn-secondary" disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - PAGE_SIZE))}>
            Previous
          </button>
          <span className="text-fg-muted">
            {offset + 1} to {Math.min(offset + PAGE_SIZE, report.total)} of {report.total}
          </span>
          <button type="button" className="btn-secondary" disabled={offset + PAGE_SIZE >= report.total} onClick={() => setOffset(offset + PAGE_SIZE)}>
            Next
          </button>
        </div>
      )}
    </div>
  );
};

export default OwnershipAdmin;
