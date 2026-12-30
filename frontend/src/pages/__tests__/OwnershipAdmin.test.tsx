import React from 'react';
import { render, screen, fireEvent, waitFor } from '@testing-library/react';

import OwnershipAdmin from '../OwnershipAdmin';
import * as ownership from '../../hooks/useOwnership';

jest.mock('../../hooks/useOwnership', () => ({
  ...jest.requireActual('../../hooks/useOwnership'),
  fetchOwnershipReport: jest.fn(),
  previewBulkOwner: jest.fn(),
  applyBulkOwner: jest.fn(),
  setRecordOwnerId: jest.fn(),
  changeRecordOwner: jest.fn(),
}));
const mocked = ownership as jest.Mocked<typeof ownership>;

const ALICE_ID = 'kc-sub-alice-original';

const REPORT: ownership.OwnershipReport = {
  id_match_mode: 'warn',
  records_without_owner_id: 1,
  mode_note: '1 records have no owner_id; they are matched by owner name and each match is logged.',
  auth_provider: 'keycloak',
  user_check_provider_supported: true,
  notes: ['Owner names do not say which identity provider issued them.'],
  total: 1,
  limit: 100,
  offset: 0,
  items: [
    {
      entity_type: 'server',
      path: '/alice-tools',
      display_name: 'Alice Tools',
      owner_name: 'alice',
      owner_id: null,
      owner_provider: null,
      registered_at: '2026-03-04T08:00:00Z',
      state: 'legacy',
      risk_rank: 2,
      risk_reason: 'plain login name; a later account can hold it',
      user_check: 'not_checked',
      is_enabled: true,
    },
  ],
};

const PREVIEW: ownership.BulkPreview = {
  owner_name: 'alice',
  owner_id: ALICE_ID,
  owner_provider: null,
  registered_before: null,
  records: [{ entity_type: 'server', path: '/alice-tools', registered_at: null }],
  excluded_newer: [],
  excluded_no_timestamp: [],
  digest: 'sha256:abc',
  warning: 'Every record above will belong to this account.',
};

describe('OwnershipAdmin', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    mocked.fetchOwnershipReport.mockResolvedValue(REPORT);
  });

  it('shows the mode note and the ranked rows', async () => {
    render(<OwnershipAdmin onShowToast={jest.fn()} />);
    expect(await screen.findByText(REPORT.mode_note)).toBeInTheDocument();
    expect(screen.getByText('plain login name; a later account can hold it')).toBeInTheDocument();
    expect(screen.getByText('Check users in the identity provider (read-only)')).toBeInTheDocument();
    expect(mocked.fetchOwnershipReport).toHaveBeenCalledWith(
      expect.objectContaining({ state: 'legacy', check_users: false, offset: 0 }),
    );
  });

  it('applies only after a preview, with its digest and a reason', async () => {
    mocked.previewBulkOwner.mockResolvedValue(PREVIEW);
    mocked.applyBulkOwner.mockResolvedValue({ applied: 1, skipped_changed: 0, results: [] });
    const toast = jest.fn();
    render(<OwnershipAdmin onShowToast={toast} />);
    await screen.findByText(REPORT.mode_note);

    fireEvent.change(screen.getByLabelText('Owner name'), { target: { value: 'alice' } });
    fireEvent.change(screen.getByLabelText('Account id'), { target: { value: ALICE_ID } });
    expect(screen.queryByText(/Apply to/)).not.toBeInTheDocument();
    fireEvent.click(screen.getByText('Preview'));

    const apply = await screen.findByText('Apply to 1 records');
    expect(apply).toBeDisabled();
    fireEvent.change(screen.getByLabelText('Reason (kept in the audit log)'), {
      target: { value: 'checked' },
    });
    fireEvent.click(apply);

    await waitFor(() => expect(mocked.applyBulkOwner).toHaveBeenCalled());
    expect(mocked.applyBulkOwner.mock.calls[0][0]).toEqual(
      expect.objectContaining({ owner_name: 'alice', digest: 'sha256:abc', reason: 'checked' }),
    );
    expect(toast).toHaveBeenCalledWith(expect.stringContaining('1 records'), 'success');
  });

  it('sets the owner id of one record', async () => {
    mocked.setRecordOwnerId.mockResolvedValue(undefined);
    render(<OwnershipAdmin onShowToast={jest.fn()} />);
    fireEvent.click(await screen.findByText('Set owner id'));
    const panel = screen.getByText('Set owner id: /alice-tools').parentElement as HTMLElement;
    fireEvent.change(panel.querySelector('[aria-label="Account id"]') as Element, {
      target: { value: ALICE_ID },
    });
    fireEvent.change(panel.querySelector('[aria-label="Reason"]') as Element, {
      target: { value: 'confirmed' },
    });
    fireEvent.click(screen.getByText('Save'));
    await waitFor(() =>
      expect(mocked.setRecordOwnerId).toHaveBeenCalledWith('server', '/alice-tools', {
        owner_id: ALICE_ID,
        owner_provider: null,
        reason: 'confirmed',
      }),
    );
  });
});
