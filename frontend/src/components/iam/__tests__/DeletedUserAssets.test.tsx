import React from 'react';
import { render, screen, fireEvent } from '@testing-library/react';

import DeletedUserAssets from '../DeletedUserAssets';
import type { UserDeleteResult } from '../../../hooks/useIAM';

const RESULT: UserDeleteResult = {
  username: 'alice',
  deleted: true,
  group_store_row_removed: true,
  owned_assets: [
    { entity_type: 'server', path: '/a', display_name: null, state: 'verified', owner_id: 'sub-1', is_enabled: true },
    { entity_type: 'skill', path: '/skills/b', display_name: null, state: 'verified', owner_id: 'sub-2', is_enabled: false },
    { entity_type: 'agent', path: '/c', display_name: null, state: 'legacy', owner_id: null, is_enabled: true },
  ],
};

describe('DeletedUserAssets', () => {
  it('lists the kept records and flags more than one owner id', () => {
    render(<DeletedUserAssets result={RESULT} onClose={jest.fn()} />);
    expect(screen.getByText(/They owned 3 records/)).toBeInTheDocument();
    expect(screen.getByText(/2 different owner ids/)).toBeInTheDocument();
    expect(screen.getByText(/skill \/skills\/b \(verified, owner id sub-2, disabled\)/)).toBeInTheDocument();
    expect(screen.getByText('Their user-groups row was removed.')).toBeInTheDocument();
  });

  it('says when the user owned nothing, and can be dismissed', () => {
    const onClose = jest.fn();
    render(
      <DeletedUserAssets
        result={{ ...RESULT, owned_assets: [], group_store_row_removed: false }}
        onClose={onClose}
      />,
    );
    expect(screen.getByText('They owned no records.')).toBeInTheDocument();
    fireEvent.click(screen.getByLabelText('Dismiss'));
    expect(onClose).toHaveBeenCalled();
  });
});
