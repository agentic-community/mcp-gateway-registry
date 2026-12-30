import React from 'react';
import { XMarkIcon } from '@heroicons/react/24/outline';
import type { UserDeleteResult } from '../../hooks/useIAM';

/**
 * After a user is deleted: the records they owned, which the registry keeps,
 * and whether their idp_user_groups row was removed. See
 * docs/asset-ownership.md.
 */
interface DeletedUserAssetsProps {
  result: UserDeleteResult;
  onClose: () => void;
}

function _distinctOwnerIds(result: UserDeleteResult): number {
  const ids = new Set<string>();
  for (const asset of result.owned_assets) {
    if (asset.owner_id) ids.add(asset.owner_id);
  }
  return ids.size;
}

const DeletedUserAssets: React.FC<DeletedUserAssetsProps> = ({ result, onClose }) => {
  const ownerIdCount = _distinctOwnerIds(result);
  return (
    <div className="rounded-lg border border-line p-4" role="status">
      <div className="flex items-start justify-between gap-2">
        <div>
          <p className="text-sm font-medium text-fg">Deleted user "{result.username}"</p>
          <p className="mt-1 text-xs text-fg-subtle">
            {result.group_store_row_removed
              ? 'Their user-groups row was removed.'
              : 'They had no user-groups row.'}
          </p>
        </div>
        <button type="button" onClick={onClose} className="btn-icon" aria-label="Dismiss">
          <XMarkIcon className="h-4 w-4" />
        </button>
      </div>
      {result.owned_assets.length === 0 ? (
        <p className="mt-2 text-sm text-fg-muted">They owned no records.</p>
      ) : (
        <>
          <p className="mt-2 text-sm text-fg-muted">
            They owned {result.owned_assets.length} records. The registry keeps them; change their owner in Settings, IAM, Ownership to hand them to someone else.
          </p>
          {ownerIdCount > 1 && (
            <p className="mt-1 text-xs text-warning-700 dark:text-warning-300">
              These records carry {ownerIdCount} different owner ids, so they belong to more than one account with this name.
            </p>
          )}
          <ul className="mt-2 max-h-48 overflow-y-auto text-xs">
            {result.owned_assets.map((asset) => (
              <li key={`${asset.entity_type}:${asset.path}`} className="font-mono text-fg-muted">
                {asset.entity_type} {asset.path} ({asset.state}
                {asset.owner_id ? `, owner id ${asset.owner_id}` : ''}
                {asset.is_enabled === false ? ', disabled' : ''})
              </li>
            ))}
          </ul>
        </>
      )}
    </div>
  );
};

export default DeletedUserAssets;
