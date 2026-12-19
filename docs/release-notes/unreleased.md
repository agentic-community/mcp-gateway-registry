# Unreleased

## Server metadata updates (#2180)

`PATCH /api/servers/{path}` now merges metadata like agent PATCH. For example,
`{"metadata":{"team":"payments"}}` used to remove every other key. It now
keeps them. Nested objects merge and arrays replace the stored array.

If your client relied on omission to delete a key, send that key as `null`.
Send `{"metadata":null}` to clear all metadata. An empty object keeps existing
keys. The server returns HTTP 422 if the patch or the merged metadata exceeds
the [metadata limits](../metadata-field-projection.md).
