"""RFC 7396 JSON Merge Patch (issue #2178).

``PATCH /api/agents/{path}`` applies its ``metadata`` field to the stored
metadata with this function, so a client can change one key without resending
the others. The rule, from https://www.rfc-editor.org/rfc/rfc7396:

- A key in the patch sets that key.
- A key whose value is ``None`` (JSON ``null``) removes that key.
- A dict value merges into the stored dict the same way, recursively.
- Anything else, lists included, replaces the stored value outright.
- Keys the patch does not name are kept.

Callers bound the recursion by validating the patch with the shared metadata
nesting limit (``registry/utils/metadata_limits.py``) first.
"""

from typing import Any


def apply_merge_patch(
    target: Any,
    patch: Any,
) -> Any:
    """Apply an RFC 7396 JSON Merge Patch and return the result.

    Neither argument is modified. The result copies every dict the patch
    changes; nested dicts the patch does not touch are shared with ``target``,
    so do not mutate the result in place.

    Args:
        target: The stored document (normally a dict).
        patch: The merge patch. A non-dict patch replaces ``target``.

    Returns:
        The merged document.

    Example:
        >>> apply_merge_patch({"a": 1, "b": {"c": 2}}, {"a": None, "b": {"d": 3}})
        {'b': {'c': 2, 'd': 3}}
    """
    if not isinstance(patch, dict):
        return patch

    result = dict(target) if isinstance(target, dict) else {}
    for key, value in patch.items():
        if value is None:
            result.pop(key, None)
        else:
            result[key] = apply_merge_patch(result.get(key), value)
    return result
