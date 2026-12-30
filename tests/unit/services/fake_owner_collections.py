"""An in-memory stand-in for the MongoDB collections the ownership service reads.

It answers only the query shapes the ownership service sends: equality
(None also matches a missing field, as in MongoDB), ``$and``, ``$or``, ``$in``,
``$nin``, ``$regex`` and ``$not``, plus ``update_one`` with ``$set`` on dotted
paths. Anything else raises, so a new query shape cannot pass by accident.
"""

import copy
import re
from typing import Any

from registry.repositories.documentdb.client import get_collection_name

_MISSING = object()


def _read(
    doc: dict[str, Any],
    dotted: str,
) -> Any:
    """Read a dotted field, or ``_MISSING``."""
    current: Any = doc
    for part in dotted.split("."):
        if not isinstance(current, dict) or part not in current:
            return _MISSING
        current = current[part]
    return current


def _equals(
    value: Any,
    target: Any,
) -> bool:
    """MongoDB equality: None matches a null or a missing field."""
    if target is None:
        return value is _MISSING or value is None
    return value is not _MISSING and value == target


def _is_operator_dict(
    condition: Any,
) -> bool:
    return (
        isinstance(condition, dict)
        and bool(condition)
        and all(k.startswith("$") for k in condition)
    )


def _field_matches(
    value: Any,
    condition: Any,
) -> bool:
    """Apply one field condition."""
    if not _is_operator_dict(condition):
        return _equals(value, condition)
    for operator, argument in condition.items():
        if operator == "$in":
            matched = any(_equals(value, item) for item in argument)
        elif operator == "$nin":
            matched = not any(_equals(value, item) for item in argument)
        elif operator == "$regex":
            matched = isinstance(value, str) and re.search(argument, value) is not None
        elif operator == "$not":
            matched = not _field_matches(value, argument)
        else:
            raise NotImplementedError(f"operator {operator}")
        if not matched:
            return False
    return True


def matches(
    doc: dict[str, Any],
    query: dict[str, Any],
) -> bool:
    """Return True when ``doc`` matches ``query``."""
    for key, condition in query.items():
        if key == "$and":
            if not all(matches(doc, clause) for clause in condition):
                return False
        elif key == "$or":
            if not any(matches(doc, clause) for clause in condition):
                return False
        elif not _field_matches(_read(doc, key), condition):
            return False
    return True


class _Cursor:
    """The cursor methods the ownership service calls."""

    def __init__(
        self,
        docs: list[dict[str, Any]],
    ) -> None:
        self._docs = docs

    def sort(
        self,
        key: str,
        direction: int,
    ) -> "_Cursor":
        self._docs.sort(key=lambda doc: str(doc.get(key)), reverse=direction < 0)
        return self

    def limit(
        self,
        count: int,
    ) -> "_Cursor":
        self._docs = self._docs[:count]
        return self

    async def to_list(
        self,
        length: int | None = None,
    ) -> list[dict[str, Any]]:
        return self._docs if length is None else self._docs[:length]


class _UpdateResult:
    def __init__(
        self,
        matched: int,
    ) -> None:
        self.matched_count = matched
        self.modified_count = matched
        self.deleted_count = matched


class FakeCollection:
    """One collection held in a list."""

    def __init__(self) -> None:
        self.docs: list[dict[str, Any]] = []
        self.writes: list[tuple[dict[str, Any], dict[str, Any]]] = []

    def find(
        self,
        query: dict[str, Any],
        projection: dict[str, int] | None = None,
    ) -> _Cursor:
        return _Cursor([copy.deepcopy(doc) for doc in self.docs if matches(doc, query)])

    async def find_one(
        self,
        query: dict[str, Any],
        projection: dict[str, int] | None = None,
    ) -> dict[str, Any] | None:
        for doc in self.docs:
            if matches(doc, query):
                return copy.deepcopy(doc)
        return None

    async def count_documents(
        self,
        query: dict[str, Any],
        **kwargs: Any,
    ) -> int:
        return sum(1 for doc in self.docs if matches(doc, query))

    async def update_one(
        self,
        query: dict[str, Any],
        update: dict[str, Any],
    ) -> _UpdateResult:
        self.writes.append((query, update))
        for doc in self.docs:
            if matches(doc, query):
                for dotted, value in update["$set"].items():
                    target = doc
                    parts = dotted.split(".")
                    for part in parts[:-1]:
                        target = target.setdefault(part, {})
                    target[parts[-1]] = value
                return _UpdateResult(1)
        return _UpdateResult(0)

    async def delete_one(
        self,
        query: dict[str, Any],
    ) -> _UpdateResult:
        for index, doc in enumerate(self.docs):
            if _delete_matches(doc, query):
                self.docs.pop(index)
                return _UpdateResult(1)
        return _UpdateResult(0)


def _delete_matches(
    doc: dict[str, Any],
    query: dict[str, Any],
) -> bool:
    """Delete filters may carry a compiled regex as the value, inside ``$or``."""
    for key, condition in query.items():
        if key == "$or":
            if not any(_delete_matches(doc, clause) for clause in condition):
                return False
            continue
        value = doc.get(key)
        if isinstance(condition, re.Pattern):
            if not isinstance(value, str) or not condition.match(value):
                return False
        elif value != condition:
            return False
    return True


class FakeDatabase:
    """Collections by full name, created on first use."""

    def __init__(self) -> None:
        self.collections: dict[str, FakeCollection] = {}

    def __getitem__(
        self,
        name: str,
    ) -> FakeCollection:
        return self.collections.setdefault(name, FakeCollection())

    def base(
        self,
        base_name: str,
    ) -> FakeCollection:
        """The collection of a base name in the configured namespace."""
        return self[get_collection_name(base_name)]
