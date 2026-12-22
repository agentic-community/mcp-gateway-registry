"""Cross-process lease contract shared by egress credential consumers."""

import asyncio
import logging
from typing import Protocol

from common.storage.egress_operational_repository import EgressOperationalRepository

logger = logging.getLogger(__name__)


class LeaseManager(Protocol):
    """Single-flight lease used for credential refresh and OBO caching."""

    async def acquire(
        self,
        key: str,
        holder: str,
        ttl_seconds: int,
    ) -> bool: ...

    async def release(
        self,
        key: str,
        holder: str,
    ) -> None: ...


class InProcessLeaseManager:
    """Per-process lease fallback for single-replica and development use."""

    def __init__(self) -> None:
        self._locks: dict[str, asyncio.Lock] = {}
        self._guard = asyncio.Lock()
        self._held: set[str] = set()

    async def acquire(
        self,
        key: str,
        holder: str,
        ttl_seconds: int,
    ) -> bool:
        async with self._guard:
            lock = self._locks.setdefault(key, asyncio.Lock())
        await lock.acquire()
        self._held.add(key)
        return True

    async def release(
        self,
        key: str,
        holder: str,
    ) -> None:
        lock = self._locks.get(key)
        if lock and lock.locked():
            self._held.discard(key)
            lock.release()


class MongoLeaseManager:
    """Cross-replica lease backed by the shared operational collection."""

    def __init__(
        self,
        repo: EgressOperationalRepository,
    ) -> None:
        self._repo = repo

    async def acquire(
        self,
        key: str,
        holder: str,
        ttl_seconds: int,
    ) -> bool:
        return await self._repo.acquire_lease(key, holder, ttl_seconds)

    async def release(
        self,
        key: str,
        holder: str,
    ) -> None:
        await self._repo.release_lease(key, holder)


_lease_manager: LeaseManager | None = None


def get_egress_lease_manager() -> LeaseManager:
    """Return the Mongo-backed lease manager, with a per-process fallback."""
    global _lease_manager
    if _lease_manager is not None:
        return _lease_manager
    try:
        _lease_manager = MongoLeaseManager(EgressOperationalRepository())
    except Exception as exc:  # pragma: no cover - dev/file-backend fallback
        logger.warning(
            "Egress operational repo unavailable (%s); OBO cache single-flight is per-replica only",
            exc,
        )
        _lease_manager = InProcessLeaseManager()
    return _lease_manager


def reset_egress_lease_manager() -> None:
    """Reset the lease singleton for tests."""
    global _lease_manager
    _lease_manager = None
