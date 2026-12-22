"""Process-wide singleton for the scope store.

Kept out of the registry's repository factory so the auth-server can reach the
scope store without importing the registry's domain repositories (servers,
agents, skills, search, federation, ...) or the 1,700-line interface module
they share.
"""

from __future__ import annotations

import logging

from common.config import settings
from common.scopes.interface import ScopeRepositoryBase

logger = logging.getLogger(__name__)

_scope_repo: ScopeRepositoryBase | None = None


def get_scope_repository() -> ScopeRepositoryBase:
    """Get the scope repository singleton."""
    global _scope_repo

    if _scope_repo is not None:
        return _scope_repo

    logger.info(f"Creating scope repository with backend: {settings.storage_backend}")

    from common.scopes.documentdb import DocumentDBScopeRepository

    _scope_repo = DocumentDBScopeRepository()
    return _scope_repo


def reset_scope_repository() -> None:
    """Drop the singleton. USE ONLY IN TESTS."""
    global _scope_repo
    _scope_repo = None
