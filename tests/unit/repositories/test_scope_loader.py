from unittest.mock import AsyncMock, MagicMock

import pytest
from pymongo import ReadPreference

from common.scopes import documentdb, factory
from common.scopes.loader import load_scopes_from_repository

pytestmark = pytest.mark.unit


async def test_scope_loader_retries_first_connection_failure(monkeypatch):
    repo = documentdb.DocumentDBScopeRepository()
    collection = MagicMock()
    collection.count_documents = AsyncMock()
    collection.create_index = AsyncMock()
    server_access = [{"server": "reports", "methods": ["tools/list"], "tools": []}]
    ui_permissions = {"list_service": ["reports"]}
    collection.find.return_value.__aiter__.return_value = [
        {"_id": "readers", "group_mappings": ["team", "team"], "server_access": server_access},
        {"_id": "report-ui", "group_mappings": ["team"], "ui_permissions": ui_permissions},
    ]
    collection.find_one = AsyncMock()
    collection.update_one = AsyncMock()
    database = MagicMock()
    database.get_collection.return_value = collection
    connect = AsyncMock(side_effect=[ConnectionRefusedError("starting up"), database])
    monkeypatch.setattr(documentdb, "get_documentdb_client", connect)
    monkeypatch.setattr(factory, "get_scope_repository", lambda: repo)

    config = await load_scopes_from_repository(max_retries=2, initial_delay=0)

    assert config == {
        "group_mappings": {"team": ["readers", "report-ui"]},
        "UI-Scopes": {"report-ui": ui_permissions},
        "readers": server_access,
    }
    assert connect.await_count == 2
    database.get_collection.assert_called_once_with(
        repo._collection_name, read_preference=ReadPreference.PRIMARY
    )
    collection.find.assert_called_once_with(
        {}, {"group_mappings": 1, "server_access": 1, "ui_permissions": 1}
    )
    collection.find_one.assert_not_called()
    collection.update_one.assert_not_called()
    collection.count_documents.assert_not_called()


@pytest.mark.parametrize("failed_read", [False, True])
async def test_scope_loader_distinguishes_failed_query_from_empty(monkeypatch, failed_read):
    repo = documentdb.DocumentDBScopeRepository()
    collection = MagicMock()
    collection.create_index = AsyncMock()
    collection.find.return_value.__aiter__.return_value = []
    if failed_read:
        collection.find.return_value.__aiter__.side_effect = OSError("scopes query failed")
    database = MagicMock()
    database.get_collection.return_value = collection
    monkeypatch.setattr(documentdb, "get_documentdb_client", AsyncMock(return_value=database))
    monkeypatch.setattr(factory, "get_scope_repository", lambda: repo)

    if failed_read:
        with pytest.raises(OSError, match="scopes query failed"):
            await load_scopes_from_repository(max_retries=1)
    else:
        assert await load_scopes_from_repository(max_retries=1) == {
            "group_mappings": {},
            "UI-Scopes": {},
        }
