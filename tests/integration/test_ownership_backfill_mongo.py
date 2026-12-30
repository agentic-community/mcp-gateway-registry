"""The ownership backfill against a real MongoDB.

Checks that the owner-id queries match stored documents (``owner_id: None``
matches both a missing field and a null) and that the compare-and-set write
lands on each collection's ``_id`` format. Requires a running MongoDB;
skipped when it is unreachable. Every record uses a unique owner name and is
removed afterwards.
"""

import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from registry.repositories.documentdb.client import (
    get_collection_name,
    get_documentdb_client,
)
from registry.repositories.documentdb.custom_entity_repository import (
    DocumentDBCustomEntityRepository,
)
from registry.repositories.documentdb.server_repository import DocumentDBServerRepository
from registry.schemas.ownership_models import (
    BulkApplyRequest,
    BulkOwnerRequest,
)
from registry.services import ownership_service

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]

OWNER_ID: str = "it-sub-owner"


@pytest.fixture
async def seeded():
    """Insert legacy records under a unique owner name, and remove them after."""
    try:
        db = await get_documentdb_client()
        await db.command("ping")
    except Exception as e:
        pytest.skip(f"MongoDB not reachable: {e}")
    name = f"it-owner-{uuid.uuid4().hex[:8]}"
    servers = db[get_collection_name("mcp_servers")]
    entities = db[get_collection_name("mcp_custom_entities")]
    server_ids = [f"/{name}-missing", f"/{name}-null", f"/{name}-has-id"]
    entity_id = f"/widget/{uuid.uuid4()}"
    await servers.insert_many(
        [
            {"_id": server_ids[0], "registered_by": name},
            {"_id": server_ids[1], "registered_by": name, "owner_id": None},
            {"_id": server_ids[2], "registered_by": name, "owner_id": "someone-else"},
        ]
    )
    await entities.insert_one({"_id": entity_id, "owner": name, "entity_type": "widget"})
    yield name, servers, entities, server_ids, entity_id
    await servers.delete_many({"_id": {"$in": server_ids}})
    await entities.delete_one({"_id": entity_id})


async def test_backfill_matches_and_writes_stored_documents(seeded):
    name, servers, entities, server_ids, entity_id = seeded
    request = BulkOwnerRequest(
        owner_name=name,
        owner_id=OWNER_ID,
        owner_provider="keycloak",
        entity_types=["server", "custom_entity"],
    )
    search = MagicMock()
    search.set_owner_fields = AsyncMock(return_value=True)
    # Fresh repositories: the factory's singletons keep a collection bound to
    # the event loop of whichever test created them first.
    repositories = {
        "server": DocumentDBServerRepository(),
        "custom_entity": DocumentDBCustomEntityRepository(),
    }
    with (
        patch.object(ownership_service, "get_search_repository", return_value=search),
        patch.object(ownership_service, "_repository_for", side_effect=repositories.get),
    ):
        preview = await ownership_service.preview_bulk_owner(request)
        assert {r.path for r in preview.records} == {server_ids[0], server_ids[1], entity_id}
        apply = BulkApplyRequest(**request.model_dump(), digest=preview.digest, reason="it")
        result = await ownership_service.apply_bulk_owner(apply, admin_username="it-admin")

    assert result.applied == 3
    for record_id in server_ids[:2]:
        doc = await servers.find_one({"_id": record_id})
        assert doc["owner_id"] == OWNER_ID
        assert doc["registered_by"] == name
    untouched = await servers.find_one({"_id": server_ids[2]})
    assert untouched["owner_id"] == "someone-else"
    entity = await entities.find_one({"_id": entity_id})
    assert entity["owner_id"] == OWNER_ID


async def test_compare_and_set_refuses_a_record_that_gained_an_id(seeded):
    name, servers, _entities, server_ids, _entity_id = seeded
    adapter = ownership_service._ADAPTERS["server"]
    repository = DocumentDBServerRepository()
    await servers.update_one({"_id": server_ids[0]}, {"$set": {"owner_id": "assigned-meanwhile"}})
    written = await repository.set_owner_fields(
        server_ids[0],
        ownership_service._legacy_name_query(adapter, name),
        {"owner_id": OWNER_ID},
    )
    assert written is False
    doc = await servers.find_one({"_id": server_ids[0]})
    assert doc["owner_id"] == "assigned-meanwhile"
