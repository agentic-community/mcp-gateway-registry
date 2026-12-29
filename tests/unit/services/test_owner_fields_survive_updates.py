"""Owner account ids are set at create, and ordinary updates never change them.

Each service strips owner_id and owner_provider from an update payload before
it reaches the repository, so a stored value survives every edit, overwrite
and rebuild, and no update writes an id onto a record that has none.
"""

from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from registry.schemas.agent_models import AgentCard
from registry.schemas.custom_entity_models import (
    CustomEntityCreate,
    CustomFieldDescriptor,
    CustomFieldType,
    CustomTypeDescriptor,
)
from registry.services.agent_service import AgentService
from registry.services.custom_entity_service import CustomEntityService
from registry.services.server_service import ServerService
from registry.services.skill_service import SkillService

STORED_OWNER_ID: str = "dana-account-id"
OTHER_OWNER_ID: str = "someone-else"
CUSTOM_TYPE: str = "workflow"


def _stored_agent(
    owner_id: str | None = STORED_OWNER_ID,
) -> AgentCard:
    """A stored agent card registered by dana."""
    return AgentCard(
        name="Dana Agent",
        description="Stored agent",
        version="1.0.0",
        url="https://agent.example.com/a2a",
        path="/dana-agent",
        registered_by="dana",
        owner_id=owner_id,
        owner_provider="keycloak" if owner_id else None,
    )


@pytest.fixture
def agent_service_with_repo(
    mock_settings,
) -> tuple[AgentService, MagicMock]:
    """AgentService with a mocked repository that records the update dict."""
    repo = MagicMock()
    repo.get = AsyncMock(return_value=_stored_agent())
    repo.update = AsyncMock(side_effect=lambda path, data: AgentCard(**data))
    repo.get_state = AsyncMock(return_value=False)
    service = AgentService()
    service._repo = repo
    service._search_repo = AsyncMock()
    return service, repo


@pytest.mark.unit
class TestServerUpdates:
    """ServerService.update_server drops owner fields from every update."""

    @pytest.mark.asyncio
    async def test_server_update_drops_owner_fields(
        self,
        mock_server_repository,
        mock_search_repository,
    ):
        """Owner fields in the payload never reach the repository write."""
        from registry.repositories import factory

        original_server_repo = factory._server_repo
        original_search_repo = factory._search_repo
        factory._server_repo = mock_server_repository
        factory._search_repo = mock_search_repository
        try:
            mock_server_repository.update.return_value = True
            service = ServerService()
            payload: dict[str, Any] = {
                "description": "edited",
                "owner_id": OTHER_OWNER_ID,
                "owner_provider": "github",
            }
            await service.update_server(
                "/dana-service",
                payload,
                updated_fields=["description", "owner_id", "owner_provider"],
            )
        finally:
            factory._server_repo = original_server_repo
            factory._search_repo = original_search_repo

        written = mock_server_repository.update.call_args.args[1]
        assert written == {"description": "edited"}
        fields = mock_server_repository.update.call_args.kwargs["updated_fields"]
        assert "owner_id" not in fields
        assert "owner_provider" not in fields

    @pytest.mark.asyncio
    async def test_server_full_record_update_keeps_name_field(
        self,
        mock_server_repository,
        mock_search_repository,
    ):
        """A full-record write keeps registered_by but not the owner id keys."""
        from registry.repositories import factory

        original_server_repo = factory._server_repo
        original_search_repo = factory._search_repo
        factory._server_repo = mock_server_repository
        factory._search_repo = mock_search_repository
        try:
            mock_server_repository.update.return_value = True
            service = ServerService()
            await service.update_server(
                "/dana-service",
                {"registered_by": "dana", "owner_id": None, "description": "d"},
            )
        finally:
            factory._server_repo = original_server_repo
            factory._search_repo = original_search_repo

        written = mock_server_repository.update.call_args.args[1]
        assert written == {"registered_by": "dana", "description": "d"}


@pytest.mark.unit
class TestAgentUpdates:
    """AgentService.update_agent keeps the stored owner fields."""

    @pytest.mark.asyncio
    async def test_agent_put_rebuild_keeps_owner_fields(
        self,
        agent_service_with_repo,
    ):
        """A card rebuilt with owner_id=None (PUT, batch replace) keeps the stored id."""
        service, repo = agent_service_with_repo
        rebuilt = _stored_agent(owner_id=None).model_dump()
        rebuilt["description"] = "Edited"

        await service.update_agent("/dana-agent", rebuilt)

        written = repo.update.call_args.args[1]
        assert written["description"] == "Edited"
        assert written["owner_id"] == STORED_OWNER_ID
        assert written["owner_provider"] == "keycloak"

    @pytest.mark.asyncio
    async def test_agent_update_with_different_ids_keeps_owner_fields(
        self,
        agent_service_with_repo,
    ):
        """Neither the snake_case nor the camelCase key can change the owner."""
        service, repo = agent_service_with_repo

        await service.update_agent(
            "/dana-agent",
            {
                "owner_id": OTHER_OWNER_ID,
                "ownerId": OTHER_OWNER_ID,
                "owner_provider": "github",
                "ownerProvider": "github",
            },
        )

        written = repo.update.call_args.args[1]
        assert written["owner_id"] == STORED_OWNER_ID
        assert written["owner_provider"] == "keycloak"

    @pytest.mark.asyncio
    async def test_namesake_update_of_legacy_agent_leaves_no_owner_id(
        self,
        agent_service_with_repo,
    ):
        """An update of an agent with no id never writes one onto it."""
        service, repo = agent_service_with_repo
        repo.get = AsyncMock(return_value=_stored_agent(owner_id=None))

        await service.update_agent(
            "/dana-agent",
            {"description": "Edited", "owner_id": OTHER_OWNER_ID},
        )

        written = repo.update.call_args.args[1]
        assert written["owner_id"] is None
        assert written["registered_by"] == "dana"


@pytest.mark.unit
class TestSkillUpdates:
    """SkillService.update_skill drops owner fields from every update."""

    @pytest.mark.asyncio
    async def test_owner_edit_of_legacy_skill_leaves_no_owner_id(self):
        """The payload that reaches the repository has no owner fields."""
        repo = MagicMock()
        repo.update = AsyncMock(return_value=None)
        service = SkillService()
        service._repo = repo

        await service.update_skill(
            "dana-pdf",
            {"description": "Edited", "owner_id": OTHER_OWNER_ID, "owner_provider": "x"},
        )

        written = repo.update.call_args.args[1]
        assert written == {"description": "Edited"}


@pytest.mark.unit
class TestSkillCreate:
    """A new skill card carries the owner fields it is given."""

    def test_build_skill_card_stores_owner_fields(self):
        from registry.schemas.skill_models import SkillRegistrationRequest
        from registry.services.skill_service import _build_skill_card

        request = SkillRegistrationRequest(
            name="dana-pdf",
            description="PDF tools",
            skill_md_url="https://github.com/example/skills/blob/main/pdf/SKILL.md",
        )
        card = _build_skill_card(
            request=request,
            path="/skills/dana-pdf",
            owner="dana",
            content_version=None,
            content_updated_at=None,
            owner_id=STORED_OWNER_ID,
            owner_provider="keycloak",
        )
        assert card.owner == "dana"
        assert card.owner_id == STORED_OWNER_ID
        assert card.owner_provider == "keycloak"


@pytest.mark.unit
class TestCustomEntityCreateAndUpdate:
    """Custom entity records store the owner fields at create only."""

    @staticmethod
    def _service() -> tuple[CustomEntityService, MagicMock]:
        descriptor = CustomTypeDescriptor(
            name=CUSTOM_TYPE,
            fields=[CustomFieldDescriptor(name="title", datatype=CustomFieldType.STRING)],
        )
        service = CustomEntityService()
        entities = MagicMock()
        entities.count = AsyncMock(return_value=0)
        entities.create = AsyncMock(side_effect=lambda record: record)
        search = MagicMock()
        search.index_custom_entity = AsyncMock()
        types = MagicMock()
        types.cache = MagicMock()
        types.cache.get_for_write = AsyncMock(return_value=descriptor)
        service._entities = entities
        service._search = search
        service._types = types
        return service, entities

    @pytest.mark.asyncio
    async def test_create_record_stores_owner_fields(self):
        """create_record writes the owner fields it is given."""
        service, entities = self._service()

        await service.create_record(
            CUSTOM_TYPE,
            CustomEntityCreate(name="x"),
            owner="dana",
            owner_id=STORED_OWNER_ID,
            owner_provider="keycloak",
        )

        created = entities.create.call_args.args[0]
        assert created.owner == "dana"
        assert created.owner_id == STORED_OWNER_ID
        assert created.owner_provider == "keycloak"

    @pytest.mark.asyncio
    async def test_create_record_defaults_to_none(self):
        """A caller that passes no id creates a record with null owner fields."""
        service, entities = self._service()

        await service.create_record(CUSTOM_TYPE, CustomEntityCreate(name="x"), owner="dana")

        created = entities.create.call_args.args[0]
        assert created.owner_id is None
        assert created.owner_provider is None


@pytest.mark.unit
class TestPatchBodiesRejectOwnerFields:
    """A PATCH that sets owner fields is refused, as one that sets registered_by is."""

    @pytest.mark.parametrize("field", ["owner_id", "owner_provider", "registered_by"])
    def test_server_patch_rejects_owner_fields(
        self,
        field: str,
    ):
        from pydantic import ValidationError

        from registry.schemas.server_update_models import ServerCardPatch

        with pytest.raises(ValidationError):
            ServerCardPatch(**{field: "x"})

    @pytest.mark.parametrize("field", ["owner_id", "ownerId", "owner_provider", "ownerProvider"])
    def test_agent_patch_rejects_owner_fields(
        self,
        field: str,
    ):
        from pydantic import ValidationError

        from registry.schemas.agent_models import AgentCardPatch

        with pytest.raises(ValidationError):
            AgentCardPatch(**{field: "x"})

    def test_registrant_only_lists_name_owner_fields(self):
        from registry.schemas.agent_models import REGISTRANT_ONLY_FIELDS
        from registry.schemas.custom_entity_models import RESERVED_FIELD_NAMES
        from registry.schemas.server_update_models import SERVER_REGISTRANT_ONLY_FIELDS

        for names in (REGISTRANT_ONLY_FIELDS, SERVER_REGISTRANT_ONLY_FIELDS, RESERVED_FIELD_NAMES):
            assert {"owner_id", "owner_provider"} <= names


def _version_documents() -> dict[str, dict[str, Any]]:
    """An active v1 owned by dana and an inactive v2 registered by an admin."""
    return {
        "/dana-service": {
            "path": "/dana-service",
            "version": "v1",
            "version_group": "dana-service",
            "other_version_ids": ["/dana-service:v2"],
            "registered_by": "dana",
            "owner_id": STORED_OWNER_ID,
            "owner_provider": "keycloak",
            "is_active": True,
        },
        "/dana-service:v2": {
            "path": "/dana-service:v2",
            "version": "v2",
            "version_group": "dana-service",
            "registered_by": "admin",
            "owner_id": OTHER_OWNER_ID,
            "owner_provider": "entra",
            "is_active": False,
            "active_version_id": "/dana-service",
        },
    }


@pytest.mark.unit
class TestSetDefaultVersion:
    """Promoting another version never changes who owns the server."""

    @pytest.mark.asyncio
    async def test_set_default_version_keeps_owner_fields(self, mock_settings):
        documents = _version_documents()
        repo = MagicMock()
        repo.get = AsyncMock(side_effect=lambda path: documents.get(path))
        repo.delete = AsyncMock(return_value=True)
        repo.create = AsyncMock(return_value=True)
        service = ServerService.__new__(ServerService)
        service._repo = repo
        service._search_repo = AsyncMock()
        with (
            patch.object(service, "_regenerate_nginx_config", AsyncMock()),
            patch("registry.health.service.health_service", MagicMock()),
        ):
            assert await service.set_default_version("/dana-service", "v2") is True

        created = {call.args[0]["path"]: call.args[0] for call in repo.create.call_args_list}
        active = created["/dana-service"]
        assert active["version"] == "v2"
        assert active["registered_by"] == "dana"
        assert active["owner_id"] == STORED_OWNER_ID
        assert active["owner_provider"] == "keycloak"
        assert created["/dana-service:v1"]["owner_id"] == STORED_OWNER_ID

    @pytest.mark.asyncio
    async def test_promoting_a_version_without_owner_keeps_the_owner(self, mock_settings):
        documents = _version_documents()
        for field in ("registered_by", "owner_id", "owner_provider"):
            documents["/dana-service:v2"].pop(field)
        repo = MagicMock()
        repo.get = AsyncMock(side_effect=lambda path: documents.get(path))
        repo.delete = AsyncMock(return_value=True)
        repo.create = AsyncMock(return_value=True)
        service = ServerService.__new__(ServerService)
        service._repo = repo
        service._search_repo = AsyncMock()
        with (
            patch.object(service, "_regenerate_nginx_config", AsyncMock()),
            patch("registry.health.service.health_service", MagicMock()),
        ):
            await service.set_default_version("/dana-service", "v2")

        active = repo.create.call_args_list[0].args[0]
        assert active["owner_id"] == STORED_OWNER_ID
        assert active["registered_by"] == "dana"
