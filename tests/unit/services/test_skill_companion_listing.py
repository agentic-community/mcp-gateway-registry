"""Complete companion inventories using the existing hosting-provider resolver."""

from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from fastapi import HTTPException

from registry.api import skill_routes
from registry.exceptions import SkillUrlValidationError
from registry.schemas.skill_models import SkillCard, SkillResource, SkillResourceManifest
from registry.services import skill_service

SOURCE = "https://source.example/2.0/repositories/team/skills/src/abc123/demo/"


@pytest.fixture
def source_client():
    requests = []
    responses = []

    def respond(request):
        requests.append(request)
        return responses.pop(0)

    with (
        patch.object(
            skill_service,
            "guarded_async_client",
            side_effect=lambda **kwargs: httpx.AsyncClient(
                transport=httpx.MockTransport(respond), **kwargs
            ),
        ),
        patch.object(skill_service._github_auth, "get_auth_headers", AsyncMock(return_value={})),
        patch.object(skill_service, "_is_safe_url", return_value=True),
    ):
        yield responses, requests


@pytest.mark.parametrize("origin", ["https://api.bitbucket.org", "https://source.example"])
@pytest.mark.parametrize("directory", ["", "demo/", "my%20skill/"])
def test_bitbucket_source_urls(origin, directory):
    url = f"{origin}/2.0/repositories/team/skills/src/abc123/{directory}"
    tree, project, ref, root = skill_service._resolve_tree_api(url + "SKILL.md")
    assert tree == url + "?pagelen=100"
    assert (project, ref, root) == (
        "team/skills",
        "abc123",
        directory.rstrip("/").replace("%20", " "),
    )


@pytest.mark.parametrize(
    "folder,kind",
    [("references", "reference"), ("scripts", "script"), ("agents", "agent"), ("assets", "asset")],
)
def test_nested_classification_is_relative_to_skill_root(folder, kind):
    assert skill_service._classify_resource(f"demo/{folder}/nested/file.md", "demo") == kind
    assert skill_service._classify_resource(f"other/{folder}/file.md", "demo") is None
    assert skill_service._classify_resource(f"demo/unrelated/{folder}/file.md", "demo") is None


async def test_bitbucket_recursion_and_pagination_preserve_proxy_and_auth(source_client):
    responses, requests = source_client
    responses.extend(
        [
            httpx.Response(
                200, json={"values": [{"type": "commit_directory", "path": "demo/references"}]}
            ),
            httpx.Response(
                200,
                json={
                    "size": 2,
                    "values": [{"type": "commit_file", "path": "demo/references/a.md", "size": 3}],
                    "next": "https://api.bitbucket.org/2.0/repositories/team/skills/src/abc123/demo/references/?page=2",
                },
            ),
            httpx.Response(
                200,
                json={
                    "size": 2,
                    "values": [{"type": "commit_directory", "path": "demo/references/nested"}],
                },
            ),
            httpx.Response(
                200,
                json={
                    "values": [
                        {"type": "commit_file", "path": "demo/references/nested/b.md", "size": 4}
                    ]
                },
            ),
        ]
    )
    manifest = await skill_service._discover_skill_resources(
        SOURCE + "SKILL.md", "bearer", "test-token"
    )
    assert [(r.path, r.size_bytes) for r in manifest.references] == [
        ("references/a.md", 3),
        ("references/nested/b.md", 4),
    ]
    assert [str(r.url) for r in requests] == [
        SOURCE + "?pagelen=100",
        SOURCE + "references/?pagelen=100",
        SOURCE + "references/?page=2",
        SOURCE + "references/nested/?pagelen=100",
    ]
    assert all(r.headers["Authorization"] == "Bearer test-token" for r in requests)


@pytest.mark.parametrize(
    "payload",
    [
        {"values": [], "next": "https://other.example/steal?page=2"},
        {"values": [], "next": SOURCE + "../other/?page=2"},
        {"values": [], "next": SOURCE + "?page=2&fields=path"},
        {"values": [], "size": 1},
        {"values": [{"type": "commit_file", "path": "demo/../secret.md"}]},
        {"values": [{"type": "commit_file", "path": "demo/%2e%2e/secret.md"}]},
        {"values": [{"type": "commit_file", "path": "other/secret.md"}]},
        {"values": [{"type": "commit_file", "path": "demo/link.md", "attributes": ["link"]}]},
        {"values": [{"type": "commit_file", "path": "demo/a.md"}] * 2},
    ],
)
async def test_invalid_bitbucket_inventory_fails_without_followup(payload, source_client):
    responses, requests = source_client
    responses.append(httpx.Response(200, json=payload))
    with pytest.raises(SkillUrlValidationError):
        await skill_service._discover_skill_resources(SOURCE + "SKILL.md")
    assert len(requests) == 1


@pytest.mark.parametrize("provider", ["bitbucket", "gitlab"])
async def test_later_page_failure_never_returns_partial_manifest(provider, source_client):
    responses, requests = source_client
    if provider == "bitbucket":
        url = SOURCE + "SKILL.md"
        first = httpx.Response(
            200,
            json={
                "values": [{"type": "commit_file", "path": "demo/a.md"}],
                "next": SOURCE + "?page=2",
            },
        )
    else:
        url = "https://gitlab.example/team/skills/-/raw/main/demo/SKILL.md"
        first = httpx.Response(
            200, json=[{"type": "blob", "path": "demo/a.md"}], headers={"x-next-page": "2"}
        )
    responses.extend([first, httpx.Response(503)])
    with pytest.raises(SkillUrlValidationError):
        await skill_service._discover_skill_resources(url)
    assert len(requests) == 2


@pytest.mark.parametrize(
    "limit", ["MAX_RESOURCE_TREE_PAGES", "MAX_RESOURCE_ENTRIES", "MAX_RESOURCE_PAGE_BYTES"]
)
async def test_listing_limits_fail_closed(limit, source_client):
    responses, _ = source_client
    responses.append(
        httpx.Response(200, json={"values": [{"type": "commit_file", "path": "demo/a.md"}]})
    )
    with patch.object(skill_service, limit, 0), pytest.raises(SkillUrlValidationError):
        await skill_service._discover_skill_resources(SOURCE + "SKILL.md")


async def test_missing_companion_invalidates_whole_integrity(source_client):
    responses, _ = source_client
    responses.extend([httpx.Response(200, content=b"instructions"), httpx.Response(404)])
    manifest = SkillResourceManifest(
        references=[SkillResource(path="references/a.md", type="reference")]
    )
    assert await skill_service._compute_content_integrity(SOURCE + "SKILL.md", manifest) is None


@pytest.mark.parametrize("failure", [None, "discovery", "integrity"])
async def test_refresh_writes_manifest_and_integrity_together_or_preserves_card(failure):
    service = AsyncMock()
    service.get_skill.return_value = SkillCard(
        name="demo", description="Demo", path="/skills/demo", skill_md_url=SOURCE + "SKILL.md"
    )
    manifest = SkillResourceManifest(
        references=[SkillResource(path="references/new.md", type="reference")]
    )
    integrity = MagicMock()
    integrity.model_dump.return_value = {"file_hashes": [{"path": "references/new.md"}]}
    with (
        patch.object(skill_routes, "get_skill_service", return_value=service),
        patch.object(
            skill_routes,
            "_discover_skill_resources",
            AsyncMock(
                return_value=manifest,
                side_effect=SkillUrlValidationError(SOURCE, "incomplete")
                if failure == "discovery"
                else None,
            ),
        ),
        patch.object(
            skill_routes,
            "_compute_content_integrity",
            AsyncMock(return_value=None if failure == "integrity" else integrity),
        ),
    ):
        if failure:
            with pytest.raises(HTTPException) as caught:
                await skill_routes.refresh_skill_resources(MagicMock(), {"is_admin": True}, "demo")
            assert caught.value.status_code == 400
            service.update_skill.assert_not_awaited()
        else:
            await skill_routes.refresh_skill_resources(MagicMock(), {"is_admin": True}, "demo")
            service.update_skill.assert_awaited_once_with(
                "/skills/demo",
                {
                    "resource_manifest": manifest.model_dump(),
                    "content_integrity": integrity.model_dump.return_value,
                },
            )
