"""A skill the caller may not read gets the same answer as a missing one.

Every skill route that looks a skill up by path answers 404 in both cases,
matching the MCP status route.
"""

from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from registry.schemas.skill_models import SkillCard

SKILL_PATH: str = "/skills/pdf-tools"

GET_ROUTES: list[str] = [
    "/api/skills/pdf-tools",
    "/api/skills/pdf-tools/content",
    "/api/skills/pdf-tools/tools",
    "/api/skills/pdf-tools/rating",
    "/api/skills/pdf-tools/integrity",
    "/api/skills/pdf-tools/security-scan",
    "/api/skills/pdf-tools/health",
    "/api/skills/pdf-tools/mcp-status",
]


def _private_card() -> SkillCard:
    return SkillCard(
        path=SKILL_PATH,
        name="pdf-tools",
        description="Fill PDF forms.",
        skill_md_url="https://example.com/SKILL.md",
        visibility="private",
        owner="alice",
    )


def _stranger() -> dict[str, Any]:
    return {
        "username": "carol",
        "is_admin": False,
        "groups": [],
        "scopes": [],
        "ui_permissions": {"list_skills": ["all"]},
        "accessible_skills": ["all"],
        "auth_method": "session",
    }


@pytest.fixture
def service() -> MagicMock:
    return MagicMock(get_skill=AsyncMock(return_value=_private_card()))


@pytest.fixture
def client(mock_settings, service):
    from registry.auth.csrf import verify_csrf_token_flexible
    from registry.auth.dependencies import nginx_proxied_auth
    from registry.main import app

    app.dependency_overrides[nginx_proxied_auth] = _stranger
    app.dependency_overrides[verify_csrf_token_flexible] = lambda: None
    with (
        patch("registry.api.skill_routes.get_skill_service", return_value=service),
        patch("registry.health.service.health_service", MagicMock()),
        patch("registry.core.nginx_service.nginx_service", MagicMock()),
    ):
        yield TestClient(app)
    app.dependency_overrides.clear()


def _answers(
    client: TestClient,
    service: MagicMock,
    send,
) -> tuple[tuple[int, Any], tuple[int, Any]]:
    """The response for the hidden skill, then for a missing one."""
    hidden = send()
    service.get_skill = AsyncMock(return_value=None)
    missing = send()
    return (hidden.status_code, hidden.json()), (missing.status_code, missing.json())


@pytest.mark.unit
@pytest.mark.parametrize("route", GET_ROUTES)
def test_hidden_skill_reads_like_a_missing_one(client, service, route):
    hidden, missing = _answers(client, service, lambda: client.get(route))

    assert (hidden, hidden[0]) == (missing, 404)


@pytest.mark.unit
def test_hidden_skill_rates_like_a_missing_one(client, service):
    hidden, missing = _answers(
        client,
        service,
        lambda: client.post("/api/skills/pdf-tools/rate", json={"rating": 5}),
    )

    assert (hidden, hidden[0]) == (missing, 404)


WRITES: list[tuple[str, str, dict | None]] = [
    (
        "PUT",
        "/api/skills/pdf-tools",
        {"name": "pdf-tools", "description": "d", "skill_md_url": "https://example.com/SKILL.md"},
    ),
    ("PATCH", "/api/skills/pdf-tools/upstream-headers", {"custom_headers": []}),
    ("DELETE", "/api/skills/pdf-tools", None),
    ("POST", "/api/skills/pdf-tools/toggle", {"enabled": False}),
    ("POST", "/api/skills/pdf-tools/refresh-resources", None),
]


@pytest.mark.unit
@pytest.mark.parametrize(("method", "route", "body"), WRITES)
def test_hidden_skill_writes_like_a_missing_one(client, service, method, route, body):
    hidden, missing = _answers(client, service, lambda: client.request(method, route, json=body))

    assert hidden == missing


@pytest.mark.unit
def test_hidden_skill_answer_is_not_found(client, service):
    assert client.get("/api/skills/pdf-tools/tools").status_code == 404
