"""The group listing CLI reports failures and retains successful source data."""

import json
import sys
from io import BytesIO
from pathlib import Path

import pytest
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "api"))

import registry_management  # noqa: E402


@pytest.mark.parametrize("json_output", [False, True], ids=["text", "json"])
@pytest.mark.parametrize(
    ("source_flag", "keycloak_failed", "scopes_failed"),
    [
        (None, False, False),
        (None, True, False),
        (None, False, True),
        (None, True, True),
        ("--no-keycloak", False, False),
        ("--no-scopes", False, False),
        ("--no-keycloak", False, True),
    ],
)
def test_list_groups_reports_failed_sources(
    monkeypatch, tmp_path, capsys, json_output, source_flag, keycloak_failed, scopes_failed
):
    token_file = tmp_path / "token.json"
    token_file.write_text('{"access_token": "test-token-value"}')
    argv = ["registry_management.py", "--token-file", str(token_file), "list-groups"]
    if source_flag:
        argv.append(source_flag)
    if json_output:
        argv.append("--json")
    monkeypatch.setattr(sys, "argv", argv)

    include_keycloak = source_flag != "--no-keycloak"
    include_scopes = source_flag != "--no-scopes"
    complete_comparison = not (source_flag or keycloak_failed or scopes_failed)
    payload = {
        "keycloak_groups": (
            [{"name": "readers", "id": "group-id", "path": "/readers"}]
            if include_keycloak and not keycloak_failed
            else []
        ),
        "scopes_groups": (
            {
                "readers": {
                    "server_count": 1,
                    "ui_scopes": {},
                    "mappings": [],
                    "is_idp_managed": True,
                    "description": None,
                }
            }
            if include_scopes and not scopes_failed
            else {}
        ),
        "synchronized": ["readers"] if complete_comparison else [],
        "keycloak_only": [],
        "scopes_only": [],
    }
    errors = {}
    if keycloak_failed:
        errors["keycloak_error"] = "private identity provider error details"
    if scopes_failed:
        errors["scopes_error"] = "private scopes error details"
    payload.update(errors)

    def request(**kwargs):
        assert kwargs["method"] == "GET"
        assert kwargs["url"].endswith("/api/servers/groups")
        assert kwargs["params"] == {
            "include_keycloak": str(include_keycloak).lower(),
            "include_scopes": str(include_scopes).lower(),
        }
        response = requests.Response()
        response.status_code = 200
        response.raw = BytesIO(json.dumps(payload).encode())
        return response

    monkeypatch.setattr(requests, "request", request)

    exit_code = registry_management.main()
    captured = capsys.readouterr()

    assert exit_code == (1 if errors else 0)
    if errors:
        assert "incomplete" in captured.err
        if keycloak_failed:
            assert "Failed to list identity provider groups" in captured.err
        if scopes_failed:
            assert "Failed to list scopes groups" in captured.err
        for error in errors.values():
            assert error not in captured.err
    else:
        assert captured.err == ""
    if json_output:
        assert json.loads(captured.out) == payload
    elif complete_comparison:
        assert "=== Summary ===" in captured.out
        assert "Synchronized: 1" in captured.out
        assert "  - readers" in captured.out
    else:
        assert "Synchronized" not in captured.out
        assert "Keycloak-only:" not in captured.out
        assert "Scopes-only:" not in captured.out
        assert ("=== Keycloak Groups ===" in captured.out) == (
            include_keycloak and not keycloak_failed
        )
        assert ("=== Scopes Groups ===" in captured.out) == (include_scopes and not scopes_failed)
        assert captured.out.count("  - readers") == (
            int(include_keycloak and not keycloak_failed)
            + int(include_scopes and not scopes_failed)
        )
