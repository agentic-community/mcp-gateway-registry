"""The ownership CLI commands and the owned-asset list printed by user-delete."""

import argparse
import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "api"))

import registry_client as rc  # noqa: E402
import registry_management as rm  # noqa: E402

ALICE_ID: str = "kc-sub-alice-original"
PREVIEW: dict = {
    "owner_name": "alice",
    "owner_id": ALICE_ID,
    "owner_provider": "keycloak",
    "registered_before": None,
    "records": [{"entity_type": "server", "path": "/a", "registered_at": None}],
    "excluded_newer": [],
    "excluded_no_timestamp": [],
    "digest": "sha256:abc",
    "warning": "Every record above will belong to this account.",
}


def _args(
    **values,
) -> argparse.Namespace:
    return argparse.Namespace(**values)


@pytest.mark.unit
class TestOwnershipCommands:
    """Each command calls the client and returns the right exit code."""

    def test_preview_writes_request_and_preview(self, tmp_path):
        client = MagicMock()
        client.preview_ownership_bulk.return_value = PREVIEW
        output = tmp_path / "preview.json"
        args = _args(
            owner_name="alice",
            owner_id=ALICE_ID,
            owner_provider="keycloak",
            registered_before="2026-11-30T00:00:00Z",
            entity_types="server, skill",
            output=str(output),
        )
        with patch.object(rm, "_create_client", return_value=client):
            assert rm.cmd_ownership_bulk_preview(args) == 0
        saved = json.loads(output.read_text())
        assert saved["request"]["entity_types"] == ["server", "skill"]
        assert saved["preview"]["digest"] == "sha256:abc"

    def test_apply_sends_the_preview_digest(self, tmp_path):
        preview_file = tmp_path / "preview.json"
        request = {"owner_name": "alice", "owner_id": ALICE_ID, "owner_provider": "keycloak"}
        preview_file.write_text(json.dumps({"request": request, "preview": PREVIEW}))
        client = MagicMock()
        client.apply_ownership_bulk.return_value = {
            "applied": 1,
            "skipped_changed": 0,
            "results": [{"entity_type": "server", "path": "/a", "result": "applied"}],
        }
        with patch.object(rm, "_create_client", return_value=client):
            assert rm.cmd_ownership_bulk_apply(_args(preview=str(preview_file), reason="ok")) == 0
        sent = client.apply_ownership_bulk.call_args.args[0]
        assert sent["digest"] == "sha256:abc"
        assert sent["reason"] == "ok"

    def test_apply_exits_non_zero_on_409(self, tmp_path):
        preview_file = tmp_path / "preview.json"
        preview_file.write_text(json.dumps({"request": {"owner_name": "a"}, "preview": PREVIEW}))
        response = MagicMock()
        response.status_code = 409
        client = MagicMock()
        client.apply_ownership_bulk.side_effect = requests.HTTPError(response=response)
        with patch.object(rm, "_create_client", return_value=client):
            assert rm.cmd_ownership_bulk_apply(_args(preview=str(preview_file), reason="ok")) == 1

    def test_report_prints_rows(self, capsys):
        client = MagicMock()
        client.get_ownership_report.return_value = {
            "id_match_mode": "warn",
            "records_without_owner_id": 1,
            "mode_note": "1 records have no owner_id.",
            "notes": ["note"],
            "total": 1,
            "offset": 0,
            "items": [
                {
                    "risk_rank": 2,
                    "entity_type": "server",
                    "state": "legacy",
                    "owner_name": "alice",
                    "user_check": "missing",
                    "path": "/a",
                    "risk_reason": "plain login name",
                }
            ],
        }
        args = _args(
            entity_type=None,
            state="legacy",
            check_users=True,
            limit=100,
            offset=0,
            output=None,
            json=False,
        )
        with patch.object(rm, "_create_client", return_value=client):
            assert rm.cmd_ownership_report(args) == 0
        printed = capsys.readouterr().out
        assert "OWNERSHIP_ID_MATCH_MODE: warn" in printed
        assert "read-only" in printed
        assert "/a" in printed

    @pytest.mark.parametrize("command", ["set-id", "change"])
    def test_per_record_commands(self, command):
        client = MagicMock()
        result = {"entity_type": "server", "path": "/a", "owner_id": ALICE_ID}
        client.set_record_owner_id.return_value = result
        client.change_record_owner.return_value = result
        args = _args(
            entity_type="server",
            path="/a",
            owner_id=ALICE_ID,
            owner_provider=None,
            owner_name="bob",
            reason="why",
        )
        with patch.object(rm, "_create_client", return_value=client):
            if command == "set-id":
                assert rm.cmd_ownership_set_id(args) == 0
            else:
                assert rm.cmd_ownership_change(args) == 0

    def test_failure_returns_one(self):
        client = MagicMock()
        client.set_record_owner_id.side_effect = RuntimeError("boom")
        args = _args(
            entity_type="server", path="/a", owner_id=ALICE_ID, owner_provider=None, reason="r"
        )
        with patch.object(rm, "_create_client", return_value=client):
            assert rm.cmd_ownership_set_id(args) == 1


@pytest.mark.unit
class TestUserDeleteOutput:
    """user-delete prints the records the user owned."""

    def test_prints_owned_assets(self, capsys):
        result = rc.UserDeleteResponse(
            username="alice",
            owned_assets=[
                rc.OwnedAsset(entity_type="server", path="/a", state="verified", owner_id=ALICE_ID),
                rc.OwnedAsset(entity_type="skill", path="/skills/b", state="legacy"),
            ],
            group_store_row_removed=True,
        )
        rm._print_owned_assets(result)
        printed = capsys.readouterr().out
        assert "Group store row removed: True" in printed
        assert ALICE_ID in printed
        assert "/skills/b" in printed

    def test_prints_none(self, capsys):
        rm._print_owned_assets(rc.UserDeleteResponse(username="alice"))
        assert "Owned assets: none" in capsys.readouterr().out


@pytest.mark.unit
class TestClientPaths:
    """The client builds the ownership URLs from a record path."""

    def test_set_owner_id_url(self):
        client = rc.RegistryClient.__new__(rc.RegistryClient)
        response = MagicMock()
        response.json.return_value = {}
        with patch.object(rc.RegistryClient, "_make_request", return_value=response) as call:
            client.set_record_owner_id("server", "/a/b", owner_id=ALICE_ID, reason="r")
        assert call.call_args.kwargs["endpoint"] == "/api/admin/ownership/server/a/b/owner-id"

    def test_report_params(self):
        client = rc.RegistryClient.__new__(rc.RegistryClient)
        response = MagicMock()
        response.json.return_value = {}
        with patch.object(rc.RegistryClient, "_make_request", return_value=response) as call:
            client.get_ownership_report(state="legacy", check_users=True)
        assert call.call_args.kwargs["params"]["check_users"] == "true"
        assert call.call_args.kwargs["params"]["state"] == "legacy"
