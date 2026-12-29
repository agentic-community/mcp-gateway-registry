"""OWNERSHIP_ID_MATCH_MODE parsing: three values, fail closed on anything else."""

import pytest
from pydantic import ValidationError

from registry.core.config import Settings

ENV_NAME: str = "OWNERSHIP_ID_MATCH_MODE"


def _settings() -> Settings:
    """Build Settings from the environment only, ignoring any .env file."""
    return Settings(_env_file=None)


@pytest.mark.unit
class TestOwnershipIdMatchMode:
    """The Settings field that decides how records without an owner id match."""

    def test_default_is_warn(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """Unset means warn in this release."""
        monkeypatch.delenv(ENV_NAME, raising=False)
        assert _settings().ownership_id_match_mode == "warn"

    @pytest.mark.parametrize("value", ["legacy", "warn", "strict"])
    def test_accepts_each_mode(
        self,
        monkeypatch: pytest.MonkeyPatch,
        value: str,
    ):
        """Each of the three modes is accepted as written."""
        monkeypatch.setenv(ENV_NAME, value)
        assert _settings().ownership_id_match_mode == value

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            (" Strict ", "strict"),
            ("LEGACY", "legacy"),
            ("Warn\t", "warn"),
        ],
    )
    def test_mode_normalizes_case_and_space(
        self,
        monkeypatch: pytest.MonkeyPatch,
        raw: str,
        expected: str,
    ):
        """Letter case and surrounding spaces do not matter."""
        monkeypatch.setenv(ENV_NAME, raw)
        assert _settings().ownership_id_match_mode == expected

    @pytest.mark.parametrize("raw", ["stric", "", "   ", "true", "none", "warn,strict"])
    def test_mode_rejects_unknown_and_empty(
        self,
        monkeypatch: pytest.MonkeyPatch,
        raw: str,
    ):
        """Any other value, an empty one included, fails and names the field."""
        monkeypatch.setenv(ENV_NAME, raw)
        with pytest.raises(ValidationError, match="ownership_id_match_mode"):
            _settings()

    def test_rejects_non_string(self):
        """A non-string value passed in code is rejected, not coerced."""
        with pytest.raises(ValidationError, match="ownership_id_match_mode"):
            Settings(_env_file=None, ownership_id_match_mode=True)
