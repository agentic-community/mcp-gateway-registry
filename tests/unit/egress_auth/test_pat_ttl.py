"""Boundary tests for the pat lifetime helper _resolve_pat_ttl_seconds.

The PAT lifetime is mandatory and bounded: no "never expires", capped at 30
days by default and at EGRESS_PAT_MAX_TTL_DAYS when set. This exercises the
accept/reject boundary table.
"""

import pytest

from registry.api.egress_auth_routes import (
    _PAT_MAX_TTL_SECONDS,
    _derive_pat_inject_header,
    _resolve_pat_ttl_seconds,
)


class TestDerivePatInjectHeader:
    """The pat inject header inherits from the server's Backend Auth scheme."""

    def test_bearer_scheme_uses_authorization_bearer(self):
        server = {"auth_scheme": "bearer"}
        assert _derive_pat_inject_header(server) == ("Authorization", "Bearer ")

    def test_bearer_scheme_honors_custom_header_name(self):
        server = {"auth_scheme": "bearer", "auth_header_name": "X-Auth"}
        assert _derive_pat_inject_header(server) == ("X-Auth", "Bearer ")

    def test_api_key_scheme_uses_bare_token(self):
        # api_key: bare token, no prefix, into the configured header.
        server = {"auth_scheme": "api_key", "auth_header_name": "PRIVATE-TOKEN"}
        assert _derive_pat_inject_header(server) == ("PRIVATE-TOKEN", "")

    def test_api_key_scheme_defaults_header_name(self):
        server = {"auth_scheme": "api_key"}
        assert _derive_pat_inject_header(server) == ("X-API-Key", "")

    def test_none_scheme_defaults_to_authorization_bearer(self):
        # Fail-safe: Backend Auth "none" still yields a usable default.
        assert _derive_pat_inject_header({"auth_scheme": "none"}) == (
            "Authorization",
            "Bearer ",
        )

    def test_missing_scheme_defaults_to_authorization_bearer(self):
        assert _derive_pat_inject_header({}) == ("Authorization", "Bearer ")


@pytest.mark.unit
class TestResolvePatTtlSeconds:
    def test_one_minute_accepted(self):
        assert _resolve_pat_ttl_seconds(1, "minutes") == 60

    def test_one_hour_accepted(self):
        assert _resolve_pat_ttl_seconds(1, "hours") == 3600

    def test_one_day_accepted(self):
        assert _resolve_pat_ttl_seconds(1, "days") == 86400

    def test_thirty_days_exact_accepted(self):
        # 30 days is the exact cap and must be allowed.
        assert _resolve_pat_ttl_seconds(30, "days") == _PAT_MAX_TTL_SECONDS

    def test_thirty_days_plus_one_second_rejected(self):
        # 30 days + 60s (the smallest unit over the cap) must be rejected.
        with pytest.raises(ValueError, match="30 days"):
            _resolve_pat_ttl_seconds(43201, "minutes")

    def test_thirty_one_days_rejected(self):
        with pytest.raises(ValueError, match="30 days"):
            _resolve_pat_ttl_seconds(31, "days")

    def test_zero_value_rejected(self):
        with pytest.raises(ValueError, match="positive integer"):
            _resolve_pat_ttl_seconds(0, "days")

    def test_negative_value_rejected(self):
        with pytest.raises(ValueError, match="positive integer"):
            _resolve_pat_ttl_seconds(-5, "hours")

    def test_unknown_unit_rejected(self):
        with pytest.raises(ValueError, match="minutes, hours, days"):
            _resolve_pat_ttl_seconds(1, "weeks")

    def test_empty_unit_rejected(self):
        with pytest.raises(ValueError, match="minutes, hours, days"):
            _resolve_pat_ttl_seconds(1, "")


@pytest.mark.unit
class TestConfigurablePatMaxTtl:
    """EGRESS_PAT_MAX_TTL_DAYS moves the cap; the default stays 30 days."""

    def test_explicit_cap_accepts_its_exact_value(self):
        assert _resolve_pat_ttl_seconds(365, "days", max_ttl_days=365) == 365 * 86400

    def test_explicit_cap_rejects_one_day_more(self):
        with pytest.raises(ValueError, match="365 days"):
            _resolve_pat_ttl_seconds(366, "days", max_ttl_days=365)

    def test_cap_is_read_from_settings(self, monkeypatch):
        from registry.api import egress_auth_routes

        monkeypatch.setattr(egress_auth_routes.settings, "egress_pat_max_ttl_days", 90)

        assert _resolve_pat_ttl_seconds(90, "days") == 90 * 86400

    def test_settings_cap_rejects_beyond_it(self, monkeypatch):
        from registry.api import egress_auth_routes

        monkeypatch.setattr(egress_auth_routes.settings, "egress_pat_max_ttl_days", 7)

        with pytest.raises(ValueError, match="7 days"):
            _resolve_pat_ttl_seconds(8, "days")

    def test_setting_is_bounded_to_one_year(self):
        from pydantic import ValidationError

        from registry.core.config import Settings

        with pytest.raises(ValidationError):
            Settings(egress_pat_max_ttl_days=366)

    def test_setting_rejects_non_positive_days(self):
        from pydantic import ValidationError

        from registry.core.config import Settings

        with pytest.raises(ValidationError):
            Settings(egress_pat_max_ttl_days=0)
