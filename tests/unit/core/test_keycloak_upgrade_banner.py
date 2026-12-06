"""Tests for the 1.40.0 Keycloak client registration startup banner."""

import logging
from types import SimpleNamespace

import pytest

from registry.core.config import (
    KEYCLOAK_UPGRADE_GUIDE,
    print_keycloak_registration_upgrade_banner,
)


@pytest.mark.unit
@pytest.mark.core
class TestKeycloakRegistrationUpgradeBanner:
    """The banner fires only for Keycloak deployments."""

    def test_banner_shown_for_keycloak(self, capsys, caplog):
        settings = SimpleNamespace(auth_provider="keycloak")
        with caplog.at_level(logging.WARNING):
            print_keycloak_registration_upgrade_banner(settings)
        out = capsys.readouterr().out
        assert "Dynamic Client Registration (DCR) OFF" in out
        assert KEYCLOAK_UPGRADE_GUIDE in out
        assert "1.40.0 changes Keycloak client registration" in caplog.text

    def test_banner_matches_provider_case_insensitively(self, capsys):
        settings = SimpleNamespace(auth_provider="Keycloak")
        print_keycloak_registration_upgrade_banner(settings)
        assert KEYCLOAK_UPGRADE_GUIDE in capsys.readouterr().out

    @pytest.mark.parametrize("provider", ["cognito", "entra", "okta", "auth0"])
    def test_banner_silent_for_other_providers(self, capsys, provider):
        settings = SimpleNamespace(auth_provider=provider)
        print_keycloak_registration_upgrade_banner(settings)
        assert capsys.readouterr().out == ""
