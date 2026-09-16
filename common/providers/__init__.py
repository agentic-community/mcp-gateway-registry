"""Authentication provider package for MCP Gateway Registry."""

from common.providers.auth0 import Auth0Provider
from common.providers.base import AuthProvider
from common.providers.cognito import CognitoProvider
from common.providers.entra import EntraIdProvider
from common.providers.factory import get_auth_provider
from common.providers.keycloak import KeycloakProvider
from common.providers.okta import OktaProvider
from common.providers.pingfederate import PingFederateProvider

__all__ = [
    "Auth0Provider",
    "AuthProvider",
    "CognitoProvider",
    "EntraIdProvider",
    "KeycloakProvider",
    "OktaProvider",
    "PingFederateProvider",
    "get_auth_provider",
]
