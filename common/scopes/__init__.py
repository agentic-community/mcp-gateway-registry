"""The authorization-scope subsystem: group->scope->access-rule resolution.

Shared because both deployables read it on their hot paths. The auth-server
resolves an IdP identity's groups to scopes on every ``/validate``; the
registry resolves UI permissions and server access on every API request.
"""
