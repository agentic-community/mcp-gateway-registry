"""Contract for the authorization-scope store.

The scope store maps IdP groups to scopes and scopes to per-server/per-tool
access rules. Both deployables read it on the authentication hot path -- the
auth-server resolves a caller's groups to scopes on every ``/validate``, the
registry resolves UI permissions on every API request -- so the interface and
its DocumentDB implementation live in ``common`` rather than in the registry's
domain repository layer.
"""

from abc import ABC, abstractmethod
from typing import Any


class ScopeRepositoryBase(ABC):
    """
    Abstract base class for authorization scopes data access.

    Implementations:
    - DocumentDBScopeRepository: reads mcp-scopes collection
    """

    @abstractmethod
    async def get_ui_scopes(
        self,
        group_name: str,
    ) -> dict[str, Any]:
        """
        Get UI scopes for a Keycloak group.

        Args:
            group_name: Keycloak group name (e.g., "mcp-registry-admin")

        Returns:
            Dict with "agent_actions", "service_actions", "allowed_agents",
            "allowed_servers" keys. Returns empty dict if group not found.
        """
        pass

    @abstractmethod
    async def get_group_mappings(
        self,
        keycloak_group: str,
    ) -> list[str]:
        """
        Get scope names mapped to a Keycloak group.

        Args:
            keycloak_group: Keycloak group name

        Returns:
            List of scope names. Returns empty list if group not found.
        """
        pass

    async def get_group_mappings_bulk(
        self,
        groups: list[str],
    ) -> list[str]:
        """Get the union of scope names mapped to any of the given groups.

        Batch equivalent of ``get_group_mappings``. ``map_groups_to_scopes``
        on the auth hot path resolves a user's groups to scopes on every
        authenticated request; issuing one query per group serializes a
        round-trip per group — cheap on a local Mongo, seconds on a remote
        cluster for a user with many groups (same fan-out that
        ``get_server_scopes_bulk`` was added to fix). Backends that can fetch
        all mappings in a single query (DocumentDB ``$in``) override this; the
        default loops over the per-group method so in-memory backends (file)
        stay correct with no extra cost.

        Args:
            groups: Group names/IDs to resolve.

        Returns:
            De-duplicated list of scope names, order-preserving across the
            input groups. Empty list if none map.

        Raises:
            Exception: If the repository cannot resolve the mappings.
        """
        seen: set[str] = set()
        result: list[str] = []
        for group in groups:
            for scope in await self.get_group_mappings(group):
                if scope not in seen:
                    seen.add(scope)
                    result.append(scope)
        return result

    @abstractmethod
    async def get_all_mapped_group_names(self) -> set[str]:
        """
        Get every IdP group name/ID that is mapped to at least one scope.

        This is the union of every scope document's ``group_mappings`` array,
        i.e. the set of groups the registry actually grants access through.
        Groups outside this set produce zero scopes, so they are safe to drop
        from a user's session at login.

        Returns:
            Set of group names/IDs. Returns an empty set if no scope has any
            group mappings.
        """
        pass

    @abstractmethod
    async def get_server_scopes(
        self,
        scope_name: str,
    ) -> list[dict[str, Any]]:
        """
        Get server access rules for a scope.

        Args:
            scope_name: Scope name (e.g., "mcp-servers-unrestricted/read")

        Returns:
            List of dicts with "server", "methods", "tools" keys.
            Returns empty list if scope not found.
        """
        pass

    async def get_server_scopes_bulk(
        self,
        scope_names: list[str],
    ) -> dict[str, list[dict[str, Any]]]:
        """Get server access rules for many scopes in one call.

        Batch equivalent of ``get_server_scopes``. On the cookie-auth hot
        path a user with many groups resolves to many scopes, and issuing
        one query per scope serializes a round-trip per scope — cheap on a
        local Mongo, seconds on a remote Atlas cluster (Issue: scope
        fan-out latency). Backends that can fetch all scopes in a single
        query (DocumentDB ``$in``) override this; the default loops over
        the per-scope method so in-memory backends (file) stay correct
        with no extra cost.

        Args:
            scope_names: Scope names to fetch.

        Returns:
            Dict mapping scope name to its access-rule list. Scopes with no
            rules are omitted (mirrors the empty-list return of the single
            getter, while keeping the map compact).
        """
        result: dict[str, list[dict[str, Any]]] = {}
        for scope_name in scope_names:
            rules = await self.get_server_scopes(scope_name)
            if rules:
                result[scope_name] = rules
        return result

    async def get_ui_scopes_bulk(
        self,
        group_names: list[str],
    ) -> dict[str, dict[str, Any]]:
        """Get UI scopes for many groups/scopes in one call.

        Batch equivalent of ``get_ui_scopes`` — see ``get_server_scopes_bulk``
        for the latency rationale. Backends with a single-query path override
        this; the default loops over the per-scope getter.

        Args:
            group_names: Group/scope names to fetch.

        Returns:
            Dict mapping group/scope name to its UI-permissions dict. Names
            with no UI permissions are omitted.
        """
        result: dict[str, dict[str, Any]] = {}
        for group_name in group_names:
            scopes = await self.get_ui_scopes(group_name)
            if scopes:
                result[group_name] = scopes
        return result

    @abstractmethod
    async def list_scope_definitions(self) -> dict[str, dict[str, Any]]:
        """Read all scope definitions without backfilling management metadata.

        Returns definitions keyed by scope name, with group mappings, server
        access rules and UI permissions. Raises if the read fails.
        """
        pass

    @abstractmethod
    async def add_server_scope(
        self,
        server_path: str,
        scope_name: str,
        methods: list[str],
        tools: list[str] | None = None,
    ) -> bool:
        """
        Add scope for a server.

        Args:
            server_path: Server path (e.g., "/currenttime")
            scope_name: Scope name
            methods: Allowed methods
            tools: Allowed tools (None = all tools)

        Returns:
            True if added successfully
        """
        pass

    @abstractmethod
    async def remove_server_scope(
        self,
        server_path: str,
        scope_name: str,
    ) -> bool:
        """
        Remove scope for a server.

        Args:
            server_path: Server path
            scope_name: Scope name to remove

        Returns:
            True if removed successfully
        """
        pass

    @abstractmethod
    async def create_group(
        self,
        group_name: str,
        description: str = "",
    ) -> bool:
        """
        Create a new group in scopes.

        Args:
            group_name: Name of the group to create
            description: Optional description for the group

        Returns:
            True if created successfully

        Note:
            This creates entries in both UI-Scopes and group_mappings sections.
        """
        pass

    @abstractmethod
    async def delete_group(
        self,
        group_name: str,
        remove_from_mappings: bool = True,
    ) -> bool:
        """
        Delete a group from scopes.

        Args:
            group_name: Name of the group to delete
            remove_from_mappings: If True, also remove from group_mappings

        Returns:
            True if deleted successfully

        Note:
            This removes the group's scope section and optionally its mappings.
        """
        pass

    @abstractmethod
    async def get_group(self, group_name: str) -> dict[str, Any]:
        """
        Get full details of a specific group.

        Args:
            group_name: Name of the group

        Returns:
            Dictionary with complete group information including:
            - scope_name: Name of the scope/group
            - scope_type: Type of scope (e.g., "server_scope")
            - description: Description of the group
            - server_access: List of server access definitions
            - group_mappings: List of group mappings
            - ui_permissions: UI permissions configuration
            - created_at: Creation timestamp
            - updated_at: Last update timestamp

        Returns None if group not found.
        """
        pass

    async def list_groups(self) -> dict[str, Any]:
        """
        List all groups with server counts.

        Returns:
            Dictionary mapping group names to their metadata including:
            - server_count: Number of servers in the group
            - ui_scopes: UI permission configuration
            - mappings: List of scope names mapped to this group

        Example:
            {
                "mcp-registry-admin": {
                    "server_count": 5,
                    "ui_scopes": {"list_agents": ["all"]},
                    "mappings": ["mcp-registry-admin", "mcp-servers-unrestricted/read"]
                }
            }
        """
        return {}

    @abstractmethod
    async def group_exists(
        self,
        group_name: str,
    ) -> bool:
        """
        Check if a group exists.

        Args:
            group_name: Name of the group to check

        Returns:
            True if group exists, False otherwise
        """
        pass

    @abstractmethod
    async def add_server_to_ui_scopes(
        self,
        group_name: str,
        server_name: str,
    ) -> bool:
        """
        Add server to group's UI scopes list_service.

        Args:
            group_name: Name of the group
            server_name: Name of the server to add

        Returns:
            True if added successfully

        Note:
            This updates the UI-Scopes section to allow the server
            to appear in the UI for users in this group.
        """
        pass

    @abstractmethod
    async def remove_server_from_ui_scopes(
        self,
        group_name: str,
        server_name: str,
    ) -> bool:
        """
        Remove server from group's UI scopes list_service.

        Args:
            group_name: Name of the group
            server_name: Name of the server to remove

        Returns:
            True if removed successfully

        Note:
            This updates the UI-Scopes section to hide the server
            from the UI for users in this group.
        """
        pass

    @abstractmethod
    async def merge_ui_permissions(
        self,
        group_name: str,
        ui_permissions: dict[str, list[str]],
    ) -> bool:
        """
        Merge a set of ui_permission keys into a group's ui_permissions.

        Targeted read-modify-write of individual permission keys, used to grant
        a group per-type custom-entity scopes on type-create without
        round-tripping the whole group document through import_group. Existing
        keys are overwritten with the provided value; keys not present are added.

        Args:
            group_name: Name of the group to update.
            ui_permissions: Mapping of permission name -> allowed resources to
                merge into the group's ui_permissions.

        Returns:
            True if the group existed and was updated, False otherwise.
        """
        pass

    @abstractmethod
    async def remove_ui_permission_keys(
        self,
        group_name: str,
        permission_keys: list[str],
    ) -> bool:
        """
        Remove a set of ui_permission keys from a group's ui_permissions.

        Used to clean up per-type custom-entity scopes on type-delete.

        Args:
            group_name: Name of the group to update.
            permission_keys: Permission names to unset from ui_permissions.

        Returns:
            True if the group existed and was updated, False otherwise.
        """
        pass

    @abstractmethod
    async def remove_ui_permission_keys_from_all_groups(
        self,
        permission_keys: list[str],
    ) -> int:
        """
        Remove a set of ui_permission keys from EVERY group that holds them.

        Sweeps all groups so a granted non-admin does not keep a dangling
        per-type scope after its type is deleted.

        Args:
            permission_keys: Permission names to unset from every group.

        Returns:
            The number of group documents modified.
        """
        pass

    @abstractmethod
    async def add_group_mapping(
        self,
        group_name: str,
        scope_name: str,
    ) -> bool:
        """
        Add a scope to group mappings.

        Args:
            group_name: Name of the group
            scope_name: Name of the scope to map to the group

        Returns:
            True if added successfully

        Note:
            This updates the group_mappings section to associate
            a scope with a Keycloak group.
        """
        pass

    @abstractmethod
    async def remove_group_mapping(
        self,
        group_name: str,
        scope_name: str,
    ) -> bool:
        """
        Remove a scope from group mappings.

        Args:
            group_name: Name of the group
            scope_name: Name of the scope to remove from the group

        Returns:
            True if removed successfully

        Note:
            This updates the group_mappings section to disassociate
            a scope from a Keycloak group.
        """
        pass

    @abstractmethod
    async def get_all_group_mappings(self) -> dict[str, list[str]]:
        """
        Get all group mappings.

        Returns:
            Dictionary mapping scope names to lists of IdP/Keycloak groups
            that grant each scope.  Both the DocumentDB and file backends
            return this canonical shape so ``map_cognito_groups_to_scopes``
            can invert it uniformly.

        Raises:
            Exception: If the repository cannot resolve the mappings.

        Example:
            {
                "mcp-registry-admin": [
                    "mcp-registry-admin"
                ],
                "mcp-servers-unrestricted/read": [
                    "mcp-registry-admin",
                    "registry-admins"
                ]
            }
        """
        pass

    @abstractmethod
    async def list_scope_names(self) -> list[str]:
        """
        List all known scope names (scope document ids).

        Used by the startup legacy-scope audit (Issue #1026) to enumerate
        scopes without loading their full bodies. Excludes well-known
        non-scope sections like 'UI-Scopes' and 'group_mappings' in the
        file backend; for DocumentDB this corresponds to the set of
        `_id` values in the mcp-scopes collection.

        Returns:
            List of scope names. Returns an empty list on repository error.
        """
        pass

    @abstractmethod
    async def add_server_to_multiple_scopes(
        self,
        server_path: str,
        scope_names: list[str],
        methods: list[str],
        tools: list[str],
    ) -> bool:
        """
        Add server to multiple scopes at once.

        Args:
            server_path: Server path (e.g., "/currenttime")
            scope_names: List of scope names to add the server to
            methods: Allowed methods for all scopes
            tools: Allowed tools for all scopes

        Returns:
            True if added successfully to all scopes

        Note:
            This is a bulk operation that atomically adds a server
            to multiple scope groups with the same permissions.
        """
        pass

    @abstractmethod
    async def remove_server_from_all_scopes(
        self,
        server_path: str,
    ) -> bool:
        """
        Remove server from all scopes.

        Args:
            server_path: Server path to remove

        Returns:
            True if removed successfully from all scopes

        Note:
            This is used during server deletion to clean up all
            scope references to the server.
        """
        pass

    @abstractmethod
    async def list_server_access(self) -> dict[str, list[dict[str, Any]]]:
        """Return every group's server access entries keyed by group name."""
        pass

    @abstractmethod
    async def replace_server_access(
        self,
        group_name: str,
        expected: list[dict[str, Any]],
        new: list[dict[str, Any]],
    ) -> bool:
        """Compare-and-set one group's complete server access list."""
        pass

    @abstractmethod
    async def import_group(
        self,
        group_name: str,
        description: str = "",
        server_access: list | None = None,
        group_mappings: list | None = None,
        ui_permissions: dict | None = None,
        agent_access: list | None = None,
        is_idp_managed: bool = True,
        allow_privileged: bool = False,
    ) -> bool:
        """
        Import a complete group definition.

        Args:
            group_name: Name of the group
            description: Description of the group
            server_access: List of server access definitions
            group_mappings: List of group names this group maps to
            ui_permissions: Dictionary of UI permissions
            agent_access: List of agent paths this group can access
            is_idp_managed: Whether PATCH/DELETE should call the upstream IdP.
            allow_privileged: Whether to permit writing admin-conferring
                ui_permissions.

        Returns:
            True if imported successfully.
        """
        pass
