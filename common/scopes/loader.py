"""
Shared scopes loader module for loading authorization scopes from repository.

This module is used by both the auth server and registry to load scopes
from the DocumentDB / MongoDB repository.
"""

import asyncio
import logging
from typing import Any

logger = logging.getLogger(__name__)


async def load_scopes_from_repository(
    max_retries: int = 5, initial_delay: float = 2.0
) -> dict[str, Any]:
    """
    Load scopes configuration from repository with retry logic.

    Args:
        max_retries: Maximum number of retry attempts
        initial_delay: Initial delay in seconds (exponential backoff)

    Returns:
        Dict with "group_mappings", scope definitions, and "UI-Scopes"

    Raises:
        Exception: The last repository error if all attempts fail.
    """
    last_exception: Exception | None = None

    for attempt in range(max_retries):
        try:
            # Import here to avoid circular dependencies
            from common.config import settings
            from common.scopes.factory import get_scope_repository

            if attempt == 0:
                logger.info(f"Repository settings - backend: {settings.storage_backend}")

            scope_repo = get_scope_repository()

            group_definitions = await scope_repo.list_scope_definitions()

            group_mappings: dict[str, list[str]] = {}
            scopes_config: dict[str, Any] = {}
            ui_scopes: dict[str, Any] = {}

            # Build scopes config from repository
            for group_name, group_data in group_definitions.items():
                # Group mappings: Keycloak group → list of scope names
                keycloak_groups = group_data.get("group_mappings", [])
                for keycloak_group in keycloak_groups:
                    if keycloak_group not in group_mappings:
                        group_mappings[keycloak_group] = []
                    if group_name not in group_mappings[keycloak_group]:
                        group_mappings[keycloak_group].append(group_name)

                # Server access scopes: scope_name → server_access list
                server_access = group_data.get("server_access", [])
                if server_access:
                    scopes_config[group_name] = server_access

                # UI permissions: scope_name → ui_permissions dict
                ui_permissions = group_data.get("ui_permissions", {})
                if ui_permissions:
                    ui_scopes[group_name] = ui_permissions

            if not group_mappings:
                # Scopes are not auto-seeded; missing mappings usually mean
                # the post-deployment init step was skipped.
                logger.warning(
                    "Loaded from repository: 0 group mappings, "
                    f"{len(scopes_config)} scope definitions, {len(ui_scopes)} UI scopes. "
                    "No IdP group mappings can grant scopes. "
                    "Seed scopes via the post-deployment init (run-documentdb-init.sh) "
                    "or the scope management API."
                )
            else:
                logger.info(
                    f"Loaded from repository: {len(group_mappings)} group mappings, "
                    f"{len(scopes_config)} scope definitions, {len(ui_scopes)} UI scopes"
                )

            # Build the complete config structure
            config = {"group_mappings": group_mappings, "UI-Scopes": ui_scopes}
            config.update(scopes_config)

            return config

        except (ConnectionRefusedError, OSError) as e:
            last_exception = e
            if attempt < max_retries - 1:
                delay = initial_delay * (2**attempt)
                logger.warning(
                    f"Repository not ready (attempt {attempt + 1}/{max_retries}), "
                    f"retrying in {delay}s: {e}"
                )
                await asyncio.sleep(delay)
            else:
                logger.error(
                    f"Failed to connect to repository after {max_retries} attempts: {e}",
                    exc_info=True,
                )
        except Exception as e:
            # Other exceptions should also be retried (might be transient repository errors)
            last_exception = e
            if attempt < max_retries - 1:
                delay = initial_delay * (2**attempt)
                logger.warning(
                    f"Error loading scopes (attempt {attempt + 1}/{max_retries}), "
                    f"retrying in {delay}s: {e}"
                )
                await asyncio.sleep(delay)
            else:
                logger.error(
                    f"Failed to load scopes after {max_retries} attempts: {e}", exc_info=True
                )

    if last_exception is not None:
        raise last_exception
    raise ValueError("max_retries must be positive")


async def reload_scopes_config(storage_backend: str | None = None) -> dict[str, Any]:
    """
    Reload scopes configuration from the repository.

    Args:
        storage_backend: Ignored (retained for call-site compatibility).

    Returns:
        Dict with scopes configuration

    Raises:
        Exception: The last repository error if all attempts fail.
    """
    logger.info("Reloading scopes from repository")
    return await load_scopes_from_repository()
