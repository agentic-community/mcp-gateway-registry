"""Pydantic audit event models for tool-level access enforcement.

These events are emitted by the tool-filter helper (Issue #1026) whenever
a user-visible tool list is pruned by policy. The events are routed through
`registry.audit.sink.emit_audit_event`, which logs them as JSON at INFO on the
`registry.audit.records` logger. That logger is terminal (it does not propagate
to the application log stream); see the sink module for why. A DB-backed sink
can be wired in later without changing the call sites.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, Field


class ToolFilterAuditEvent(BaseModel):
    """Emitted when a user-visible tool list is pruned by policy.

    Emitted only when `pruned_count > 0`. Wildcard and admin paths do not
    emit audit events because no pruning occurred.
    """

    username: str
    # Every endpoint label the tool filter is called with. A label missing here
    # fails validation, and the best-effort emitter then drops the event, so
    # test_tool_filter_audit_endpoints checks that every call site is listed.
    endpoint: Literal[
        "servers",
        "tools_service",
        "tools_all",
        "semantic_search",
        "mcp_tools_list",
        "server_detail",
        "server_details",
        "server_canonical",
        "tool_catalog",
        "virtual_server_tools",
        "unknown",
    ]
    server_name: str
    pruned_count: int = Field(..., ge=0)
    kept_count: int = Field(..., ge=0)
    pruned_tool_names: list[str]
    user_scopes: list[str]
    ts: datetime = Field(default_factory=lambda: datetime.now(tz=UTC))
