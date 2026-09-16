"""Audit and compliance logging for the registry process.

The audit record models, the async writer (``AuditLogger``), the durable sink,
the MCP protocol logger, and the Mongo-backed repository live in
``common/audit/`` -- the auth-server emits the same record types, so both
deployables share one definition. What remains here is the registry's own
HTTP plumbing: the request/response capture middleware, the per-request audit
context, and the audit-event helpers.
"""

from .context import set_audit_action, set_audit_authorization
from .middleware import AuditMiddleware, add_audit_middleware

__all__ = [
    "AuditMiddleware",
    "add_audit_middleware",
    "set_audit_action",
    "set_audit_authorization",
]
