"""Audit record models, writer, sink and repository shared by all deployables.

Both the registry and the auth-server emit the same audit record types through
the same async writer, so the models, the ``AuditLogger``, the durable sink,
the MCP protocol logger and the Mongo-backed repository live here. The
registry's HTTP capture middleware and audit query routes stay in
``registry/audit/``.
"""
