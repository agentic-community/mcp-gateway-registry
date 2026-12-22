"""Code shared by every AI Registry deployable (registry, auth-server, mcpgw).

The gateway ships as several processes that talk to the same DocumentDB, mint
and verify each other's tokens, and read the same environment contract. This
package owns exactly that shared surface: configuration, storage access,
audit/observability plumbing, the inter-service token and session contracts,
and the URL/redaction guards that must behave identically on both sides of a
hop.

Invariant, enforced by ``tests/unit/test_module_boundaries.py``: nothing under
``common/`` may import ``registry`` or ``auth_server``. Dependencies point one
way -- services import ``common``, never the reverse -- so the auth-server
image does not have to ship the registry's code (and vice versa).
"""
