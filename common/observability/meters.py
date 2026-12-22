"""OTel instruments emitted by code that both deployables run.

Instruments declared here are incremented from ``common/`` modules (rate
limiting, the Mongo log handler, the OAuth session store, the internal-token
replay store) or from one process against a metric the other process owns (the
egress-policy gauge, which only the auth-server sets). Instruments used by
exactly one service stay in that service's ``observability/meters.py``.

The meter's instrumentation-scope name is deliberately ``mcp-gateway-registry``
rather than something like "common": these instruments were declared in
``registry/observability/meters.py`` before the split, and every one of them is
already exported under that scope from BOTH processes (the auth-server has
always imported them from the registry package). Renaming the scope would
change the exported ``otel_scope_name`` and break existing dashboards.
"""

from __future__ import annotations

import logging
from typing import Any

from opentelemetry import metrics

from common.observability._compat import _CounterAdapter
from common.observability.otel import get_meter

logger = logging.getLogger(__name__)

_meter = get_meter("mcp-gateway-registry")


# Guarded egress routing; bounded attributes: profile, route and outcome.
egress_forward_proxy_requests_total = _meter.create_counter(
    name="mcpgw_egress_forward_proxy_requests_total",
    description="Guarded egress requests by routing decision (forward proxy vs direct)",
    unit="1",
)

# Audit records that were dropped or lost identity fidelity.
audit_integrity_degraded_total = _meter.create_counter(
    name="mcpgw_registry_audit_integrity_degraded_total",
    description=(
        "Audit-integrity degradations, labeled by reason (record_dropped | "
        "write_unconfirmed | identity_hop_claim_missing | claim_dropped)."
    ),
    unit="1",
)


# =============================================================================
# Rate limiting (issue #295)
#
# Bounded labels only: axis (caller/target), entity_type (small allowlist),
# window_seconds (distinct configured windows), backend/op. NEVER the subject
# name (user/client/server/tool) -- that is unbounded. Per-entity-name
# attribution lives in the WARNING log and the /api/rate-limits/status endpoint.
# =============================================================================

rate_limit_throttled_total = _meter.create_counter(
    name="mcpgw_rate_limit_throttled_total",
    description="Times an axis entity was throttled (a gate denied a request)",
    unit="1",
)

rate_limit_checks_total = _meter.create_counter(
    name="mcpgw_rate_limit_checks_total",
    description="Total rate-limit gate checks (denominator for a throttle rate)",
    unit="1",
)

rate_limit_errors_total = _meter.create_counter(
    name="mcpgw_rate_limit_errors_total",
    description="Rate-limit backend errors (fail-open events)",
    unit="1",
)

rate_limit_backend_duration_ms = _meter.create_histogram(
    name="mcpgw_rate_limit_backend_duration",
    description="Per-op latency of the rate-limit counter-store round trip",
    unit="ms",
)

rate_limit_quarantine_denied_total = _meter.create_counter(
    name="mcpgw_rate_limit_quarantine_denied_total",
    description="Requests dropped because a caller or target is quarantined (kill-switch)",
    unit="1",
)


def _quarantine_members_callback(options: Any) -> Any:
    """ObservableGauge: current member count of each reserved quarantine group.

    Runs on the metrics-export cycle (NOT the request path). Each replica reports
    the same DB-backed ``count_documents`` per reserved group, so the gauge is
    correct across replicas. Bounded labels (only the fixed group name).
    """
    try:
        from common.rate_limiting.memberships_repository import (
            get_shared_memberships_repo,
        )
        from common.rate_limiting.models import (
            QUARANTINE_CALLER_GROUP,
            QUARANTINE_TARGET_GROUP,
        )

        repo = get_shared_memberships_repo()
        for group in (QUARANTINE_CALLER_GROUP, QUARANTINE_TARGET_GROUP):
            count = repo.count_group_members_cached(group)
            yield metrics.Observation(count, {"group": group})
    except Exception as exc:  # pragma: no cover - defensive; never break export
        logger.debug(f"quarantine_members callback failed: {exc}")
        return


_meter.create_observable_gauge(
    name="mcpgw_rate_limit_quarantine_members",
    callbacks=[_quarantine_members_callback],
    description="Current members in each rate-limit quarantine (kill-switch) group",
    unit="1",
)


# =============================================================================
# Shared storage and session plumbing
#
# Names are preserved verbatim from the pre-split declarations so existing
# Grafana dashboards and PromQL alerts keep working. Each counter is wrapped by
# the legacy adapter so ``METRIC.labels(...).inc()`` call sites keep working.
# =============================================================================

# Mongo application-log handler (common/storage/log_handler.py).
_app_log_flush_failures_counter = _meter.create_counter(
    name="app_log_mongodb_flush_failures_total",
    description="Total MongoDB log handler flush failures",
    unit="1",
)
app_log_flush_failures_total = _CounterAdapter(_app_log_flush_failures_counter)


# OAuth session store (common/session/store.py), written by the auth-server and
# read by the registry.
_session_store_resolve_counter = _meter.create_counter(
    name="mcpgw_registry_session_store_resolve_total",
    description="Session store resolve outcomes (hit/miss/expired/store_error)",
    unit="1",
)
session_store_resolve_total = _CounterAdapter(_session_store_resolve_counter)


# Internal service-token single-use enforcement (common/auth/internal_replay_store.py).
# Emitted from both the registry and auth-server processes (validate_internal_auth
# runs in both), same as the session store counter above.
# result: accepted | replay | missing_jti | store_error. store_error is the
# fail-closed signal: DocumentDB unreachable => every internal call 401s, so
# rate(...{result="store_error"}) distinguishes a store outage from
# rate(...{result="replay"}) which flags an actual replay attack.
_internal_token_replay_check_counter = _meter.create_counter(
    name="mcpgw_registry_internal_token_replay_check_total",
    description="Internal service-token single-use checks by outcome",
    unit="1",
)
internal_token_replay_check_total = _CounterAdapter(_internal_token_replay_check_counter)


# =============================================================================
# Egress-policy verification gauge
#
# 1 = the startup egress self-check found a cloud metadata IP reachable (network
# egress policy NOT enforced; the generic proxy feature has been disabled for
# this process). 0 = verified/clean or the check was opted out. A permanent 1 is
# the operator's signal that an enabled generic-proxy feature is running without
# its required DNS-rebind defense. Set by the auth-server's self-check; declared
# here because the metric name is part of the registry's exported surface.
# =============================================================================


class _EgressUnverifiedGauge:
    """Minimal settable-gauge shim: .set(v) stores; an ObservableGauge emits it."""

    def __init__(self) -> None:
        self._value: int = 0

    def set(self, value: int) -> None:  # noqa: A003 - mirroring prometheus_client API
        self._value = int(value)

    def _observe(self, _options: Any) -> Any:
        yield metrics.Observation(self._value, {})


gateway_egress_policy_unverified = _EgressUnverifiedGauge()

_meter.create_observable_gauge(
    name="mcpgw_registry_gateway_egress_policy_unverified",
    callbacks=[gateway_egress_policy_unverified._observe],
    description=(
        "1 if the generic-proxy egress self-check found a metadata IP reachable "
        "(policy unverified; feature disabled for this process), else 0"
    ),
    unit="1",
)


__all__ = [
    "app_log_flush_failures_total",
    "gateway_egress_policy_unverified",
    "internal_token_replay_check_total",
    "rate_limit_backend_duration_ms",
    "rate_limit_checks_total",
    "rate_limit_errors_total",
    "rate_limit_quarantine_denied_total",
    "rate_limit_throttled_total",
    "session_store_resolve_total",
]
