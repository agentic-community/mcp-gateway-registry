"""OpenTelemetry SDK bootstrap shared by every deployable's meters module.

Each process declares its own instruments against its own meter (service name
differs), but the provider bootstrap is identical: when
``opentelemetry-instrument`` did not wrap the process, nothing installs a real
``MeterProvider``, so ``metrics.get_meter_provider()`` hands back a proxy/no-op
provider and the Prometheus pull endpoint never binds. This module installs a
``MeterProvider`` with a ``PrometheusMetricReader`` in exactly that case.

This used to be copy-pasted, byte for byte, into ``registry/observability/
meters.py`` and ``auth_server/observability/meters.py``; a fix to the exporter
bootstrap that landed in only one of them produced a silently unexported metric
set in the other process.
"""

from __future__ import annotations

import logging
import os

from opentelemetry import metrics

logger = logging.getLogger(__name__)

_DEFAULT_PROMETHEUS_PORT = 9464


def init_meter_provider_if_needed() -> None:
    """Bootstrap the OTel SDK when ``opentelemetry-instrument`` did not.

    Why this exists: when ``OTEL_EXPORTER_OTLP_ENDPOINT`` is unset, the docker
    entrypoints do NOT prefix uvicorn with ``opentelemetry-instrument``, so the
    SDK is never auto-bootstrapped. The Prometheus exporter env vars
    (``OTEL_EXPORTER_PROMETHEUS_HOST`` / ``_PORT``) are read by the SDK only
    when it initializes, so without this the ``:9464/metrics`` listener never
    starts and the in-process instruments are not scrape-able.

    No-op when the operator has not opted in (``OTEL_EXPORTER_PROMETHEUS_HOST``
    unset) or when a real ``MeterProvider`` is already installed.
    """
    prom_host = os.getenv("OTEL_EXPORTER_PROMETHEUS_HOST", "").strip()
    if not prom_host:
        return

    current_name = type(metrics.get_meter_provider()).__name__
    # If a real SDK MeterProvider is already installed (e.g. by
    # opentelemetry-instrument), don't fight it.
    if "ProxyMeterProvider" not in current_name and "NoOp" not in current_name:
        return

    try:
        from opentelemetry.exporter.prometheus import PrometheusMetricReader
        from opentelemetry.sdk.metrics import MeterProvider
        from prometheus_client import start_http_server
    except ImportError as exc:
        logger.warning(
            "Cannot start Prometheus exporter: %s. Install "
            "opentelemetry-exporter-prometheus and prometheus-client.",
            exc,
        )
        return

    port_str = os.getenv("OTEL_EXPORTER_PROMETHEUS_PORT", str(_DEFAULT_PROMETHEUS_PORT))
    try:
        prom_port = int(port_str)
    except ValueError:
        logger.warning(
            "Invalid OTEL_EXPORTER_PROMETHEUS_PORT=%r, falling back to %d",
            port_str,
            _DEFAULT_PROMETHEUS_PORT,
        )
        prom_port = _DEFAULT_PROMETHEUS_PORT

    try:
        # The exporter relies on prometheus_client's default REGISTRY. Start the
        # HTTP server first so the listener is bound by the time the reader
        # registers.
        start_http_server(port=prom_port, addr=prom_host)
        metrics.set_meter_provider(MeterProvider(metric_readers=[PrometheusMetricReader()]))
        logger.info(
            "Started OTel Prometheus exporter on %s:%d (provider=MeterProvider)",
            prom_host,
            prom_port,
        )
    except OSError as exc:
        # Most likely cause: port already in use (a re-import in tests, or a
        # second process binding). Don't crash the app.
        logger.warning(
            "Could not start Prometheus exporter on %s:%d: %s",
            prom_host,
            prom_port,
            exc,
        )
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("OTel Prometheus exporter init failed: %s", exc)


def get_meter(service_name: str) -> metrics.Meter:
    """Bootstrap the provider if needed, then return the process's meter."""
    init_meter_provider_if_needed()
    return metrics.get_meter(service_name)


def is_otel_enabled() -> bool:
    """Return True when the OTel SDK is configured to export metrics.

    Auto-instrumentation initializes the SDK only when
    ``OTEL_EXPORTER_OTLP_ENDPOINT`` is set.
    """
    return bool(os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", "").strip())
