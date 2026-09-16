"""Shared security-scan verdict and scan-store reads.

MCP servers, A2A agents and skills run different scanner pipelines, but what a
scan MEANS is one decision: a CRITICAL or HIGH finding makes the entity unsafe,
and medium/low findings are advisory. Registration gating (block_unsafe_*) and the
UI's shield icon both read that verdict, so the three entity types have to agree
on it -- which is why it is computed here rather than three times.

Reading a stored scan is shared for a different reason: both reads must degrade to
"no scan" on a store failure, because a scan is decoration on an entity page and a
DocumentDB blip must not turn that page into a 500.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

#: Severities that make an entity unsafe. Anything else is advisory.
BLOCKING_SEVERITIES: frozenset[str] = frozenset({"critical", "high"})

#: Severities counted for display, in report order.
COUNTED_SEVERITIES: tuple[str, ...] = ("critical", "high", "medium", "low")


def _scanner_high_severity_count(
    scan_results: Any,
) -> int | None:
    """Return the scanner's own "high_severity_count", or None when unusable.

    The count is the predicate the scanner uses for its exit-1 decision. A missing
    key, a non-integer value, and a bool (an int subclass in Python) are all unusable.
    """
    if not isinstance(scan_results, dict):
        return None
    count = scan_results.get("high_severity_count")
    if isinstance(count, bool) or not isinstance(count, int):
        return None
    return count


def analyze_scan_findings(
    raw_output: dict,
    *,
    entity_label: str,
) -> tuple[bool, int, int, int, int]:
    """Tally a scanner's findings by severity and decide the verdict.

    Args:
        raw_output: Parsed scanner output. Findings live under
            ``analysis_results[<analyzer>]["findings"]``, one entry per analyzer.
        entity_label: What is being scanned, for the log line ("server", "agent").

    Returns:
        ``(is_safe, critical, high, medium, low)``.

    Unrecognised severities are counted nowhere and cannot make an entity unsafe;
    a malformed analyzer entry is skipped rather than raising, because failing here
    would block the registration of an entity that may be perfectly fine.
    """
    counts = dict.fromkeys(COUNTED_SEVERITIES, 0)

    for analyzer_data in (raw_output.get("analysis_results") or {}).values():
        if not isinstance(analyzer_data, dict):
            continue
        for finding in analyzer_data.get("findings", []):
            severity = (finding.get("severity") or "").lower()
            if severity in counts:
                counts[severity] += 1

    scanner_high_count = _scanner_high_severity_count(raw_output.get("scan_results"))
    if scanner_high_count is not None:
        counts["high"] = max(counts["high"], scanner_high_count)

    is_safe = not any(counts[severity] for severity in BLOCKING_SEVERITIES)

    logger.info(
        "%s security analysis: critical=%d high=%d medium=%d low=%d -> %s",
        entity_label.capitalize(),
        counts["critical"],
        counts["high"],
        counts["medium"],
        counts["low"],
        "SAFE" if is_safe else "UNSAFE",
    )

    return (
        is_safe,
        counts["critical"],
        counts["high"],
        counts["medium"],
        counts["low"],
    )


async def latest_scan_summaries(scan_repo: Any, *, entity_label: str) -> dict[str, dict]:
    """Bulk-load one lightweight summary per entity for a list endpoint.

    ``list_latest()`` collapses scan history to the newest document per path at the
    data layer, so the full history is never transferred; the map builder dedups
    defensively in case a backend returns duplicates.

    Returns:
        Path -> summary map, or an empty map on any failure (the list page then
        renders without shields instead of failing).
    """
    from .scan_summary import build_scan_summary_map

    try:
        return build_scan_summary_map(await scan_repo.list_latest())
    except Exception as exc:
        logger.error(
            "Failed to bulk-load %s security scan summaries type=%s",
            entity_label,
            type(exc).__name__,
        )
        return {}


async def latest_scan_result(scan_repo: Any, path: str, *, entity_label: str) -> dict | None:
    """Read the newest stored scan for one entity.

    Returns:
        The scan as a dict, or None when the entity has never been scanned OR the
        store could not be read -- the caller renders "no scan" either way rather
        than surfacing an error on the entity page.
    """
    try:
        scan_result = await scan_repo.get_latest(path)
    except Exception as exc:
        logger.error(
            "Unexpected %s scan lookup failure for %s type=%s",
            entity_label,
            path,
            type(exc).__name__,
        )
        return None

    if not scan_result:
        logger.warning("No %s scan results found for %s", entity_label, path)
        return None

    if hasattr(scan_result, "model_dump"):
        return scan_result.model_dump()
    return scan_result
