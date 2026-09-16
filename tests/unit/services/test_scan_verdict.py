"""What a security scan verdict means, for every entity type that has one.

MCP servers, A2A agents and skills each run a different scanner pipeline against
different content, but the verdict they publish is one product decision: a
CRITICAL or HIGH finding makes the entity unsafe, and medium/low findings do not.
The registry gates registration on that verdict (block_unsafe_* settings) and the
UI renders a shield icon from it, so if the three entity types disagreed about
what "unsafe" means, the same class of vulnerability would be blocking in one
place and advisory in another.

These tests are written across all three scanner services on purpose: agreement
between them is the property, and only skill's analyzer had a test before.
The scan lookups are here too, because they are what the entity pages call: a
store failure must degrade to "no scan shown", never to a broken page.
"""

from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

pytestmark = [pytest.mark.unit]


def _findings(*severities: str) -> dict[str, Any]:
    """Raw scanner output carrying one finding per severity given."""
    return {
        "analysis_results": {
            "some_analyzer": {"findings": [{"severity": s} for s in severities]},
        }
    }


@pytest.fixture(params=["server", "agent", "skill"])
def scanner(request):
    """Each entity type's scanner service, with its store stubbed out."""
    if request.param == "server":
        from registry.services.security_scanner import SecurityScannerService

        service = SecurityScannerService()
        service._scan_repo = MagicMock()
        return service
    if request.param == "agent":
        from registry.services.agent_scanner import AgentScannerService

        service = AgentScannerService()
        service._scan_repo = MagicMock()
        return service

    from registry.services.skill_scanner import SkillScannerService

    service = SkillScannerService()
    service._scan_repo = MagicMock()
    return service


def _store(scanner) -> MagicMock:
    """The scan store the service reads (attribute name differs per service)."""
    return scanner._scan_repo


class TestTheVerdict:
    """is_safe is the gate; the counts are what the UI shows."""

    def test_a_clean_scan_is_safe(self, scanner):
        is_safe, critical, high, medium, low = scanner._analyze_scan_results(_findings())

        assert is_safe is True
        assert (critical, high, medium, low) == (0, 0, 0, 0)

    def test_a_critical_finding_makes_it_unsafe(self, scanner):
        is_safe, critical, *_ = scanner._analyze_scan_results(_findings("critical"))

        assert is_safe is False
        assert critical == 1

    def test_a_high_finding_makes_it_unsafe(self, scanner):
        is_safe, _critical, high, *_ = scanner._analyze_scan_results(_findings("high"))

        assert is_safe is False
        assert high == 1

    def test_medium_and_low_findings_do_not_make_it_unsafe(self, scanner):
        """They are reported, not blocking -- otherwise nothing would ever register."""
        is_safe, _critical, _high, medium, low = scanner._analyze_scan_results(
            _findings("medium", "low", "medium")
        )

        assert is_safe is True
        assert (medium, low) == (2, 1)

    def test_severity_is_matched_case_insensitively(self, scanner):
        """Real scanners emit "HIGH", "High" and "high" interchangeably."""
        is_safe, critical, high, *_ = scanner._analyze_scan_results(_findings("CRITICAL", "High"))

        assert is_safe is False
        assert (critical, high) == (1, 1)

    def test_findings_from_every_analyzer_are_counted(self, scanner):
        """The output has one entry per analyzer; missing one hides real findings."""
        raw = {
            "analysis_results": {
                "static": {"findings": [{"severity": "high"}]},
                "secrets": {"findings": [{"severity": "critical"}]},
                "deps": {"findings": [{"severity": "low"}]},
            }
        }

        is_safe, critical, high, _medium, low = scanner._analyze_scan_results(raw)

        assert is_safe is False
        assert (critical, high, low) == (1, 1, 1)

    def test_an_unrecognised_severity_is_not_silently_promoted(self, scanner):
        """An unknown label must not become a blocking finding by accident."""
        is_safe, critical, high, medium, low = scanner._analyze_scan_results(
            _findings("informational", "blocker")
        )

        assert (critical, high, medium, low) == (0, 0, 0, 0)
        assert is_safe is True

    def test_malformed_scanner_output_does_not_break_the_scan(self, scanner):
        """A scanner that returns a list where a dict was expected is skipped.

        The alternative -- an exception here -- would fail the registration of an
        entity that may be perfectly fine.
        """
        raw = {"analysis_results": {"broken": ["not", "a", "dict"], "ok": {"findings": []}}}

        is_safe, *counts = scanner._analyze_scan_results(raw)

        assert is_safe is True
        assert counts == [0, 0, 0, 0]

    def test_output_without_analysis_results_is_safe(self, scanner):
        is_safe, *counts = scanner._analyze_scan_results({})

        assert is_safe is True
        assert counts == [0, 0, 0, 0]


class TestReadingTheLatestScan:
    """The entity detail page. A store problem must not become a page error."""

    @pytest.mark.asyncio
    async def test_latest_scan_is_returned_as_a_dict(self, scanner):
        stored = MagicMock()
        stored.model_dump = MagicMock(return_value={"path": "/x", "is_safe": False})
        _store(scanner).get_latest = AsyncMock(return_value=stored)

        assert await scanner.get_scan_result("/x") == {"path": "/x", "is_safe": False}

    @pytest.mark.asyncio
    async def test_a_plain_dict_from_the_store_passes_through(self, scanner):
        _store(scanner).get_latest = AsyncMock(return_value={"path": "/x", "is_safe": True})

        assert await scanner.get_scan_result("/x") == {"path": "/x", "is_safe": True}

    @pytest.mark.asyncio
    async def test_never_scanned_reports_no_scan(self, scanner):
        _store(scanner).get_latest = AsyncMock(return_value=None)

        assert await scanner.get_scan_result("/never-scanned") is None

    @pytest.mark.asyncio
    async def test_store_failure_reports_no_scan_rather_than_raising(self, scanner):
        """A DocumentDB blip must not 500 the entity page."""
        _store(scanner).get_latest = AsyncMock(side_effect=ConnectionError("documentdb down"))

        assert await scanner.get_scan_result("/x") is None


class TestSummariesForTheListPage:
    """The list endpoints attach a summary per entity to avoid an N+1 fetch."""

    @pytest.mark.asyncio
    async def test_summaries_are_keyed_by_entity_path(self, scanner):
        _store(scanner).list_latest = AsyncMock(
            return_value=[
                {"server_path": "/a", "is_safe": True, "critical_count": 0, "high_count": 0},
                {"server_path": "/b", "is_safe": False, "critical_count": 2, "high_count": 1},
            ]
        )

        summaries = await scanner.get_scan_summaries()

        assert set(summaries) == {"/a", "/b"}

    @pytest.mark.asyncio
    async def test_store_failure_yields_no_summaries_rather_than_raising(self, scanner):
        """The list page renders without shields instead of failing outright."""
        _store(scanner).list_latest = AsyncMock(side_effect=ConnectionError("documentdb down"))

        assert await scanner.get_scan_summaries() == {}
