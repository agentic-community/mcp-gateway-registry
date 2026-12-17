"""Scan the exact bytes of a skill's content baseline (issue #2200).

The registry fingerprints every file of a skill when it fetches the skill's
content. This module hands those same bytes, every file included, to the skill
scanner, then records the result on the baseline that was scanned. Scanning a
separate download would let a source show the scanner different bytes from the
ones the registry serves, and would leave companion files unscanned.
"""

import logging
import os
import shutil
import tempfile
from pathlib import (
    Path,
    PurePosixPath,
)
from typing import Any

from ..schemas.skill_models import SkillCard
from .lifecycle_events import fire_scan_complete_event
from .skill_scanner import skill_scanner_service
from .skill_service import (
    SCAN_STATUS_FAILED,
    SCAN_STATUS_NOT_SCANNED,
    SCAN_STATUS_PASSED,
    SkillService,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
)
logger = logging.getLogger(__name__)


SCAN_FOLDER_PREFIX: str = "skill_scan_"
SCAN_FOLDER_MODE: int = 0o700


def _safe_relative_path(
    rel_path: str,
) -> PurePosixPath:
    """Return a relative path that cannot leave the scan folder.

    Raises:
        ValueError: The path is absolute, empty, or has a backslash, a NUL,
            or a ``..`` or ``.`` segment.
    """
    if not rel_path or "\\" in rel_path or "\x00" in rel_path or rel_path.startswith("/"):
        raise ValueError(f"Unsafe file path in skill content: {rel_path!r}")
    # Check the raw segments: PurePosixPath would quietly fold "a/./b" and "a//b"
    # into "a/b", and two such paths would then share one file in the scan folder.
    if any(segment in ("", ".", "..") for segment in rel_path.split("/")):
        raise ValueError(f"Unsafe file path in skill content: {rel_path!r}")
    return PurePosixPath(rel_path)


def _write_scan_folder(
    files: dict[str, bytes],
) -> str:
    """Write the skill's files into a new private folder and return its path.

    Each path is checked before anything is written, and each target is
    resolved and confirmed to sit inside the folder.

    Raises:
        ValueError: A file path is unsafe.
    """
    checked = {rel: _safe_relative_path(rel) for rel in files}
    folder = Path(tempfile.mkdtemp(prefix=SCAN_FOLDER_PREFIX))
    os.chmod(folder, SCAN_FOLDER_MODE)
    root = folder.resolve()
    try:
        for rel, rel_path in checked.items():
            target = (root / rel_path).resolve()
            if root not in target.parents:
                raise ValueError(f"Unsafe file path in skill content: {rel!r}")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(files[rel])
    except Exception:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    return str(folder)


def _scan_status_for(
    result: Any,
    block_on_scan_failure: bool,
) -> str:
    """Map a scan result to the baseline's scan state.

    A scan that could not run is not an unsafe verdict. It holds the content
    only when the operator chose fail-closed scanning
    (SECURITY_BLOCK_ON_SCAN_FAILURE=true), matching how registration has
    always treated a scan error.
    """
    if result is None:
        return SCAN_STATUS_FAILED if block_on_scan_failure else SCAN_STATUS_NOT_SCANNED
    if result.is_safe:
        return SCAN_STATUS_PASSED
    if result.scan_failed and not block_on_scan_failure:
        return SCAN_STATUS_NOT_SCANNED
    return SCAN_STATUS_FAILED


async def _run_scan(
    skill_path: str,
    files: dict[str, bytes],
) -> Any:
    """Scan the files from a private folder, removing it afterwards.

    Returns:
        The scan result, or None when the folder could not be written.
    """
    try:
        folder = _write_scan_folder(files)
    except (OSError, ValueError) as e:
        logger.error("Could not prepare the scan of %s: %s", skill_path, e)
        return None
    try:
        return await skill_scanner_service.scan_skill(
            skill_path=skill_path,
            skill_content_path=folder,
        )
    finally:
        shutil.rmtree(folder, ignore_errors=True)


async def scan_fetched_content(
    skill: SkillCard,
    files: dict[str, bytes],
    composite_hash: str,
    service: SkillService,
    reenable_if_passed: bool,
) -> Any:
    """Scan the bytes that were fingerprinted, then record the result on that baseline.

    The result applies only while the stored baseline still has
    ``composite_hash``. A passing scan releases the content, and enables the
    skill when ``reenable_if_passed`` is true. A failing scan keeps the content
    withheld, adds ``security-pending`` when configured, and disables the skill
    when unsafe skills are blocked.

    Args:
        skill: The skill as saved with this baseline.
        files: The exact bytes of every fingerprinted file, by relative path.
        composite_hash: The baseline's composite hash.
        service: The skill service.
        reenable_if_passed: Enable the skill when the scan passes. The caller
            decides this from why the skill was disabled and what the caller
            is allowed to do.

    Returns:
        The scan result, or None when the scan could not be prepared.
    """
    config = skill_scanner_service.get_scan_config()
    previous_scan = await skill_scanner_service.get_scan_result(skill.path)
    logger.info("Scanning %d file(s) of %s as fetched", len(files), skill.path)
    result = await _run_scan(skill.path, files)

    scan_status = _scan_status_for(result, config.block_on_scan_failure)
    unsafe = scan_status != SCAN_STATUS_PASSED
    disable = scan_status == SCAN_STATUS_FAILED and config.block_unsafe_skills
    recorded = await service.record_scan_outcome(
        skill.path,
        composite_hash,
        scan_status,
        previous_scan,
        add_pending_tag=unsafe and config.add_security_pending_tag,
        disable=disable,
        enable=reenable_if_passed and scan_status == SCAN_STATUS_PASSED,
    )

    if result is None:
        fire_scan_complete_event(
            skill.model_dump(),
            None,
            scan_error="The skill's files could not be prepared for scanning",
            registration_type="skill",
        )
    else:
        fire_scan_complete_event(
            skill.model_dump(),
            result,  # type: ignore[arg-type]  # SkillSecurityScanResult is handled structurally
            auto_disabled=recorded and disable,
            registration_type="skill",
        )
    return result
