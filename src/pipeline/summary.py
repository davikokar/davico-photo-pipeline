"""Per-group overview of a session, written to ``00_summary.json`` after every state change.

Groups take different paths through the pipeline (non-HDR groups skip the HDR steps, single shots are
not stitched, ...), so their latest result can be in any step folder. The summary tells, per group:

- ``status``: ``running``, ``failed``, ``waiting_review`` (``review_page`` tells which page),
  ``in_progress`` (waiting for its next step) or ``done``
- ``last_step``: the last step that completed, its folder and time; ``next_step``: the first unfinished step
- ``current_images``: the latest image of each bracket; ``panorama``: the stitched image, once stitched

It is derived from ``state.json`` and the step results and never read back by the pipeline.
"""

from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path

from pipeline.artifacts import (
    DUST_DETECTION,
    DUST_REMOVAL,
    GROUPING,
    HDR_ALIGNMENT,
    HDR_GHOST_DETECTION,
    HDR_GHOST_REMOVAL,
    HDR_MERGING,
    HDR_MIXING,
    HDR_RAW_CONVERSION,
    STITCHING,
)
from pipeline.current_images import resolve_current_images
from pipeline.state import PIPELINE_STEPS, SessionState, StepStatus
from pipeline.steps.hdr.hdr_results_mixer.hdr_mixes_io import load_hdr_mixes_json
from pipeline.steps.sensor_dust.dust_removal.dust_removal_io import load_dust_removal_json
from pipeline.steps.stitching.stitching_io import load_stitching_json

SUMMARY_FILENAME = "00_summary.json"
SUMMARY_VERSION = 1

STATUS_RUNNING = "running"
STATUS_FAILED = "failed"
STATUS_WAITING_REVIEW = "waiting_review"
STATUS_IN_PROGRESS = "in_progress"
STATUS_DONE = "done"

STEP_FOLDERS = {
    "grouping": GROUPING,
    "raw_to_jpg": HDR_RAW_CONVERSION,
    "align": HDR_ALIGNMENT,
    "exif_restore": HDR_ALIGNMENT,
    "ghost_detection": HDR_GHOST_DETECTION,
    "hdr_merge": HDR_MERGING,
    "ghost_application": HDR_GHOST_REMOVAL,
    "hdr_mix_prepare": HDR_MIXING,
    "hdr_results_mixer": HDR_MIXING,
    "sensor_dust": DUST_DETECTION,
    "dust_removal": DUST_REMOVAL,
    "stitch_prepare": STITCHING,
    "stitch": STITCHING,
}

GROUPING_REVIEW_PAGE = f"{GROUPING}_review.html"
# (step done before the review pause, step run once reviewed, review page)
REVIEW_GATES = (
    ("hdr_mix_prepare", "hdr_results_mixer", f"{HDR_MIXING}_review.html"),
    ("sensor_dust", "dust_removal", f"{DUST_DETECTION}_review.html"),
    ("stitch_prepare", "stitch", f"{STITCHING}_review.html"),
)
FINISHED_STATUSES = (StepStatus.DONE, StepStatus.SKIPPED)


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------


def build_summary(state: SessionState) -> dict:
    """Build the summary of every group of the session.

    :param SessionState state: Session state
    :return: Serialisable summary payload
    :raises ValueError: If a step results JSON is malformed
    """
    session_dir = state.session_dir
    session = state.session
    input_dir = Path(session.get("input_dir") or "")
    results = {
        "hdr_results_mixer": load_hdr_mixes_json(session_dir),
        "dust_removal": load_dust_removal_json(session_dir),
        "stitch": load_stitching_json(session_dir),
    }
    groups = [
        summarize_group(group, state.grouping_confirmed, results, input_dir, session_dir)
        for group in state.all_groups()
    ]
    return {
        "version": SUMMARY_VERSION,
        "session": session["session"],
        "updated_at": session["updated_at"],
        "input_dir": session.get("input_dir"),
        "grouping_confirmed": state.grouping_confirmed,
        "finished": state.is_finished,
        "status_counts": dict(Counter(group["status"] for group in groups)),
        "pending_reviews": sorted({group["review_page"] for group in groups if group["review_page"]}),
        "groups": groups,
    }


def summarize_group(
    group: dict,
    grouping_confirmed: bool,
    results: dict[str, dict | None],
    input_dir: Path,
    session_dir: Path,
) -> dict:
    """Summarize where one group is in the pipeline.

    :param dict group: Group entry from the session state
    :param bool grouping_confirmed: Whether the grouping review was confirmed
    :param results: Aggregate results JSON keyed by the step that writes it
        (``hdr_results_mixer``, ``dust_removal``, ``stitch``), ``None`` when absent
    :param Path input_dir: Session input directory holding the original images
    :param Path session_dir: Session directory
    :return: Serialisable group summary
    """
    steps = group["steps"]
    status, review_page = _group_status(steps, grouping_confirmed)
    done = [step for step in PIPELINE_STEPS if steps[step]["status"] == StepStatus.DONE]
    last_step = done[-1] if done else None
    failed = next((step for step in PIPELINE_STEPS if steps[step]["status"] == StepStatus.FAILED), None)

    return {
        "id": group["id"],
        "type": group["type"],
        "capture_source": group.get("capture_source"),
        "status": status,
        "review_page": review_page,
        "last_step": last_step,
        "last_step_folder": STEP_FOLDERS.get(last_step),
        "last_step_at": steps[last_step]["ts"] if last_step else None,
        "next_step": next((step for step in PIPELINE_STEPS if steps[step]["status"] not in FINISHED_STATUSES), None),
        "error": {"step": failed, "message": steps[failed]["error"]} if failed else None,
        "steps_done": done,
        "steps_skipped": {
            step: steps[step]["error"] or "" for step in PIPELINE_STEPS if steps[step]["status"] == StepStatus.SKIPPED
        },
        "current_images": _current_images(group, results, input_dir, session_dir),
        "panorama": _panorama(group, results),
    }


def _group_status(steps: dict, grouping_confirmed: bool) -> tuple[str, str | None]:
    """Return ``(status, review_page)``; the review page is set only while waiting for a review."""
    statuses = {step: steps[step]["status"] for step in PIPELINE_STEPS}
    if StepStatus.RUNNING in statuses.values():
        return STATUS_RUNNING, None
    if StepStatus.FAILED in statuses.values():
        return STATUS_FAILED, None
    if not grouping_confirmed:
        return STATUS_WAITING_REVIEW, GROUPING_REVIEW_PAGE
    for prepared, reviewed, page in REVIEW_GATES:
        if statuses[prepared] == StepStatus.DONE and statuses[reviewed] == StepStatus.PENDING:
            return STATUS_WAITING_REVIEW, page
    if all(status in FINISHED_STATUSES for status in statuses.values()):
        return STATUS_DONE, None
    return STATUS_IN_PROGRESS, None


def _current_images(group: dict, results: dict[str, dict | None], input_dir: Path, session_dir: Path) -> list[dict]:
    mixes = _completed_result(group, results, "hdr_results_mixer")
    removal = _completed_result(group, results, "dust_removal")
    return [
        {
            "bracket_index": image.bracket_index,
            "path": _display_path(image.path, session_dir) if image.path else None,
            "from": image.source,
        }
        for image in resolve_current_images(group, mixes, removal, input_dir, session_dir)
    ]


def _panorama(group: dict, results: dict[str, dict | None]) -> str | None:
    stitched = _completed_result(group, results, "stitch")
    return stitched["relative_path"] if stitched else None


def _completed_result(group: dict, results: dict[str, dict | None], step: str) -> dict | None:
    # Results of a step reset for a rerun are stale until it completes again
    if group["steps"][step]["status"] != StepStatus.DONE:
        return None
    return _find_group(results.get(step), group["id"])


def _display_path(path: Path, session_dir: Path) -> str:
    """Session-relative path for session files, absolute for originals outside it."""
    try:
        return path.relative_to(session_dir).as_posix()
    except ValueError:
        return path.as_posix()


def _find_group(json_data: dict | None, group_id: str) -> dict | None:
    return next((group for group in (json_data or {}).get("groups", []) if group["id"] == group_id), None)


# ---------------------------------------------------------------------------
# Write / format
# ---------------------------------------------------------------------------


def write_summary(state: SessionState) -> dict:
    """Write ``00_summary.json`` to the session directory.

    The file is replaced atomically so a reader never sees it half-written.

    :param SessionState state: Session state
    :return: The summary payload written
    :raises OSError: If the file cannot be written
    :raises ValueError: If a step results JSON is malformed
    """
    summary = build_summary(state)
    path = state.session_dir / SUMMARY_FILENAME
    tmp_path = path.with_name(f"{path.name}.tmp")
    tmp_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_path, path)
    return summary


def format_summary(summary: dict) -> str:
    """Render the summary as one line per group for the CLI.

    :param dict summary: Payload from :func:`build_summary`
    :return: Multi-line text
    """
    lines = [f"\nWhere each group is ({SUMMARY_FILENAME}):"]
    for group in summary["groups"]:
        detail = f"last={group['last_step'] or '-'}  next={group['next_step'] or '-'}"
        if group["review_page"]:
            detail += f"  review={group['review_page']}"
        if group["error"]:
            detail += f"  error[{group['error']['step']}]={group['error']['message']}"
        lines.append(f"  {group['id']:<12} {group['status']:<15} {detail}")
        if group["panorama"]:
            lines.append(f"    panorama: {group['panorama']}")
    for review_page in summary["pending_reviews"]:
        lines.append(f"\n  Pending review: {review_page}")
    return "\n".join(lines)
