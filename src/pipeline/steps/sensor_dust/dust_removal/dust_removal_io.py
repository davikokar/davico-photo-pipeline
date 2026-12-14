"""Persistence for sensor dust removal results (``09_dust_removal.json``)."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from pipeline.artifacts import DUST_REMOVAL

DUST_REMOVAL_VERSION = 1
DUST_REMOVAL_FILENAME = f"{DUST_REMOVAL}.json"
SPOT_STATUS_REMOVED = "removed"
SPOT_STATUS_SKIPPED = "skipped"


def build_spot_entry(
    spot_id: str,
    removed: bool,
    x: float,
    y: float,
    radius: float,
    darkening_before: float,
    darkening_after: float,
    crop: Path | str,
) -> dict:
    """Describe the outcome for one confirmed spot.

    :param str spot_id: Spot id from the detection results
    :param bool removed: ``False`` when the spot showed no measurable darkening and was left untouched
    :param float x: Centre of the measured darkening
    :param float y: Centre of the measured darkening
    :param float radius: Equivalent radius of the retouched core
    :param float darkening_before: Mean relative darkening of the core before removal
    :param float darkening_after: The same after removal
    :param crop: Before/after review crop, relative to session_dir
    """
    entry = {
        "id": spot_id,
        "status": SPOT_STATUS_REMOVED if removed else SPOT_STATUS_SKIPPED,
        "x": round(x, 1),
        "y": round(y, 1),
        "radius": round(radius, 1),
        "darkening_before": round(darkening_before, 4),
        "darkening_after": round(darkening_after, 4),
        "crop": _posix(crop),
    }
    if not removed:
        entry["reason"] = "no measurable darkening"
    return entry


def build_image_entry(
    filename: str,
    bracket_index: int,
    source: Path | str,
    output: Path | str,
    size: tuple[int, int],
    display: Path | str,
    high_contrast: Path | str,
    spots: list[dict],
) -> dict:
    """Describe one cleaned image.

    :param str filename: Reference image the spots were detected on
    :param int bracket_index: Zero-based bracket index within the group
    :param source: Image that was cleaned (HDR mix output or original)
    :param output: Cleaned image, relative to session_dir
    :param tuple size: ``(width, height)`` in display orientation
    :param display: Browser-viewable copy of the cleaned image (the output itself for JPEGs)
    :param high_contrast: High-contrast copy of the cleaned image, relative to session_dir
    :param list[dict] spots: Spot entries from :func:`build_spot_entry`
    """
    return {
        "filename": filename,
        "bracket_index": bracket_index,
        "source": _posix(source),
        "output": _posix(output),
        "width": size[0],
        "height": size[1],
        "display": _posix(display),
        "high_contrast": _posix(high_contrast),
        "spots": spots,
    }


def load_dust_removal_json(session_dir: Path) -> dict | None:
    """Load the aggregate ``09_dust_removal.json``, or ``None`` if absent."""
    path = Path(session_dir) / DUST_REMOVAL_FILENAME
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    _validate(data)
    return data


def upsert_group_in_dust_removal_json(session_dir: Path, source_payload: dict, group_payload: dict) -> Path:
    """Insert or replace one group in the aggregate ``09_dust_removal.json``.

    :param Path session_dir: Session directory
    :param dict source_payload: Upstream JSON payload — used for session metadata
    :param dict group_payload: Serialisable group payload
    :return: Path to the aggregate JSON
    """
    aggregate_path = Path(session_dir) / DUST_REMOVAL_FILENAME

    if aggregate_path.exists():
        with open(aggregate_path, encoding="utf-8") as handle:
            payload = json.load(handle)
    else:
        payload = {
            "version": DUST_REMOVAL_VERSION,
            "session_id": source_payload.get("session_id"),
            "input_dir": source_payload.get("input_dir"),
            "groups": [],
        }

    payload["generated_at"] = datetime.now().isoformat()

    groups_by_id = {group["id"]: group for group in payload.get("groups", [])}
    groups_by_id[group_payload["id"]] = group_payload
    payload["groups"] = sorted(groups_by_id.values(), key=lambda item: item["id"])

    with open(aggregate_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)

    return aggregate_path


def _posix(path: Path | str) -> str:
    return str(path).replace("\\", "/")


def _validate(data: dict) -> None:
    if data.get("version") != DUST_REMOVAL_VERSION:
        raise ValueError(
            f"Unsupported {DUST_REMOVAL_FILENAME} version: {data.get('version')} (expected {DUST_REMOVAL_VERSION})"
        )
    if "groups" not in data or not isinstance(data["groups"], list):
        raise ValueError(f"{DUST_REMOVAL_FILENAME}: missing or invalid 'groups' field")
