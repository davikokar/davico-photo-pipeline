"""Persistence for the stitching step.

- ``10_stitching_settings.json``      written by the prepare phase: per group, the projection previews
                                      and the projection selected by default
- ``10_stitching_settings_NNN.json``  reviewed versions exported from ``10_stitching_review.html``
- ``10_stitching.json``               results of the final stitch

Only the selected projection is taken from reviewed files; previews always come from the aggregate,
so re-preparing a group never resurrects stale files.
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

from pipeline.artifacts import STITCHING

STITCH_SETTINGS_VERSION = 1
STITCH_SETTINGS_BASENAME = f"{STITCHING}_settings"
STITCH_SETTINGS_FILENAME = f"{STITCH_SETTINGS_BASENAME}.json"
REVIEW_FILE_PATTERN = re.compile(rf"^{STITCH_SETTINGS_BASENAME}_(\d+)\.json$")

STITCHING_VERSION = 1
STITCHING_FILENAME = f"{STITCHING}.json"


def _posix(path: Path | str) -> str:
    return str(path).replace("\\", "/")


# ---------------------------------------------------------------------------
# Payload builders
# ---------------------------------------------------------------------------


def build_preview_entry(
    projection: str,
    relative_path: Path | str,
    projected_size: list[int],
    crop_rect: list[int],
    scale: float,
) -> dict:
    """Describe the preview of one projection.

    :param str projection: Canonical lower-case projection name
    :param relative_path: Preview JPG, relative to session_dir
    :param list[int] projected_size: ``[width, height]`` of the full projected canvas at scale 1
    :param list[int] crop_rect: ``[x, y, width, height]`` of the largest clean rectangle, in the same pixels
    :param float scale: Scale of the preview image relative to the canvas
    """
    return {
        "projection": projection,
        "relative_path": _posix(relative_path),
        "projected_size": projected_size,
        "crop_rect": crop_rect,
        "scale": scale,
    }


def build_settings_group(
    group_id: str,
    group_type: str | None,
    motion_model: str,
    default_projection: str | None,
    projection: str,
    previews: list[dict],
) -> dict:
    """Build the settings payload of one group.

    :param str group_id: Group id
    :param group_type: Group type (``panorama`` or ``hdr+panorama``)
    :param str motion_model: Camera motion the engine detected
    :param default_projection: The engine's automatic projection choice
    :param str projection: Selected projection (one of the previews)
    :param list[dict] previews: Entries from :func:`build_preview_entry`
    """
    return {
        "id": group_id,
        "type": group_type,
        "motion_model": motion_model,
        "default_projection": default_projection,
        "projection": projection,
        "previews": previews,
    }


def build_input_entry(bracket_index: int, source: str, path: Path | str) -> dict:
    """Describe one image fed to the stitcher.

    :param int bracket_index: Zero-based bracket index within the group
    :param str source: Where the image came from (``dust_removal``, ``hdr_mixing`` or ``original``)
    :param path: Image path, relative to session_dir for session files, absolute for originals
    """
    return {"bracket_index": bracket_index, "source": source, "path": _posix(path)}


# ---------------------------------------------------------------------------
# Settings (previews + reviewed projection)
# ---------------------------------------------------------------------------


def upsert_group_in_stitch_settings_json(session_dir: Path, source_payload: dict, group_payload: dict) -> Path:
    """Insert or replace one group in the aggregate ``10_stitching_settings.json``.

    :param Path session_dir: Session directory
    :param dict source_payload: Upstream JSON payload — used for session metadata
    :param dict group_payload: Serialisable group payload
    :return: Path to the aggregate JSON
    """
    return _upsert_group(
        Path(session_dir) / STITCH_SETTINGS_FILENAME, STITCH_SETTINGS_VERSION, source_payload, group_payload
    )


def load_stitch_settings(session_dir: Path) -> tuple[dict | None, str | None]:
    """Load the aggregate settings with the projections of the latest reviewed file applied.

    :param Path session_dir: Session directory
    :return: ``(settings, reviewed_filename)``; settings is ``None`` if the prepare phase
        has not run, reviewed_filename is ``None`` if nothing was reviewed yet
    """
    session_dir = Path(session_dir)
    settings = _read(session_dir / STITCH_SETTINGS_FILENAME, STITCH_SETTINGS_VERSION)
    if settings is None:
        return None, None

    reviewed_path = _latest_review_file(session_dir)
    if reviewed_path is None:
        return settings, None

    _apply_reviewed_projections(settings, _read(reviewed_path, STITCH_SETTINGS_VERSION))
    return settings, reviewed_path.name


def next_review_version(session_dir: Path) -> int:
    """Return the version number for the next reviewed ``10_stitching_settings_NNN.json`` (1-based)."""
    return max(_review_files(session_dir), default=0) + 1


def _apply_reviewed_projections(settings: dict, reviewed: dict) -> None:
    chosen = {group["id"]: group.get("projection") for group in reviewed["groups"]}
    for group in settings["groups"]:
        # A projection without a preview cannot have been chosen on the page — ignore it
        if chosen.get(group["id"]) in {preview["projection"] for preview in group["previews"]}:
            group["projection"] = chosen[group["id"]]


def _review_files(session_dir: Path) -> dict[int, Path]:
    return {
        int(match.group(1)): path
        for path in Path(session_dir).iterdir()
        if (match := REVIEW_FILE_PATTERN.match(path.name))
    }


def _latest_review_file(session_dir: Path) -> Path | None:
    files = _review_files(session_dir)
    return files[max(files)] if files else None


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------


def upsert_group_in_stitching_json(session_dir: Path, source_payload: dict, group_payload: dict) -> Path:
    """Insert or replace one group in the aggregate ``10_stitching.json``.

    :param Path session_dir: Session directory
    :param dict source_payload: Upstream JSON payload — used for session metadata
    :param dict group_payload: Serialisable group payload
    :return: Path to the aggregate JSON
    """
    return _upsert_group(Path(session_dir) / STITCHING_FILENAME, STITCHING_VERSION, source_payload, group_payload)


def load_stitching_json(session_dir: Path) -> dict | None:
    """Load the aggregate ``10_stitching.json``, or ``None`` if absent."""
    return _read(Path(session_dir) / STITCHING_FILENAME, STITCHING_VERSION)


# ---------------------------------------------------------------------------
# Shared read/write
# ---------------------------------------------------------------------------


def _upsert_group(aggregate_path: Path, version: int, source_payload: dict, group_payload: dict) -> Path:
    if aggregate_path.exists():
        with open(aggregate_path, encoding="utf-8") as handle:
            payload = json.load(handle)
    else:
        payload = {
            "version": version,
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


def _read(path: Path, version: int) -> dict | None:
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    if data.get("version") != version:
        raise ValueError(f"Unsupported {path.name} version: {data.get('version')} (expected {version})")
    if "groups" not in data or not isinstance(data["groups"], list):
        raise ValueError(f"{path.name}: missing or invalid 'groups' field")
    return data
