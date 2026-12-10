"""Versioned persistence for dust detection/removal results.

Reads/writes the aggregate ``dust_spots.json`` file in the session directory.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from pipeline.utils.logger import get_logger

logger = get_logger(__name__)

DUST_SPOTS_VERSION = 1
DUST_SPOTS_FILENAME = "dust_spots.json"


# ---------------------------------------------------------------------------
# Per-image / per-bracket payload builders
# ---------------------------------------------------------------------------


def build_image_entry(
    style: str,
    source_file: Path | str,
    spots: list[dict],
    relative_path: Path | str | None,
) -> dict:
    """Describe one analysed image in the JSON payload.

    :param str style: Merge style of the analysed image
    :param source_file: Analysed image, relative to session_dir
    :param list[dict] spots: Detected dust spots
    :param relative_path: Cleaned output relative to session_dir, or ``None``
        when no removal was performed
    """
    return {
        "style": style,
        "source_file": str(source_file).replace("\\", "/"),
        "spots": list(spots),
        "relative_path": (
            str(relative_path).replace("\\", "/") if relative_path is not None else None
        ),
    }


def build_bracket_payload(
    bracket_index: int,
    reference: dict,
    images: list[dict],
) -> dict:
    """Build the JSON payload for one bracket's dust results.

    :param int bracket_index: Zero-based bracket index within the group
    :param dict reference: Reference shot info (``filename``, ``relative_path``)
    :param list[dict] images: One entry per analysed image
    """
    return {
        "index": bracket_index,
        "reference": reference,
        "images": images,
    }


# ---------------------------------------------------------------------------
# Aggregate JSON read/write
# ---------------------------------------------------------------------------


def load_dust_spots_json(session_dir: Path) -> dict | None:
    """Load the aggregate ``dust_spots.json``, or ``None`` if absent."""
    path = Path(session_dir) / DUST_SPOTS_FILENAME
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    _validate(data)
    return data


def upsert_group_in_dust_spots_json(
    session_dir: Path,
    source_payload: dict,
    group_payload: dict,
) -> Path:
    """Insert or replace one group in the aggregate ``dust_spots.json``.

    :param Path session_dir: Session directory
    :param dict source_payload: Upstream JSON payload — used for session metadata
    :param dict group_payload: Serialisable group payload
    :return: Path to the aggregate JSON
    """
    aggregate_path = Path(session_dir) / DUST_SPOTS_FILENAME

    if aggregate_path.exists():
        with open(aggregate_path, encoding="utf-8") as handle:
            payload = json.load(handle)
    else:
        payload = {
            "version": DUST_SPOTS_VERSION,
            "session_id": source_payload.get("session_id"),
            "input_dir": source_payload.get("input_dir"),
            "generated_at": datetime.now().isoformat(),
            "groups": [],
        }

    payload["generated_at"] = datetime.now().isoformat()

    groups_by_id = {group["id"]: group for group in payload.get("groups", [])}
    groups_by_id[group_payload["id"]] = group_payload
    payload["groups"] = sorted(groups_by_id.values(), key=lambda item: item["id"])

    with open(aggregate_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)

    return aggregate_path


def _validate(data: dict) -> None:
    if data.get("version") != DUST_SPOTS_VERSION:
        raise ValueError(
            f"Unsupported dust_spots.json version: {data.get('version')} "
            f"(expected {DUST_SPOTS_VERSION})"
        )
    if "groups" not in data or not isinstance(data["groups"], list):
        raise ValueError("dust_spots.json: missing or invalid 'groups' field")
