"""Persistence for sensor dust detection results.

- ``08_dust_detection.json``      aggregate detector output, one entry per analysed image
- ``08_dust_detection_NNN.json``  reviewed versions exported from ``08_dust_detection_review.html``
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

from pipeline.artifacts import DUST_DETECTION
from pipeline.utils.logger import get_logger

logger = get_logger(__name__)

DUST_DETECTION_VERSION = 1
DUST_DETECTION_FILENAME = f"{DUST_DETECTION}.json"
REVIEW_FILE_PATTERN = re.compile(rf"^{DUST_DETECTION}_(\d+)\.json$")
SPOT_STATUS_PENDING = "pending"
SPOT_STATUS_CONFIRMED = "confirmed"


# ---------------------------------------------------------------------------
# Payload builders
# ---------------------------------------------------------------------------


def build_spot_entry(
    spot_id: str,
    x: float,
    y: float,
    width: float,
    height: float,
    confidence: float,
    imgsz: list[int],
    crop: Path | str,
) -> dict:
    """Describe one detected spot (coordinates in full-resolution image pixels).

    :param str spot_id: Unique spot id within the session
    :param float x: Spot centre x
    :param float y: Spot centre y
    :param float width: Box width
    :param float height: Box height
    :param float confidence: Model confidence
    :param list[int] imgsz: Inference sizes that found the spot
    :param crop: Review crop, relative to session_dir
    """
    return {
        "id": spot_id,
        "x": round(x, 1),
        "y": round(y, 1),
        "width": round(width, 1),
        "height": round(height, 1),
        "confidence": round(confidence, 3),
        "imgsz": list(imgsz),
        "crop": _posix(crop),
        "status": SPOT_STATUS_PENDING,
    }


def build_image_entry(
    filename: str,
    bracket_index: int,
    camera_model: str,
    size: tuple[int, int],
    imgsz: list[int],
    overlay: Path | str,
    spots: list[dict],
    high_contrast: Path | str,
) -> dict:
    """Describe one analysed image.

    :param str filename: Image file name in the session input directory
    :param int bracket_index: Zero-based bracket index within the group
    :param str camera_model: EXIF camera model ("" if unknown)
    :param tuple size: ``(width, height)`` after EXIF orientation
    :param list[int] imgsz: Inference sizes used
    :param overlay: Overlay image, relative to session_dir
    :param list[dict] spots: Spot entries from :func:`build_spot_entry`
    :param high_contrast: High-contrast overlay image, relative to session_dir
    """
    return {
        "filename": filename,
        "bracket_index": bracket_index,
        "camera_model": camera_model,
        "width": size[0],
        "height": size[1],
        "imgsz": list(imgsz),
        "overlay": _posix(overlay),
        "high_contrast": _posix(high_contrast),
        "spots": spots,
    }


def _posix(path: Path | str) -> str:
    return str(path).replace("\\", "/")


# ---------------------------------------------------------------------------
# Aggregate JSON read/write
# ---------------------------------------------------------------------------


def load_dust_detection_json(session_dir: Path) -> dict | None:
    """Load the aggregate ``08_dust_detection.json``, or ``None`` if absent."""
    path = Path(session_dir) / DUST_DETECTION_FILENAME
    if not path.exists():
        return None
    return _read(path)


def load_reviewed_dust_detection(session_dir: Path) -> tuple[dict | None, str | None]:
    """Load the detection results with the decisions of the latest reviewed file applied.

    Groups present in the latest ``08_dust_detection_NNN.json`` replace their aggregate entry
    (they carry the dust / not dust statuses and the manually added spots); groups detected
    after that export keep their pending spots.

    :param Path session_dir: Session directory
    :return: ``(detection, reviewed_filename)``; detection is ``None`` if detection has not run,
        reviewed_filename is ``None`` if nothing was reviewed yet
    """
    detection = load_dust_detection_json(session_dir)
    if detection is None:
        return None, None

    files = _review_files(session_dir)
    if not files:
        return detection, None

    reviewed_path = files[max(files)]
    reviewed_groups = {group["id"]: group for group in _read(reviewed_path)["groups"]}
    detection["groups"] = [reviewed_groups.get(group["id"], group) for group in detection["groups"]]
    return detection, reviewed_path.name


def upsert_group_in_dust_detection_json(
    session_dir: Path,
    source_payload: dict,
    group_payload: dict,
) -> Path:
    """Insert or replace one group in the aggregate ``08_dust_detection.json``.

    :param Path session_dir: Session directory
    :param dict source_payload: Upstream JSON payload — used for session metadata
    :param dict group_payload: Serialisable group payload
    :return: Path to the aggregate JSON
    """
    aggregate_path = Path(session_dir) / DUST_DETECTION_FILENAME

    if aggregate_path.exists():
        with open(aggregate_path, encoding="utf-8") as handle:
            payload = json.load(handle)
    else:
        payload = {
            "version": DUST_DETECTION_VERSION,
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


def next_review_version(session_dir: Path) -> int:
    """Return the version number for the next reviewed ``08_dust_detection_NNN.json`` (1-based)."""
    return max(_review_files(session_dir), default=0) + 1


def _review_files(session_dir: Path) -> dict[int, Path]:
    return {
        int(match.group(1)): path
        for path in Path(session_dir).iterdir()
        if (match := REVIEW_FILE_PATTERN.match(path.name))
    }


def _read(path: Path) -> dict:
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    _validate(data, path.name)
    return data


def _validate(data: dict, filename: str = DUST_DETECTION_FILENAME) -> None:
    if data.get("version") != DUST_DETECTION_VERSION:
        raise ValueError(
            f"Unsupported {filename} version: {data.get('version')} "
            f"(expected {DUST_DETECTION_VERSION})"
        )
    if "groups" not in data or not isinstance(data["groups"], list):
        raise ValueError(f"{filename}: missing or invalid 'groups' field")
