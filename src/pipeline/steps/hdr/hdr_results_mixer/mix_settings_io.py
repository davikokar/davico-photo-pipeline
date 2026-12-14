"""Persistence for HDR mix settings (per-bracket opacity stacks).

- ``07_hdr_mixing_settings.json``      written by the prepare phase: per bracket, the available
                                       style layers with default opacities, the sky mask and
                                       the preview images used by the review page
- ``07_hdr_mixing_settings_NNN.json``  reviewed versions exported from ``07_hdr_mixing_review.html``

Only the opacities are taken from reviewed files; paths and masks always come from the
aggregate, so re-preparing a group never resurrects stale files. Opacities are stored
as percentages (0-100).
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

from pipeline.artifacts import HDR_MIXING
from pipeline.utils.logger import get_logger

logger = get_logger(__name__)

HDR_MIX_SETTINGS_VERSION = 1
HDR_MIX_SETTINGS_BASENAME = f"{HDR_MIXING}_settings"
HDR_MIX_SETTINGS_FILENAME = f"{HDR_MIX_SETTINGS_BASENAME}.json"
REVIEW_FILE_PATTERN = re.compile(rf"^{HDR_MIX_SETTINGS_BASENAME}_(\d+)\.json$")


def _posix(path: Path | str) -> str:
    return str(path).replace("\\", "/")


# ---------------------------------------------------------------------------
# Payload builders
# ---------------------------------------------------------------------------


def build_settings_layer(
    style: str,
    source: str,
    relative_path: Path | str,
    preview: Path | str,
    ground: float,
    sky: float,
) -> dict:
    """Describe one style layer of a bracket.

    :param str style: Merge style
    :param str source: ``deghosted`` or the hdr_merge source set the image came from
    :param relative_path: Full-resolution image, relative to session_dir
    :param preview: Downscaled preview, relative to session_dir
    :param float ground: Ground opacity in %
    :param float sky: Sky opacity in %
    """
    return {
        "style": style,
        "source": source,
        "relative_path": _posix(relative_path),
        "preview": _posix(preview),
        "ground": ground,
        "sky": sky,
    }


def build_settings_sky_mask(
    method: str,
    relative_path: Path | str,
    preview: Path | str,
    sky_fraction: float,
) -> dict:
    """Describe the sky mask of a bracket.

    :param str method: Detection method (``hybrid``, ``luminance``)
    :param relative_path: Full-resolution grayscale mask, relative to session_dir
    :param preview: Downscaled mask with the sky in the alpha channel, relative to session_dir
    :param float sky_fraction: Fraction of the image that is sky
    """
    return {
        "method": method,
        "relative_path": _posix(relative_path),
        "preview": _posix(preview),
        "sky_fraction": round(sky_fraction, 4),
    }


def build_settings_bracket(
    bracket_index: int,
    reference: dict,
    layers: list[dict],
    sky_mask: dict | None,
) -> dict:
    """Build the settings payload of one bracket (layers bottom to top)."""
    return {
        "index": bracket_index,
        "reference": reference,
        "sky_mask": sky_mask,
        "layers": layers,
    }


# ---------------------------------------------------------------------------
# Read/write
# ---------------------------------------------------------------------------


def upsert_group_in_mix_settings_json(session_dir: Path, source_payload: dict, group_payload: dict) -> Path:
    """Insert or replace one group in the aggregate ``07_hdr_mixing_settings.json``.

    :param Path session_dir: Session directory
    :param dict source_payload: Upstream JSON payload — used for session metadata
    :param dict group_payload: Serialisable group payload
    :return: Path to the aggregate JSON
    """
    aggregate_path = Path(session_dir) / HDR_MIX_SETTINGS_FILENAME

    if aggregate_path.exists():
        with open(aggregate_path, encoding="utf-8") as handle:
            payload = json.load(handle)
    else:
        payload = {
            "version": HDR_MIX_SETTINGS_VERSION,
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


def load_mix_settings(session_dir: Path) -> tuple[dict | None, str | None]:
    """Load the aggregate settings with the opacities of the latest reviewed file applied.

    :param Path session_dir: Session directory
    :return: ``(settings, reviewed_filename)``; settings is ``None`` if the prepare phase
        has not run, reviewed_filename is ``None`` if nothing was reviewed yet
    """
    session_dir = Path(session_dir)
    settings = _read(session_dir / HDR_MIX_SETTINGS_FILENAME)
    if settings is None:
        return None, None

    reviewed_path = _latest_review_file(session_dir)
    if reviewed_path is None:
        return settings, None

    _apply_reviewed_opacities(settings, _read(reviewed_path))
    return settings, reviewed_path.name


def next_review_version(session_dir: Path) -> int:
    """Return the version number for the next reviewed ``07_hdr_mixing_settings_NNN.json`` (1-based)."""
    return max(_review_files(session_dir), default=0) + 1


def _apply_reviewed_opacities(settings: dict, reviewed: dict) -> None:
    reviewed_layers = {
        (group["id"], bracket["index"], layer["style"]): layer
        for group in reviewed.get("groups", [])
        for bracket in group.get("brackets", [])
        for layer in bracket.get("layers", [])
    }
    for group in settings["groups"]:
        for bracket in group["brackets"]:
            for layer in bracket["layers"]:
                match = reviewed_layers.get((group["id"], bracket["index"], layer["style"]))
                if match is not None:
                    layer["ground"] = match["ground"]
                    layer["sky"] = match["sky"]


def _review_files(session_dir: Path) -> dict[int, Path]:
    return {
        int(match.group(1)): path
        for path in Path(session_dir).iterdir()
        if (match := REVIEW_FILE_PATTERN.match(path.name))
    }


def _latest_review_file(session_dir: Path) -> Path | None:
    files = _review_files(session_dir)
    return files[max(files)] if files else None


def _read(path: Path) -> dict | None:
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    if data.get("version") != HDR_MIX_SETTINGS_VERSION:
        raise ValueError(
            f"Unsupported {path.name} version: {data.get('version')} (expected {HDR_MIX_SETTINGS_VERSION})"
        )
    if "groups" not in data or not isinstance(data["groups"], list):
        raise ValueError(f"{path.name}: missing or invalid 'groups' field")
    return data
