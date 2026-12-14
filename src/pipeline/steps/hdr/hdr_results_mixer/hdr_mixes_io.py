"""Versioned persistence for HDR results mixer outputs.

Reads/writes the aggregate ``07_hdr_mixing.json`` file in the session directory.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from pipeline.artifacts import HDR_MIXING

HDR_MIXES_VERSION = 1
HDR_MIXES_FILENAME = f"{HDR_MIXING}.json"


def _relative(path: Path | str) -> str:
    return str(path).replace("\\", "/")


def build_layer_entry(style: str, source: str, relative_path: Path | str, ground: float, sky: float) -> dict:
    """Describe one layer of the mix.

    :param str style: Merge style of the layer
    :param str source: Where the image came from (``deghosted`` or an hdr_merge source set)
    :param relative_path: Input image path relative to session_dir
    :param float ground: Ground opacity in %
    :param float sky: Sky opacity in %
    """
    return {
        "style": style,
        "source": source,
        "relative_path": _relative(relative_path),
        "ground": ground,
        "sky": sky,
    }


def build_sky_mask_entry(method: str, relative_path: Path | str, sky_fraction: float) -> dict:
    """Describe the sky mask used for a bracket.

    :param str method: Detection method (``hybrid``, ``luminance``)
    :param relative_path: Mask path relative to session_dir
    :param float sky_fraction: Mean mask value (fraction of the image that is sky)
    """
    return {
        "method": method,
        "relative_path": _relative(relative_path),
        "sky_fraction": round(sky_fraction, 4),
    }


def build_bracket_payload(
    bracket_index: int,
    reference: dict,
    layers: list[dict],
    sky_mask: dict | None,
    output_filename: str,
    relative_path: Path | str,
) -> dict:
    """Build the JSON payload for one bracket's mixed output.

    :param int bracket_index: Zero-based bracket index within the group
    :param dict reference: Reference shot info (``filename``, ``relative_path``)
    :param list[dict] layers: Layers used, bottom to top
    :param sky_mask: Sky mask entry, or ``None`` if no mask was needed
    :param str output_filename: Name of the mixed file
    :param relative_path: Output path relative to session_dir
    """
    return {
        "index": bracket_index,
        "reference": reference,
        "layers": layers,
        "sky_mask": sky_mask,
        "output_filename": output_filename,
        "relative_path": _relative(relative_path),
    }


def load_hdr_mixes_json(session_dir: Path) -> dict | None:
    """Load the aggregate ``07_hdr_mixing.json``, or ``None`` if absent."""
    path = Path(session_dir) / HDR_MIXES_FILENAME
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    _validate(data)
    return data


def upsert_group_in_hdr_mixes_json(session_dir: Path, source_payload: dict, group_payload: dict) -> Path:
    """Insert or replace one group in the aggregate ``07_hdr_mixing.json``.

    :param Path session_dir: Session directory
    :param dict source_payload: Upstream JSON payload — used for session metadata
    :param dict group_payload: Serialisable group payload
    :return: Path to the aggregate JSON
    """
    aggregate_path = Path(session_dir) / HDR_MIXES_FILENAME

    if aggregate_path.exists():
        with open(aggregate_path, encoding="utf-8") as handle:
            payload = json.load(handle)
    else:
        payload = {
            "version": HDR_MIXES_VERSION,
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


def _validate(data: dict) -> None:
    if data.get("version") != HDR_MIXES_VERSION:
        raise ValueError(
            f"Unsupported {HDR_MIXES_FILENAME} version: {data.get('version')} (expected {HDR_MIXES_VERSION})"
        )
    if "groups" not in data or not isinstance(data["groups"], list):
        raise ValueError(f"{HDR_MIXES_FILENAME}: missing or invalid 'groups' field")
