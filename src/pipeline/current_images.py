"""Latest image of each bracket of a group, whatever steps it went through.

A bracket's latest image is, in order of preference: its dust-removed image (``09_dust_removal.json``),
its HDR mix output (``07_hdr_mixing.json``), the original reference shot (non-HDR groups only).
HDR brackets without a mix have no usable image yet: an unmixed single exposure is not a result.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

SOURCE_DUST_REMOVAL = "dust_removal"
SOURCE_HDR_MIX = "hdr_mixing"
SOURCE_ORIGINAL = "original"
HDR_GROUP_TYPES = ("hdr", "hdr+panorama")


@dataclass(frozen=True)
class CurrentImage:
    """Latest image of one bracket; ``path`` and ``source`` are ``None`` for an HDR bracket not mixed yet."""

    bracket_index: int
    path: Path | None
    source: str | None


def resolve_current_images(
    group: dict,
    mixes_group: dict | None,
    removal_group: dict | None,
    input_dir: Path,
    session_dir: Path,
) -> list[CurrentImage]:
    """Pick the latest image of each bracket, in shooting order.

    :param dict group: Group entry with ``brackets`` (groups JSON or session state)
    :param mixes_group: Group entry from ``07_hdr_mixing.json``, or ``None``
    :param removal_group: Group entry from ``09_dust_removal.json``, or ``None``
    :param Path input_dir: Session input directory holding the original images
    :param Path session_dir: Session directory
    :return: One entry per bracket
    """
    cleaned = {
        image["bracket_index"]: session_dir / image["output"] for image in (removal_group or {}).get("images", [])
    }
    mixed = {
        bracket["index"]: session_dir / bracket["relative_path"] for bracket in (mixes_group or {}).get("brackets", [])
    }
    is_hdr = group.get("type") in HDR_GROUP_TYPES

    images = []
    for position, bracket in enumerate(group.get("brackets", [])):
        index = bracket.get("index", position)
        if index in cleaned:
            images.append(CurrentImage(index, cleaned[index], SOURCE_DUST_REMOVAL))
        elif index in mixed:
            images.append(CurrentImage(index, mixed[index], SOURCE_HDR_MIX))
        elif is_hdr:
            images.append(CurrentImage(index, None, None))
        else:
            images.append(CurrentImage(index, input_dir / reference_shot(bracket)["filename"], SOURCE_ORIGINAL))
    return images


def reference_shot(bracket: dict) -> dict:
    """Return the reference shot of a bracket.

    :param dict bracket: Bracket entry with ``shots``
    :return: The shot flagged ``reference_shot``, else the middle one
    """
    shots = bracket["shots"]
    # Hand-edited groups JSON may lack the flag
    return next((shot for shot in shots if shot.get("reference_shot")), shots[len(shots) // 2])
