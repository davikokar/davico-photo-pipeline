"""Dust removal step adapter.

Bridges the dust detector/remover workers to the orchestrator:
  1. Collects the final HDR outputs of the group — ghost-applied images from
     ``ghost_applications.json`` when available, otherwise the merges from
     ``hdr_merges.json``
  2. Detects dust spots in each image (and removes them when ``remove`` is enabled)
  3. Writes results to ``dust_spots.json``
"""

from __future__ import annotations

from pathlib import Path

from pipeline.steps.dust_removal.detector import detect_dust_spots
from pipeline.steps.dust_removal.dust_spots_io import (
    build_bracket_payload,
    build_image_entry,
    upsert_group_in_dust_spots_json,
)
from pipeline.steps.dust_removal.remover import remove_dust_spots
from pipeline.steps.hdr.ghost_application.ghost_applications_io import (
    load_ghost_applications_json,
)
from pipeline.steps.hdr.merger.hdr_merges_io import load_hdr_merges_json
from pipeline.utils.logger import get_logger

logger = get_logger(__name__)

DUST_REMOVAL_OUTPUT_SUBDIR = "dust_removed"

# Non-deghosted merges used when a bracket has no ghost application
_FALLBACK_SOURCE_SETS = ("aligned_originals", "originals")


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def run_group(
    group_id: str,
    session_dir: Path,
    config: dict,
    log=None,
) -> Path | None:
    """Run dust detection (and optional removal) for a single group.

    :param str group_id: ID of the group to process
    :param Path session_dir: Session workspace directory
    :param dict config: Full pipeline configuration
    :param log: Optional logger
    :return: Path to ``dust_spots.json``, or ``None`` if there was nothing to process
    """
    log = log or logger
    session_dir = Path(session_dir)
    params = config.get("steps", {}).get("dust_removal", {})

    hdr_merges = load_hdr_merges_json(session_dir)
    if hdr_merges is None:
        log.info("dust_removal: no hdr_merges.json — skipping %s", group_id)
        return None

    merges_group = _find_group(hdr_merges, group_id)
    if merges_group is None:
        log.info("dust_removal: group %s not in hdr_merges — skipping", group_id)
        return None

    applications_group = _find_group(load_ghost_applications_json(session_dir), group_id)
    output_dir = session_dir / DUST_REMOVAL_OUTPUT_SUBDIR / group_id
    bracket_payloads = []

    for merge_bracket in merges_group.get("brackets", []):
        bracket_index = merge_bracket.get("index", 0)
        inputs = _collect_bracket_inputs(merge_bracket, applications_group)
        if not inputs:
            log.info("dust_removal: no input images for bracket %d — skipping", bracket_index)
            continue

        image_entries = _process_bracket(inputs, session_dir, output_dir, params, log)
        if image_entries:
            bracket_payloads.append(
                build_bracket_payload(
                    bracket_index=bracket_index,
                    reference=merge_bracket.get("reference", {}),
                    images=image_entries,
                )
            )

    if not bracket_payloads:
        log.info("dust_removal: no images processed for %s", group_id)
        return None

    group_payload = {
        "id": group_id,
        "type": merges_group.get("type"),
        "brackets": bracket_payloads,
    }
    aggregate_path = upsert_group_in_dust_spots_json(
        session_dir=session_dir,
        source_payload=hdr_merges,
        group_payload=group_payload,
    )

    log.info("dust_removal: results written to %s", aggregate_path)
    return aggregate_path


# ---------------------------------------------------------------------------
# Per-bracket processing
# ---------------------------------------------------------------------------


def _collect_bracket_inputs(merge_bracket: dict, applications_group: dict | None) -> list[dict]:
    """Return ``{"style", "relative_path"}`` items to analyse for one bracket.

    Ghost-applied outputs are preferred; otherwise the non-deghosted merges are used.
    """
    if applications_group is not None:
        app_bracket = _find_bracket(applications_group, merge_bracket.get("index", 0))
        if app_bracket and app_bracket.get("applications"):
            return [
                {"style": app["style"], "relative_path": app["relative_path"]}
                for app in app_bracket["applications"]
            ]

    return [
        {"style": merge["style"], "relative_path": merge["relative_path"]}
        for merge in merge_bracket.get("merges", [])
        if merge.get("source_set") in _FALLBACK_SOURCE_SETS
    ]


def _process_bracket(
    inputs: list[dict],
    session_dir: Path,
    output_dir: Path,
    params: dict,
    log,
) -> list[dict]:
    """Detect (and optionally remove) dust spots in each input image."""
    remove = params.get("remove", False)
    image_entries: list[dict] = []

    for item in inputs:
        image_path = session_dir / item["relative_path"]
        if not image_path.exists():
            log.warning("dust_removal: input file missing: %s", image_path)
            continue

        spots = detect_dust_spots(image_path, params)
        log.info("dust_removal: %d spot(s) detected in %s", len(spots), image_path.name)

        relative_output = None
        if remove and spots:
            output_path = output_dir / f"{image_path.stem}_dustfree{image_path.suffix}"
            remove_dust_spots(image_path, spots, output_path, params)
            relative_output = output_path.relative_to(session_dir)

        image_entries.append(
            build_image_entry(
                style=item["style"],
                source_file=item["relative_path"],
                spots=spots,
                relative_path=relative_output,
            )
        )

    return image_entries


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _find_group(json_data: dict | None, group_id: str) -> dict | None:
    if json_data is None:
        return None
    for group in json_data.get("groups", []):
        if group["id"] == group_id:
            return group
    return None


def _find_bracket(group: dict, bracket_index: int) -> dict | None:
    for bracket in group.get("brackets", []):
        if bracket.get("index") == bracket_index:
            return bracket
    return None
