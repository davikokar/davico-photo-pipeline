"""Panorama stitching step adapter, split around a human review of the projection.

``prepare_group`` (step ``stitch_prepare``)
  Only when the projection is not fixed in the config (``steps.stitching.projection`` is null).
  Renders a low-resolution preview of every ``preview_projections`` entry from one alignment, writes them
  with the engine's automatic choice as default selection to ``10_stitching_settings.json`` and
  regenerates ``10_stitching_review.html``.

``run_group`` (step ``stitch``)
  Stitches the group with the projection from the config, else from the latest reviewed
  ``10_stitching_settings_NNN.json`` (the default selection if none), else the engine's automatic choice.
  Writes ``10_stitching/<group_id>/<group_id>_panorama.jpg``, copies the camera metadata of the first
  original shot onto it (exiftool) and upserts the group into ``10_stitching.json``.

Each image fed to the stitcher is, in order of preference: its dust-removed image
(``09_dust_removal.json``), its HDR mix output (``07_hdr_mixing.json``), the original shot (non-HDR
panoramas only).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from pipeline.artifacts import STITCHING
from pipeline.steps.grouping.groups_io import load_latest_groups_json
from pipeline.steps.hdr.exif_restore.restorer import copy_exif_tags
from pipeline.steps.hdr.hdr_results_mixer.hdr_mixes_io import load_hdr_mixes_json
from pipeline.steps.sensor_dust.dust_removal.dust_removal_io import load_dust_removal_json
from pipeline.steps.stitching.ice_stitcher import (
    IceSettings,
    build_preview_job,
    build_stitch_job,
    normalize_projection,
    run_ice,
)
from pipeline.steps.stitching.stitch_review_html import generate_review_html
from pipeline.steps.stitching.stitching_io import (
    build_input_entry,
    build_preview_entry,
    build_settings_group,
    load_stitch_settings,
    next_review_version,
    upsert_group_in_stitch_settings_json,
    upsert_group_in_stitching_json,
)
from pipeline.utils.logger import get_logger

logger = get_logger(__name__)

OUTPUT_SUBDIR = STITCHING
REVIEW_HTML_FILENAME = f"{STITCHING}_review.html"
HDR_GROUP_TYPES = ("hdr", "hdr+panorama")

SOURCE_DUST_REMOVAL = "dust_removal"
SOURCE_HDR_MIX = "hdr_mixing"
SOURCE_ORIGINAL = "original"

PROJECTION_FROM_CONFIG = "config"
PROJECTION_FROM_REVIEW = "review"
PROJECTION_DEFAULT = "default"
PROJECTION_AUTO = "auto"


@dataclass(frozen=True)
class StitchInput:
    """One image fed to the stitcher."""

    bracket_index: int
    path: Path
    source: str


# ---------------------------------------------------------------------------
# Phase 1 — previews of the projections and review page
# ---------------------------------------------------------------------------


def prepare_group(
    group_id: str,
    session_dir: Path,
    config: dict,
    log=None,
) -> Path | None:
    """Render the projection previews of a single group and refresh the review page.

    :param str group_id: ID of the group to process
    :param Path session_dir: Session workspace directory
    :param dict config: Full pipeline configuration
    :param log: Optional logger
    :return: Path to ``10_stitching_settings.json``, or ``None`` if the engine offered no projection choice
    :raises ValueError: If the configuration is invalid or the group cannot be stitched
    """
    log = log or logger
    # Absolute, because the exe resolves paths against its own working directory
    session_dir = Path(session_dir).resolve()
    settings = _ice_settings(config)

    groups_payload, group, inputs = _load_group_inputs(group_id, session_dir)
    work_dir = session_dir / OUTPUT_SUBDIR / group_id
    preview_dir = work_dir / "preview"
    job = build_preview_job([item.path for item in inputs], settings, preview_dir)
    result = run_ice(settings, job, work_dir, "prepare", log)

    renders = result.get("previews", [])
    if not renders:
        log.info("stitch_prepare: no projection choice for %s (motion model %s)", group_id, result.get("motion_model"))
        return None

    previews = [
        build_preview_entry(
            projection=normalize_projection(render["projection"]),
            relative_path=(preview_dir / Path(render["path"]).name).relative_to(session_dir),
            projected_size=render["projected_size"],
            crop_rect=render["auto_crop_rect"],
            scale=render["scale"],
        )
        for render in renders
    ]
    default = normalize_projection(result.get("default_projection"))
    names = [preview["projection"] for preview in previews]
    selected = default if default in names else names[0]

    settings_path = upsert_group_in_stitch_settings_json(
        session_dir,
        groups_payload,
        build_settings_group(group_id, group.get("type"), result["motion_model"], default, selected, previews),
    )
    stitch_settings, _ = load_stitch_settings(session_dir)
    html_path = generate_review_html(
        stitch_settings, session_dir / REVIEW_HTML_FILENAME, next_review_version(session_dir)
    )
    log.info("stitch_prepare: settings written to %s, review page %s", settings_path, html_path)
    return settings_path


# ---------------------------------------------------------------------------
# Phase 2 — final stitch
# ---------------------------------------------------------------------------


def run_group(
    group_id: str,
    session_dir: Path,
    config: dict,
    log=None,
) -> Path:
    """Stitch a single group with the configured or reviewed projection.

    :param str group_id: ID of the group to process
    :param Path session_dir: Session workspace directory
    :param dict config: Full pipeline configuration
    :param log: Optional logger
    :return: Path to ``10_stitching.json``
    :raises ValueError: If the configuration is invalid or the group cannot be stitched
    :raises RuntimeError: If the stitching engine fails
    """
    log = log or logger
    session_dir = Path(session_dir).resolve()
    settings = _ice_settings(config)

    stitch_settings, reviewed_file = load_stitch_settings(session_dir)
    projection, projection_source = _choose_projection(settings, _find_group(stitch_settings, group_id), reviewed_file)
    log.info("stitch: projection %s (%s)", projection or "automatic", projection_source)

    groups_payload, group, inputs = _load_group_inputs(group_id, session_dir)
    work_dir = session_dir / OUTPUT_SUBDIR / group_id
    output_path = work_dir / f"{group_id}_panorama.jpg"
    job = build_stitch_job([item.path for item in inputs], settings, output_path, projection)
    result = run_ice(settings, job, work_dir, "stitch", log)

    render = result["output"]
    exiftool_exe = config.get("steps", {}).get("grouping", {}).get("exitool_exe", "exiftool")
    _copy_metadata(_first_original(group, Path(groups_payload.get("input_dir", ""))), output_path, exiftool_exe, log)

    export_width, export_height = (round(side * render["scale"]) for side in render["export_rect"][2:])
    aggregate_path = upsert_group_in_stitching_json(
        session_dir,
        groups_payload,
        {
            "id": group_id,
            "type": group.get("type"),
            "settings_file": reviewed_file,
            "images": [
                build_input_entry(item.bracket_index, item.source, _session_relative(item.path, session_dir))
                for item in inputs
            ],
            "motion_model": result["motion_model"],
            "projection": normalize_projection(render["projection"]),
            "projection_source": projection_source,
            "crop_mode": render["crop_mode"],
            "scale": render["scale"],
            "output_filename": output_path.name,
            "relative_path": output_path.relative_to(session_dir).as_posix(),
            "width": export_width,
            "height": export_height,
            "aligned_count": result["aligned_count"],
            "warnings": result.get("warnings", []),
            "timings_sec": result.get("timings_sec", {}),
        },
    )
    log.info("stitch: %s written (%dx%d), results in %s", output_path.name, export_width, export_height, aggregate_path)
    return aggregate_path


# ---------------------------------------------------------------------------
# Image selection
# ---------------------------------------------------------------------------


def select_inputs(
    group: dict,
    mixes_group: dict | None,
    removal_group: dict | None,
    input_dir: Path,
    session_dir: Path,
) -> list[StitchInput]:
    """Pick the image of each bracket to stitch, in shooting order.

    :param dict group: Group entry from the groups JSON
    :param mixes_group: Group entry from ``07_hdr_mixing.json``, or ``None``
    :param removal_group: Group entry from ``09_dust_removal.json``, or ``None``
    :param Path input_dir: Session input directory holding the original images
    :param Path session_dir: Session directory
    :return: One input per bracket
    :raises ValueError: If an HDR bracket has no mix output, or the group has fewer than 2 brackets
    :raises FileNotFoundError: If a selected image does not exist
    """
    group_id = group["id"]
    cleaned = {
        image["bracket_index"]: session_dir / image["output"] for image in (removal_group or {}).get("images", [])
    }
    mixed = {
        bracket["index"]: session_dir / bracket["relative_path"] for bracket in (mixes_group or {}).get("brackets", [])
    }
    is_hdr = group.get("type") in HDR_GROUP_TYPES

    inputs = []
    for position, bracket in enumerate(group.get("brackets", [])):
        index = bracket.get("index", position)
        if index in cleaned:
            item = StitchInput(index, cleaned[index], SOURCE_DUST_REMOVAL)
        elif index in mixed:
            item = StitchInput(index, mixed[index], SOURCE_HDR_MIX)
        elif is_hdr:
            # An unmixed single exposure would silently ruin the HDR result
            raise ValueError(f"{group_id}: bracket {index} has no HDR mix output")
        else:
            item = StitchInput(index, input_dir / _reference_shot(bracket)["filename"], SOURCE_ORIGINAL)
        if not item.path.is_file():
            raise FileNotFoundError(f"{group_id}: image of bracket {index} not found: {item.path}")
        inputs.append(item)

    if len(inputs) < 2:
        raise ValueError(f"{group_id}: a panorama needs at least 2 images, found {len(inputs)}")
    return inputs


def _reference_shot(bracket: dict) -> dict:
    shots = bracket["shots"]
    # Hand-edited groups JSON may lack the flag — fall back to the middle shot
    return next((shot for shot in shots if shot.get("reference_shot")), shots[len(shots) // 2])


def _first_original(group: dict, input_dir: Path) -> Path:
    return input_dir / _reference_shot(group["brackets"][0])["filename"]


def _load_group_inputs(group_id: str, session_dir: Path) -> tuple[dict, dict, list[StitchInput]]:
    """Load the groups JSON and select the images of one group."""
    groups_payload = load_latest_groups_json(session_dir)
    group = _find_group(groups_payload, group_id)
    if group is None:
        raise ValueError(f"{group_id} not found in the groups JSON")
    inputs = select_inputs(
        group,
        _find_group(load_hdr_mixes_json(session_dir), group_id),
        _find_group(load_dust_removal_json(session_dir), group_id),
        Path(groups_payload.get("input_dir", "")),
        session_dir,
    )
    return groups_payload, group, inputs


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _choose_projection(
    settings: IceSettings, settings_group: dict | None, reviewed_file: str | None
) -> tuple[str | None, str]:
    """Projection to stitch with and where it came from: config, review, previews' default, or automatic."""
    if settings.projection:
        return settings.projection, PROJECTION_FROM_CONFIG
    if settings_group is not None:
        return settings_group["projection"], PROJECTION_FROM_REVIEW if reviewed_file else PROJECTION_DEFAULT
    return None, PROJECTION_AUTO


def _copy_metadata(original: Path, target: Path, exiftool_exe: str, log) -> None:
    """Copy the camera metadata of the first original shot onto the panorama."""
    if not original.exists():
        log.warning("stitch: original %s not found — no camera metadata on %s", original.name, target.name)
        return
    # The embedded thumbnail would show a single shot, not the panorama
    if copy_exif_tags(original, target, exiftool_exe, log, exclude=("ThumbnailImage",)):
        log.info("stitch: metadata of %s copied to %s", original.name, target.name)


def _session_relative(path: Path, session_dir: Path) -> Path:
    """Session-relative path for session files, absolute for originals outside it."""
    try:
        return path.relative_to(session_dir)
    except ValueError:
        return path


def _ice_settings(config: dict) -> IceSettings:
    return IceSettings.from_config(config.get("steps", {}).get("stitching", {}), _config_dir(config))


def _config_dir(config: dict) -> Path:
    config_dir = config.get("__config_dir__")
    return Path(config_dir).resolve() if config_dir else Path.cwd()


def _find_group(json_data: dict | None, group_id: str) -> dict | None:
    if json_data is None:
        return None
    for group in json_data.get("groups", []):
        if group["id"] == group_id:
            return group
    return None
