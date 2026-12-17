"""HDR results mixer step adapter.

Final HDR sub-step, split around a human review:

``prepare_group`` (step ``hdr_mix_prepare``)
  1. Loads ``05_hdr_merging.json`` (and ``06_hdr_ghost_removal.json`` if present)
  2. Picks, per style, the best available result according to ``source_priority``
  3. Detects the sky on the base layer and writes the full-resolution mask
  4. Writes downscaled previews and the default opacities to ``07_hdr_mixing_settings.json``
  5. Regenerates ``07_hdr_mixing_review.html``

``run_group`` (step ``hdr_results_mixer``)
  Blends the full-resolution layers with the opacities of the latest reviewed
  ``07_hdr_mixing_settings_NNN.json`` (defaults if none), writes the result without chroma
  subsampling, copies the camera metadata of the bracket's original reference shot onto it
  (exiftool) and writes ``07_hdr_mixing.json``.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from pipeline.artifacts import HDR_MIXING
from pipeline.steps.grouping.groups_io import load_latest_groups_json
from pipeline.steps.hdr.exif_restore.restorer import copy_exif_tags
from pipeline.steps.hdr.ghost_application.ghost_applications_io import load_ghost_applications_json
from pipeline.steps.hdr.hdr_results_mixer.hdr_mixes_io import (
    build_bracket_payload,
    build_layer_entry,
    build_sky_mask_entry,
    upsert_group_in_hdr_mixes_json,
)
from pipeline.steps.hdr.hdr_results_mixer.mix_review_html import generate_review_html
from pipeline.steps.hdr.hdr_results_mixer.mix_settings_io import (
    HDR_MIX_SETTINGS_FILENAME,
    build_settings_bracket,
    build_settings_layer,
    build_settings_sky_mask,
    load_mix_settings,
    next_review_version,
    upsert_group_in_mix_settings_json,
)
from pipeline.steps.hdr.hdr_results_mixer.mixer import (
    MixLayer,
    blend_layer,
    load_image,
    parse_stack,
    save_image,
)
from pipeline.steps.hdr.hdr_results_mixer.sky_mask import (
    DEFAULT_SEGMENTATION_MODEL,
    SkyMaskSettings,
    compute_sky_mask,
)
from pipeline.steps.hdr.merger.hdr_merges_io import load_hdr_merges_json
from pipeline.utils.logger import get_logger

logger = get_logger(__name__)

HDR_MIX_OUTPUT_SUBDIR = HDR_MIXING
REVIEW_HTML_FILENAME = f"{HDR_MIXING}_review.html"
# "deghosted" refers to ghost_application outputs; the rest are hdr_merge source sets
DEFAULT_SOURCE_PRIORITY = ["deghosted", "aligned_originals", "noghost", "originals"]
DEFAULT_PREVIEW_WIDTH = 1600


# ---------------------------------------------------------------------------
# Phase 1 — prepare (sky detection, previews, default settings, review page)
# ---------------------------------------------------------------------------


def prepare_group(
    group_id: str,
    session_dir: Path,
    config: dict,
    log=None,
) -> Path | None:
    """Detect the sky and write the review material for a single group.

    :param str group_id: ID of the group to process
    :param Path session_dir: Session workspace directory
    :param dict config: Full pipeline configuration
    :param log: Optional logger
    :return: Path to ``07_hdr_mixing_settings.json``, or ``None`` if nothing to mix
    """
    log = log or logger
    session_dir = Path(session_dir)

    mixer_cfg = _mixer_config(config)
    stack = parse_stack(mixer_cfg.get("stack"))
    sky_settings = _build_sky_settings(mixer_cfg.get("sky_detection", {}), _config_dir(config))
    source_priority = mixer_cfg.get("source_priority", DEFAULT_SOURCE_PRIORITY)
    preview_width = int(mixer_cfg.get("preview_width", DEFAULT_PREVIEW_WIDTH))

    hdr_merges = load_hdr_merges_json(session_dir)
    merges_group = _find_group(hdr_merges, group_id)
    if merges_group is None:
        log.info("hdr_mix_prepare: group %s not in hdr_merges — skipping", group_id)
        return None

    ghost_group = _find_group(load_ghost_applications_json(session_dir), group_id)
    output_dir = session_dir / HDR_MIX_OUTPUT_SUBDIR / group_id

    bracket_payloads = []
    for merge_bracket in merges_group.get("brackets", []):
        bracket_index = merge_bracket.get("index", 0)
        candidates = _candidates_by_style(
            merge_bracket, _find_bracket(ghost_group, bracket_index), source_priority
        )
        payload = _prepare_bracket(
            bracket_index=bracket_index,
            reference=merge_bracket.get("reference", {}),
            candidates=candidates,
            stack=stack,
            sky_settings=sky_settings,
            preview_width=preview_width,
            session_dir=session_dir,
            output_dir=output_dir,
            log=log,
        )
        if payload is not None:
            bracket_payloads.append(payload)

    if not bracket_payloads:
        log.info("hdr_mix_prepare: nothing to mix for %s", group_id)
        return None

    settings_path = upsert_group_in_mix_settings_json(
        session_dir=session_dir,
        source_payload=hdr_merges,
        group_payload={"id": group_id, "type": merges_group.get("type"), "brackets": bracket_payloads},
    )
    settings, _ = load_mix_settings(session_dir)
    html_path = generate_review_html(
        settings, session_dir / REVIEW_HTML_FILENAME, next_review_version(session_dir)
    )
    log.info("hdr_mix_prepare: settings written to %s, review page %s", settings_path, html_path)
    return settings_path


def _prepare_bracket(
    bracket_index: int,
    reference: dict,
    candidates: dict[str, tuple[str, str]],
    stack: list[MixLayer],
    sky_settings: SkyMaskSettings,
    preview_width: int,
    session_dir: Path,
    output_dir: Path,
    log,
) -> dict | None:
    """Write mask and previews of one bracket and return its settings payload."""
    if stack[0].style not in candidates:
        log.warning(
            "hdr_mix_prepare: base style '%s' not available for bracket %d — skipping",
            stack[0].style, bracket_index,
        )
        return None

    # Configured stack first, then any other merged style (off by default) so it can be enabled
    stack_styles = {layer.style for layer in stack}
    layers = [layer for layer in stack if layer.style in candidates]
    layers += [MixLayer(style, 0.0, 0.0) for style in sorted(candidates) if style not in stack_styles]

    ref_stem = Path(reference.get("filename", f"bracket_{bracket_index}")).stem
    preview_dir = output_dir / "preview"
    preview_dir.mkdir(parents=True, exist_ok=True)

    layer_entries = []
    sky_mask_entry = None
    for position, layer in enumerate(layers):
        source, rel = candidates[layer.style]
        image, _ = load_image(session_dir / rel)

        if position == 0 and sky_settings.method != "none":
            log.info("hdr_mix_prepare: detecting sky (%s) on '%s' layer", sky_settings.method, layer.style)
            sky_mask = compute_sky_mask(image, sky_settings)
            if sky_mask.any():
                sky_mask_entry = _write_sky_mask(
                    sky_mask, sky_settings.method, ref_stem, preview_width, session_dir, output_dir
                )
            del sky_mask

        preview_path = preview_dir / f"{ref_stem}_{layer.style}.jpg"
        cv2.imwrite(str(preview_path), _to_preview(image, preview_width), [cv2.IMWRITE_JPEG_QUALITY, 90])
        del image

        layer_entries.append(
            build_settings_layer(
                style=layer.style,
                source=source,
                relative_path=rel,
                preview=preview_path.relative_to(session_dir),
                ground=round(layer.ground * 100, 1),
                sky=round(layer.sky * 100, 1),
            )
        )

    return build_settings_bracket(bracket_index, reference, layer_entries, sky_mask_entry)


def _write_sky_mask(
    sky_mask: np.ndarray,
    method: str,
    ref_stem: str,
    preview_width: int,
    session_dir: Path,
    output_dir: Path,
) -> dict:
    """Write the full-resolution mask and an RGBA preview (sky in the alpha channel)."""
    mask_path = output_dir / f"{ref_stem}_sky_mask.png"
    cv2.imwrite(str(mask_path), np.round(sky_mask * 255.0).astype(np.uint8))

    alpha = _to_preview(sky_mask, preview_width)
    preview = np.dstack([np.full_like(alpha, 255)] * 3 + [alpha])
    preview_path = output_dir / "preview" / f"{ref_stem}_sky_mask.png"
    cv2.imwrite(str(preview_path), preview)

    return build_settings_sky_mask(
        method=method,
        relative_path=mask_path.relative_to(session_dir),
        preview=preview_path.relative_to(session_dir),
        sky_fraction=float(sky_mask.mean()),
    )


def _to_preview(image: np.ndarray, width: int) -> np.ndarray:
    """Downscale a float32 [0, 1] image to ``width`` and convert it to uint8."""
    height, full_width = image.shape[:2]
    if full_width > width:
        image = cv2.resize(image, (width, max(1, round(height * width / full_width))), interpolation=cv2.INTER_AREA)
    return np.clip(image * 255.0 + 0.5, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Phase 2 — mix at full resolution with the reviewed settings
# ---------------------------------------------------------------------------


def run_group(
    group_id: str,
    session_dir: Path,
    config: dict,
    log=None,
) -> Path | None:
    """Mix a single group with the latest reviewed (or default) settings.

    :param str group_id: ID of the group to process
    :param Path session_dir: Session workspace directory
    :param dict config: Full pipeline configuration
    :param log: Optional logger
    :return: Path to ``07_hdr_mixing.json``, or ``None`` if nothing was mixed
    """
    log = log or logger
    session_dir = Path(session_dir)
    jpeg_quality = int(_mixer_config(config).get("jpeg_quality", 100))

    settings, reviewed_file = load_mix_settings(session_dir)
    settings_group = _find_group(settings, group_id)
    if settings_group is None:
        log.info("hdr_results_mixer: group %s has no mix settings — skipping", group_id)
        return None

    settings_file = reviewed_file or HDR_MIX_SETTINGS_FILENAME
    log.info("hdr_results_mixer: using opacities from %s", settings_file)
    output_dir = session_dir / HDR_MIX_OUTPUT_SUBDIR / group_id
    originals = _original_references(load_latest_groups_json(session_dir), group_id)
    exiftool_exe = config.get("steps", {}).get("grouping", {}).get("exitool_exe", "exiftool")

    bracket_payloads = []
    for bracket in settings_group["brackets"]:
        payload = _mix_bracket(bracket, session_dir, output_dir, jpeg_quality, log)
        _copy_metadata(originals.get(bracket["index"]), session_dir / payload["relative_path"], exiftool_exe, log)
        bracket_payloads.append(payload)

    aggregate_path = upsert_group_in_hdr_mixes_json(
        session_dir=session_dir,
        source_payload=settings,
        group_payload={
            "id": group_id,
            "type": settings_group.get("type"),
            "settings_file": settings_file,
            "brackets": bracket_payloads,
        },
    )
    log.info("hdr_results_mixer: results written to %s", aggregate_path)
    return aggregate_path


def _mix_bracket(bracket: dict, session_dir: Path, output_dir: Path, jpeg_quality: int, log) -> dict:
    """Blend the layers of one bracket and return its ``07_hdr_mixing.json`` payload."""
    bracket_index = bracket["index"]
    sky_mask_info = bracket.get("sky_mask")
    layers = parse_stack(bracket["layers"])
    if sky_mask_info is None:
        # No sky detected: the whole image is ground
        layers = [MixLayer(layer.style, layer.ground, layer.ground) for layer in layers]

    sky_mask = None
    if any(layer.needs_sky_mask for layer in layers):
        sky_mask = cv2.imread(str(session_dir / sky_mask_info["relative_path"]), cv2.IMREAD_GRAYSCALE)
        if sky_mask is None:
            raise FileNotFoundError(f"Cannot read sky mask: {sky_mask_info['relative_path']}")
        sky_mask = sky_mask.astype(np.float32) / 255.0

    entries_by_style = {entry["style"]: entry for entry in bracket["layers"]}
    base_entry = entries_by_style[layers[0].style]
    result, dtype = load_image(session_dir / base_entry["relative_path"])
    layer_entries = [_layer_entry(base_entry, layers[0])]

    for layer in layers[1:]:
        if layer.ground == 0.0 and layer.sky == 0.0:
            continue
        entry = entries_by_style[layer.style]
        log.info(
            "hdr_results_mixer: bracket %d + %s ground=%.0f%% sky=%.0f%%",
            bracket_index, layer.style, layer.ground * 100, layer.sky * 100,
        )
        layer_image, _ = load_image(session_dir / entry["relative_path"])
        blend_layer(result, layer_image, layer, sky_mask)
        del layer_image
        layer_entries.append(_layer_entry(entry, layer))

    ref_stem = Path(bracket["reference"].get("filename", f"bracket_{bracket_index}")).stem
    output_filename = f"{ref_stem}_mixed{Path(base_entry['relative_path']).suffix}"
    output_path = output_dir / output_filename
    save_image(output_path, result, dtype, jpeg_quality)

    sky_mask_entry = (
        build_sky_mask_entry(sky_mask_info["method"], sky_mask_info["relative_path"], sky_mask_info["sky_fraction"])
        if sky_mask_info
        else None
    )
    return build_bracket_payload(
        bracket_index=bracket_index,
        reference=bracket["reference"],
        layers=layer_entries,
        sky_mask=sky_mask_entry,
        output_filename=output_filename,
        relative_path=output_path.relative_to(session_dir),
    )


def _layer_entry(settings_layer: dict, layer: MixLayer) -> dict:
    return build_layer_entry(
        style=layer.style,
        source=settings_layer["source"],
        relative_path=settings_layer["relative_path"],
        ground=round(layer.ground * 100, 1),
        sky=round(layer.sky * 100, 1),
    )


def _original_references(groups_payload: dict | None, group_id: str) -> dict[int, Path]:
    """Original reference shot of each bracket, keyed by bracket index.

    Neither the Photomatix results nor the aligned reference carry the camera EXIF, so the
    metadata is taken from the shot in the session input directory.
    """
    group = _find_group(groups_payload, group_id)
    if group is None:
        return {}
    input_dir = Path(groups_payload.get("input_dir", ""))
    references = {}
    for position, bracket in enumerate(group.get("brackets", [])):
        shots = bracket.get("shots", [])
        if shots:
            # Hand-edited groups JSON may lack the flag — fall back to the middle shot
            reference = next((shot for shot in shots if shot.get("reference_shot")), shots[len(shots) // 2])
            references[bracket.get("index", position)] = input_dir / reference["filename"]
    return references


def _copy_metadata(original: Path | None, target: Path, exiftool_exe: str, log) -> None:
    """Copy the camera metadata of the original reference shot onto the mixed image."""
    if original is None or not original.exists():
        log.warning("hdr_results_mixer: original reference of %s not found — no camera metadata", target.name)
        return
    # The embedded thumbnail would show the single exposure, not the HDR result
    if copy_exif_tags(original, target, exiftool_exe, log, exclude=("ThumbnailImage",)):
        log.info("hdr_results_mixer: metadata of %s copied to %s", original.name, target.name)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _candidates_by_style(
    merge_bracket: dict,
    ghost_bracket: dict | None,
    source_priority: list[str],
) -> dict[str, tuple[str, str]]:
    """Map each style to ``(source, relative_path)`` of its preferred existing result."""
    available: dict[str, dict[str, str]] = {}
    for merge in merge_bracket.get("merges", []):
        available.setdefault(merge["style"], {})[merge["source_set"]] = merge["relative_path"]
    if ghost_bracket is not None:
        for application in ghost_bracket.get("applications", []):
            available.setdefault(application["style"], {})["deghosted"] = application["relative_path"]

    candidates: dict[str, tuple[str, str]] = {}
    for style, by_source in available.items():
        for source in source_priority:
            if source in by_source:
                candidates[style] = (source, by_source[source])
                break
    return candidates


def _mixer_config(config: dict) -> dict:
    return config.get("steps", {}).get("hdr", {}).get("hdr_results_mixer", {})


def _build_sky_settings(sky_cfg: dict, config_dir: Path) -> SkyMaskSettings:
    model = str(sky_cfg.get("model", DEFAULT_SEGMENTATION_MODEL))
    # Accept a local model directory relative to the config, otherwise a HF hub id
    local_model = config_dir / model
    if local_model.exists():
        model = str(local_model.resolve())

    defaults = SkyMaskSettings()
    return SkyMaskSettings(
        method=sky_cfg.get("method", defaults.method),
        model=model,
        device=sky_cfg.get("device", defaults.device),
        inference_width=int(sky_cfg.get("inference_width", defaults.inference_width)),
        guided_filter_radius=int(sky_cfg.get("guided_filter_radius", defaults.guided_filter_radius)),
        guided_filter_eps=float(sky_cfg.get("guided_filter_eps", defaults.guided_filter_eps)),
        feather_px=float(sky_cfg.get("feather_px", defaults.feather_px)),
        min_sky_fraction=float(sky_cfg.get("min_sky_fraction", defaults.min_sky_fraction)),
        luminance_texture_max=float(sky_cfg.get("luminance_texture_max", defaults.luminance_texture_max)),
    )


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


def _find_bracket(group: dict | None, bracket_index: int) -> dict | None:
    if group is None:
        return None
    for bracket in group.get("brackets", []):
        if bracket.get("index") == bracket_index:
            return bracket
    return None
