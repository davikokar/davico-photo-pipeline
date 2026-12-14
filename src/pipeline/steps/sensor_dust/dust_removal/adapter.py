"""Sensor dust removal adapter.

Bridges the gain-correction worker to the orchestrator:
  1. Reads the spots confirmed as dust in the latest reviewed ``08_dust_detection_NNN.json``
  2. Picks the image to clean for each analysed reference image: its HDR mix output
     (``07_hdr_mixing.json``) for HDR groups, the original image otherwise. The reference
     shot is never warped, so the spot coordinates are valid on both.
  3. Retouches the spots and writes ``09_dust_removal/<group_id>/<stem>_dedusted.<ext>``;
     JPEGs reuse the source's quantization tables, chroma subsampling, EXIF and ICC profile
     so the untouched areas stay almost bit-identical
  4. Writes a before/after crop per spot to ``09_dust_removal/crops/``, a high-contrast copy
     of each cleaned image to ``09_dust_removal/review/``, upserts the group into
     ``09_dust_removal.json`` and regenerates ``09_dust_removal_review.html``
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, JpegImagePlugin

from pipeline.artifacts import DUST_DETECTION, DUST_REMOVAL
from pipeline.steps.hdr.hdr_results_mixer.hdr_mixes_io import load_hdr_mixes_json
from pipeline.steps.sensor_dust.dust_detection.adapter import DEFAULT_HIGH_CONTRAST, build_high_contrast
from pipeline.steps.sensor_dust.dust_detection.dust_detection_io import (
    SPOT_STATUS_CONFIRMED,
    load_reviewed_dust_detection,
)
from pipeline.steps.sensor_dust.dust_removal.dust_removal_html import generate_review_html
from pipeline.steps.sensor_dust.dust_removal.dust_removal_io import (
    build_image_entry,
    build_spot_entry,
    load_dust_removal_json,
    upsert_group_in_dust_removal_json,
)
from pipeline.steps.sensor_dust.dust_removal.remover import RemovalSettings, remove_spot
from pipeline.utils.logger import get_logger

logger = get_logger(__name__)

OUTPUT_SUBDIR = DUST_REMOVAL
REVIEW_HTML_FILENAME = f"{DUST_REMOVAL}_review.html"
OUTPUT_SUFFIX = "_dedusted"
HDR_GROUP_TYPES = ("hdr", "hdr+panorama")
JPEG_SUFFIXES = (".jpg", ".jpeg")
EXIF_ORIENTATION_TAG = 274
CROP_MIN_SIDE = 160
CROP_TILE = 200


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def run_group(
    group_id: str,
    session_dir: Path,
    config: dict,
    log=None,
) -> Path | None:
    """Remove the spots confirmed as dust from the images of one group.

    :param str group_id: ID of the group to process
    :param Path session_dir: Session workspace directory
    :param dict config: Full pipeline configuration
    :param log: Optional logger
    :return: Path to ``09_dust_removal.json``, or ``None`` if the group has no confirmed spot
    """
    log = log or logger
    session_dir = Path(session_dir)
    params = config.get("steps", {}).get("sensor_dust", {}).get("dust_removal", {})
    settings = RemovalSettings.from_config(params)
    detection_params = config.get("steps", {}).get("sensor_dust", {}).get("dust_detection", {})
    high_contrast = {**DEFAULT_HIGH_CONTRAST, **(detection_params.get("high_contrast") or {})}

    detection, reviewed_file = load_reviewed_dust_detection(session_dir)
    group = _find_group(detection, group_id)
    if group is None:
        log.info("dust_removal: group %s has no detection results — skipping", group_id)
        return None
    if reviewed_file is None:
        log.warning("dust_removal: no reviewed %s_NNN.json — no spot is confirmed as dust", DUST_DETECTION)

    mixes_group = _find_group(load_hdr_mixes_json(session_dir), group_id)
    input_dir = Path(detection.get("input_dir") or "")

    image_entries = []
    for image_entry, source in select_targets(group, mixes_group, input_dir, session_dir):
        spots = [spot for spot in image_entry["spots"] if spot.get("status") == SPOT_STATUS_CONFIRMED]
        if not spots:
            continue
        if source is None:
            log.warning(
                "dust_removal: %s has no HDR mix output — %d confirmed spot(s) not removed",
                image_entry["filename"], len(spots),
            )
            continue
        image_entries.append(
            _clean_image(image_entry, spots, source, group_id, session_dir, settings, high_contrast, log)
        )

    if not image_entries:
        log.info("dust_removal: no confirmed spots in %s", group_id)
        return None

    group_payload = {
        "id": group_id,
        "type": group.get("type"),
        "detection_file": reviewed_file,
        "images": image_entries,
    }
    json_path = upsert_group_in_dust_removal_json(session_dir, detection, group_payload)
    html_path = generate_review_html(load_dust_removal_json(session_dir), session_dir / REVIEW_HTML_FILENAME)
    log.info("dust_removal: results written to %s, review page %s", json_path, html_path)
    return json_path


def select_targets(
    group: dict, mixes_group: dict | None, input_dir: Path, session_dir: Path
) -> list[tuple[dict, Path | None]]:
    """Pair each analysed reference image with the image to clean.

    HDR brackets are cleaned on their HDR mix output, matched by bracket index (``None`` if the
    bracket was not mixed); single and panorama shots on the original image.

    :param dict group: Group entry from the detection results
    :param mixes_group: Group entry from ``07_hdr_mixing.json``, or ``None``
    :param Path input_dir: Session input directory holding the original images
    :param Path session_dir: Session directory
    :return: ``(image_entry, source)`` per analysed image
    """
    images = group.get("images", [])
    if group.get("type") not in HDR_GROUP_TYPES:
        return [(image, input_dir / image["filename"]) for image in images]
    brackets = (mixes_group or {}).get("brackets", [])
    mixed = {bracket["index"]: session_dir / bracket["relative_path"] for bracket in brackets}
    return [(image, mixed.get(image["bracket_index"])) for image in images]


# ---------------------------------------------------------------------------
# Per-image processing
# ---------------------------------------------------------------------------


def _clean_image(
    image_entry: dict,
    spots: list[dict],
    source: Path,
    group_id: str,
    session_dir: Path,
    settings: RemovalSettings,
    high_contrast: dict,
    log,
) -> dict:
    """Retouch the spots of one image, write it, the review crops and images; return the image entry."""
    # IMREAD_COLOR applies the EXIF orientation like detection did; ANYDEPTH keeps 16-bit TIFFs
    image = cv2.imread(str(source), cv2.IMREAD_COLOR | cv2.IMREAD_ANYDEPTH)
    if image is None:
        raise FileNotFoundError(f"Cannot read image: {source}")
    height, width = image.shape[:2]
    if (width, height) != (image_entry["width"], image_entry["height"]):
        raise ValueError(
            f"{source.name} is {width}x{height} but its spots were detected on a "
            f"{image_entry['width']}x{image_entry['height']} image"
        )

    crops_dir = session_dir / OUTPUT_SUBDIR / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)
    spot_entries = []
    for spot in spots:
        size = max(spot["width"], spot["height"])
        region = _crop_region(image.shape, spot["x"], spot["y"], size)
        before = image[region].copy()
        outcome = remove_spot(image, spot["x"], spot["y"], size, settings)

        crop_path = crops_dir / f"{spot['id']}.jpg"
        cv2.imwrite(str(crop_path), _review_crop(before, image[region]), [cv2.IMWRITE_JPEG_QUALITY, 90])
        spot_entries.append(
            build_spot_entry(
                spot["id"], outcome.removed, outcome.x, outcome.y, outcome.radius,
                outcome.darkening_before, outcome.darkening_after, crop_path.relative_to(session_dir),
            )
        )
        log.info(
            "dust_removal: %s %s (darkening %.2f%% -> %.2f%%)",
            spot["id"], "removed" if outcome.removed else "skipped, no measurable darkening",
            outcome.darkening_before * 100, outcome.darkening_after * 100,
        )

    output_path = session_dir / OUTPUT_SUBDIR / group_id / f"{source.stem}{OUTPUT_SUFFIX}{source.suffix}"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_like_source(output_path, image, source)
    display_path, high_contrast_path = _write_review_images(image, output_path, session_dir, high_contrast)
    return build_image_entry(
        image_entry["filename"], image_entry["bracket_index"], _session_relative(source, session_dir),
        output_path.relative_to(session_dir), (width, height), display_path, high_contrast_path, spot_entries,
    )


def save_like_source(path: Path, image: np.ndarray, source: Path) -> None:
    """Write the cleaned image without losing more quality than necessary.

    8-bit JPEG sources are re-encoded with their own quantization tables and chroma subsampling
    on the same 8x8 block grid, so untouched areas barely change; EXIF and ICC are copied. The
    pixels are turned back to the stored orientation because the copied EXIF still carries it.
    Other formats (e.g. 16-bit TIFF mixes) are written losslessly by OpenCV.

    :param Path path: Destination
    :param np.ndarray image: BGR image in display orientation
    :param Path source: Image the cleaned one was read from
    :raises OSError: If the image cannot be written
    """
    if source.suffix.lower() not in JPEG_SUFFIXES or image.dtype != np.uint8:
        if not cv2.imwrite(str(path), image):
            raise OSError(f"Failed to write image: {path}")
        return

    with Image.open(source) as original:
        stored = _undo_orientation(image, original.getexif().get(EXIF_ORIENTATION_TAG, 1))
        options = {key: original.info[key] for key in ("exif", "icc_profile") if original.info.get(key)}
        sampling = JpegImagePlugin.get_sampling(original)
        if sampling >= 0:
            options |= {"qtables": original.quantization, "subsampling": sampling}
        else:
            options |= {"quality": 100, "subsampling": 0}
    Image.fromarray(cv2.cvtColor(np.ascontiguousarray(stored), cv2.COLOR_BGR2RGB)).save(path, "JPEG", **options)


def _undo_orientation(image: np.ndarray, orientation: int) -> np.ndarray:
    """Inverse of the EXIF orientation transform applied by ``cv2.imread``."""
    if orientation == 2:
        return image[:, ::-1]
    if orientation == 3:
        return image[::-1, ::-1]
    if orientation == 4:
        return image[::-1]
    if orientation == 5:
        return image.transpose(1, 0, 2)
    if orientation == 6:
        return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if orientation == 7:
        return image.transpose(1, 0, 2)[::-1, ::-1]
    if orientation == 8:
        return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    return image


# ---------------------------------------------------------------------------
# Review crops and images
# ---------------------------------------------------------------------------


def _write_review_images(
    image: np.ndarray, output_path: Path, session_dir: Path, high_contrast: dict
) -> tuple[Path, Path]:
    """Write the high-contrast copy (and a JPEG copy if browsers cannot show the output).

    :return: ``(display, high_contrast)`` paths relative to session_dir
    """
    review_dir = session_dir / OUTPUT_SUBDIR / "review"
    review_dir.mkdir(parents=True, exist_ok=True)
    preview = _to_uint8(image)

    display_path = output_path
    if output_path.suffix.lower() not in JPEG_SUFFIXES:
        display_path = review_dir / f"{output_path.stem}_preview.jpg"
        cv2.imwrite(str(display_path), preview, [cv2.IMWRITE_JPEG_QUALITY, 90])

    high_contrast_path = review_dir / f"{output_path.stem}_high_contrast.jpg"
    cv2.imwrite(
        str(high_contrast_path), build_high_contrast(preview, high_contrast), [cv2.IMWRITE_JPEG_QUALITY, 90]
    )
    return display_path.relative_to(session_dir), high_contrast_path.relative_to(session_dir)


def _crop_region(shape: tuple[int, ...], x: float, y: float, size: float) -> tuple[slice, slice]:
    height, width = shape[:2]
    side = min(max(CROP_MIN_SIDE, int(4 * size)), width, height)
    x0 = int(min(max(x - side / 2, 0), width - side))
    y0 = int(min(max(y - side / 2, 0), height - side))
    return slice(y0, y0 + side), slice(x0, x0 + side)


def _review_crop(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """2x2 grid: before | after on top, the same contrast-stretched below (stretch taken from before)."""
    before, after = _to_uint8(before), _to_uint8(after)
    low, high = np.percentile(cv2.cvtColor(before, cv2.COLOR_BGR2LAB)[:, :, 0], (1, 99))
    tiles = [[before, after], [_stretch(before, low, high), _stretch(after, low, high)]]
    rows = [np.hstack([cv2.resize(tile, (CROP_TILE, CROP_TILE), interpolation=cv2.INTER_NEAREST) for tile in row])
            for row in tiles]
    return np.vstack(rows)


def _stretch(image: np.ndarray, low: float, high: float) -> np.ndarray:
    """Stretch luminance so the few-percent darkening of a dust spot becomes visible."""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    luminance = lab[:, :, 0].astype(np.float32)
    lab[:, :, 0] = np.clip((luminance - low) * 255.0 / max(high - low, 1.0), 0, 255).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def _to_uint8(image: np.ndarray) -> np.ndarray:
    if image.dtype == np.uint8:
        return image
    if np.issubdtype(image.dtype, np.integer):
        return np.rint(image / (np.iinfo(image.dtype).max / 255.0)).astype(np.uint8)
    return np.clip(np.rint(image * 255.0), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _session_relative(path: Path, session_dir: Path) -> Path:
    """Session-relative path for session files, absolute for originals outside it."""
    try:
        return path.relative_to(session_dir)
    except ValueError:
        return path


def _find_group(json_data: dict | None, group_id: str) -> dict | None:
    if json_data is None:
        return None
    for group in json_data.get("groups", []):
        if group["id"] == group_id:
            return group
    return None
