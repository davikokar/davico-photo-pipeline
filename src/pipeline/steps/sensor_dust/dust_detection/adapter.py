"""Sensor dust detection adapter.

Bridges the KlarSky detector to the orchestrator:
  1. Selects the group's reference images from the latest ``01_grouping_NNN.json``
     (HDR: reference shot of each bracket; single/panorama: every shot)
  2. Detects spots at the inference sizes configured for the image's camera model
  3. Writes overlays (original and high-contrast) and review crops to ``08_dust_detection/``
  4. Upserts the group into ``08_dust_detection.json`` and regenerates ``08_dust_detection_review.html``
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from pipeline.artifacts import DUST_DETECTION
from pipeline.steps.grouping.groups_io import load_latest_groups_json
from pipeline.steps.sensor_dust.dust_detection.detector import DustSpot, detect_dust_spots, load_model
from pipeline.steps.sensor_dust.dust_detection.dust_detection_html import generate_review_html
from pipeline.steps.sensor_dust.dust_detection.dust_detection_io import (
    build_image_entry,
    build_spot_entry,
    load_dust_detection_json,
    next_review_version,
    upsert_group_in_dust_detection_json,
)
from pipeline.utils.exif import read_exif
from pipeline.utils.logger import get_logger

logger = get_logger(__name__)

OUTPUT_SUBDIR = DUST_DETECTION
REVIEW_HTML_FILENAME = f"{DUST_DETECTION}_review.html"
HDR_GROUP_TYPES = ("hdr", "hdr+panorama")
DEFAULT_MODEL_PATH = "../models/klarsky/klarsky_dust_spot_detector_experimental.pt"
DEFAULT_IMGSZ = [1920, 2560]
DEFAULT_CONFIDENCE = 0.25
CROP_MIN_SIDE = 160
CROP_DISPLAY_HEIGHT = 240
DEFAULT_HIGH_CONTRAST = {"brightness": -35, "saturation": -30, "contrast": 70, "local_contrast": 100}
# Gaussian sigma of the local-contrast blur, as a fraction of the longest side
LOCAL_CONTRAST_RADIUS_FRACTION = 0.01


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def run_group(
    group_id: str,
    session_dir: Path,
    config: dict,
    log=None,
) -> Path | None:
    """Run dust detection on the reference images of one group.

    :param str group_id: ID of the group to process
    :param Path session_dir: Session workspace directory
    :param dict config: Full pipeline configuration
    :param log: Optional logger
    :return: Path to ``08_dust_detection.json``, or ``None`` if no image could be analysed
    """
    log = log or logger
    session_dir = Path(session_dir)
    params = config.get("steps", {}).get("sensor_dust", {}).get("dust_detection", {})

    groups_payload = load_latest_groups_json(session_dir)
    group = _find_group(groups_payload, group_id)
    if group is None:
        log.info("dust_detection: group %s not in groups JSON — skipping", group_id)
        return None

    input_dir = Path(groups_payload.get("input_dir", ""))
    model = load_model(_resolve_path(params.get("model_path", DEFAULT_MODEL_PATH), config))
    confidence = params.get("confidence", DEFAULT_CONFIDENCE)
    high_contrast = {**DEFAULT_HIGH_CONTRAST, **(params.get("high_contrast") or {})}
    (session_dir / OUTPUT_SUBDIR / "crops").mkdir(parents=True, exist_ok=True)

    image_entries = []
    for bracket_index, filename in select_reference_images(group):
        image_path = input_dir / filename
        # IMREAD_COLOR applies EXIF orientation, so coordinates match the displayed image
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            log.warning("dust_detection: cannot read %s — skipped", image_path)
            continue

        camera_model = _camera_model(image_path, config)
        imgsz = _imgsz_for_camera(params, camera_model, log)
        spots = detect_dust_spots(image, model, imgsz, confidence)
        log.info(
            "dust_detection: %d spot(s) in %s (%s, imgsz=%s)",
            len(spots), filename, camera_model or "unknown camera", imgsz,
        )
        image_entries.append(
            _write_image_outputs(
                image, filename, bracket_index, camera_model, imgsz, spots, session_dir, high_contrast
            )
        )

    if not image_entries:
        log.info("dust_detection: no images analysed for %s", group_id)
        return None

    group_payload = {
        "id": group_id,
        "type": group.get("type"),
        "capture_source": group.get("capture_source"),
        "images": image_entries,
    }
    json_path = upsert_group_in_dust_detection_json(session_dir, groups_payload, group_payload)
    html_path = generate_review_html(
        load_dust_detection_json(session_dir),
        session_dir / REVIEW_HTML_FILENAME,
        next_review_version(session_dir),
    )
    log.info("dust_detection: results written to %s, review page %s", json_path, html_path)
    return json_path


def select_reference_images(group: dict) -> list[tuple[int, str]]:
    """Return ``(bracket_index, filename)`` for every image to analyse.

    HDR brackets contribute their reference shot only; single and panorama groups
    contribute every shot.

    :param dict group: Group entry from ``01_grouping_NNN.json``
    :return: Images to analyse, in bracket order
    """
    selected: list[tuple[int, str]] = []
    is_hdr = group.get("type") in HDR_GROUP_TYPES
    for index, bracket in enumerate(group.get("brackets", [])):
        shots = bracket.get("shots", [])
        if is_hdr and shots:
            # Hand-edited groups JSON may lack the flag — fall back to the middle shot
            references = [s for s in shots if s.get("reference_shot")] or [shots[len(shots) // 2]]
            selected += [(index, shot["filename"]) for shot in references]
        else:
            selected += [(index, shot["filename"]) for shot in shots]
    return selected


# ---------------------------------------------------------------------------
# Per-image outputs
# ---------------------------------------------------------------------------


def _write_image_outputs(
    image: np.ndarray,
    filename: str,
    bracket_index: int,
    camera_model: str,
    imgsz: list[int],
    spots: list[DustSpot],
    session_dir: Path,
    high_contrast: dict,
) -> dict:
    """Write the overlays (original and high-contrast) and one review crop per spot; return the image entry."""
    stem = Path(filename).stem
    spot_entries = []
    for number, spot in enumerate(spots, start=1):
        spot_id = f"{stem}_s{number:02d}"
        crop_path = Path(OUTPUT_SUBDIR) / "crops" / f"{spot_id}.jpg"
        cv2.imwrite(str(session_dir / crop_path), _review_crop(image, spot))
        spot_entries.append(
            build_spot_entry(
                spot_id, spot.x, spot.y, spot.width, spot.height, spot.confidence, spot.imgsz, crop_path
            )
        )

    overlay_path = Path(OUTPUT_SUBDIR) / f"{stem}_overlay.jpg"
    cv2.imwrite(str(session_dir / overlay_path), _draw_overlay(image, spots), [cv2.IMWRITE_JPEG_QUALITY, 90])
    high_contrast_path = Path(OUTPUT_SUBDIR) / f"{stem}_high_contrast.jpg"
    cv2.imwrite(
        str(session_dir / high_contrast_path),
        _draw_overlay(build_high_contrast(image, high_contrast), spots),
        [cv2.IMWRITE_JPEG_QUALITY, 90],
    )

    height, width = image.shape[:2]
    return build_image_entry(
        filename, bracket_index, camera_model, (width, height), imgsz, overlay_path, spot_entries, high_contrast_path
    )


def _draw_overlay(image: np.ndarray, spots: list[DustSpot]) -> np.ndarray:
    """Circle and number every spot (numbers match the spot ids)."""
    overlay = image.copy()
    thickness = max(2, image.shape[1] // 1500)
    for number, spot in enumerate(spots, start=1):
        center = (int(spot.x), int(spot.y))
        radius = int(max(spot.width, spot.height) * 0.8) + 2 * thickness
        cv2.circle(overlay, center, radius, (0, 0, 255), thickness)
        cv2.putText(
            overlay, str(number), (center[0] + radius, center[1] - radius),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8 * thickness, (0, 0, 255), thickness,
        )
    return overlay


def _review_crop(image: np.ndarray, spot: DustSpot) -> np.ndarray:
    """Crop around a spot: original next to a contrast-stretched copy."""
    side = max(CROP_MIN_SIDE, int(max(spot.width, spot.height) * 3))
    height, width = image.shape[:2]
    x0 = int(min(max(spot.x - side / 2, 0), max(width - side, 0)))
    y0 = int(min(max(spot.y - side / 2, 0), max(height - side, 0)))
    crop = image[y0 : y0 + side, x0 : x0 + side]

    pair = np.hstack([crop, _stretch_contrast(crop)])
    scale = CROP_DISPLAY_HEIGHT / pair.shape[0]
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    return cv2.resize(pair, None, fx=scale, fy=scale, interpolation=interpolation)


def _stretch_contrast(crop: np.ndarray) -> np.ndarray:
    """Stretch luminance so the few-percent darkening of a dust spot becomes visible."""
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    luminance = lab[:, :, 0].astype(np.float32)
    low, high = np.percentile(luminance, (1, 99))
    lab[:, :, 0] = np.clip((luminance - low) * 255.0 / max(high - low, 1.0), 0, 255).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


# ---------------------------------------------------------------------------
# High-contrast review image
# ---------------------------------------------------------------------------


def build_high_contrast(image: np.ndarray, settings: dict) -> np.ndarray:
    """Return a copy of the image tuned to make faint dust spots stand out.

    Brightness (gain) and contrast (linear around mid-grey) are per-channel lookup tables;
    local contrast is an unsharp mask with a large radius on the Lab lightness, and
    saturation scales the Lab chroma channels. Everything stays uint8 so that full-size
    images do not need several float copies in memory.

    :param np.ndarray image: BGR uint8 image
    :param dict settings: ``brightness``, ``saturation``, ``contrast``, ``local_contrast`` in percent
    :return: Enhanced BGR uint8 image of the same size
    :rtype: np.ndarray
    """
    toned = cv2.LUT(image, _tone_lut(float(settings["brightness"]), float(settings["contrast"])))
    lightness, a, b = cv2.split(cv2.cvtColor(toned, cv2.COLOR_BGR2LAB))
    lightness = _boost_local_contrast(lightness, float(settings["local_contrast"]) / 100.0)
    chroma_lut = _chroma_lut(float(settings["saturation"]))
    lab = cv2.merge([lightness, cv2.LUT(a, chroma_lut), cv2.LUT(b, chroma_lut)])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def _tone_lut(brightness: float, contrast: float) -> np.ndarray:
    values = np.arange(256, dtype=np.float32) / 255.0
    values = values * (1.0 + brightness / 100.0)
    values = (values - 0.5) * (1.0 + contrast / 100.0) + 0.5
    return np.clip(values * 255.0 + 0.5, 0, 255).astype(np.uint8)


def _chroma_lut(saturation: float) -> np.ndarray:
    # 8-bit Lab stores a/b with a +128 offset; neutral grey is 128
    values = (np.arange(256, dtype=np.float32) - 128.0) * (1.0 + saturation / 100.0) + 128.0
    return np.clip(values + 0.5, 0, 255).astype(np.uint8)


def _boost_local_contrast(lightness: np.ndarray, amount: float) -> np.ndarray:
    """Unsharp mask with a radius around the size of typical dust spots."""
    if amount == 0:
        return lightness
    height, width = lightness.shape
    sigma = max(height, width) * LOCAL_CONTRAST_RADIUS_FRACTION
    # A full-size Gaussian with this radius is very slow; blur a downscaled copy instead
    factor = max(1.0, sigma / 4.0)
    small = cv2.resize(
        lightness, (max(1, round(width / factor)), max(1, round(height / factor))), interpolation=cv2.INTER_AREA
    )
    blurred = cv2.resize(cv2.GaussianBlur(small, (0, 0), sigma / factor), (width, height),
                         interpolation=cv2.INTER_LINEAR)
    # Saturating uint8 arithmetic: lightness + amount * (lightness - blurred)
    return cv2.addWeighted(lightness, 1.0 + amount, blurred, -amount, 0)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _camera_model(image_path: Path, config: dict) -> str:
    exif = read_exif(image_path, config)
    return exif.camera_model.strip() if exif else ""


def _imgsz_for_camera(params: dict, camera_model: str, log) -> list[int]:
    """Inference sizes configured for the camera, or the defaults with a warning."""
    entry = (params.get("cameras") or {}).get(camera_model) or {}
    if entry.get("imgsz"):
        return list(entry["imgsz"])
    default = list(params.get("default_imgsz", DEFAULT_IMGSZ))
    log.warning(
        "dust_detection: camera %r not configured — using default imgsz %s", camera_model or "unknown", default
    )
    return default


def _resolve_path(value: str | Path, config: dict) -> Path:
    """Resolve a path relative to the config file's directory."""
    path = Path(value)
    if path.is_absolute():
        return path
    config_dir = config.get("__config_dir__")
    return ((Path(config_dir) if config_dir else Path.cwd()) / path).resolve()


def _find_group(json_data: dict | None, group_id: str) -> dict | None:
    if json_data is None:
        return None
    for group in json_data.get("groups", []):
        if group["id"] == group_id:
            return group
    return None
