"""Integration tests for the sensor dust removal adapter."""

import json
from pathlib import Path
from unittest.mock import patch

import cv2
import pytest

from pipeline.steps.sensor_dust.dust_detection.dust_detection_io import (
    SPOT_STATUS_CONFIRMED,
    load_reviewed_dust_detection,
)
from pipeline.steps.sensor_dust.dust_removal.adapter import OUTPUT_SUFFIX, run_group, save_like_source
from pipeline.steps.sensor_dust.dust_removal.dust_removal_io import load_dust_removal_json
from pipeline.steps.sensor_dust.dust_removal.remover import RemovalSettings, remove_spot
from pipeline.utils.logger import get_logger
from run import DEFAULT_CONFIG, load_config

logger = get_logger("integration_test")


def _confirm_all(session_dir):
    """Replaces load_reviewed_dust_detection: every detected spot counts as confirmed dust."""
    detection, _ = load_reviewed_dust_detection(session_dir)
    for group in detection["groups"]:
        for image in group["images"]:
            for spot in image["spots"]:
                spot["status"] = SPOT_STATUS_CONFIRMED
    return detection, "all spots confirmed (test)"


@pytest.mark.parametrize("confirm_all", [False])
@pytest.mark.parametrize("session_dir", ["C:\\Temp\\pipeline_tests\\output\\20261214_101209"])
def test_sensor_dust_removal_integration(session_dir, confirm_all):
    """Requires ``08_dust_detection.json`` and, for HDR groups, ``07_hdr_mixing.json`` in session_dir.

    Removes the spots confirmed in the latest reviewed ``08_dust_detection_NNN.json``; with
    ``confirm_all=True`` every detected spot is treated as confirmed instead.
    """
    config = load_config(DEFAULT_CONFIG)
    session_dir = Path(session_dir)
    detection, reviewed_file = load_reviewed_dust_detection(session_dir)
    assert detection is not None, "08_dust_detection.json not found — run the dust detection step first"
    if not confirm_all:
        assert reviewed_file is not None, "no reviewed 08_dust_detection_NNN.json — export one from the review page"

    loader = "pipeline.steps.sensor_dust.dust_removal.adapter.load_reviewed_dust_detection"
    with patch(loader, side_effect=_confirm_all) if confirm_all else _noop_context():
        outputs = [run_group(group["id"], session_dir, config, log=logger) for group in detection["groups"]]

    if not any(outputs):
        pytest.skip("no spot confirmed as dust — nothing removed")
    removal = load_dust_removal_json(session_dir)
    for group in removal["groups"]:
        for image in group["images"]:
            assert (session_dir / image["output"]).exists(), f"cleaned image missing: {image['output']}"
            for spot in image["spots"]:
                assert (session_dir / spot["crop"]).exists(), f"crop missing: {spot['crop']}"
                logger.info(
                    "%s %s: darkening %.2f%% -> %.2f%%",
                    spot["id"], spot["status"], spot["darkening_before"] * 100, spot["darkening_after"] * 100,
                )


@pytest.mark.parametrize("image_path", ["C:\\Temp\\pipeline_tests\\dust-removal-spike-test\\IMG_9326.JPG"])
def test_sensor_dust_removal_single_image(image_path):
    """Removes every spot of ``<stem>_dust_spots.json`` (from the single-image detection test).

    Writes ``<stem>_dedusted.jpg`` next to the image, with the original's JPEG settings and EXIF.
    """
    image_path = Path(image_path)
    spots_path = image_path.with_name(f"{image_path.stem}_dust_spots.json")
    if not spots_path.exists():
        pytest.skip(f"run test_sensor_dust_detection_single_image first: {spots_path} not found")

    config = load_config(DEFAULT_CONFIG)
    settings = RemovalSettings.from_config(config["steps"]["sensor_dust"]["dust_removal"])
    spots = json.loads(spots_path.read_text(encoding="utf-8"))["spots"]
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    assert image is not None, f"cannot read {image_path}"

    outcomes = [remove_spot(image, s["x"], s["y"], max(s["width"], s["height"]), settings) for s in spots]
    output_path = image_path.with_name(f"{image_path.stem}{OUTPUT_SUFFIX}{image_path.suffix}")
    save_like_source(output_path, image, image_path)

    removed = [o for o in outcomes if o.removed]
    logger.info("%d of %d spot(s) removed, written to %s", len(removed), len(spots), output_path)
    for number, outcome in enumerate(outcomes, start=1):
        logger.info(
            "s%02d %s r=%.0f px: darkening %.2f%% -> %.2f%%", number, "removed" if outcome.removed else "skipped",
            outcome.radius, outcome.darkening_before * 100, outcome.darkening_after * 100,
        )
    assert output_path.exists()
    assert all(abs(o.darkening_after) < abs(o.darkening_before) + 0.001 for o in removed)


class _noop_context:
    """Context manager that does nothing (used when the patch is disabled)."""

    def __enter__(self):
        return None

    def __exit__(self, *_):
        return False
