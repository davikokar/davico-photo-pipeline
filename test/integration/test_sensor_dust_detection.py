"""Integration test for the sensor dust detection adapter."""

from pathlib import Path
from unittest.mock import patch

import pytest

from pipeline.state import SessionState
from pipeline.steps.grouping.groups_io import load_latest_groups_json
from pipeline.steps.sensor_dust.dust_detection.adapter import (
    REVIEW_HTML_FILENAME,
    run_group,
    select_reference_images,
)
from pipeline.steps.sensor_dust.dust_detection.detector import DustSpot
from pipeline.steps.sensor_dust.dust_detection.dust_detection_io import load_dust_detection_json
from pipeline.utils.logger import get_logger
from run import DEFAULT_CONFIG, load_config

logger = get_logger("integration_test")


def _fake_detect_dust_spots(image, model, imgsz_list, confidence):
    """Replaces detect_dust_spots: reports one spot in the image centre."""
    height, width = image.shape[:2]
    return [DustSpot(x=width / 2, y=height / 2, width=60, height=60, confidence=0.9, imgsz=list(imgsz_list))]


@pytest.mark.parametrize("mock_detector", [False])
@pytest.mark.parametrize("session_dir", ["C:\\Temp\\pipeline_tests\\output\\20261208_152351"])
def test_sensor_dust_detection_integration(session_dir, mock_detector):
    """Requires a session with a ``groups_NNN.json`` whose ``input_dir`` still holds the JPGs.

    Runs the real KlarSky model unless ``mock_detector=True``, which replaces inference
    with one fake spot per image to test the JSON, overlay, crop and HTML outputs only.
    """
    config = load_config(DEFAULT_CONFIG)
    session_path = Path(session_dir)
    state = SessionState(workspace=session_path.parent, session_id=session_path.name)

    groups_payload = load_latest_groups_json(state.session_dir)
    assert groups_payload is not None, "groups_NNN.json not found — run the grouping step first"
    sources = config["steps"]["sensor_dust"]["dust_detection"]["capture_sources"]
    groups = [g for g in groups_payload["groups"] if g.get("capture_source", "terrestrial") in sources]
    assert groups, "no groups with a configured capture source — nothing to test"

    detect_target = "pipeline.steps.sensor_dust.dust_detection.adapter.detect_dust_spots"
    with patch(detect_target, side_effect=_fake_detect_dust_spots) if mock_detector else _noop_context():
        for group in groups:
            output = run_group(group_id=group["id"], session_dir=state.session_dir, config=config, log=logger)
            assert output is not None and output.exists(), f"dust_detection.json not written for {group['id']}"

    detection = load_dust_detection_json(state.session_dir)
    assert detection is not None, "dust_detection.json not found after processing"
    assert (state.session_dir / REVIEW_HTML_FILENAME).exists(), "dust_detection.html not written"

    detected_by_id = {g["id"]: g for g in detection["groups"]}
    for group in groups:
        analysed = {image["filename"] for image in detected_by_id[group["id"]]["images"]}
        expected = {filename for _, filename in select_reference_images(group)}
        assert analysed == expected, f"{group['id']}: analysed {analysed}, expected {expected}"

        for image in detected_by_id[group["id"]]["images"]:
            assert (state.session_dir / image["overlay"]).exists(), f"overlay missing: {image['overlay']}"
            for spot in image["spots"]:
                assert (state.session_dir / spot["crop"]).exists(), f"crop missing: {spot['crop']}"
                assert spot["status"] == "pending"
                assert 0 <= spot["x"] <= image["width"] and 0 <= spot["y"] <= image["height"]


class _noop_context:
    """Context manager that does nothing (used when the mock is disabled)."""

    def __enter__(self):
        return None

    def __exit__(self, *_):
        return False
