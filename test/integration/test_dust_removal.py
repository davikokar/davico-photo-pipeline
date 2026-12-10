"""Integration test for the dust removal adapter."""

from pathlib import Path
from unittest.mock import patch

import pytest

from pipeline.state import SessionState
from pipeline.steps.dust_removal.adapter import run_group
from pipeline.steps.dust_removal.dust_spots_io import load_dust_spots_json
from pipeline.steps.hdr.merger.hdr_merges_io import load_hdr_merges_json
from pipeline.utils.logger import get_logger
from run import DEFAULT_CONFIG, load_config

logger = get_logger("integration_test")


# ---------------------------------------------------------------------------
# Mocks — fake detection/removal until the real logic is implemented
# ---------------------------------------------------------------------------


def _fake_detect_dust_spots(image_path, params):
    """Replaces detect_dust_spots: reports a single spot per image."""
    return [{"x": 100, "y": 100, "radius": 8.0, "confidence": 1.0}]


def _fake_remove_dust_spots(image_path, spots, output_path, params):
    """Replaces remove_dust_spots: creates an empty file at output_path."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(b"")
    return output_path


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mock_workers", [True])
@pytest.mark.parametrize("remove", [False, True])
@pytest.mark.parametrize(
    "session_dir", ["C:\\Temp\\pipeline_tests\\output\\20261208_152351"]
)
def test_dust_removal_integration(session_dir, remove, mock_workers):
    """Requires hdr_merges.json (and optionally ghost_applications.json) to already
    exist in session_dir (produced by the hdr_merge and ghost_application steps).

    When mock_workers=True, detection reports one fake spot per image and removal
    writes an empty file, so the JSON I/O and output layout can be tested before
    the real detection/removal logic exists.
    """
    config = load_config(DEFAULT_CONFIG)
    config.setdefault("steps", {}).setdefault("dust_removal", {})["remove"] = remove

    workspace = Path(session_dir).parent
    session_id = Path(session_dir).name
    state = SessionState(workspace=workspace, session_id=session_id)

    merges = load_hdr_merges_json(state.session_dir)
    assert merges is not None, "hdr_merges.json not found — run hdr_merge step first"
    assert merges["groups"], "hdr_merges.json has no groups — nothing to test"

    detect_target = "pipeline.steps.dust_removal.adapter.detect_dust_spots"
    remove_target = "pipeline.steps.dust_removal.adapter.remove_dust_spots"

    with (
        patch(detect_target, side_effect=_fake_detect_dust_spots) if mock_workers else _noop_context(),
        patch(remove_target, side_effect=_fake_remove_dust_spots) if mock_workers else _noop_context(),
    ):
        for group in merges["groups"]:
            output = run_group(
                group_id=group["id"],
                session_dir=state.session_dir,
                config=config,
                log=logger,
            )
            assert output is not None and output.exists(), (
                f"dust_spots.json was not written for {group['id']}"
            )

    dust_spots = load_dust_spots_json(state.session_dir)
    assert dust_spots is not None, "dust_spots.json not found after processing"
    assert {g["id"] for g in merges["groups"]} <= {g["id"] for g in dust_spots["groups"]}, (
        "not all hdr_merges groups are present in dust_spots.json"
    )

    for group in dust_spots["groups"]:
        for bracket in group["brackets"]:
            assert bracket["images"], (
                f"no images in bracket {bracket['index']} of {group['id']}"
            )
            for image in bracket["images"]:
                assert (Path(session_dir) / image["source_file"]).exists(), (
                    f"analysed source file not found: {image['source_file']}"
                )
                if remove and image["spots"]:
                    output_path = Path(session_dir) / image["relative_path"]
                    assert output_path.exists(), f"dust-free file not found: {output_path}"
                else:
                    assert image["relative_path"] is None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _noop_context:
    """Context manager that does nothing (used when mocks are disabled)."""

    def __enter__(self):
        return None

    def __exit__(self, *_):
        return False
