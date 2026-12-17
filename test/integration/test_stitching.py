"""Integration tests for the stitching adapter (runs the real ice_stitch.exe on a session)."""

from pathlib import Path

import pytest

from pipeline.steps.grouping.groups_io import load_latest_groups_json
from pipeline.steps.stitching.adapter import REVIEW_HTML_FILENAME, prepare_group, run_group
from pipeline.steps.stitching.ice_stitcher import IceSettings
from pipeline.steps.stitching.stitching_io import load_stitch_settings, load_stitching_json
from pipeline.utils.logger import get_logger
from run import DEFAULT_CONFIG, load_config

logger = get_logger("integration_test")

PANORAMA_TYPES = ("panorama", "hdr+panorama")


def _panorama_ids(session_dir: Path) -> list[str]:
    groups = load_latest_groups_json(session_dir)["groups"]
    return [group["id"] for group in groups if group["type"] in PANORAMA_TYPES]


@pytest.fixture
def config():
    config = load_config(DEFAULT_CONFIG)
    exe = IceSettings.from_config(config["steps"]["stitching"], Path(config["__config_dir__"])).exe
    if not exe.is_file():
        pytest.skip(f"{exe} not built — run: dotnet build -c Release spikes/ice_stitch/IceStitch")
    return config


@pytest.mark.parametrize("session_dir", ["C:\\Temp\\pipeline_tests\\output\\20261214_101209"])
def test_stitch_prepare_integration(session_dir, config):
    """Requires the outputs of the HDR mixing (and dust removal) steps for the panorama groups in session_dir.

    Renders the projection previews and the review page; the projection in the config must be null.
    """
    session_dir = Path(session_dir)
    assert not config["steps"]["stitching"].get("projection"), "steps.stitching.projection is set — no review is needed"
    group_ids = _panorama_ids(session_dir)
    if not group_ids:
        pytest.skip("no panorama group in the session")

    for group_id in group_ids:
        assert prepare_group(group_id, session_dir, config, log=logger) is not None

    settings, _ = load_stitch_settings(session_dir)
    assert (session_dir / REVIEW_HTML_FILENAME).exists()
    for group in settings["groups"]:
        assert group["projection"] in {preview["projection"] for preview in group["previews"]}
        for preview in group["previews"]:
            assert (session_dir / preview["relative_path"]).exists(), f"preview missing: {preview['relative_path']}"


@pytest.mark.parametrize("session_dir", ["C:\\Temp\\pipeline_tests\\output\\20261214_101209"])
def test_stitch_integration(session_dir, config):
    """Stitches each panorama group with the reviewed projection (the default selection if none was exported)."""
    session_dir = Path(session_dir)
    group_ids = _panorama_ids(session_dir)
    if not group_ids:
        pytest.skip("no panorama group in the session")

    for group_id in group_ids:
        run_group(group_id, session_dir, config, log=logger)

    for group in load_stitching_json(session_dir)["groups"]:
        panorama = session_dir / group["relative_path"]
        assert panorama.exists(), f"panorama missing: {group['relative_path']}"
        logger.info(
            "%s: %dx%d %s (%s), %d image(s)",
            group["id"],
            group["width"],
            group["height"],
            group["projection"],
            group["projection_source"],
            len(group["images"]),
        )
