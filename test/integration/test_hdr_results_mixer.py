"""Integration tests for the HDR results mixer (real images, SegFormer sky detection).

Run ``test_hdr_mix_prepare_integration`` first, open ``07_hdr_mixing_review.html`` in the
session directory, export ``07_hdr_mixing_settings_NNN.json`` into it, then run
``test_hdr_results_mixer_integration`` to mix with the reviewed opacities.
"""

from pathlib import Path

import pytest

from pipeline.steps.hdr.hdr_results_mixer.adapter import REVIEW_HTML_FILENAME, prepare_group, run_group
from pipeline.steps.hdr.hdr_results_mixer.hdr_mixes_io import load_hdr_mixes_json
from pipeline.steps.hdr.hdr_results_mixer.mix_settings_io import load_mix_settings
from pipeline.steps.hdr.merger.hdr_merges_io import load_hdr_merges_json
from pipeline.utils.logger import get_logger
from run import DEFAULT_CONFIG, load_config

logger = get_logger("integration_test")

SESSION_DIR = "C:\\Temp\\pipeline_tests\\output\\20261211_155025"


@pytest.mark.parametrize("sky_method", ["hybrid"])
@pytest.mark.parametrize("session_dir", [SESSION_DIR])
def test_hdr_mix_prepare_integration(session_dir, sky_method):
    """Requires 05_hdr_merging.json (and optionally 06_hdr_ghost_removal.json) in session_dir."""
    config = load_config(DEFAULT_CONFIG)
    config["steps"]["hdr"]["hdr_results_mixer"]["sky_detection"]["method"] = sky_method
    session_dir = Path(session_dir)

    merges = load_hdr_merges_json(session_dir)
    assert merges is not None, "05_hdr_merging.json not found in session directory"

    for group in merges["groups"]:
        output = prepare_group(group_id=group["id"], session_dir=session_dir, config=config, log=logger)
        assert output is not None and output.exists(), f"07_hdr_mixing_settings.json was not written for {group['id']}"

    assert (session_dir / REVIEW_HTML_FILENAME).exists()
    settings, _ = load_mix_settings(session_dir)
    for group in settings["groups"]:
        for bracket in group["brackets"]:
            for layer in bracket["layers"]:
                assert (session_dir / layer["preview"]).exists()
            if bracket["sky_mask"] is not None:
                logger.info(
                    "%s bracket %d: sky fraction %.3f",
                    group["id"], bracket["index"], bracket["sky_mask"]["sky_fraction"],
                )


@pytest.mark.parametrize("session_dir", [SESSION_DIR])
def test_hdr_results_mixer_integration(session_dir):
    """Requires 07_hdr_mixing_settings.json (from the prepare test) in session_dir."""
    config = load_config(DEFAULT_CONFIG)
    session_dir = Path(session_dir)

    settings, reviewed_file = load_mix_settings(session_dir)
    assert settings is not None, "07_hdr_mixing_settings.json not found — run the prepare test first"
    logger.info("mixing with %s", reviewed_file or "default opacities")

    for group in settings["groups"]:
        output = run_group(group_id=group["id"], session_dir=session_dir, config=config, log=logger)
        assert output is not None and output.exists(), f"07_hdr_mixing.json was not written for {group['id']}"

    mixes = load_hdr_mixes_json(session_dir)
    for group in mixes["groups"]:
        for bracket in group["brackets"]:
            assert (session_dir / bracket["relative_path"]).exists()
