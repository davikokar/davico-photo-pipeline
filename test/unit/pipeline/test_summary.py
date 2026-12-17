"""Unit tests for the session summary (00_summary.json) and the current-image resolver."""

import json
from pathlib import Path

from pipeline.current_images import (
    SOURCE_DUST_REMOVAL,
    SOURCE_HDR_MIX,
    SOURCE_ORIGINAL,
    resolve_current_images,
)
from pipeline.orchestrator import Orchestrator
from pipeline.state import PIPELINE_STEPS, SessionState, StepStatus
from pipeline.summary import (
    STATUS_DONE,
    STATUS_FAILED,
    STATUS_IN_PROGRESS,
    STATUS_RUNNING,
    STATUS_WAITING_REVIEW,
    SUMMARY_FILENAME,
    build_summary,
    format_summary,
    write_summary,
)


def _bracket(index: int, shots: int = 1) -> dict:
    return {
        "index": index,
        "shots": [{"filename": f"{index}_{shot}.jpg", "reference_shot": shot == shots // 2} for shot in range(shots)],
    }


def _state(tmp_path: Path) -> SessionState:
    """Session with a confirmed grouping: an HDR panorama of 2 brackets and a single shot."""
    state = SessionState(workspace=tmp_path, session_id="s1", input_dir=str(tmp_path / "in"))
    state.add_group("hdr_pano", ["0_0.jpg", "0_1.jpg", "0_2.jpg", "1_0.jpg", "1_1.jpg", "1_2.jpg"], "hdr+panorama")
    state.add_group("single", ["0_0.jpg"], "single")
    state.get_group("hdr_pano")["brackets"] = [_bracket(0, 3), _bracket(1, 3)]
    state.get_group("single")["brackets"] = [_bracket(0)]
    for group_id in ("hdr_pano", "single"):
        state.step_done(group_id, "grouping")
    state.confirm_grouping()
    return state


def _write(session_dir: Path, name: str, groups: list[dict]) -> None:
    (session_dir / name).write_text(json.dumps({"version": 1, "groups": groups}), encoding="utf-8")


def _group(summary: dict, group_id: str) -> dict:
    return next(group for group in summary["groups"] if group["id"] == group_id)


def _finish_all(state: SessionState, group_id: str, skipped: tuple[str, ...] = ()) -> None:
    for step in PIPELINE_STEPS:
        if step in skipped:
            state.step_skip(group_id, step, reason=f"{step} not needed")
        else:
            state.step_done(group_id, step)


# ---------------------------------------------------------------------------
# Current-image resolver
# ---------------------------------------------------------------------------


class TestResolveCurrentImages:
    def test_dust_removal_wins_over_hdr_mix(self, tmp_path):
        """Bracket 1 was cleaned, bracket 0 only mixed."""
        group = {"type": "hdr", "brackets": [_bracket(0, 3), _bracket(1, 3)]}
        mixes = {"brackets": [{"index": 0, "relative_path": "m0.jpg"}, {"index": 1, "relative_path": "m1.jpg"}]}
        removal = {"images": [{"bracket_index": 1, "output": "c1.jpg"}]}

        images = resolve_current_images(group, mixes, removal, tmp_path / "in", tmp_path)

        assert [(image.bracket_index, image.path.name, image.source) for image in images] == [
            (0, "m0.jpg", SOURCE_HDR_MIX),
            (1, "c1.jpg", SOURCE_DUST_REMOVAL),
        ]

    def test_unmixed_hdr_bracket_has_no_image(self, tmp_path):
        images = resolve_current_images({"type": "hdr", "brackets": [_bracket(0, 3)]}, None, None, tmp_path, tmp_path)

        assert (images[0].path, images[0].source) == (None, None)

    def test_non_hdr_falls_back_to_the_reference_shot(self, tmp_path):
        """Without a reference flag the middle shot is used."""
        bracket = {"index": 0, "shots": [{"filename": "a.jpg"}, {"filename": "b.jpg"}, {"filename": "c.jpg"}]}

        images = resolve_current_images({"type": "single", "brackets": [bracket]}, None, None, tmp_path, tmp_path)

        assert (images[0].path, images[0].source) == (tmp_path / "b.jpg", SOURCE_ORIGINAL)

    def test_group_without_brackets(self, tmp_path):
        """Groups auto-detected but not yet reviewed have no bracket structure in the state."""
        assert resolve_current_images({"type": "single"}, None, None, tmp_path, tmp_path) == []


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------


class TestGroupStatus:
    def test_unconfirmed_grouping_waits_for_the_grouping_review(self, tmp_path):
        state = SessionState(workspace=tmp_path, session_id="s1")
        state.add_group("g", ["a.jpg"], "single")

        group = _group(build_summary(state), "g")

        assert (group["status"], group["review_page"]) == (STATUS_WAITING_REVIEW, "01_grouping_review.html")

    def test_in_progress_reports_last_and_next_step(self, tmp_path):
        """Skipped steps are neither the last step nor the next one."""
        state = _state(tmp_path)
        state.step_skip("single", "raw_to_jpg", reason="no RAW conversions")

        group = _group(build_summary(state), "single")

        assert group["status"] == STATUS_IN_PROGRESS
        assert (group["last_step"], group["last_step_folder"]) == ("grouping", "01_grouping")
        assert group["next_step"] == "align"
        assert group["steps_skipped"] == {"raw_to_jpg": "no RAW conversions"}

    def test_review_gate_sets_waiting_review(self, tmp_path):
        state = _state(tmp_path)
        state.step_done("hdr_pano", "sensor_dust")

        group = _group(build_summary(state), "hdr_pano")

        assert (group["status"], group["review_page"]) == (STATUS_WAITING_REVIEW, "08_dust_detection_review.html")

    def test_running_and_failed(self, tmp_path):
        state = _state(tmp_path)
        state.step_start("hdr_pano", "hdr_merge")
        state.step_failed("single", "sensor_dust", error="model missing")

        summary = build_summary(state)

        assert _group(summary, "hdr_pano")["status"] == STATUS_RUNNING
        failed = _group(summary, "single")
        assert failed["status"] == STATUS_FAILED
        assert failed["error"] == {"step": "sensor_dust", "message": "model missing"}

    def test_done_when_every_step_is_done_or_skipped(self, tmp_path):
        state = _state(tmp_path)
        _finish_all(state, "single", skipped=("stitch_prepare", "stitch", "geometry", "crop"))

        summary = build_summary(state)
        group = _group(summary, "single")

        assert group["status"] == STATUS_DONE
        assert group["last_step"] == "cleanup"
        assert group["next_step"] is None
        assert summary["status_counts"] == {STATUS_IN_PROGRESS: 1, STATUS_DONE: 1}


class TestImages:
    def test_latest_images_follow_the_completed_steps(self, tmp_path):
        state = _state(tmp_path)
        session = state.session_dir
        _write(session, "07_hdr_mixing.json", [
            {"id": "hdr_pano", "brackets": [{"index": 0, "relative_path": "07_hdr_mixing/m0.tif"},
                                            {"index": 1, "relative_path": "07_hdr_mixing/m1.tif"}]},
        ])
        _write(session, "09_dust_removal.json", [
            {"id": "hdr_pano", "images": [{"bracket_index": 0, "output": "09_dust_removal/c0.tif"}]},
        ])
        state.step_done("hdr_pano", "hdr_results_mixer")

        images = _group(build_summary(state), "hdr_pano")["current_images"]

        # dust_removal is not done in the state: its stale results are ignored
        assert images == [
            {"bracket_index": 0, "path": "07_hdr_mixing/m0.tif", "from": SOURCE_HDR_MIX},
            {"bracket_index": 1, "path": "07_hdr_mixing/m1.tif", "from": SOURCE_HDR_MIX},
        ]

        state.step_done("hdr_pano", "dust_removal")

        images = _group(build_summary(state), "hdr_pano")["current_images"]
        assert images[0] == {"bracket_index": 0, "path": "09_dust_removal/c0.tif", "from": SOURCE_DUST_REMOVAL}

    def test_originals_are_absolute_and_unmixed_hdr_is_null(self, tmp_path):
        state = _state(tmp_path)

        summary = build_summary(state)

        assert _group(summary, "single")["current_images"] == [
            {"bracket_index": 0, "path": (tmp_path / "in" / "0_0.jpg").as_posix(), "from": SOURCE_ORIGINAL}
        ]
        assert [image["path"] for image in _group(summary, "hdr_pano")["current_images"]] == [None, None]

    def test_panorama_once_stitched(self, tmp_path):
        state = _state(tmp_path)
        _write(state.session_dir, "10_stitching.json", [
            {"id": "hdr_pano", "relative_path": "10_stitching/hdr_pano/hdr_pano_panorama.jpg"},
        ])
        assert _group(build_summary(state), "hdr_pano")["panorama"] is None

        state.step_done("hdr_pano", "stitch")

        group = _group(build_summary(state), "hdr_pano")
        assert group["panorama"] == "10_stitching/hdr_pano/hdr_pano_panorama.jpg"
        assert group["last_step_folder"] == "10_stitching"


class TestWriteAndFormat:
    def test_write_replaces_the_file(self, tmp_path):
        state = _state(tmp_path)

        write_summary(state)
        state.step_done("single", "raw_to_jpg")
        write_summary(state)

        written = json.loads((state.session_dir / SUMMARY_FILENAME).read_text("utf-8"))
        assert _group(written, "single")["last_step"] == "raw_to_jpg"
        assert not list(state.session_dir.glob("*.tmp"))

    def test_format_lists_groups_and_pending_reviews(self, tmp_path):
        state = _state(tmp_path)
        state.step_done("hdr_pano", "stitch_prepare")

        text = format_summary(build_summary(state))

        assert "hdr_pano" in text and "single" in text
        assert "Pending review: 10_stitching_review.html" in text


class TestOrchestratorWiring:
    def test_summary_follows_every_state_change(self, tmp_path):
        state = _state(tmp_path)
        orchestrator = Orchestrator(state, {}, tmp_path / "output")
        summary_path = state.session_dir / SUMMARY_FILENAME

        orchestrator._dispatch_step(state.get_group("single"), "geometry")

        group = _group(json.loads(summary_path.read_text("utf-8")), "single")
        assert group["steps_skipped"] == {"geometry": "not implemented yet"}

    def test_broken_step_results_do_not_break_the_pipeline(self, tmp_path):
        state = _state(tmp_path)
        Orchestrator(state, {}, tmp_path / "output")
        (state.session_dir / "07_hdr_mixing.json").write_text("{not json", encoding="utf-8")

        state.step_done("single", "raw_to_jpg")

        assert state.get_step_status("single", "raw_to_jpg") == StepStatus.DONE
