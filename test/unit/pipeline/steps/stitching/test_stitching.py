"""Unit tests for the stitching step (settings, image selection, review IO/HTML, adapter, ICE runner)."""

import json
import sys
from pathlib import Path

import pytest

from pipeline.current_images import SOURCE_DUST_REMOVAL, SOURCE_HDR_MIX, SOURCE_ORIGINAL
from pipeline.orchestrator import Orchestrator
from pipeline.state import SessionState, StepStatus
from pipeline.steps.stitching import adapter
from pipeline.steps.stitching.adapter import (
    PROJECTION_AUTO,
    PROJECTION_DEFAULT,
    PROJECTION_FROM_CONFIG,
    PROJECTION_FROM_REVIEW,
    prepare_group,
    run_group,
    select_inputs,
)
from pipeline.steps.stitching.ice_stitcher import (
    IceSettings,
    build_preview_job,
    build_stitch_job,
    normalize_projection,
    run_ice,
)
from pipeline.steps.stitching.stitch_review_html import generate_review_html
from pipeline.steps.stitching.stitching_io import (
    build_preview_entry,
    build_settings_group,
    load_stitch_settings,
    load_stitching_json,
    next_review_version,
    upsert_group_in_stitch_settings_json,
)


def _params(**overrides) -> dict:
    return {"ice_stitch_exe": "ice_stitch.exe", **overrides}


def _settings(tmp_path: Path, **overrides) -> IceSettings:
    return IceSettings.from_config(_params(**overrides), tmp_path)


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------


class TestIceSettings:
    def test_defaults_and_relative_exe_resolved_against_config_dir(self, tmp_path):
        settings = _settings(tmp_path)

        assert settings.exe == (tmp_path / "ice_stitch.exe").resolve()
        assert settings.projection is None
        assert settings.crop_mode == "crop"
        assert settings.jpeg_quality == 95
        assert settings.scale == 1.0
        assert settings.ice_dir is None
        assert settings.preview_projections == ("cylindrical", "spherical", "perspective")

    def test_empty_values_mean_not_set(self, tmp_path):
        settings = _settings(tmp_path, projection="", ice_dir="  ", crop_mode=None)

        assert settings.projection is None
        assert settings.ice_dir is None
        assert settings.crop_mode == "crop"

    def test_values_are_normalised(self, tmp_path):
        settings = _settings(
            tmp_path,
            projection="Transverse_Mercator",
            crop_mode="FILL",
            ice_dir="D:\\ICE",
            preview_projections=["Spherical", "spherical", "Fish-Eye"],
        )

        assert settings.projection == "transversemercator"
        assert settings.crop_mode == "fill"
        assert settings.ice_dir == "D:\\ICE"
        assert settings.preview_projections == ("spherical", "fisheye")

    def test_exe_must_be_configured(self, tmp_path):
        with pytest.raises(ValueError, match="ice_stitch_exe"):
            IceSettings.from_config({}, tmp_path)

    @pytest.mark.parametrize(
        "overrides",
        [{"crop_mode": "trim"}, {"projection": "equirectangular"}, {"jpeg_quality": 0}, {"jpeg_quality": 101}],
    )
    def test_invalid_values_are_rejected(self, tmp_path, overrides):
        with pytest.raises(ValueError):
            _settings(tmp_path, **overrides)

    def test_normalize_projection_none(self):
        assert normalize_projection(None) is None


class TestJobs:
    def test_stitch_job_without_projection_leaves_it_to_the_engine(self, tmp_path):
        settings = _settings(tmp_path, jpeg_quality=90, scale=0.5, crop_mode="none")

        job = build_stitch_job([Path("a.jpg"), Path("b.jpg")], settings, tmp_path / "out.jpg", None)

        assert "projection" not in job
        assert "previews" not in job
        assert job["images"] == ["a.jpg", "b.jpg"]
        assert (job["jpeg_quality"], job["scale"], job["crop_mode"]) == (90, 0.5, "none")
        assert job["output"] == str(tmp_path / "out.jpg")

    def test_stitch_job_with_projection_and_ice_dir(self, tmp_path):
        job = build_stitch_job([Path("a.jpg")], _settings(tmp_path, ice_dir="D:\\ICE"), tmp_path / "o.jpg", "spherical")

        assert job["projection"] == "spherical"
        assert job["ice_dir"] == "D:\\ICE"

    def test_preview_job_renders_the_full_extent_without_output(self, tmp_path):
        settings = _settings(tmp_path, crop_mode="fill", preview_scale=0.1, preview_projections=["spherical"])

        job = build_preview_job([Path("a.jpg")], settings, tmp_path / "preview")

        assert "output" not in job
        assert job["previews"] == {
            "projections": ["spherical"],
            "dir": str(tmp_path / "preview"),
            "scale": 0.1,
            "crop_mode": "none",
        }


# ---------------------------------------------------------------------------
# Image selection
# ---------------------------------------------------------------------------


def _touch(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x")
    return path


def _hdr_group(count: int = 2) -> dict:
    return {
        "id": "group_001",
        "type": "hdr+panorama",
        "brackets": [
            {
                "index": index,
                "shots": [
                    {"filename": f"{index}_under.jpg", "reference_shot": False},
                    {"filename": f"{index}_ref.jpg", "reference_shot": True},
                ],
            }
            for index in range(count)
        ],
    }


class TestSelectInputs:
    def test_dust_removed_image_wins_over_hdr_mix(self, tmp_path):
        _touch(tmp_path / "mix0.jpg")
        _touch(tmp_path / "mix1.jpg")
        _touch(tmp_path / "clean1.jpg")
        mixes = {"brackets": [{"index": 0, "relative_path": "mix0.jpg"}, {"index": 1, "relative_path": "mix1.jpg"}]}
        removal = {"images": [{"bracket_index": 1, "output": "clean1.jpg"}]}

        inputs = select_inputs(_hdr_group(), mixes, removal, tmp_path / "in", tmp_path)

        assert [(item.bracket_index, item.path.name, item.source) for item in inputs] == [
            (0, "mix0.jpg", SOURCE_HDR_MIX),
            (1, "clean1.jpg", SOURCE_DUST_REMOVAL),
        ]

    def test_hdr_bracket_without_mix_is_an_error(self, tmp_path):
        _touch(tmp_path / "mix0.jpg")
        mixes = {"brackets": [{"index": 0, "relative_path": "mix0.jpg"}]}

        with pytest.raises(ValueError, match="bracket 1 has no HDR mix output"):
            select_inputs(_hdr_group(), mixes, None, tmp_path / "in", tmp_path)

    def test_plain_panorama_uses_the_original_shots(self, tmp_path):
        group = {
            "id": "group_002",
            "type": "panorama",
            "brackets": [{"index": i, "shots": [{"filename": f"{i}.jpg"}]} for i in range(2)],
        }
        _touch(tmp_path / "in" / "0.jpg")
        _touch(tmp_path / "in" / "1.jpg")

        inputs = select_inputs(group, None, None, tmp_path / "in", tmp_path)

        assert [item.source for item in inputs] == [SOURCE_ORIGINAL] * 2
        assert [item.path.name for item in inputs] == ["0.jpg", "1.jpg"]

    def test_missing_file_is_an_error(self, tmp_path):
        mixes = {"brackets": [{"index": i, "relative_path": f"mix{i}.jpg"} for i in range(2)]}

        with pytest.raises(FileNotFoundError, match="bracket 0"):
            select_inputs(_hdr_group(), mixes, None, tmp_path / "in", tmp_path)

    def test_single_image_is_not_a_panorama(self, tmp_path):
        _touch(tmp_path / "mix0.jpg")
        mixes = {"brackets": [{"index": 0, "relative_path": "mix0.jpg"}]}

        with pytest.raises(ValueError, match="at least 2 images"):
            select_inputs(_hdr_group(count=1), mixes, None, tmp_path / "in", tmp_path)


# ---------------------------------------------------------------------------
# Settings JSON and review page
# ---------------------------------------------------------------------------


def _settings_group(group_id: str = "group_001", selected: str = "cylindrical") -> dict:
    previews = [
        build_preview_entry(
            name, f"10_stitching/{group_id}/preview/preview_{name}.jpg", [1000, 400], [10, 20, 900, 300], 0.2
        )
        for name in ("cylindrical", "spherical")
    ]
    return build_settings_group(group_id, "panorama", "Rotation3D", "cylindrical", selected, previews)


class TestStitchSettingsIo:
    def test_missing_settings(self, tmp_path):
        assert load_stitch_settings(tmp_path) == (None, None)

    def test_upsert_keeps_other_groups_sorted(self, tmp_path):
        upsert_group_in_stitch_settings_json(tmp_path, {"session_id": "s"}, _settings_group("group_002"))
        upsert_group_in_stitch_settings_json(tmp_path, {"session_id": "s"}, _settings_group("group_001"))
        upsert_group_in_stitch_settings_json(tmp_path, {"session_id": "s"}, _settings_group("group_002", "spherical"))

        settings, reviewed = load_stitch_settings(tmp_path)

        assert reviewed is None
        assert [(group["id"], group["projection"]) for group in settings["groups"]] == [
            ("group_001", "cylindrical"),
            ("group_002", "spherical"),
        ]

    def test_latest_reviewed_projection_is_applied(self, tmp_path):
        upsert_group_in_stitch_settings_json(tmp_path, {}, _settings_group("group_001"))
        upsert_group_in_stitch_settings_json(tmp_path, {}, _settings_group("group_002"))
        for version, projection in ((1, "spherical"), (2, "spherical")):
            reviewed = {"version": 1, "groups": [{"id": "group_001", "projection": projection}]}
            (tmp_path / f"10_stitching_settings_{version:03d}.json").write_text(json.dumps(reviewed))

        settings, reviewed_file = load_stitch_settings(tmp_path)

        assert reviewed_file == "10_stitching_settings_002.json"
        assert settings["groups"][0]["projection"] == "spherical"
        assert settings["groups"][1]["projection"] == "cylindrical"
        assert next_review_version(tmp_path) == 3

    def test_reviewed_projection_without_preview_is_ignored(self, tmp_path):
        upsert_group_in_stitch_settings_json(tmp_path, {}, _settings_group())
        reviewed = {"version": 1, "groups": [{"id": "group_001", "projection": "fisheye"}]}
        (tmp_path / "10_stitching_settings_001.json").write_text(json.dumps(reviewed))

        settings, _ = load_stitch_settings(tmp_path)

        assert settings["groups"][0]["projection"] == "cylindrical"

    def test_unsupported_version_is_rejected(self, tmp_path):
        (tmp_path / "10_stitching_settings.json").write_text(json.dumps({"version": 99, "groups": []}))

        with pytest.raises(ValueError, match="version"):
            load_stitch_settings(tmp_path)


class TestReviewHtml:
    def test_page_embeds_the_settings_and_export_name(self, tmp_path):
        settings = {"session_id": "s1", "groups": [_settings_group()]}

        html_path = generate_review_html(settings, tmp_path / "review.html", next_version=3)
        html = html_path.read_text(encoding="utf-8")

        assert "10_stitching_settings_003.json" in html
        assert "10_stitching/group_001/preview/preview_spherical.jpg" in html
        assert "__DATA__" not in html and "__EXPORT_FILENAME__" not in html

    def test_names_cannot_close_the_script_block(self, tmp_path):
        group = _settings_group()
        group["id"] = "</script><b>"

        html = generate_review_html({"session_id": "s", "groups": [group]}, tmp_path / "r.html", 1).read_text("utf-8")

        assert html.count("</script>") == 1


# ---------------------------------------------------------------------------
# Adapter (the engine is faked)
# ---------------------------------------------------------------------------


class FakeIce:
    """Stands in for ``run_ice``: writes the files the exe would and records the jobs."""

    def __init__(self, default_projection: str = "Spherical", previews: bool = True):
        self.jobs: list[dict] = []
        self.default_projection = default_projection
        self.previews = previews

    def __call__(self, settings, job, work_dir, name, log=None):
        self.jobs.append(job)
        if "previews" in job:
            renders = []
            for projection in job["previews"]["projections"] if self.previews else []:
                path = _touch(Path(job["previews"]["dir"]) / f"preview_{projection}.jpg")
                renders.append(
                    {
                        "path": str(path),
                        "projection": projection.capitalize(),
                        "projected_size": [1000, 400],
                        "auto_crop_rect": [10, 20, 900, 300],
                        "scale": job["previews"]["scale"],
                    }
                )
            return {
                "ok": True,
                "motion_model": "Rotation3D",
                "default_projection": self.default_projection,
                "previews": renders,
            }
        _touch(Path(job["output"]))
        return {
            "ok": True,
            "motion_model": "Rotation3D",
            "aligned_count": len(job["images"]),
            "output": {
                "path": job["output"],
                "projection": (job.get("projection") or self.default_projection).capitalize(),
                "crop_mode": job["crop_mode"],
                "scale": job["scale"],
                "export_rect": [10, 20, 900, 300],
            },
            "warnings": ["only a warning"],
            "timings_sec": {"total": 1.0},
        }


@pytest.fixture
def session(tmp_path):
    """Session with a 2-image plain panorama group whose originals exist."""
    input_dir = tmp_path / "input"
    session_dir = tmp_path / "session"
    for name in ("a.jpg", "b.jpg"):
        _touch(input_dir / name)
    session_dir.mkdir()
    groups = {
        "version": 2,
        "session_id": "s1",
        "input_dir": str(input_dir),
        "groups": [
            {
                "id": "group_001",
                "type": "panorama",
                "capture_source": "terrestrial",
                "brackets": [
                    {"index": i, "shots": [{"filename": name, "reference_shot": True}]}
                    for i, name in enumerate(("a.jpg", "b.jpg"))
                ],
            }
        ],
    }
    (session_dir / "01_grouping_001.json").write_text(json.dumps(groups))
    return session_dir


@pytest.fixture
def config(tmp_path):
    return {"__config_dir__": str(tmp_path), "steps": {"stitching": _params(), "grouping": {"exitool_exe": "exiftool"}}}


@pytest.fixture
def fake_ice(monkeypatch):
    fake = FakeIce()
    monkeypatch.setattr(adapter, "run_ice", fake)
    monkeypatch.setattr(adapter, "copy_exif_tags", lambda *args, **kwargs: True)
    return fake


class TestPrepareGroup:
    def test_previews_default_to_the_engines_projection_and_page_is_written(self, session, config, fake_ice):
        path = prepare_group("group_001", session, config)

        settings, reviewed = load_stitch_settings(session)
        group = settings["groups"][0]
        assert path == session / "10_stitching_settings.json"
        assert reviewed is None
        assert (group["projection"], group["default_projection"]) == ("spherical", "spherical")
        assert [preview["projection"] for preview in group["previews"]] == ["cylindrical", "spherical", "perspective"]
        assert group["previews"][0]["relative_path"] == "10_stitching/group_001/preview/preview_cylindrical.jpg"
        assert group["previews"][0]["crop_rect"] == [10, 20, 900, 300]
        assert "10_stitching_settings_001.json" in (session / "10_stitching_review.html").read_text("utf-8")

    def test_default_outside_the_previews_falls_back_to_the_first(self, session, config, fake_ice):
        fake_ice.default_projection = "Mercator"

        prepare_group("group_001", session, config)

        assert load_stitch_settings(session)[0]["groups"][0]["projection"] == "cylindrical"

    def test_no_previews_means_no_choice(self, session, config, fake_ice):
        fake_ice.previews = False

        assert prepare_group("group_001", session, config) is None
        assert load_stitch_settings(session) == (None, None)
        assert not (session / "10_stitching_review.html").exists()

    def test_unknown_group(self, session, config, fake_ice):
        with pytest.raises(ValueError, match="group_009"):
            prepare_group("group_009", session, config)


class TestRunGroup:
    def test_without_review_the_engine_chooses(self, session, config, fake_ice):
        path = run_group("group_001", session, config)

        group = load_stitching_json(session)["groups"][0]
        job = fake_ice.jobs[0]
        assert path == session / "10_stitching.json"
        assert "projection" not in job
        assert job["output"] == str(session / "10_stitching" / "group_001" / "group_001_panorama.jpg")
        assert [Path(image).name for image in job["images"]] == ["a.jpg", "b.jpg"]
        assert group["projection_source"] == PROJECTION_AUTO
        assert group["relative_path"] == "10_stitching/group_001/group_001_panorama.jpg"
        assert (group["width"], group["height"]) == (900, 300)
        assert group["warnings"] == ["only a warning"]
        assert [image["source"] for image in group["images"]] == [SOURCE_ORIGINAL] * 2

    def test_previews_default_is_used_when_not_reviewed(self, session, config, fake_ice):
        prepare_group("group_001", session, config)

        run_group("group_001", session, config)

        assert fake_ice.jobs[-1]["projection"] == "spherical"
        group = load_stitching_json(session)["groups"][0]
        assert (group["projection"], group["projection_source"]) == ("spherical", PROJECTION_DEFAULT)

    def test_reviewed_projection_is_used(self, session, config, fake_ice):
        prepare_group("group_001", session, config)
        reviewed = {"version": 1, "groups": [{"id": "group_001", "projection": "perspective"}]}
        (session / "10_stitching_settings_001.json").write_text(json.dumps(reviewed))

        run_group("group_001", session, config)

        assert fake_ice.jobs[-1]["projection"] == "perspective"
        group = load_stitching_json(session)["groups"][0]
        assert group["projection_source"] == PROJECTION_FROM_REVIEW
        assert group["settings_file"] == "10_stitching_settings_001.json"

    def test_configured_projection_wins_over_the_review(self, session, config, fake_ice):
        prepare_group("group_001", session, config)
        config["steps"]["stitching"]["projection"] = "cylindrical"

        run_group("group_001", session, config)

        assert fake_ice.jobs[-1]["projection"] == "cylindrical"
        assert load_stitching_json(session)["groups"][0]["projection_source"] == PROJECTION_FROM_CONFIG

    def test_metadata_is_copied_from_the_first_original(self, session, config, fake_ice, monkeypatch):
        copies = []
        monkeypatch.setattr(
            adapter, "copy_exif_tags", lambda source, target, *args, **kwargs: copies.append((source, target))
        )

        run_group("group_001", session, config)

        assert [(source.name, target.name) for source, target in copies] == [("a.jpg", "group_001_panorama.jpg")]

    def test_engine_failure_propagates(self, session, config, monkeypatch):
        def failing(*args, **kwargs):
            raise RuntimeError("ICE stitching failed: only 1 of 2 images could be aligned")

        monkeypatch.setattr(adapter, "run_ice", failing)

        with pytest.raises(RuntimeError, match="could be aligned"):
            run_group("group_001", session, config)
        assert load_stitching_json(session) is None


# ---------------------------------------------------------------------------
# run_ice with a scripted stand-in for the exe
# ---------------------------------------------------------------------------


@pytest.mark.skipif(sys.platform != "win32", reason="the stand-in exe is a .cmd file")
class TestRunIce:
    def _exe(self, tmp_path: Path, body: str) -> IceSettings:
        script = tmp_path / "fake_ice.cmd"
        script.write_text("@echo off\r\n" + body, encoding="utf-8")
        return _settings(tmp_path, ice_stitch_exe=str(script), task_timeout_sec=60)

    def test_result_is_returned_and_stderr_logged(self, tmp_path):
        settings = self._exe(tmp_path, 'echo [align] done in 1.0 s 1>&2\r\necho {"ok":true,"warnings":[]}> "%~2"\r\n')

        result = run_ice(settings, {"images": ["a", "b"]}, tmp_path / "work", "stitch")

        assert result["ok"]
        assert "[align] done" in (tmp_path / "work" / "stitch.log").read_text()
        assert json.loads((tmp_path / "work" / "stitch_job.json").read_text())["images"] == ["a", "b"]

    def test_reported_error_is_raised(self, tmp_path):
        settings = self._exe(tmp_path, 'echo {"ok":false,"error":"only 1 of 2 images aligned"}> "%~2"\r\nexit /b 1\r\n')

        with pytest.raises(RuntimeError, match="only 1 of 2 images aligned"):
            run_ice(settings, {"images": ["a", "b"]}, tmp_path / "work", "stitch")

    def test_crash_without_result_is_raised(self, tmp_path):
        settings = self._exe(tmp_path, "exit /b 3\r\n")

        with pytest.raises(RuntimeError, match="exited with code 3"):
            run_ice(settings, {"images": ["a", "b"]}, tmp_path / "work", "stitch")

    def test_stale_result_is_not_trusted(self, tmp_path):
        settings = self._exe(tmp_path, "exit /b 0\r\n")
        work = tmp_path / "work"
        work.mkdir()
        (work / "stitch_result.json").write_text('{"ok": true}')

        with pytest.raises(RuntimeError, match="without a result"):
            run_ice(settings, {"images": ["a", "b"]}, work, "stitch")

    def test_missing_exe(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="dotnet build"):
            run_ice(_settings(tmp_path), {"images": []}, tmp_path / "work", "stitch")


# ---------------------------------------------------------------------------
# Orchestrator wiring
# ---------------------------------------------------------------------------


def _orchestrator(tmp_path: Path, stitch_params: dict) -> tuple[Orchestrator, SessionState]:
    state = SessionState(workspace=tmp_path / "workspace", session_id="s1")
    state.add_group("pano", ["a.jpg", "b.jpg"], "panorama")
    state.add_group("single", ["c.jpg"], "single")
    orchestrator = Orchestrator(state, {"steps": {"stitching": stitch_params}}, tmp_path / "output")
    return orchestrator, state


class TestOrchestrator:
    def test_projection_review_is_skipped_when_the_config_fixes_the_projection(self, tmp_path):
        orchestrator, state = _orchestrator(tmp_path, {"projection": "spherical"})

        orchestrator._dispatch_step(state.get_group("pano"), "stitch_prepare")

        assert state.get_step_status("pano", "stitch_prepare") == StepStatus.SKIPPED

    def test_non_panoramas_are_not_stitched(self, tmp_path):
        orchestrator, state = _orchestrator(tmp_path, {})

        for step in ("stitch_prepare", "stitch"):
            orchestrator._dispatch_step(state.get_group("single"), step)

        assert state.get_step_status("single", "stitch_prepare") == StepStatus.SKIPPED
        assert state.get_step_status("single", "stitch") == StepStatus.SKIPPED

    def test_review_is_pending_until_the_group_is_stitched(self, tmp_path):
        orchestrator, state = _orchestrator(tmp_path, {})
        assert not orchestrator._stitch_review_pending()

        state.step_done("pano", "stitch_prepare", output="settings.json")
        assert orchestrator._stitch_review_pending()

        state.step_done("pano", "stitch", output="10_stitching.json")
        assert not orchestrator._stitch_review_pending()
