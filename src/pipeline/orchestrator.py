"""
Pipeline orchestrator.

Coordinates execution of all steps across all groups,
manages review points, and handles errors.
"""

from pathlib import Path
from typing import Callable

from pipeline.artifacts import DUST_REMOVAL
from pipeline.state import SessionState, StepStatus, PIPELINE_STEPS
from pipeline.summary import SUMMARY_FILENAME, write_summary
from pipeline.utils.logger import get_logger, step_logger

logger = get_logger(__name__)

HDR_GROUP_TYPES = ("hdr", "hdr+panorama")
PANORAMA_GROUP_TYPES = ("panorama", "hdr+panorama")


# ---------------------------------------------------------------------------
# Review point helpers
# ---------------------------------------------------------------------------


def _ask(prompt: str, choices: list[str] = ["y", "n"]) -> str:
    """Simple CLI prompt. Returns lowercased user input."""
    opts = "/".join(choices)
    while True:
        answer = input(f"\n{prompt} [{opts}]: ").strip().lower()
        if answer in choices:
            return answer
        print(f"  Please enter one of: {opts}")


def _review_grouping(state: SessionState) -> str:
    """Show the current groups and ask for confirmation. Returns 'y', 'n' or 'r'."""
    from pipeline.steps.grouping.groups_io import REVIEW_HTML_FILENAME

    print("\n" + "─" * 60)
    print("REVIEW POINT — Grouping")
    print("─" * 60)
    for g in state.all_groups():
        print(f"\n  {g['id']}  type={g['type']}  source={g.get('capture_source')}")
        for f in g["files"]:
            print(f"    · {f}")
    print(f"\n  Review page: {state.session_dir / REVIEW_HTML_FILENAME}")
    print("  To correct: export a new 01_grouping_NNN.json into the session dir, then answer 'r'.")
    return _ask("Proceed with these groups? (y = continue, n = stop, r = reload)", ["y", "n", "r"])


def _review_hdr(state: SessionState) -> bool:
    """After HDR merge, show any ghost warnings from AI review notes."""
    print("\n" + "─" * 60)
    print("REVIEW POINT — HDR merge complete")
    print("─" * 60)
    warnings = []
    for g in state.all_groups():
        notes = [n for n in g.get("notes", []) if "ghost" in n["text"].lower()]
        if notes:
            warnings.append((g["id"], notes))

    if warnings:
        print("\n  ⚠️  Ghost warnings detected:")
        for gid, notes in warnings:
            for n in notes:
                print(f"    [{gid}] {n['text']}")
    else:
        print("\n  ✅ No ghost issues detected.")

    dust_review = state.session_dir / f"{DUST_REMOVAL}_review.html"
    if dust_review.exists():
        print(f"\n  Dust removal review: {dust_review}")

    return _ask("Continue to next steps?") == "y"


def _review_final(state: SessionState, output_dir: Path) -> bool:
    """Final review before closing session."""
    done = [
        g
        for g in state.all_groups()
        if all(
            s["status"] in (StepStatus.DONE, StepStatus.SKIPPED)
            for s in g["steps"].values()
        )
    ]
    print("\n" + "─" * 60)
    print("REVIEW POINT — Pipeline complete")
    print("─" * 60)
    print(f"\n  {len(done)} image(s) ready in: {output_dir}")
    for g in done:
        final = g["steps"]["cleanup"]["output"] or g["steps"]["color"]["output"]
        print(f"    · {final}")
    return _ask("Mark session as finished?") == "y"


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------


class Orchestrator:
    """
    Runs the full pipeline for a session.

    Steps are defined as methods named `_run_<stepname>`.
    Each method receives a group dict and the session state,
    and is responsible for calling state.step_start / step_done / step_failed.
    """

    def __init__(self, state: SessionState, config: dict, output_dir: Path):
        self.state = state
        self.config = config
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Attach file logger to session log dir
        self.logger = get_logger(
            "orchestrator",
            log_file=state.log_dir / "pipeline.log",
        )

        state.on_save = self._write_summary
        self._write_summary()

    def _write_summary(self):
        """Refresh 00_summary.json; never let the overview break the pipeline."""
        try:
            write_summary(self.state)
        except (OSError, ValueError, KeyError) as e:
            self.logger.warning(f"Could not write {SUMMARY_FILENAME}: {e}")

    # ------------------------------------------------------------------
    # Public entry points
    # ------------------------------------------------------------------

    def run(self):
        """Run full pipeline from current state (skips already-done steps)."""
        self.logger.info("Pipeline started")

        # STEP: grouping (special — produces the groups themselves)
        if not self._grouping_done():
            self._run_grouping()

        if not self.state.grouping_confirmed and not self._confirm_grouping():
            self.logger.warning("User stopped after grouping review — use `resume` to continue")
            return

        # Process each group through the remaining steps
        for group in self.state.all_groups():
            self._process_group(group)

        if self._hdr_mix_pending() and not self._confirm_hdr_mix():
            self.logger.warning("User stopped at HDR mix review — use `resume` to continue")
            return

        for group in self.state.all_groups():
            self._process_group_after_mix_review(group)

        if self._dust_review_pending() and not self._confirm_dust_review():
            self.logger.warning("User stopped at dust review — use `resume` to continue")
            return

        for group in self.state.all_groups():
            self._process_group_after_dust_review(group)

        if self._stitch_review_pending() and not self._confirm_stitch_review():
            self.logger.warning("User stopped at projection review — use `resume` to continue")
            return

        for group in self.state.all_groups():
            self._process_group_after_stitch_review(group)

        # HDR review point
        if not _review_hdr(self.state):
            self.logger.warning("User aborted after HDR review")
            return

        # Continue remaining steps
        for group in self.state.all_groups():
            self._process_group_post_hdr(group)

        # Final review
        if _review_final(self.state, self.output_dir):
            self.state.mark_finished()
            self.logger.info("Session marked as finished")

        self.logger.info("Pipeline ended")

    def rerun_step(self, group_id: str, step: str):
        """Force reprocess a single step for a group."""
        group = self.state.get_group(group_id)
        if group is None:
            self.logger.error(f"Group {group_id} not found")
            return
        if step not in PIPELINE_STEPS:
            self.logger.error(f"Unknown step: {step}. Valid: {PIPELINE_STEPS}")
            return

        # Reset the step status so it runs again
        self.state._set_step(
            group_id, step, status=StepStatus.PENDING, output=None, error=None
        )
        self.logger.info(f"Re-running step {step} for {group_id}")
        self._dispatch_step(group, step)

    # ------------------------------------------------------------------
    # Group processing
    # ------------------------------------------------------------------

    def _grouping_done(self) -> bool:
        return len(self.state.all_groups()) > 0

    def _confirm_grouping(self) -> bool:
        """Loop on the grouping review until the user confirms or stops."""
        while True:
            # Picks up a corrected 01_grouping_NNN.json exported from the HTML page
            self._reload_groups_from_json()
            answer = _review_grouping(self.state)
            if answer == "y":
                self.state.confirm_grouping()
                return True
            if answer == "n":
                return False

    def _process_group(self, group: dict):
        """Run RAW conversion, HDR preparation, HDR merge and mix preparation for a group."""
        for step in [
            "raw_to_jpg",
            "align",
            "exif_restore",
            "ghost_detection",
            "hdr_merge",
            "ghost_application",
            "hdr_mix_prepare",
        ]:
            self._dispatch_step(group, step)

    def _process_group_after_mix_review(self, group: dict):
        """Run the HDR mix and sensor dust detection for a group."""
        for step in ["hdr_results_mixer", "sensor_dust"]:
            self._dispatch_step(group, step)

    def _process_group_after_dust_review(self, group: dict):
        """Run dust removal and the stitching previews for a group."""
        for step in ["dust_removal", "stitch_prepare"]:
            self._dispatch_step(group, step)

    def _process_group_after_stitch_review(self, group: dict):
        """Stitch a group with the reviewed projection."""
        self._dispatch_step(group, "stitch")

    def _hdr_mix_pending(self) -> bool:
        """True if some group is prepared for mixing but not mixed yet."""
        return any(
            self.state.get_step_status(g["id"], "hdr_mix_prepare") == StepStatus.DONE
            and self.state.get_step_status(g["id"], "hdr_results_mixer") != StepStatus.DONE
            for g in self.state.all_groups()
        )

    def _confirm_hdr_mix(self) -> bool:
        """Loop on the HDR mix review until the user confirms or stops."""
        from pipeline.steps.hdr.hdr_results_mixer.adapter import REVIEW_HTML_FILENAME
        from pipeline.steps.hdr.hdr_results_mixer.mix_settings_io import (
            HDR_MIX_SETTINGS_FILENAME,
            load_mix_settings,
        )

        while True:
            _, reviewed_file = load_mix_settings(self.state.session_dir)
            print("\n" + "─" * 60)
            print("REVIEW POINT — HDR mix")
            print("─" * 60)
            print(f"\n  Review page: {self.state.session_dir / REVIEW_HTML_FILENAME}")
            print("  Adjust the opacities, export 07_hdr_mixing_settings_NNN.json into the session dir.")
            print(f"  Opacities in use: {reviewed_file or HDR_MIX_SETTINGS_FILENAME + ' (defaults)'}")
            answer = _ask("Mix with these settings? (y = mix, n = stop, r = re-check)", ["y", "n", "r"])
            if answer != "r":
                return answer == "y"

    def _dust_review_pending(self) -> bool:
        """True if some group has dust detection results but dust removal has not run yet."""
        return any(
            self.state.get_step_status(g["id"], "sensor_dust") == StepStatus.DONE
            and self.state.get_step_status(g["id"], "dust_removal") not in (StepStatus.DONE, StepStatus.SKIPPED)
            for g in self.state.all_groups()
        )

    def _confirm_dust_review(self) -> bool:
        """Loop on the dust detection review until the user confirms or stops."""
        from pipeline.steps.sensor_dust.dust_detection.adapter import REVIEW_HTML_FILENAME
        from pipeline.steps.sensor_dust.dust_detection.dust_detection_io import (
            SPOT_STATUS_CONFIRMED,
            load_reviewed_dust_detection,
        )

        while True:
            detection, reviewed_file = load_reviewed_dust_detection(self.state.session_dir)
            confirmed = sum(
                spot.get("status") == SPOT_STATUS_CONFIRMED
                for group in (detection or {}).get("groups", [])
                for image in group["images"]
                for spot in image["spots"]
            )
            print("\n" + "─" * 60)
            print("REVIEW POINT — Sensor dust")
            print("─" * 60)
            print(f"\n  Review page: {self.state.session_dir / REVIEW_HTML_FILENAME}")
            print("  Mark the spots as dust / not dust, export 08_dust_detection_NNN.json into the session dir.")
            print(f"  Decisions in use: {reviewed_file or 'none yet'} — {confirmed} spot(s) confirmed as dust")
            answer = _ask("Remove the confirmed spots? (y = remove, n = stop, r = re-check)", ["y", "n", "r"])
            if answer != "r":
                return answer == "y"

    def _stitch_review_pending(self) -> bool:
        """True if some group has projection previews but has not been stitched yet."""
        return any(
            self.state.get_step_status(g["id"], "stitch_prepare") == StepStatus.DONE
            and self.state.get_step_status(g["id"], "stitch") != StepStatus.DONE
            for g in self.state.all_groups()
        )

    def _confirm_stitch_review(self) -> bool:
        """Loop on the projection review until the user confirms or stops."""
        from pipeline.steps.stitching.adapter import REVIEW_HTML_FILENAME
        from pipeline.steps.stitching.stitching_io import STITCH_SETTINGS_FILENAME, load_stitch_settings

        while True:
            _, reviewed_file = load_stitch_settings(self.state.session_dir)
            print("\n" + "─" * 60)
            print("REVIEW POINT — Panorama projection")
            print("─" * 60)
            print(f"\n  Review page: {self.state.session_dir / REVIEW_HTML_FILENAME}")
            print("  Choose the projection of each panorama, export 10_stitching_settings_NNN.json to the session dir.")
            print(f"  Projections in use: {reviewed_file or STITCH_SETTINGS_FILENAME + ' (defaults)'}")
            answer = _ask("Stitch with these projections? (y = stitch, n = stop, r = re-check)", ["y", "n", "r"])
            if answer != "r":
                return answer == "y"

    def _process_group_post_hdr(self, group: dict):
        """Run all steps after the HDR review point."""
        for step in ["geometry", "crop", "optics", "color", "cleanup"]:
            self._dispatch_step(group, step)

    def _dispatch_step(self, group: dict, step: str):
        """Route a step to the appropriate handler method."""
        status = self.state.get_step_status(group["id"], step)

        if status == StepStatus.DONE:
            self.logger.debug(f"Skipping {step} for {group['id']} (already done)")
            return

        handler: Callable | None = getattr(self, f"_run_{step}", None)
        if handler is None:
            self.logger.warning(f"No handler for step {step} — marking skipped")
            self.state.step_skip(group["id"], step, reason="no handler")
            return

        log = step_logger(self.logger, step=step, group=group["id"])
        log.info("Starting")
        self.state.step_start(group["id"], step)

        try:
            output = handler(group, log)
            if self.state.get_step_status(group["id"], step) == StepStatus.SKIPPED:
                log.info("Skipped")
                return
            self.state.step_done(group["id"], step, output=output)
            log.info(f"Done → {output}")
        except Exception as e:
            self.state.step_failed(group["id"], step, error=str(e))
            log.error(f"Failed: {e}")

    # ------------------------------------------------------------------
    # Step handlers (stubs — to be implemented module by module)
    # ------------------------------------------------------------------

    def _run_grouping(self):
        """
        Detect groups, save versioned JSON, generate HTML review page.

        After this runs, the session directory will contain:
          01_grouping_001.json      ← auto-detected groups
          01_grouping_review.html   ← interactive review/edit page

        The pipeline pauses at _review_grouping() so the user can open
        the HTML page, drag-and-drop any corrections, export a new JSON
        (01_grouping_002.json), drop it in the session directory, then continue.
        The HDR step will automatically use the highest-numbered JSON.
        """
        from pipeline.steps.grouping import adapter as grouping_adapter

        grouping_adapter.run(self.state, self.config, self.logger)

    def _reload_groups_from_json(self):
        """
        Reload groups into state from the most recent 01_grouping_NNN.json.

        Called just before HDR merge so that any manual edits made via the
        HTML review tool are picked up automatically.
        """
        from pipeline.steps.grouping.groups_io import (
            load_latest_groups_json,
            json_to_state_groups,
        )

        data = load_latest_groups_json(self.state.session_dir)
        if data is None:
            self.logger.warning("No groups JSON found — using current state")
            return

        state_groups = json_to_state_groups(data["groups"])
        self.logger.info(
            f"Loaded {len(state_groups)} group(s) from "
            f"{data.get('generated_at', '?')[:19]}"
        )

        # Re-register groups (overwrite whatever was in state from auto-detection)
        self.state._state["groups"] = {}
        for g in state_groups:
            self.state.add_group(
                g["id"], g["files"], g["type"], g.get("capture_source", "terrestrial")
            )
            # Preserve bracket structure for HDR step
            self.state._state["groups"][g["id"]]["brackets"] = g.get("brackets", [])
            self.state._state["groups"][g["id"]]["steps"]["grouping"]["status"] = StepStatus.DONE
        self.state.save()

    def _prerequisite_done(self, group: dict, step: str, prerequisite: str) -> bool:
        """Skip `step` for the group unless `prerequisite` completed."""
        if self.state.get_step_status(group["id"], prerequisite) == StepStatus.DONE:
            return True
        self.state.step_skip(group["id"], step, reason=f"{prerequisite} not done")
        return False

    def _run_align(self, group: dict, log) -> str | None:
        """Align terrestrial HDR brackets that have RAW conversions."""
        if group.get("capture_source") == "aerial":
            self.state.step_skip(
                group["id"], "align", reason="aerial group — alignment left to HDR merge"
            )
            return None
        if group["type"] not in HDR_GROUP_TYPES:
            self.state.step_skip(group["id"], "align", reason="not an HDR group")
            return None
        if not self._prerequisite_done(group, "align", "raw_to_jpg"):
            return None

        from pipeline.steps.hdr.aligner import adapter as aligner_adapter

        result = aligner_adapter.run(
            self.state, self.config, log=log, group_ids={group["id"]}
        )
        if result is None:
            self.state.step_skip(group["id"], "align", reason="nothing to align")
            return None
        return str(result)

    def _run_exif_restore(self, group: dict, log) -> str | None:
        """Copy EXIF from source images onto aligned images (cv2 strips it)."""
        if not self._prerequisite_done(group, "exif_restore", "align"):
            return None

        from pipeline.steps.hdr.exif_restore.adapter import run_group

        result = run_group(
            group_id=group["id"],
            session_dir=self.state.session_dir,
            config=self.config,
            log=log,
        )
        return str(result) if result else None

    def _run_ghost_detection(self, group: dict, log) -> str | None:
        """Build ghost masks from the aligned bracket."""
        if not self._prerequisite_done(group, "ghost_detection", "align"):
            return None

        from pipeline.steps.hdr.ghost_detector import adapter as ghost_adapter

        result = ghost_adapter.run(
            self.state, self.config, log=log, group_ids={group["id"]}
        )
        if result is None:
            self.state.step_skip(
                group["id"], "ghost_detection", reason="no ghost masks produced"
            )
            return None
        return str(result)

    def _run_hdr_merge(self, group: dict, log) -> str | None:
        """Merge HDR exposures using PhotomatixCL."""
        if group["type"] not in HDR_GROUP_TYPES:
            self.state.step_skip(group["id"], "hdr_merge", reason="not an HDR group")
            return None

        from pipeline.steps.hdr.merger.adapter import run_group

        result = run_group(
            group_id=group["id"],
            session_dir=self.state.session_dir,
            config=self.config,
            log=log,
        )
        return str(result) if result else None

    def _run_raw_to_jpg(self, group: dict, log) -> str | None:
        """Convert RAW files to JPEG derivatives required by the HDR step."""
        if group.get("capture_source") == "aerial":
            self.state.step_skip(
                group["id"], "raw_to_jpg", reason="aerial group — no RAW files"
            )
            return None

        from pipeline.steps.hdr.raw_to_jpg import adapter as raw_to_jpg_adapter

        result = raw_to_jpg_adapter.run(
            self.state, self.config, log=log, group_ids={group["id"]}
        )
        if result is None:
            self.state.step_skip(group["id"], "raw_to_jpg", reason="no RAW conversions")
            return None
        return str(result)

    def _run_ghost_application(self, group: dict, log) -> str | None:
        """Apply ghost masks to blend HDR merge results."""
        if not self._prerequisite_done(group, "ghost_application", "ghost_detection"):
            return None

        from pipeline.steps.hdr.ghost_application.adapter import run_group

        result = run_group(
            group_id=group["id"],
            session_dir=self.state.session_dir,
            config=self.config,
            log=log,
        )
        return str(result) if result else None

    def _hdr_mixer_enabled(self, group: dict, step: str) -> bool:
        params = self.config.get("steps", {}).get("hdr", {}).get("hdr_results_mixer", {})
        if params.get("enabled", True):
            return True
        self.state.step_skip(group["id"], step, reason="disabled in config")
        return False

    def _run_hdr_mix_prepare(self, group: dict, log) -> str | None:
        """Detect the sky and write previews + default opacities for the mix review."""
        if not self._hdr_mixer_enabled(group, "hdr_mix_prepare"):
            return None
        if not self._prerequisite_done(group, "hdr_mix_prepare", "hdr_merge"):
            return None

        from pipeline.steps.hdr.hdr_results_mixer.adapter import prepare_group

        result = prepare_group(
            group_id=group["id"],
            session_dir=self.state.session_dir,
            config=self.config,
            log=log,
        )
        if result is None:
            self.state.step_skip(group["id"], "hdr_mix_prepare", reason="nothing to mix")
            return None
        return str(result)

    def _run_hdr_results_mixer(self, group: dict, log) -> str | None:
        """Blend the per-style HDR results with the reviewed ground/sky opacities."""
        if not self._hdr_mixer_enabled(group, "hdr_results_mixer"):
            return None
        if not self._prerequisite_done(group, "hdr_results_mixer", "hdr_mix_prepare"):
            return None

        from pipeline.steps.hdr.hdr_results_mixer.adapter import run_group

        result = run_group(
            group_id=group["id"],
            session_dir=self.state.session_dir,
            config=self.config,
            log=log,
        )
        if result is None:
            self.state.step_skip(group["id"], "hdr_results_mixer", reason="nothing to mix")
            return None
        return str(result)

    def _run_sensor_dust(self, group: dict, log) -> str | None:
        """Detect sensor dust spots on the group's reference images."""
        params = self.config.get("steps", {}).get("sensor_dust", {}).get("dust_detection", {})
        if not params.get("enabled", True):
            self.state.step_skip(group["id"], "sensor_dust", reason="disabled in config")
            return None
        source = group.get("capture_source", "terrestrial")
        if source not in params.get("capture_sources", ["terrestrial"]):
            self.state.step_skip(group["id"], "sensor_dust", reason=f"{source} group — not in capture_sources")
            return None

        from pipeline.steps.sensor_dust.dust_detection.adapter import run_group

        result = run_group(
            group_id=group["id"],
            session_dir=self.state.session_dir,
            config=self.config,
            log=log,
        )
        if result is None:
            self.state.step_skip(group["id"], "sensor_dust", reason="no images analysed")
            return None
        return str(result)

    def _run_dust_removal(self, group: dict, log) -> str | None:
        """Retouch the spots confirmed as dust in the dust detection review."""
        params = self.config.get("steps", {}).get("sensor_dust", {}).get("dust_removal", {})
        if not params.get("enabled", True):
            self.state.step_skip(group["id"], "dust_removal", reason="disabled in config")
            return None
        if not self._prerequisite_done(group, "dust_removal", "sensor_dust"):
            return None

        from pipeline.steps.sensor_dust.dust_removal.adapter import run_group

        result = run_group(
            group_id=group["id"],
            session_dir=self.state.session_dir,
            config=self.config,
            log=log,
        )
        if result is None:
            self.state.step_skip(group["id"], "dust_removal", reason="no spots confirmed as dust")
            return None
        return str(result)

    def _run_stitch_prepare(self, group: dict, log) -> str | None:
        """Render previews of the candidate projections for the projection review."""
        if group["type"] not in PANORAMA_GROUP_TYPES:
            self.state.step_skip(group["id"], "stitch_prepare", reason="not a panorama")
            return None
        if self.config.get("steps", {}).get("stitching", {}).get("projection"):
            self.state.step_skip(group["id"], "stitch_prepare", reason="projection set in config")
            return None

        from pipeline.steps.stitching.adapter import prepare_group

        result = prepare_group(
            group_id=group["id"],
            session_dir=self.state.session_dir,
            config=self.config,
            log=log,
        )
        if result is None:
            self.state.step_skip(group["id"], "stitch_prepare", reason="no projection choice")
            return None
        return str(result)

    def _run_stitch(self, group: dict, log) -> str | None:
        """Stitch the panorama with Microsoft ICE, using the configured or reviewed projection."""
        if group["type"] not in PANORAMA_GROUP_TYPES:
            self.state.step_skip(group["id"], "stitch", reason="not a panorama")
            return None

        from pipeline.steps.stitching.adapter import run_group

        result = run_group(
            group_id=group["id"],
            session_dir=self.state.session_dir,
            config=self.config,
            log=log,
        )
        return str(result)

    def _run_geometry(self, group: dict, log) -> str | None:
        """Lens distortion + perspective + horizon correction."""
        # TODO: implement pipeline/steps/geometry.py
        self.state.step_skip(group["id"], "geometry", reason="not implemented yet")
        return None

    def _run_crop(self, group: dict, log) -> str | None:
        """Crop and/or content-aware fill irregular borders."""
        # TODO: implement pipeline/steps/crop.py
        self.state.step_skip(group["id"], "crop", reason="not implemented yet")
        return None

    def _run_optics(self, group: dict, log) -> str | None:
        """Chromatic aberration + noise reduction."""
        # TODO: implement pipeline/steps/optics.py
        self.state.step_skip(group["id"], "optics", reason="not implemented yet")
        return None

    def _run_color(self, group: dict, log) -> str | None:
        """Color grading and tone correction."""
        # TODO: implement pipeline/steps/color.py
        self.state.step_skip(group["id"], "color", reason="not implemented yet")
        return None

    def _run_cleanup(self, group: dict, log) -> str | None:
        """Remove distracting elements via inpainting."""
        # TODO: implement pipeline/steps/cleanup.py
        self.state.step_skip(group["id"], "cleanup", reason="not implemented yet")
        return None
