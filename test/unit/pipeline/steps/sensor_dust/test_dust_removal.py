"""Unit tests for sensor dust removal (gain correction, target selection, IO, JPEG writing)."""

import json

import cv2
import numpy as np
import pytest
from PIL import Image, JpegImagePlugin

from pipeline.steps.sensor_dust.dust_detection.dust_detection_io import load_reviewed_dust_detection
from pipeline.steps.sensor_dust.dust_removal.adapter import run_group, save_like_source, select_targets
from pipeline.steps.sensor_dust.dust_removal.dust_removal_io import load_dust_removal_json
from pipeline.steps.sensor_dust.dust_removal.remover import RemovalSettings, remove_spot

SIZE = 400
CENTRE = (200.0, 200.0)
SETTINGS = RemovalSettings()


def _sky(seed: int = 0) -> np.ndarray:
    """Float32 BGR sky: vertical gradient plus sensor-like grain."""
    rng = np.random.default_rng(seed)
    gradient = np.linspace(150, 190, SIZE, dtype=np.float32)[:, None]
    sky = np.stack([gradient * 1.1, gradient, gradient * 0.8], axis=2) * np.ones((1, SIZE, 1), np.float32)
    return sky + rng.normal(0, 2.0, sky.shape).astype(np.float32)


def _shadow(radius: float = 15, depth: float = 0.04, ring: bool = False) -> np.ndarray:
    """Multiplicative dust attenuation (1 = no dust) with a soft edge; a ring leaves its centre clear."""
    yy, xx = np.mgrid[:SIZE, :SIZE].astype(np.float32)
    dist = np.hypot(xx - CENTRE[0], yy - CENTRE[1])
    profile = np.clip((radius + 3 - dist) / 6, 0, 1)
    if ring:
        profile *= np.clip((dist - radius / 2 + 3) / 6, 0, 1)
    return (1 - depth * profile)[..., None]


def _to_uint8(image: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(image), 0, 255).astype(np.uint8)


def _mean_error(image: np.ndarray, clean: np.ndarray, radius: float = 15) -> float:
    """Mean relative brightness difference to the dust-free scene inside the spot."""
    yy, xx = np.mgrid[:SIZE, :SIZE]
    core = np.hypot(xx - CENTRE[0], yy - CENTRE[1]) <= radius
    return float(image[core].astype(np.float32).mean() / clean[core].astype(np.float32).mean() - 1)


def _high_pass_std(image: np.ndarray, radius: float = 15) -> float:
    gray = image.astype(np.float32).mean(axis=2)
    high = gray - cv2.GaussianBlur(gray, (0, 0), 2)
    yy, xx = np.mgrid[:SIZE, :SIZE]
    return float(high[np.hypot(xx - CENTRE[0], yy - CENTRE[1]) <= radius].std())


# ---------------------------------------------------------------------------
# remove_spot
# ---------------------------------------------------------------------------


class TestRemoveSpot:
    def test_spot_is_removed_and_grain_kept(self):
        """A 4% soft spot is brought within 0.5% of the dust-free scene; grain is not smoothed away."""
        clean = _sky()
        image = _to_uint8(clean * _shadow())

        outcome = remove_spot(image, *CENTRE, size=36, settings=SETTINGS)

        assert outcome.removed
        # Mean over the core, soft edge included, of a spot 4% deep at its centre
        assert outcome.darkening_before > 0.02
        assert abs(outcome.darkening_after) < 0.005
        assert abs(_mean_error(image, clean)) < 0.005
        assert _high_pass_std(image) > 0.8 * _high_pass_std(_to_uint8(clean))

    def test_pixels_outside_the_window_untouched(self):
        image = _to_uint8(_sky() * _shadow())
        original = image.copy()

        remove_spot(image, *CENTRE, size=36, settings=SETTINGS)

        changed = np.argwhere(np.any(image != original, axis=2))
        assert changed.size and np.abs(changed - [CENTRE[1], CENTRE[0]]).max() <= 2 * 1.5 * 36

    def test_ring_shaped_spot_is_followed(self):
        """Out-of-focus dust can be a ring: its clear centre must not end up over-brightened."""
        clean = _sky()
        image = _to_uint8(clean * _shadow(radius=20, ring=True))

        outcome = remove_spot(image, *CENTRE, size=44, settings=SETTINGS)

        assert outcome.removed
        assert abs(_mean_error(image, clean, radius=20)) < 0.005
        assert abs(_mean_error(image, clean, radius=5)) < 0.01

    def test_no_darkening_leaves_image_untouched(self):
        """Edge case: a false detection on clean sky is skipped, not repainted."""
        image = _to_uint8(_sky())
        original = image.copy()

        outcome = remove_spot(image, *CENTRE, size=36, settings=SETTINGS)

        assert not outcome.removed
        np.testing.assert_array_equal(image, original)

    def test_uint16_image_keeps_its_dtype(self):
        clean = _sky() * 257
        image = np.clip(np.rint(clean * _shadow()), 0, 65535).astype(np.uint16)

        outcome = remove_spot(image, *CENTRE, size=36, settings=SETTINGS)

        assert outcome.removed and image.dtype == np.uint16
        assert abs(_mean_error(image, clean)) < 0.005

    def test_spot_at_image_border(self):
        """Edge case: the window is clipped by the border; the spot is still processed."""
        image = _to_uint8(_sky() * _shadow())
        image = np.ascontiguousarray(image[:, 190:])

        outcome = remove_spot(image, 10.0, 200.0, size=36, settings=SETTINGS)

        assert outcome.removed

    def test_spot_outside_image_raises(self):
        with pytest.raises(ValueError):
            remove_spot(_to_uint8(_sky()), SIZE + 5.0, 10.0, size=36, settings=SETTINGS)


class TestRemovalSettings:
    def test_from_config_ignores_unknown_keys(self):
        settings = RemovalSettings.from_config({"enabled": True, "gain_sigma": 2, "min_darkening": "0.01"})

        assert settings.gain_sigma == 2.0
        assert settings.min_darkening == 0.01
        assert settings.feather_ratio == RemovalSettings().feather_ratio


# ---------------------------------------------------------------------------
# Target selection
# ---------------------------------------------------------------------------


class TestSelectTargets:
    def test_hdr_brackets_use_mix_output_by_bracket_index(self, tmp_path):
        group = {"type": "hdr+panorama", "images": [{"filename": "a.JPG", "bracket_index": 0},
                                                    {"filename": "b.JPG", "bracket_index": 1}]}
        mixes = {"brackets": [{"index": 1, "relative_path": "07_hdr_mixing/g/b_reference_mixed.jpg"}]}

        targets = select_targets(group, mixes, tmp_path / "input", tmp_path)

        assert targets[0][1] is None
        assert targets[1][1] == tmp_path / "07_hdr_mixing/g/b_reference_mixed.jpg"

    def test_single_and_panorama_use_original_image(self, tmp_path):
        group = {"type": "panorama", "images": [{"filename": "p1.JPG", "bracket_index": 0}]}

        assert select_targets(group, None, tmp_path, tmp_path)[0][1] == tmp_path / "p1.JPG"


# ---------------------------------------------------------------------------
# IO
# ---------------------------------------------------------------------------


def _detection_payload(status: str, input_dir: str = "") -> dict:
    spot = {"id": "IMG_s01", "x": CENTRE[0], "y": CENTRE[1], "width": 36, "height": 36, "status": status}
    rejected = {"id": "IMG_s02", "x": 50.0, "y": 50.0, "width": 30, "height": 30, "status": "rejected"}
    image = {"filename": "IMG.JPG", "bracket_index": 0, "width": SIZE, "height": SIZE, "spots": [spot, rejected]}
    return {"version": 1, "input_dir": input_dir, "groups": [{"id": "group_001", "type": "single", "images": [image]}]}


def _write_json(path, payload: dict) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


class TestLoadReviewedDustDetection:
    def test_latest_reviewed_file_applies_its_decisions(self, tmp_path):
        _write_json(tmp_path / "08_dust_detection.json", _detection_payload("pending"))
        _write_json(tmp_path / "08_dust_detection_001.json", _detection_payload("rejected"))
        _write_json(tmp_path / "08_dust_detection_002.json", _detection_payload("confirmed"))

        detection, reviewed = load_reviewed_dust_detection(tmp_path)

        assert reviewed == "08_dust_detection_002.json"
        assert detection["groups"][0]["images"][0]["spots"][0]["status"] == "confirmed"

    def test_without_review_returns_aggregate(self, tmp_path):
        _write_json(tmp_path / "08_dust_detection.json", _detection_payload("pending"))

        detection, reviewed = load_reviewed_dust_detection(tmp_path)

        assert reviewed is None and detection["groups"][0]["id"] == "group_001"

    def test_missing_detection(self, tmp_path):
        assert load_reviewed_dust_detection(tmp_path) == (None, None)


# ---------------------------------------------------------------------------
# JPEG writing
# ---------------------------------------------------------------------------


def _write_source_jpeg(path, display: np.ndarray, orientation: int = 1) -> None:
    """Write a camera-like JPEG (4:2:2, high quality, EXIF) whose displayed pixels are ``display``."""
    stored = cv2.rotate(display, cv2.ROTATE_90_COUNTERCLOCKWISE) if orientation == 6 else display
    exif = Image.Exif()
    exif[274] = orientation
    exif[272] = "Test Camera"
    Image.fromarray(cv2.cvtColor(stored, cv2.COLOR_BGR2RGB)).save(
        path, "JPEG", quality=97, subsampling=1, exif=exif.tobytes()
    )


class TestSaveLikeSource:
    @pytest.mark.parametrize("orientation", [1, 6])
    def test_jpeg_keeps_tables_sampling_exif_and_orientation(self, tmp_path, orientation):
        source, output = tmp_path / "src.jpg", tmp_path / "out.jpg"
        _write_source_jpeg(source, _to_uint8(_sky()[:, :300]), orientation)
        image = cv2.imread(str(source), cv2.IMREAD_COLOR)

        save_like_source(output, image, source)

        with Image.open(source) as original, Image.open(output) as written:
            assert written.quantization == original.quantization
            assert JpegImagePlugin.get_sampling(written) == JpegImagePlugin.get_sampling(original)
            assert written.getexif().get(272) == "Test Camera"
            assert written.size == original.size
        reread = cv2.imread(str(output), cv2.IMREAD_COLOR)
        assert reread.shape == image.shape
        difference = np.abs(reread.astype(int) - image.astype(int))
        # Re-encoding with the same tables only adds rounding noise
        assert difference.mean() < 0.5 and difference.max() <= 6

    def test_non_jpeg_written_losslessly(self, tmp_path):
        image = (_sky() * 257).astype(np.uint16)
        source = tmp_path / "mix.tif"
        cv2.imwrite(str(source), image)

        save_like_source(tmp_path / "out.tif", image, source)

        np.testing.assert_array_equal(cv2.imread(str(tmp_path / "out.tif"), cv2.IMREAD_UNCHANGED), image)


# ---------------------------------------------------------------------------
# Adapter
# ---------------------------------------------------------------------------


class TestRunGroup:
    def test_confirmed_spot_removed_and_results_written(self, tmp_path):
        """Only the confirmed spot is retouched; output image, crop and JSON are written."""
        input_dir, session_dir = tmp_path / "input", tmp_path / "session"
        input_dir.mkdir()
        session_dir.mkdir()
        clean = _sky()
        _write_source_jpeg(input_dir / "IMG.JPG", _to_uint8(clean * _shadow()))
        _write_json(session_dir / "08_dust_detection.json", _detection_payload("pending", str(input_dir)))
        _write_json(session_dir / "08_dust_detection_001.json", _detection_payload("confirmed", str(input_dir)))

        output = run_group("group_001", session_dir, config={})

        removal = load_dust_removal_json(session_dir)
        assert output == session_dir / "09_dust_removal.json" and removal is not None
        image_entry = removal["groups"][0]["images"][0]
        assert [spot["id"] for spot in image_entry["spots"]] == ["IMG_s01"]
        assert image_entry["spots"][0]["status"] == "removed"
        assert (session_dir / image_entry["spots"][0]["crop"]).exists()
        cleaned = cv2.imread(str(session_dir / image_entry["output"]), cv2.IMREAD_COLOR)
        assert abs(_mean_error(cleaned, clean)) < 0.006
        # Review page material: the JPEG output is shown directly, next to a high-contrast copy
        assert (image_entry["width"], image_entry["height"]) == (SIZE, SIZE)
        assert image_entry["display"] == image_entry["output"]
        assert (session_dir / image_entry["high_contrast"]).exists()
        html = (session_dir / "09_dust_removal_review.html").read_text(encoding="utf-8")
        assert image_entry["high_contrast"] in html and "IMG_s01" in html

    def test_no_confirmed_spot_returns_none(self, tmp_path):
        """Edge case: nothing reviewed yet — no image is touched, no JSON written."""
        _write_json(tmp_path / "08_dust_detection.json", _detection_payload("pending", str(tmp_path)))

        assert run_group("group_001", tmp_path, config={}) is None
        assert load_dust_removal_json(tmp_path) is None

    def test_size_mismatch_raises(self, tmp_path):
        """The cleaned image must be the one the spots were detected on (same size)."""
        _write_source_jpeg(tmp_path / "IMG.JPG", _to_uint8(_sky()[:300]))
        _write_json(tmp_path / "08_dust_detection_001.json", _detection_payload("confirmed", str(tmp_path)))
        _write_json(tmp_path / "08_dust_detection.json", _detection_payload("pending", str(tmp_path)))

        with pytest.raises(ValueError):
            run_group("group_001", tmp_path, config={})
