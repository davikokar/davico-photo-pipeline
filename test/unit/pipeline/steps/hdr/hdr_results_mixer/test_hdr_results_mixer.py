"""Unit tests for the HDR results mixer (stack parsing, blending, sky mask, adapter)."""

import json
from unittest.mock import patch

import cv2
import numpy as np
import pytest
from PIL import Image, JpegImagePlugin

from pipeline.steps.hdr.hdr_results_mixer.adapter import _original_references, prepare_group, run_group
from pipeline.steps.hdr.hdr_results_mixer.hdr_mixes_io import load_hdr_mixes_json
from pipeline.steps.hdr.hdr_results_mixer.mix_settings_io import load_mix_settings
from pipeline.steps.hdr.hdr_results_mixer.mixer import (
    MixLayer,
    blend_layer,
    load_image,
    parse_stack,
    save_image,
)
from pipeline.steps.hdr.hdr_results_mixer.sky_mask import SkyMaskSettings, compute_sky_mask

HEIGHT, WIDTH = 120, 160


def _sky_scene() -> np.ndarray:
    """Float32 BGR scene: smooth bright sky on top, dark noisy ground below."""
    rng = np.random.default_rng(0)
    image = np.empty((HEIGHT, WIDTH, 3), dtype=np.float32)
    image[: HEIGHT // 2] = (0.95, 0.85, 0.75)
    image[HEIGHT // 2 :] = rng.uniform(0.0, 0.4, size=(HEIGHT - HEIGHT // 2, WIDTH, 3))
    return image


# ---------------------------------------------------------------------------
# parse_stack
# ---------------------------------------------------------------------------


class TestParseStack:
    def test_percentages_converted_and_sky_defaults_to_ground(self):
        """sky falls back to ground when omitted; values become fractions."""
        layers = parse_stack(
            [
                {"style": "photographic", "ground": 100, "sky": 100},
                {"style": "natural", "ground": 80, "sky": 60},
                {"style": "realistic", "ground": 20},
            ]
        )
        assert layers == [
            MixLayer("photographic", 1.0, 1.0),
            MixLayer("natural", 0.8, 0.6),
            MixLayer("realistic", 0.2, 0.2),
        ]
        assert layers[1].needs_sky_mask and not layers[2].needs_sky_mask

    @pytest.mark.parametrize(
        "stack",
        [
            [],
            None,
            [{"style": "natural", "ground": 50, "sky": 100}],
            [{"style": "natural", "ground": 100}, {"style": "natural", "ground": 10}],
            [{"style": "natural", "ground": 100}, {"style": "realistic", "ground": 120}],
            [{"style": "natural", "ground": 100}, {"style": "realistic"}],
            [{"ground": 100}],
        ],
        ids=["empty", "none", "base-not-opaque", "duplicate", "out-of-range", "missing-ground", "missing-style"],
    )
    def test_invalid_stacks_raise(self, stack):
        """Malformed stacks are rejected with ValueError."""
        with pytest.raises(ValueError):
            parse_stack(stack)


# ---------------------------------------------------------------------------
# blend_layer
# ---------------------------------------------------------------------------


class TestBlendLayer:
    def test_uniform_opacity(self):
        """Without a sky mask, alpha is the ground opacity everywhere."""
        result = np.zeros((4, 4, 3), np.float32)
        layer_image = np.ones((4, 4, 3), np.float32)
        blend_layer(result, layer_image, MixLayer("natural", 0.25, 0.25), None)
        np.testing.assert_allclose(result, 0.25)

    def test_sky_and_ground_opacity(self):
        """Sky pixels use the sky opacity, ground pixels the ground opacity, soft pixels interpolate."""
        result = np.zeros((3, 1, 3), np.float32)
        layer_image = np.ones((3, 1, 3), np.float32)
        sky_mask = np.array([[1.0], [0.0], [0.5]], np.float32)
        blend_layer(result, layer_image, MixLayer("natural", 0.8, 0.2), sky_mask)
        np.testing.assert_allclose(result[:, 0, 0], [0.2, 0.8, 0.5], rtol=1e-6)

    def test_missing_mask_raises(self):
        with pytest.raises(ValueError):
            blend_layer(np.zeros((2, 2, 3), np.float32), np.ones((2, 2, 3), np.float32), MixLayer("n", 0.1, 0.9), None)

    def test_shape_mismatch_raises(self):
        with pytest.raises(ValueError):
            blend_layer(np.zeros((2, 2, 3), np.float32), np.ones((3, 2, 3), np.float32), MixLayer("n", 0.5, 0.5), None)


def test_load_save_roundtrip_uint16(tmp_path):
    """16-bit images keep their dtype and values through load/save."""
    original = np.random.default_rng(1).integers(0, 65535, size=(8, 8, 3), dtype=np.uint16)
    path = tmp_path / "img.png"
    cv2.imwrite(str(path), original)

    image, dtype = load_image(path)
    assert dtype == np.uint16 and image.dtype == np.float32
    save_image(tmp_path / "out.png", image, dtype)
    np.testing.assert_array_equal(cv2.imread(str(tmp_path / "out.png"), cv2.IMREAD_UNCHANGED), original)


def test_jpeg_saved_without_chroma_subsampling(tmp_path):
    """JPEGs keep full colour resolution (4:4:4) at the requested quality."""
    image = _sky_scene()

    save_image(tmp_path / "out.jpg", image, np.dtype(np.uint8), jpeg_quality=100)

    with Image.open(tmp_path / "out.jpg") as written:
        assert JpegImagePlugin.get_sampling(written) == 0
        assert sum(written.quantization[0]) == 64  # quality 100: every coefficient step is 1
    reread = cv2.imread(str(tmp_path / "out.jpg"), cv2.IMREAD_COLOR).astype(np.float32)
    np.testing.assert_allclose(reread, np.round(image * 255), atol=4)


# ---------------------------------------------------------------------------
# Sky mask
# ---------------------------------------------------------------------------


class TestSkyMask:
    def test_luminance_method_separates_sky_and_ground(self):
        settings = SkyMaskSettings(method="luminance", guided_filter_radius=4, feather_px=1)
        mask = compute_sky_mask(_sky_scene(), settings)
        assert mask.shape == (HEIGHT, WIDTH) and mask.dtype == np.float32
        assert mask[: HEIGHT // 2 - 10].mean() > 0.9
        assert mask[HEIGHT // 2 + 10 :].mean() < 0.1

    def test_none_method_returns_zeros(self):
        mask = compute_sky_mask(_sky_scene(), SkyMaskSettings(method="none"))
        assert not mask.any()

    def test_dark_scene_has_no_sky(self):
        """A uniformly dark textured image (e.g. interior) yields no sky after min_sky_fraction."""
        image = np.random.default_rng(2).uniform(0.0, 0.3, size=(HEIGHT, WIDTH, 3)).astype(np.float32)
        mask = compute_sky_mask(image, SkyMaskSettings(method="luminance", min_sky_fraction=0.05))
        assert mask.mean() < 0.05

    def test_unknown_method_rejected(self):
        with pytest.raises(ValueError):
            SkyMaskSettings(method="magic")


# ---------------------------------------------------------------------------
# Adapter
# ---------------------------------------------------------------------------


def _write_session(session_dir) -> np.ndarray:
    """Write three style merges (base carries a sky scene, others are flat) and 05_hdr_merging.json."""
    scene = _sky_scene()
    merges_dir = session_dir / "05_hdr_merging" / "group_001"
    merges_dir.mkdir(parents=True)
    style_values = {"photographic": 0.0, "natural": 1.0, "realistic": 0.5}
    merges = []
    for style, value in style_values.items():
        image = scene if style == "photographic" else np.full_like(scene, value)
        cv2.imwrite(str(merges_dir / f"{style}.png"), np.round(image * 255).astype(np.uint8))
        merges.append({"style": style, "source_set": "originals", "relative_path": f"05_hdr_merging/group_001/{style}.png"})

    (session_dir / "05_hdr_merging.json").write_text(
        json.dumps(
            {
                "version": 1,
                "session_id": "s",
                "groups": [
                    {
                        "id": "group_001",
                        "type": "hdr",
                        "brackets": [{"index": 0, "reference": {"filename": "IMG_1.JPG"}, "merges": merges}],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    return scene


MIXER_CONFIG = {
    "steps": {
        "hdr": {
            "hdr_results_mixer": {
                "stack": [
                    {"style": "photographic", "ground": 100, "sky": 100},
                    {"style": "natural", "ground": 0, "sky": 100},
                    {"style": "missing_style", "ground": 50},
                ],
                "sky_detection": {"method": "luminance", "guided_filter_radius": 4, "feather_px": 1},
            }
        }
    }
}


def test_prepare_writes_settings_previews_and_review_page(tmp_path):
    _write_session(tmp_path)

    output = prepare_group("group_001", tmp_path, MIXER_CONFIG)

    assert output == tmp_path / "07_hdr_mixing_settings.json"
    assert (tmp_path / "07_hdr_mixing_review.html").exists()
    settings, reviewed = load_mix_settings(tmp_path)
    assert reviewed is None
    bracket = settings["groups"][0]["brackets"][0]
    # Stack order for configured styles, unconfigured merged styles appended at 0%
    assert [(layer["style"], layer["ground"], layer["sky"]) for layer in bracket["layers"]] == [
        ("photographic", 100.0, 100.0),
        ("natural", 0.0, 100.0),
        ("realistic", 0.0, 0.0),
    ]
    assert bracket["sky_mask"]["method"] == "luminance"
    for path in [bracket["sky_mask"]["relative_path"], bracket["sky_mask"]["preview"]]:
        assert (tmp_path / path).exists()
    for layer in bracket["layers"]:
        assert (tmp_path / layer["preview"]).exists()
    assert cv2.imread(str(tmp_path / bracket["sky_mask"]["preview"]), cv2.IMREAD_UNCHANGED).shape[2] == 4


def test_run_group_mixes_with_default_settings(tmp_path):
    """Defaults from the config: sky replaced by the white "natural" layer, ground untouched."""
    scene = _write_session(tmp_path)
    prepare_group("group_001", tmp_path, MIXER_CONFIG)

    output = run_group("group_001", tmp_path, MIXER_CONFIG)

    assert output == tmp_path / "07_hdr_mixing.json"
    group = load_hdr_mixes_json(tmp_path)["groups"][0]
    assert group["settings_file"] == "07_hdr_mixing_settings.json"
    bracket = group["brackets"][0]
    assert [layer["style"] for layer in bracket["layers"]] == ["photographic", "natural"]

    mixed = cv2.imread(str(tmp_path / bracket["relative_path"]), cv2.IMREAD_UNCHANGED)
    assert mixed.shape == (HEIGHT, WIDTH, 3)
    assert mixed[:10].mean() > 250
    np.testing.assert_allclose(
        mixed[HEIGHT - 10 :].astype(np.float32),
        np.round(scene[HEIGHT - 10 :] * 255),
        atol=2,
    )


def test_run_group_uses_latest_reviewed_settings(tmp_path):
    """Opacities from the highest 07_hdr_mixing_settings_NNN.json override the defaults."""
    _write_session(tmp_path)
    prepare_group("group_001", tmp_path, MIXER_CONFIG)

    reviewed = json.loads((tmp_path / "07_hdr_mixing_settings.json").read_text(encoding="utf-8"))
    layers = reviewed["groups"][0]["brackets"][0]["layers"]
    layers[1].update(ground=0, sky=0)
    layers[2].update(ground=100, sky=100)
    (tmp_path / "07_hdr_mixing_settings_001.json").write_text(json.dumps(reviewed), encoding="utf-8")

    run_group("group_001", tmp_path, MIXER_CONFIG)

    group = load_hdr_mixes_json(tmp_path)["groups"][0]
    assert group["settings_file"] == "07_hdr_mixing_settings_001.json"
    bracket = group["brackets"][0]
    assert [layer["style"] for layer in bracket["layers"]] == ["photographic", "realistic"]
    mixed = cv2.imread(str(tmp_path / bracket["relative_path"]), cv2.IMREAD_UNCHANGED)
    np.testing.assert_allclose(mixed, 128, atol=1)


def test_steps_without_inputs_return_none(tmp_path):
    config = {"steps": {"hdr": {"hdr_results_mixer": {"stack": [{"style": "natural", "ground": 100}]}}}}
    assert prepare_group("group_001", tmp_path, config) is None
    assert run_group("group_001", tmp_path, config) is None


def test_original_references_per_bracket(tmp_path):
    """The flagged reference shot is used; brackets without the flag fall back to the middle shot."""
    groups = {
        "input_dir": str(tmp_path),
        "groups": [
            {
                "id": "group_001",
                "brackets": [
                    {"shots": [{"filename": "a1"}, {"filename": "a2", "reference_shot": True}, {"filename": "a3"}]},
                    {"shots": [{"filename": "b1"}, {"filename": "b2"}, {"filename": "b3"}]},
                ],
            }
        ],
    }

    assert _original_references(groups, "group_001") == {0: tmp_path / "a2", 1: tmp_path / "b2"}
    assert _original_references(None, "group_001") == {}


def test_run_group_copies_metadata_of_original_reference(tmp_path):
    """The camera EXIF of the original reference shot is copied onto the mix, without its thumbnail."""
    _write_session(tmp_path)
    prepare_group("group_001", tmp_path, MIXER_CONFIG)
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    (input_dir / "IMG_1.JPG").write_bytes(b"")
    groups = {"version": 2, "input_dir": str(input_dir), "groups": [
        {"id": "group_001", "brackets": [{"shots": [{"filename": "IMG_1.JPG", "reference_shot": True}]}]}
    ]}
    (tmp_path / "01_grouping_001.json").write_text(json.dumps(groups), encoding="utf-8")

    with patch("pipeline.steps.hdr.hdr_results_mixer.adapter.copy_exif_tags", return_value=True) as copy:
        config = {"steps": {**MIXER_CONFIG["steps"], "grouping": {"exitool_exe": "exiftool.exe"}}}
        run_group("group_001", tmp_path, config)

    bracket = load_hdr_mixes_json(tmp_path)["groups"][0]["brackets"][0]
    source, target, exiftool_exe, _ = copy.call_args.args
    assert (source, target, exiftool_exe) == (input_dir / "IMG_1.JPG", tmp_path / bracket["relative_path"], "exiftool.exe")
    assert copy.call_args.kwargs["exclude"] == ("ThumbnailImage",)
