"""Unit tests for sensor dust detection helpers that do not need the model."""

from pipeline.steps.sensor_dust.dust_detection.adapter import select_reference_images
from pipeline.steps.sensor_dust.dust_detection.detector import DustSpot, merge_dust_spots


def _spot(x: float, y: float, size: float, confidence: float, imgsz: int) -> DustSpot:
    return DustSpot(x=x, y=y, width=size, height=size, confidence=confidence, imgsz=[imgsz])


class TestMergeDustSpots:
    def test_same_spot_at_two_sizes_is_merged_keeping_best_detection(self):
        """Overlapping detections from two inference sizes become one spot with both sizes."""
        merged = merge_dust_spots([_spot(100, 100, 60, 0.5, 1920), _spot(110, 95, 70, 0.8, 2560)])

        assert len(merged) == 1
        assert merged[0].confidence == 0.8
        assert (merged[0].x, merged[0].y) == (110, 95)
        assert merged[0].imgsz == [1920, 2560]

    def test_distant_spots_stay_separate(self):
        """Spots further apart than half the larger box are distinct."""
        merged = merge_dust_spots([_spot(100, 100, 60, 0.7, 1920), _spot(200, 100, 60, 0.6, 1920)])

        assert len(merged) == 2

    def test_result_sorted_by_confidence_and_inputs_untouched(self):
        """Output is highest confidence first; input objects are not mutated."""
        low, high = _spot(0, 0, 40, 0.3, 1920), _spot(500, 500, 40, 0.9, 2560)
        merged = merge_dust_spots([low, high, _spot(5, 0, 40, 0.2, 2560)])

        assert [s.confidence for s in merged] == [0.9, 0.3]
        assert low.imgsz == [1920]

    def test_empty_input(self):
        assert merge_dust_spots([]) == []


class TestSelectReferenceImages:
    def test_hdr_group_uses_reference_shot_per_bracket(self):
        group = {
            "type": "hdr+panorama",
            "brackets": [
                {"shots": [{"filename": "a1"}, {"filename": "a2", "reference_shot": True}, {"filename": "a3"}]},
                {"shots": [{"filename": "b1", "reference_shot": True}, {"filename": "b2"}]},
            ],
        }
        assert select_reference_images(group) == [(0, "a2"), (1, "b1")]

    def test_hdr_bracket_without_flag_falls_back_to_middle_shot(self):
        group = {"type": "hdr", "brackets": [{"shots": [{"filename": "x"}, {"filename": "y"}, {"filename": "z"}]}]}
        assert select_reference_images(group) == [(0, "y")]

    def test_panorama_and_single_use_every_shot(self):
        panorama = {"type": "panorama", "brackets": [{"shots": [{"filename": "p1"}]}, {"shots": [{"filename": "p2"}]}]}
        single = {"type": "single", "brackets": [{"shots": [{"filename": "s1", "reference_shot": True}]}]}

        assert select_reference_images(panorama) == [(0, "p1"), (1, "p2")]
        assert select_reference_images(single) == [(0, "s1")]
