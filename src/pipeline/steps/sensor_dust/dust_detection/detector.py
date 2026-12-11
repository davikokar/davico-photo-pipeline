"""KlarSky dust spot detector (fine-tuned YOLOv8, AGPL-3.0).

The model only recognises spots that appear roughly 10–25 px wide in its input, so a
spot's size in the original image decides which inference size works. Each image is
therefore analysed at several inference sizes (``imgsz`` = longest side the image is
resized to before inference) and the detections are merged.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from ultralytics import YOLO

_MODEL_CACHE: dict[Path, YOLO] = {}


@dataclass
class DustSpot:
    """One detected dust spot, in full-resolution image pixels."""

    x: float
    y: float
    width: float
    height: float
    confidence: float
    imgsz: list[int] = field(default_factory=list)


def load_model(model_path: Path) -> YOLO:
    """Load the model weights, once per process.

    :param Path model_path: Path to the ``.pt`` weights
    :return: Loaded YOLO model
    :raises FileNotFoundError: If the weights file does not exist
    """
    model_path = Path(model_path).resolve()
    if model_path not in _MODEL_CACHE:
        if not model_path.exists():
            raise FileNotFoundError(f"Dust detection model not found: {model_path}")
        _MODEL_CACHE[model_path] = YOLO(str(model_path))
    return _MODEL_CACHE[model_path]


def detect_dust_spots(
    image: np.ndarray,
    model: YOLO,
    imgsz_list: list[int],
    confidence: float,
) -> list[DustSpot]:
    """Detect dust spots at every inference size and merge the results.

    :param np.ndarray image: BGR image, EXIF orientation already applied
    :param YOLO model: Loaded model
    :param list[int] imgsz_list: Inference sizes to run
    :param float confidence: Minimum detection confidence
    :return: Merged spots, highest confidence first
    """
    candidates: list[DustSpot] = []
    for imgsz in imgsz_list:
        result = model.predict(image, conf=confidence, imgsz=imgsz, verbose=False)[0]
        boxes = result.boxes.xyxy.cpu().numpy()
        scores = result.boxes.conf.cpu().numpy()
        for (x1, y1, x2, y2), score in zip(boxes, scores):
            candidates.append(
                DustSpot(
                    x=float(x1 + x2) / 2,
                    y=float(y1 + y2) / 2,
                    width=float(x2 - x1),
                    height=float(y2 - y1),
                    confidence=float(score),
                    imgsz=[imgsz],
                )
            )
    return merge_dust_spots(candidates)


def merge_dust_spots(candidates: list[DustSpot]) -> list[DustSpot]:
    """Merge detections of the same spot found at different inference sizes.

    Greedy, highest confidence first: a candidate joins an already kept spot when the
    centres are closer than half the larger box side. The kept spot keeps its geometry
    and confidence and records the extra inference size.

    :param list[DustSpot] candidates: Raw detections from all inference sizes
    :return: De-duplicated spots, highest confidence first
    """
    merged: list[DustSpot] = []
    for candidate in sorted(candidates, key=lambda s: s.confidence, reverse=True):
        for spot in merged:
            reach = max(spot.width, spot.height, candidate.width, candidate.height) / 2
            if math.hypot(spot.x - candidate.x, spot.y - candidate.y) <= reach:
                spot.imgsz = sorted(set(spot.imgsz) | set(candidate.imgsz))
                break
        else:
            merged.append(replace(candidate, imgsz=list(candidate.imgsz)))
    return merged
