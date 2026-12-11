"""Spike: evaluate the KlarSky dust spot detector (YOLOv8) on images with known dust.

Deliberately isolated from the pipeline — nothing in ``src/`` imports this.

Model: https://huggingface.co/fujiba/klarsky-dust-spot-detector-experimental (AGPL-3.0)

Two inference modes are compared:

- ``full``  — whole image downscaled to ``--imgsz`` (standard YOLO usage); small spots
  on large frames may vanish in the downscale.
- ``tiled`` — full-resolution overlapping tiles, detections shifted back to image
  coordinates and de-duplicated with non-maximum suppression.

Usage (from this folder, in its own venv)::

    pip install -r requirements.txt
    python klarsky_spike.py C:/Temp/dust/IMG_0001.JPG --output-dir ./out
    python klarsky_spike.py C:/Temp/dust/*.JPG --truth truth.json --mode both --conf 0.15
    python klarsky_spike.py C:/Temp/dust/IMG_0001.JPG --mode full --imgsz 1280 1920 2560 3200

``truth.json`` (optional) maps image file names to known spot centres in pixels::

    {"IMG_0001.JPG": [[1520, 830], [4012, 2210]]}

Outputs per image and mode: an overlay (red = detections, green = known spots),
zoomed crops of every detection, and a JSON with detections and the evaluation.
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
from huggingface_hub import hf_hub_download
from ultralytics import YOLO

logger = logging.getLogger("klarsky_spike")

REPO_ID = "fujiba/klarsky-dust-spot-detector-experimental"
WEIGHTS_FILENAME = "klarsky_dust_spot_detector_experimental.pt"
CROP_PADDING = 48
CROP_MIN_SIZE = 256


@dataclass
class Detection:
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float

    def contains(self, x: float, y: float, margin: float) -> bool:
        return self.x1 - margin <= x <= self.x2 + margin and self.y1 - margin <= y <= self.y2 + margin


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------


def load_model(weights: Path | None) -> YOLO:
    """Load the KlarSky weights, downloading them from Hugging Face if no local path is given.

    :param weights: Optional local ``.pt`` file
    :return: Ultralytics YOLO model
    """
    path = weights or Path(hf_hub_download(repo_id=REPO_ID, filename=WEIGHTS_FILENAME))
    logger.info("Loading weights from %s", path)
    return YOLO(str(path))


def predict_full(model: YOLO, image: np.ndarray, conf: float, imgsz: int) -> list[Detection]:
    """Run the model once on the whole (internally downscaled) image."""
    result = model.predict(image, conf=conf, imgsz=imgsz, verbose=False)[0]
    return _to_detections(result, 0, 0)


def predict_tiled(
    model: YOLO,
    image: np.ndarray,
    conf: float,
    tile_size: int,
    overlap: float,
    iou: float,
) -> list[Detection]:
    """Run the model on overlapping full-resolution tiles and merge the detections.

    :param YOLO model: Loaded model
    :param np.ndarray image: BGR image
    :param float conf: Minimum confidence
    :param int tile_size: Tile edge in pixels (also used as inference size, so no downscale)
    :param float overlap: Fraction of overlap between neighbouring tiles
    :param float iou: IoU threshold for merging duplicates from overlapping tiles
    :return: Detections in full-image coordinates
    """
    height, width = image.shape[:2]
    detections: list[Detection] = []
    for y0 in _tile_origins(height, tile_size, overlap):
        for x0 in _tile_origins(width, tile_size, overlap):
            tile = image[y0 : y0 + tile_size, x0 : x0 + tile_size]
            result = model.predict(tile, conf=conf, imgsz=tile_size, verbose=False)[0]
            detections.extend(_to_detections(result, x0, y0))
    return _nms(detections, conf, iou)


def _tile_origins(length: int, tile: int, overlap: float) -> list[int]:
    if length <= tile:
        return [0]
    step = max(1, int(tile * (1 - overlap)))
    origins = list(range(0, length - tile, step))
    # Last tile is aligned to the border so the edge is always covered
    origins.append(length - tile)
    return origins


def _to_detections(result, offset_x: int, offset_y: int) -> list[Detection]:
    boxes = result.boxes.xyxy.cpu().numpy()
    scores = result.boxes.conf.cpu().numpy()
    return [
        Detection(
            float(x1 + offset_x), float(y1 + offset_y), float(x2 + offset_x), float(y2 + offset_y), float(score)
        )
        for (x1, y1, x2, y2), score in zip(boxes, scores)
    ]


def _nms(detections: list[Detection], conf: float, iou: float) -> list[Detection]:
    if not detections:
        return []
    rects = [[d.x1, d.y1, d.x2 - d.x1, d.y2 - d.y1] for d in detections]
    scores = [d.confidence for d in detections]
    keep = cv2.dnn.NMSBoxes(rects, scores, conf, iou)
    return [detections[i] for i in np.array(keep).flatten()]


# ---------------------------------------------------------------------------
# Evaluation and output
# ---------------------------------------------------------------------------


def evaluate(detections: list[Detection], truth: list[list[float]], margin: float) -> dict:
    """Match known spot centres against detection boxes.

    A known spot is found if it lies inside a box (grown by ``margin`` px); a detection
    matching no known spot counts as a false positive.
    """
    found = [p for p in truth if any(d.contains(p[0], p[1], margin) for d in detections)]
    false_positives = [d for d in detections if not any(d.contains(p[0], p[1], margin) for p in truth)]
    return {
        "known_spots": len(truth),
        "found": len(found),
        "missed": [p for p in truth if p not in found],
        "false_positives": len(false_positives),
        "recall": round(len(found) / len(truth), 3) if truth else None,
    }


def write_outputs(
    image: np.ndarray,
    detections: list[Detection],
    truth: list[list[float]],
    output_dir: Path,
    name: str,
) -> None:
    """Write the overlay image and zoomed crops for one image/mode."""
    thickness = max(2, image.shape[1] // 1500)
    overlay = image.copy()
    for point in truth:
        cv2.circle(overlay, (int(point[0]), int(point[1])), 12 * thickness, (0, 255, 0), thickness)
    for det in detections:
        p1, p2 = (int(det.x1), int(det.y1)), (int(det.x2), int(det.y2))
        cv2.rectangle(overlay, p1, p2, (0, 0, 255), thickness)
        cv2.putText(
            overlay, f"{det.confidence:.2f}", (p1[0], p1[1] - 4), cv2.FONT_HERSHEY_SIMPLEX,
            0.6 * thickness, (0, 0, 255), thickness,
        )
    cv2.imwrite(str(output_dir / f"{name}_overlay.jpg"), overlay)

    crops_dir = output_dir / "crops"
    crops_dir.mkdir(exist_ok=True)
    height, width = image.shape[:2]
    for i, det in enumerate(detections):
        x1, y1 = max(0, int(det.x1) - CROP_PADDING), max(0, int(det.y1) - CROP_PADDING)
        x2, y2 = min(width, int(det.x2) + CROP_PADDING), min(height, int(det.y2) + CROP_PADDING)
        crop = overlay[y1:y2, x1:x2]
        # Spots are tiny — upscale crops so they are reviewable
        scale = max(1.0, CROP_MIN_SIZE / max(1, min(crop.shape[:2])))
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
        cv2.imwrite(str(crops_dir / f"{name}_{i:03d}_{det.confidence:.2f}.png"), crop)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("images", nargs="+", type=Path, help="Images to analyse")
    parser.add_argument("--output-dir", type=Path, default=Path("out"))
    parser.add_argument("--mode", choices=["full", "tiled", "both"], default="both")
    parser.add_argument("--conf", type=float, default=0.25, help="Minimum detection confidence")
    parser.add_argument(
        "--imgsz", type=int, nargs="+", default=[640], help="Inference size(s) for full mode; several values = sweep"
    )
    parser.add_argument("--tile-size", type=int, default=640)
    parser.add_argument("--overlap", type=float, default=0.2)
    parser.add_argument("--iou", type=float, default=0.5, help="NMS IoU threshold for tiled mode")
    parser.add_argument("--truth", type=Path, help="JSON mapping file name -> [[x, y], ...]")
    parser.add_argument("--margin", type=float, default=10.0, help="Tolerance in px when matching known spots")
    parser.add_argument("--weights", type=Path, help="Local .pt file instead of downloading")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = _parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    truth_by_name: dict[str, list[list[float]]] = {}
    if args.truth:
        raw_truth = json.loads(args.truth.read_text(encoding="utf-8"))
        truth_by_name = {Path(key).name: points for key, points in raw_truth.items()}

    model = load_model(args.weights)
    modes = ["full", "tiled"] if args.mode == "both" else [args.mode]
    summary = []

    for image_path in args.images:
        # cv2.imread applies EXIF orientation, matching the pipeline's reference images
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            logger.error("Cannot read %s — skipped", image_path)
            continue
        truth = truth_by_name.get(image_path.name, [])
        if args.truth and not truth:
            logger.warning("No known spots for %s in %s", image_path.name, args.truth)

        runs = []
        if "full" in modes:
            runs += [(f"full{size}", size) for size in args.imgsz]
        if "tiled" in modes:
            runs.append(("tiled", None))

        for mode, imgsz in runs:
            if imgsz is not None:
                detections = predict_full(model, image, args.conf, imgsz)
            else:
                detections = predict_tiled(model, image, args.conf, args.tile_size, args.overlap, args.iou)

            name = f"{image_path.stem}_{mode}"
            write_outputs(image, detections, truth, args.output_dir, name)
            report = {
                "image": str(image_path),
                "mode": mode,
                "size": [image.shape[1], image.shape[0]],
                "detections": [asdict(d) for d in detections],
                "evaluation": evaluate(detections, truth, args.margin) if truth else None,
            }
            (args.output_dir / f"{name}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            logger.info("%s [%s]: %d detection(s) %s", image_path.name, mode, len(detections), report["evaluation"] or "")
            summary.append({k: report[k] for k in ("image", "mode", "evaluation")} | {"detections": len(detections)})

    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Results written to %s", args.output_dir.resolve())


if __name__ == "__main__":
    main()
