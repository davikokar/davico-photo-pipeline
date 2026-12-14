"""Spike: compare automatic sensor dust removal methods on known dust spots.

Deliberately isolated from the pipeline — nothing in ``src/`` imports this.

Dust on the sensor casts a soft, semi-transparent shadow: the scene is still there, only
attenuated by a few percent. Each spot is processed in a window around its centre:

1. **Spot shape** — the spot-free background is estimated by normalized convolution
   (a Gaussian blur that ignores the area around the spot) and the relative darkening
   ``1 - luminance / background`` is computed. The spot core is either the darkened region
   itself (``--mask shape``: thresholded darkening map, so rings and crescents are followed) or
   a disc whose radius is read from the radial darkening profile (``--mask disc``). The mask
   is the core plus a raised-cosine feather.
2. **Removal methods**, all blended into the image through that soft mask:

   - ``gain``  — divides out the smooth attenuation field (blurred image / background) per
     channel; the grain and texture under the spot are kept.
   - ``telea`` / ``ns`` — OpenCV inpainting (Telea, Navier-Stokes); fills from the mask border.
   - ``lama``  — LaMa deep inpainting (Apache-2.0, TorchScript ``big-lama.pt``) on the window.

3. **Metrics** per spot and method:

   - ``residual`` — remaining relative darkening in the spot core (0 = removed, < 0 = over-brightened)
   - ``grain``    — high-frequency std-dev in the core / in a surrounding ring
     (1 = same grain as the surroundings, < 1 = smoothed patch)

Usage (from this folder, in its own venv)::

    pip install -r requirements.txt
    python dust_removal_spike.py C:/Temp/dust/IMG_0001.JPG --truth truth.json --output-dir ./out
    python dust_removal_spike.py C:/Temp/dust/*.JPG --truth truth.json --methods gain telea --save-full

``truth.json`` uses the KlarSky spike format, keyed by file name or path. An optional third
value overrides ``--max-radius`` (the largest spot radius searched) for that spot::

    {"IMG_0001.JPG": [[1520, 830], [4012, 2210, 120]]}

Spot coordinates of a reference image are valid on its HDR mix output, so the same points can
be reused keyed by the ``*_mixed.jpg`` file name.

Outputs: one comparison panel per spot (top row as-is, bottom row contrast-stretched with the
original's stretch so the columns are comparable; the ``mask`` column outlines the core in
red and the feather limit in yellow), ``report.json`` and, with ``--save-full``, one cleaned
full-size image per method.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, JpegImagePlugin
from torch.hub import download_url_to_file, get_dir

logger = logging.getLogger("dust_removal_spike")

METHODS = ("gain", "telea", "ns", "lama")
MASK_MODES = ("shape", "disc")
# TorchScript export of big-lama published by the simple-lama-inpainting project; loaded
# directly because that package pins numpy<2 / pillow<10
LAMA_MODEL_URL = "https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt"
DEFAULT_MAX_RADIUS = 120
LUMA_WEIGHTS = np.array([0.114, 0.587, 0.299], dtype=np.float32)  # BGR order
DEFAULT_EDGE_FRACTION = 0.15  # darkening level, as a fraction of the peak, taken as the spot edge
DEFAULT_FEATHER_RATIO = 0.3  # feather width as a fraction of the spot radius
DEFAULT_GAIN_SIGMA = 3.0  # px; attenuation blur of the gain method
NOISE_SIGMAS = 3.0  # shape mask: the edge level is at least this many std-devs of the background noise
MIN_COMPONENT_SHARE = 0.2  # shape mask: keep darkened blobs carrying this share of the largest one
MIN_PEAK_DEFICIT = 0.003  # below this no spot is visible at the given position
MASK_THRESHOLD = 0.05  # soft-mask level above which inpainting methods treat pixels as a hole
PANEL_CELL = 256
EXIF_ORIENTATION_TAG = 274


@dataclass
class Spot:
    """Spot shape in window coordinates."""

    cx: float
    cy: float
    radius: float  # equivalent radius of the core area
    feather: float
    peak_deficit: float
    core: np.ndarray  # bool HxW
    gap: np.ndarray  # float32 HxW, distance in px to the core (0 inside)

    @property
    def outer(self) -> float:
        return self.radius + self.feather

    def describe(self, x0: int, y0: int) -> dict:
        return {
            "centre": [round(self.cx + x0, 1), round(self.cy + y0, 1)],
            "radius": round(self.radius, 1),
            "feather": round(self.feather, 1),
            "core_px": int(self.core.sum()),
            "peak_deficit": round(self.peak_deficit, 4),
        }


# ---------------------------------------------------------------------------
# Spot shape
# ---------------------------------------------------------------------------


def estimate_spot(
    crop: np.ndarray,
    cx: float,
    cy: float,
    max_radius: float,
    mask_mode: str = "shape",
    edge_fraction: float = DEFAULT_EDGE_FRACTION,
    feather_ratio: float = DEFAULT_FEATHER_RATIO,
) -> tuple[Spot, np.ndarray]:
    """Locate the spot and estimate the spot-free background.

    Pass 1 excludes a generous disc (``max_radius``) to measure the darkening and find the core;
    pass 2 excludes only the core plus feather so the background follows local gradients closely.

    :param np.ndarray crop: BGR float32 window
    :param float cx: Approximate spot centre x (window coordinates)
    :param float cy: Approximate spot centre y (window coordinates)
    :param float max_radius: Largest spot radius searched
    :param str mask_mode: ``shape`` (darkened region) or ``disc``
    :param float edge_fraction: Darkening level (fraction of the peak) taken as the spot edge
    :param float feather_ratio: Feather width as a fraction of the radius
    :return: Spot and the per-channel background (same shape as ``crop``)
    """
    luma = _luma(crop)
    smooth = cv2.GaussianBlur(luma, (0, 0), 1.5)

    dist = _distance(luma.shape, cx, cy)
    background = masked_background(luma, (dist > max_radius).astype(np.float32), max_radius / 2)
    deficit = 1.0 - smooth / np.maximum(background, 1e-3)

    # The blurred darkening of a shadow peaks near its centre
    blurred = cv2.GaussianBlur(deficit, (0, 0), max(2.0, max_radius / 8))
    search = np.where(dist <= max_radius / 2, blurred, -np.inf)
    peak_y, peak_x = np.unravel_index(np.argmax(search), search.shape)
    cx, cy = float(peak_x), float(peak_y)

    radius, peak = _radius_from_profile(deficit, cx, cy, int(max_radius), edge_fraction)
    core = None
    if mask_mode == "shape" and peak >= MIN_PEAK_DEFICIT:
        core = _shape_core(deficit, dist, max_radius, edge_fraction)
    if core is None:
        core = _distance(luma.shape, cx, cy) <= radius
    else:
        radius = float(np.sqrt(core.sum() / np.pi))
        ys, xs = np.nonzero(core)
        cx, cy = float(xs.mean()), float(ys.mean())

    gap = cv2.distanceTransform((~core).astype(np.uint8), cv2.DIST_L2, 5)
    feather = max(3.0, feather_ratio * radius)
    valid = (gap > feather + 2).astype(np.float32)
    background = masked_background(crop, valid, max(3.0, (radius + feather) / 2))
    return Spot(cx, cy, radius, feather, peak, core, gap), background


def _shape_core(deficit: np.ndarray, dist: np.ndarray, max_radius: float, edge_fraction: float) -> np.ndarray | None:
    """Darkened region inside ``max_radius``: thresholded, closed, small noise blobs dropped.

    The threshold is relative to the peak darkening but never below the background noise,
    otherwise faint spots grow into the surrounding grain.
    """
    level = cv2.GaussianBlur(deficit, (0, 0), 3)
    inside = dist <= max_radius
    outside = (dist > max_radius) & (dist <= 1.5 * max_radius)
    peak = float(np.percentile(level[inside], 99))
    noise = float(level[outside].std()) if outside.any() else 0.0
    threshold = max(edge_fraction * peak, NOISE_SIGMAS * noise)

    region = ((level > threshold) & inside).astype(np.uint8)
    region = cv2.morphologyEx(region, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    count, labels = cv2.connectedComponents(region)
    if count < 2:
        return None
    # A spot may split into several blobs (rings, crescents): keep those carrying real darkening
    mass = np.bincount(labels.ravel(), weights=np.clip(level, 0, None).ravel(), minlength=count)[1:]
    keep = np.nonzero(mass >= MIN_COMPONENT_SHARE * mass.max())[0] + 1
    return np.isin(labels, keep)


def masked_background(values: np.ndarray, valid: np.ndarray, sigma: float) -> np.ndarray:
    """Normalized convolution: Gaussian-weighted mean of the valid pixels only.

    Fills the excluded disc with a smooth interpolation of its surroundings.

    :param np.ndarray values: 2D or HxWxC float32 image
    :param np.ndarray valid: HxW float32, 1 where the pixel is spot-free
    :param float sigma: Gaussian sigma in pixels
    :return: Background estimate, same shape as ``values``
    """
    weight = cv2.GaussianBlur(valid, (0, 0), sigma)
    if values.ndim == 3:
        valid, weight = valid[..., None], weight[..., None]
    blurred = cv2.GaussianBlur(values * valid, (0, 0), sigma)
    return blurred / np.maximum(weight, 1e-6)


def _radius_from_profile(
    deficit: np.ndarray, cx: float, cy: float, max_radius: int, edge_fraction: float
) -> tuple[float, float]:
    """Radius where the mean ring darkening falls below ``edge_fraction`` of its peak."""
    dist = np.rint(_distance(deficit.shape, cx, cy)).astype(int)
    inside = dist <= max_radius
    sums = np.bincount(dist[inside], weights=deficit[inside], minlength=max_radius + 1)
    counts = np.bincount(dist[inside], minlength=max_radius + 1)
    profile = sums / np.maximum(counts, 1)
    profile = np.convolve(np.pad(profile, 1, mode="edge"), np.ones(3) / 3, mode="valid")

    peak = float(profile[:4].max())
    if peak < MIN_PEAK_DEFICIT:
        return max_radius / 2, peak
    below = np.nonzero(profile[1:] < edge_fraction * peak)[0]
    return (float(below[0] + 1) if below.size else float(max_radius)), peak


def soft_mask(spot: Spot) -> np.ndarray:
    """1 on the core, raised-cosine falloff to 0 across the feather."""
    t = np.clip(spot.gap / spot.feather, 0.0, 1.0)
    return (0.5 * (1.0 + np.cos(np.pi * t))).astype(np.float32)


# ---------------------------------------------------------------------------
# Removal methods
# ---------------------------------------------------------------------------


def remove_gain(crop: np.ndarray, background: np.ndarray, spot: Spot, sigma: float = DEFAULT_GAIN_SIGMA) -> np.ndarray:
    """Divide out the attenuation field; keeps the grain and texture under the spot.

    The attenuation is the locally blurred image over the background, so only its smooth
    (shadow) component is removed. It is clipped to <= 1 because dust only darkens. A small
    blur keeps the spot's edges (wider blurs leave a light/dark outline); a very small one
    starts removing grain.
    """
    attenuation = cv2.GaussianBlur(crop, (0, 0), sigma) / np.maximum(background, 1e-3)
    attenuation = np.clip(attenuation, 0.3, 1.0)
    # The attenuation is ~1 where there is no dust, so the full feather can be corrected at full
    # strength; fading it out there would leave the spot's soft edge as a faint outline
    extent = np.clip((spot.feather + 2 - spot.gap) / 2, 0.0, 1.0)
    return crop / (1.0 - extent[..., None] * (1.0 - attenuation))


def remove_inpaint(crop: np.ndarray, mask: np.ndarray, flag: int) -> np.ndarray:
    """OpenCV inpainting of the masked area."""
    hole = ((mask > MASK_THRESHOLD) * 255).astype(np.uint8)
    filled = cv2.inpaint(_to_uint8(crop), hole, 3, flag).astype(np.float32)
    return _blend(crop, filled, mask)


class LamaInpainter:
    """LaMa (big-lama TorchScript) inpainting of a window."""

    def __init__(self, model_path: Path | None, device: str):
        self.device = torch.device(device)
        path = model_path or _download_lama()
        logger.info("Loading LaMa from %s on %s", path, self.device)
        self.model = torch.jit.load(str(path), map_location=self.device).eval()

    def __call__(self, crop: np.ndarray, mask: np.ndarray) -> np.ndarray:
        height, width = mask.shape
        rgb = cv2.cvtColor(_to_uint8(crop), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        hole = (mask > MASK_THRESHOLD).astype(np.float32)

        # The network needs sides that are multiples of 8
        pad = ((0, -height % 8), (0, -width % 8))
        image = np.pad(rgb, (*pad, (0, 0)), mode="symmetric").transpose(2, 0, 1)
        hole = np.pad(hole, pad, mode="symmetric")[None]

        with torch.inference_mode():
            result = self.model(
                torch.from_numpy(np.ascontiguousarray(image))[None].to(self.device),
                torch.from_numpy(np.ascontiguousarray(hole))[None].to(self.device),
            )
        filled = result[0].permute(1, 2, 0).cpu().numpy()[:height, :width]
        filled = cv2.cvtColor(_to_uint8(filled * 255.0), cv2.COLOR_RGB2BGR).astype(np.float32)
        return _blend(crop, filled, mask)


def _download_lama() -> Path:
    cached = Path(get_dir()) / "checkpoints" / "big-lama.pt"
    if not cached.exists():
        cached.parent.mkdir(parents=True, exist_ok=True)
        logger.info("Downloading LaMa model to %s", cached)
        download_url_to_file(LAMA_MODEL_URL, str(cached), progress=True)
    return cached


def apply_method(
    method: str,
    crop: np.ndarray,
    mask: np.ndarray,
    background: np.ndarray,
    spot: Spot,
    lama: LamaInpainter | None,
    gain_sigma: float = DEFAULT_GAIN_SIGMA,
) -> np.ndarray:
    if method == "gain":
        return remove_gain(crop, background, spot, gain_sigma)
    if method == "telea":
        return remove_inpaint(crop, mask, cv2.INPAINT_TELEA)
    if method == "ns":
        return remove_inpaint(crop, mask, cv2.INPAINT_NS)
    if method == "lama" and lama is not None:
        return lama(crop, mask)
    raise ValueError(f"Unknown or unavailable method: {method}")


# ---------------------------------------------------------------------------
# Metrics and panels
# ---------------------------------------------------------------------------


def measure(crop: np.ndarray, background_luma: np.ndarray, spot: Spot) -> dict:
    """Remaining darkening in the spot core and grain relative to a surrounding ring."""
    luma = _luma(crop)
    ring_start = spot.feather + 4
    ring = (spot.gap >= ring_start) & (spot.gap <= ring_start + max(8.0, spot.radius / 2))

    residual = 1.0 - luma[spot.core].mean() / max(float(background_luma[spot.core].mean()), 1e-3)
    high = luma - cv2.GaussianBlur(luma, (0, 0), 2)
    # Spots at the image border may leave no ring inside the window
    grain = float(high[spot.core].std() / max(high[ring].std(), 1e-6)) if ring.any() else None
    return {"residual": round(float(residual), 4), "grain": None if grain is None else round(grain, 3)}


def build_panel(columns: list[tuple[str, np.ndarray]], spot: Spot) -> np.ndarray:
    """Side-by-side zoom on the spot: as-is on top, contrast-stretched below."""
    ys, xs = np.nonzero(spot.gap <= spot.feather)
    side = max(64, int(1.4 * max(np.ptp(xs), np.ptp(ys))))
    height, width = columns[0][1].shape[:2]
    x0 = int(np.clip((xs.min() + xs.max() - side) / 2, 0, max(width - side, 0)))
    y0 = int(np.clip((ys.min() + ys.max() - side) / 2, 0, max(height - side, 0)))
    views = [(label, _to_uint8(crop[y0 : y0 + side, x0 : x0 + side])) for label, crop in columns]

    low, high = np.percentile(cv2.cvtColor(views[0][1], cv2.COLOR_BGR2LAB)[:, :, 0], (1, 99))
    mask_view = _stretch(views[0][1], low, high)
    for region, colour in ((spot.core, (0, 0, 255)), (spot.gap <= spot.feather, (0, 255, 255))):
        contours, _ = cv2.findContours(
            region[y0 : y0 + side, x0 : x0 + side].astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE
        )
        cv2.drawContours(mask_view, contours, -1, colour, 1)

    top = [_cell(view, label) for label, view in views] + [_cell(np.zeros_like(views[0][1]), "")]
    bottom = [_cell(_stretch(view, low, high), "") for _, view in views] + [_cell(mask_view, "mask")]
    return np.vstack([np.hstack(top), np.hstack(bottom)])


def _cell(image: np.ndarray, label: str) -> np.ndarray:
    scale = PANEL_CELL / max(image.shape[:2])
    cell = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    cell = cv2.copyMakeBorder(cell, 0, PANEL_CELL - cell.shape[0], 0, PANEL_CELL - cell.shape[1], cv2.BORDER_CONSTANT)
    if label:
        cv2.rectangle(cell, (0, 0), (PANEL_CELL, 18), (0, 0, 0), -1)
        cv2.putText(cell, label, (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    return cv2.copyMakeBorder(cell, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(64, 64, 64))


def _stretch(image: np.ndarray, low: float, high: float) -> np.ndarray:
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    luminance = lab[:, :, 0].astype(np.float32)
    lab[:, :, 0] = np.clip((luminance - low) * 255.0 / max(high - low, 1.0), 0, 255).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def _label(name: str, metrics: dict) -> str:
    grain = "-" if metrics["grain"] is None else f"{metrics['grain']:.2f}"
    return f"{name} r={metrics['residual'] * 100:+.2f}% g={grain}"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _luma(image: np.ndarray) -> np.ndarray:
    return image @ LUMA_WEIGHTS


def _distance(shape: tuple[int, ...], cx: float, cy: float) -> np.ndarray:
    yy, xx = np.indices(shape[:2], dtype=np.float32)
    return np.hypot(xx - cx, yy - cy)


def _blend(base: np.ndarray, replacement: np.ndarray, mask: np.ndarray) -> np.ndarray:
    weight = mask[..., None]
    return base * (1.0 - weight) + replacement * weight


def _to_uint8(image: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(image), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def process_image(
    image_path: Path,
    points: list[list[float]],
    methods: list[str],
    lama: LamaInpainter | None,
    args: argparse.Namespace,
) -> dict:
    """Run every method on every known spot of one image; write panels and optional full images."""
    # cv2.imread applies EXIF orientation, matching the pipeline's spot coordinates
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot read {image_path}")
    height, width = image.shape[:2]
    working = {method: image.astype(np.float32) for method in methods} if args.save_full else {}
    spots = []

    for number, point in enumerate(points, start=1):
        x, y = float(point[0]), float(point[1])
        max_radius = float(point[2]) if len(point) > 2 else args.max_radius
        half = int(2 * max_radius)
        x0, y0 = max(0, int(x) - half), max(0, int(y) - half)
        x1, y1 = min(width, int(x) + half), min(height, int(y) + half)
        crop = image[y0:y1, x0:x1].astype(np.float32)

        spot, background = estimate_spot(
            crop, x - x0, y - y0, max_radius, args.mask, args.edge_fraction, args.feather_ratio
        )
        if spot.peak_deficit < MIN_PEAK_DEFICIT:
            logger.warning("%s spot %d at (%.0f, %.0f): no visible darkening", image_path.name, number, x, y)
        mask = soft_mask(spot)
        background_luma = _luma(background)

        original = measure(crop, background_luma, spot)
        columns = [(_label("original", original), crop)]
        results = {}
        for method in methods:
            start = time.perf_counter()
            cleaned = apply_method(method, crop, mask, background, spot, lama, args.gain_sigma)
            elapsed_ms = round((time.perf_counter() - start) * 1000, 1)
            results[method] = measure(cleaned, background_luma, spot) | {"ms": elapsed_ms}
            columns.append((_label(method, results[method]), cleaned))
            if method in working:
                region = working[method][y0:y1, x0:x1]
                region[:] = np.where(mask[..., None] > 0, cleaned, region)

        cv2.imwrite(str(args.output_dir / f"{image_path.stem}_s{number:02d}.png"), build_panel(columns, spot))
        spots.append(
            {"number": number, "given": [x, y], **spot.describe(x0, y0), "original": original, "methods": results}
        )
        logger.info(
            "%s s%02d r=%.0f px, darkening %.2f%% | %s",
            image_path.name, number, spot.radius, original["residual"] * 100,
            "  ".join(_label(method, metrics) for method, metrics in results.items()),
        )

    for method, cleaned in working.items():
        output = args.output_dir / f"{image_path.stem}_{method}.jpg"
        save_like_original(output, _to_uint8(cleaned), image_path)
    return {"image": str(image_path), "spots": spots}


def save_like_original(path: Path, image: np.ndarray, original_path: Path) -> None:
    """Write a JPEG with the original's quantization tables, chroma subsampling, EXIF and ICC.

    Re-encoding with the same tables on the same 8x8 block grid leaves untouched areas almost
    bit-identical, so only the retouched spots change. The pixels are turned back to the stored
    orientation because ``cv2.imread`` applied the EXIF orientation and the EXIF is copied as-is.

    :param Path path: Destination ``.jpg``
    :param np.ndarray image: BGR uint8 image in display orientation
    :param Path original_path: Source image whose encoding settings and metadata are reused
    """
    with Image.open(original_path) as source:
        stored = _undo_orientation(image, source.getexif().get(EXIF_ORIENTATION_TAG, 1))
        options = {key: source.info[key] for key in ("exif", "icc_profile") if source.info.get(key)}
        sampling = JpegImagePlugin.get_sampling(source) if source.format == "JPEG" else -1
        if sampling >= 0:
            options |= {"qtables": source.quantization, "subsampling": sampling}
        else:
            # Not a JPEG (or unknown sampling): highest quality, no chroma subsampling
            options |= {"quality": 100, "subsampling": 0}
    Image.fromarray(cv2.cvtColor(stored, cv2.COLOR_BGR2RGB)).save(path, "JPEG", **options)


def _undo_orientation(image: np.ndarray, orientation: int) -> np.ndarray:
    """Inverse of the EXIF orientation transform applied on read."""
    if orientation == 2:
        return image[:, ::-1]
    if orientation == 3:
        return image[::-1, ::-1]
    if orientation == 4:
        return image[::-1]
    if orientation == 5:
        return image.transpose(1, 0, 2)
    if orientation == 6:
        return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if orientation == 7:
        return image.transpose(1, 0, 2)[::-1, ::-1]
    if orientation == 8:
        return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    return image


def summarize(reports: list[dict], methods: list[str]) -> dict:
    """Mean absolute residual and mean grain ratio per method over all spots."""
    summary = {}
    for method in ["original", *methods]:
        metrics = [spot[method] if method == "original" else spot["methods"][method]
                   for report in reports for spot in report["spots"]]
        grains = [m["grain"] for m in metrics if m["grain"] is not None]
        summary[method] = {
            "spots": len(metrics),
            "mean_abs_residual": round(float(np.mean([abs(m["residual"]) for m in metrics])), 4) if metrics else None,
            "mean_grain": round(float(np.mean(grains)), 3) if grains else None,
            "mean_ms": round(float(np.mean([m["ms"] for m in metrics])), 1) if metrics and "ms" in metrics[0] else None,
        }
    return summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("images", nargs="+", type=Path, help="Images to clean")
    parser.add_argument("--truth", type=Path, required=True, help="JSON mapping file name -> [[x, y(, max_r)], ...]")
    parser.add_argument("--output-dir", type=Path, default=Path("out"))
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--max-radius", type=float, default=DEFAULT_MAX_RADIUS, help="Largest spot radius searched (px)")
    parser.add_argument("--mask", choices=MASK_MODES, default="shape", help="Spot core: darkened region or disc")
    parser.add_argument("--edge-fraction", type=float, default=DEFAULT_EDGE_FRACTION, help="Spot edge level")
    parser.add_argument("--feather-ratio", type=float, default=DEFAULT_FEATHER_RATIO, help="Feather / radius")
    parser.add_argument("--gain-sigma", type=float, default=DEFAULT_GAIN_SIGMA, help="Attenuation blur for gain (px)")
    parser.add_argument("--save-full", action="store_true", help="Write one cleaned full-size image per method")
    parser.add_argument("--lama-model", type=Path, help="Local big-lama.pt instead of downloading")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto", help="Device for LaMa")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = _parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    raw_truth = json.loads(args.truth.read_text(encoding="utf-8"))
    truth_by_name = {Path(key).name: points for key, points in raw_truth.items()}

    lama = None
    if "lama" in args.methods:
        device = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
        lama = LamaInpainter(args.lama_model, device)

    reports = []
    for image_path in args.images:
        points = truth_by_name.get(image_path.name, [])
        if not points:
            logger.warning("No known spots for %s in %s — skipped", image_path.name, args.truth)
            continue
        try:
            reports.append(process_image(image_path, points, args.methods, lama, args))
        except ValueError as error:
            logger.error("%s", error)

    summary = summarize(reports, args.methods)
    for method, values in summary.items():
        logger.info("%-8s %s", method, values)
    report = {"methods": args.methods, "summary": summary, "images": reports}
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Results written to %s", args.output_dir.resolve())


if __name__ == "__main__":
    main()
