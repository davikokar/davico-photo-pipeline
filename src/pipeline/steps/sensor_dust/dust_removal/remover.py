"""Pure image worker for sensor dust spot removal.

Dust on the sensor casts a soft, semi-transparent shadow: the scene is still recorded, only
attenuated by a few percent. Each spot is retouched in a window around it:

1. **Background** — a quadratic surface fitted to the pixels around the spot, plus a
   normalized convolution (a Gaussian blur that ignores the spot) of what the surface does not
   explain, estimates the image without the shadow. The surface keeps sky gradients from
   biasing the estimate inside the excluded area.
2. **Shape** — the relative darkening ``1 - luminance / background`` is thresholded into the
   spot core, so rings and crescents are followed. Cores too small to trust fall back to a
   disc whose radius is read from the radial darkening profile.
3. **Gain correction** — the smooth attenuation (lightly blurred image / background) is divided
   out per channel over the core and a feather around it. The grain and texture under the
   spot are kept, whereas inpainting would repaint the area.

Spots whose core is darkened by less than ``min_darkening`` on average are left untouched. The
comparison with OpenCV and LaMa inpainting that led to this method lives in ``spikes/dust_removal``.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import cv2
import numpy as np

LUMA_WEIGHTS = np.array([0.114, 0.587, 0.299], dtype=np.float32)  # BGR order
NOISE_SIGMAS = 3.0  # the shape threshold is at least this many std-devs of the background noise
MIN_COMPONENT_SHARE = 0.2  # keep darkened blobs carrying this share of the strongest one's darkening
MIN_CORE_RADIUS = 3.0  # px; smaller shape cores are replaced by a disc


@dataclass(frozen=True)
class RemovalSettings:
    """Tuning of the gain correction (``steps.sensor_dust.dust_removal`` in the config)."""

    search_radius_factor: float = 1.5  # spot search radius as a multiple of the detected box size
    min_search_radius: float = 20.0  # px
    edge_fraction: float = 0.15  # darkening level, as a fraction of the peak, taken as the spot edge
    feather_ratio: float = 0.3  # soft edge width as a fraction of the spot radius
    gain_sigma: float = 3.0  # px; larger leaves an outline around the spot, smaller removes grain
    min_darkening: float = 0.003  # spots darkening the image less than this are left untouched

    @classmethod
    def from_config(cls, params: dict) -> RemovalSettings:
        """Build the settings from a config section; unknown keys (e.g. ``enabled``) are ignored."""
        known = {field.name for field in fields(cls)}
        return cls(**{key: float(value) for key, value in params.items() if key in known})


@dataclass
class SpotRemoval:
    """Outcome for one spot, in full-image coordinates."""

    removed: bool
    x: float  # centre of the measured darkening
    y: float
    radius: float  # equivalent radius of the spot core
    darkening_before: float  # mean relative darkening in the core
    darkening_after: float


@dataclass
class _Spot:
    """Spot shape in window coordinates."""

    cx: float
    cy: float
    radius: float
    feather: float
    peak_darkening: float
    core: np.ndarray  # bool HxW
    gap: np.ndarray  # float32 HxW, distance in px to the core (0 inside)


def remove_spot(image: np.ndarray, x: float, y: float, size: float, settings: RemovalSettings) -> SpotRemoval:
    """Retouch one dust spot in place.

    :param np.ndarray image: BGR image (uint8, uint16 or float), modified in place
    :param float x: Detected spot centre x
    :param float y: Detected spot centre y
    :param float size: Largest side of the detected box, in px
    :param RemovalSettings settings: Tuning
    :return: What was measured and whether the spot was retouched
    :raises ValueError: If the spot lies outside the image
    """
    height, width = image.shape[:2]
    if not (0 <= x < width and 0 <= y < height):
        raise ValueError(f"Spot ({x:.0f}, {y:.0f}) outside the {width}x{height} image")

    max_radius = max(settings.min_search_radius, settings.search_radius_factor * size)
    half = int(np.ceil(2 * max_radius))
    x0, y0 = max(0, int(x) - half), max(0, int(y) - half)
    window = image[y0 : min(height, int(y) + half + 1), x0 : min(width, int(x) + half + 1)]
    crop = window.astype(np.float32)

    spot, background = _estimate_spot(crop, x - x0, y - y0, max_radius, settings)
    before = _darkening(crop, background, spot.core)
    result = SpotRemoval(False, spot.cx + x0, spot.cy + y0, spot.radius, before, before)
    if before < settings.min_darkening:
        return result

    window[:] = _to_dtype(_divide_attenuation(crop, background, spot, settings.gain_sigma), image.dtype)
    result.removed = True
    result.darkening_after = _darkening(window.astype(np.float32), background, spot.core)
    return result


# ---------------------------------------------------------------------------
# Spot shape
# ---------------------------------------------------------------------------


def _estimate_spot(
    crop: np.ndarray, cx: float, cy: float, max_radius: float, settings: RemovalSettings
) -> tuple[_Spot, np.ndarray]:
    """Locate the spot and estimate the spot-free background (per channel).

    Pass 1 excludes a generous disc (``max_radius``) to measure the darkening and find the core;
    pass 2 excludes only the core and its feather so the background follows local gradients.
    """
    luma = _luma(crop)
    smooth = cv2.GaussianBlur(luma, (0, 0), 1.5)

    dist = _distance(luma.shape, cx, cy)
    background = _masked_background(luma, (dist > max_radius).astype(np.float32), max_radius / 2)
    darkening = 1.0 - smooth / np.maximum(background, 1e-3)

    # The blurred darkening of a shadow peaks near its centre
    blurred = cv2.GaussianBlur(darkening, (0, 0), max(2.0, max_radius / 8))
    search = np.where(dist <= max_radius / 2, blurred, -np.inf)
    peak_y, peak_x = np.unravel_index(np.argmax(search), search.shape)
    cx, cy = float(peak_x), float(peak_y)
    peak = float(search[peak_y, peak_x])

    radius = _radius_from_profile(darkening, cx, cy, int(max_radius), settings.edge_fraction)
    core = None
    if peak >= settings.min_darkening:
        core = _shape_core(darkening, dist, max_radius, settings.edge_fraction)
    if core is not None and np.sqrt(core.sum() / np.pi) >= MIN_CORE_RADIUS:
        radius = float(np.sqrt(core.sum() / np.pi))
        ys, xs = np.nonzero(core)
        cx, cy = float(xs.mean()), float(ys.mean())
    else:
        radius = min(max(radius, MIN_CORE_RADIUS), max_radius / 2)
        core = _distance(luma.shape, cx, cy) <= radius

    gap = cv2.distanceTransform((~core).astype(np.uint8), cv2.DIST_L2, 5)
    feather = max(3.0, settings.feather_ratio * radius)
    valid = (gap > feather + 2).astype(np.float32)
    background = _masked_background(crop, valid, max(3.0, (radius + feather) / 2))
    return _Spot(cx, cy, radius, feather, peak, core, gap), background


def _masked_background(values: np.ndarray, valid: np.ndarray, sigma: float) -> np.ndarray:
    """Estimate the image under the excluded area from the valid pixels around it.

    A quadratic surface fitted to the valid pixels carries the large-scale gradient; a
    normalized convolution (Gaussian-weighted mean of the valid pixels only) of the residual
    adds local detail. Normalized convolution alone is biased on gradients: inside the hole
    the weights lean towards the nearest edge, so one side comes out too bright.
    """
    height, width = valid.shape
    yy, xx = np.indices((height, width), dtype=np.float64)
    xx, yy = xx / max(width - 1, 1) - 0.5, yy / max(height - 1, 1) - 0.5
    terms = np.stack([np.ones_like(xx), xx, yy, xx * xx, xx * yy, yy * yy], axis=-1).reshape(-1, 6)
    flat = values.reshape(height * width, -1).astype(np.float64)
    inside = valid.ravel() > 0
    coefficients, *_ = np.linalg.lstsq(terms[inside], flat[inside], rcond=None)
    surface = (terms @ coefficients).astype(np.float32).reshape(values.shape)

    residual = values - surface
    weight = cv2.GaussianBlur(valid, (0, 0), sigma)
    if values.ndim == 3:
        valid, weight = valid[..., None], weight[..., None]
    blurred = cv2.GaussianBlur(residual * valid, (0, 0), sigma)
    return surface + blurred / np.maximum(weight, 1e-6)


def _radius_from_profile(
    darkening: np.ndarray, cx: float, cy: float, max_radius: int, edge_fraction: float
) -> float:
    """Radius where the mean ring darkening falls below ``edge_fraction`` of its peak."""
    dist = np.rint(_distance(darkening.shape, cx, cy)).astype(int)
    inside = dist <= max_radius
    sums = np.bincount(dist[inside], weights=darkening[inside], minlength=max_radius + 1)
    counts = np.bincount(dist[inside], minlength=max_radius + 1)
    profile = sums / np.maximum(counts, 1)
    profile = np.convolve(np.pad(profile, 1, mode="edge"), np.ones(3) / 3, mode="valid")

    peak = float(profile[:4].max())
    below = np.nonzero(profile[1:] < edge_fraction * peak)[0]
    return float(below[0] + 1) if below.size else float(max_radius)


def _shape_core(darkening: np.ndarray, dist: np.ndarray, max_radius: float, edge_fraction: float) -> np.ndarray | None:
    """Darkened region near the detected centre: thresholded, closed, noise blobs dropped.

    The region is limited to ``max_radius / 2`` (0.75x the detected box size by default) so
    darker scene structure next to the spot, such as clouds, is not taken for dust. The
    threshold is relative to the peak darkening but never below the background noise,
    otherwise faint spots grow into the surrounding grain.
    """
    level = cv2.GaussianBlur(darkening, (0, 0), 3)
    inside = dist <= max_radius / 2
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


# ---------------------------------------------------------------------------
# Correction and measurement
# ---------------------------------------------------------------------------


def _divide_attenuation(crop: np.ndarray, background: np.ndarray, spot: _Spot, sigma: float) -> np.ndarray:
    """Divide out the smooth attenuation over the core and its feather.

    Clipped to <= 1 because dust only darkens. The attenuation is ~1 where there is no dust,
    so the whole feather is corrected at full strength; fading the correction out there would
    leave the spot's soft edge as a faint outline.
    """
    attenuation = cv2.GaussianBlur(crop, (0, 0), sigma) / np.maximum(background, 1e-3)
    attenuation = np.clip(attenuation, 0.3, 1.0)
    extent = np.clip((spot.feather + 2 - spot.gap) / 2, 0.0, 1.0)
    return crop / (1.0 - extent[..., None] * (1.0 - attenuation))


def _darkening(crop: np.ndarray, background: np.ndarray, core: np.ndarray) -> float:
    """Mean relative darkening of the core against the background."""
    return float(1.0 - _luma(crop)[core].mean() / max(float(_luma(background)[core].mean()), 1e-3))


def _to_dtype(values: np.ndarray, dtype: np.dtype) -> np.ndarray:
    if np.issubdtype(dtype, np.integer):
        return np.clip(np.rint(values), 0, np.iinfo(dtype).max).astype(dtype)
    return values.astype(dtype)


def _luma(image: np.ndarray) -> np.ndarray:
    return image @ LUMA_WEIGHTS


def _distance(shape: tuple[int, ...], cx: float, cy: float) -> np.ndarray:
    yy, xx = np.indices(shape[:2], dtype=np.float32)
    return np.hypot(xx - cx, yy - cy)
