"""Sky/ground segmentation for the HDR results mixer.

Hybrid approach:
  1. Coarse sky probability on a downscaled copy of the image, from a SegFormer
     model trained on ADE20K (which has a ``sky`` class). Using the soft-max
     probability rather than the argmax keeps transitions soft.
  2. Upscale to full resolution and refine with a guided filter driven by the
     full-resolution luminance, so the mask snaps to real edges (branches,
     rooftops) instead of the model's coarse 1/4-resolution output. This avoids
     halos when ground and sky opacities differ.
  3. Gaussian feathering for a gradual sky/ground transition.

The ``luminance`` method replaces step 1 with a model-free heuristic (bright,
low-texture regions connected to the top border) and keeps steps 2-3.

Uses Hugging Face ``transformers`` for the SegFormer model and
``opencv-contrib-python`` for ``cv2.ximgproc.guidedFilter``.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from transformers import SegformerForSemanticSegmentation

from pipeline.utils.logger import get_logger

logger = get_logger(__name__)

SKY_METHODS = ("hybrid", "luminance", "none")
DEFAULT_SEGMENTATION_MODEL = "nvidia/segformer-b2-finetuned-ade-512-512"

# SegFormer checkpoints are trained on ImageNet-normalised RGB input
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

_MODEL_CACHE: dict[tuple[str, str], tuple[SegformerForSemanticSegmentation, int, torch.device]] = {}


@dataclass(frozen=True)
class SkyMaskSettings:
    """Sky detection parameters (see ``hdr_results_mixer.sky_detection`` in the config)."""

    method: str = "hybrid"
    model: str = DEFAULT_SEGMENTATION_MODEL
    device: str = "auto"
    inference_width: int = 1024
    guided_filter_radius: int = 16
    guided_filter_eps: float = 1e-3
    feather_px: float = 25.0
    min_sky_fraction: float = 0.005
    luminance_texture_max: float = 0.04

    def __post_init__(self):
        if self.method not in SKY_METHODS:
            raise ValueError(f"sky_detection.method must be one of {SKY_METHODS}, got '{self.method}'")


def compute_sky_mask(image: np.ndarray, settings: SkyMaskSettings) -> np.ndarray:
    """Compute a soft sky mask for an image.

    :param np.ndarray image: Float32 BGR image in [0, 1]
    :param SkyMaskSettings settings: Detection settings
    :return: Float32 HxW mask in [0, 1] (1 = sky). All zeros when the method is
        ``none`` or the detected sky covers less than ``min_sky_fraction``.
    :rtype: np.ndarray
    """
    height, width = image.shape[:2]
    if settings.method == "none":
        return np.zeros((height, width), dtype=np.float32)

    small = _downscale(image, settings.inference_width)
    if settings.method == "hybrid":
        coarse = _model_sky_probability(small, settings.model, settings.device)
    else:
        coarse = _luminance_sky_probability(small, settings.luminance_texture_max)

    mask = cv2.resize(coarse, (width, height), interpolation=cv2.INTER_LINEAR)
    mask = _refine(mask, image, settings)

    # Interiors and close-ups: ignore spurious specks of "sky"
    if float(mask.mean()) < settings.min_sky_fraction:
        return np.zeros_like(mask)
    return mask


def _downscale(image: np.ndarray, target_width: int) -> np.ndarray:
    height, width = image.shape[:2]
    if width <= target_width:
        return image
    target_height = max(1, round(height * target_width / width))
    return cv2.resize(image, (target_width, target_height), interpolation=cv2.INTER_AREA)


def _refine(mask: np.ndarray, image: np.ndarray, settings: SkyMaskSettings) -> np.ndarray:
    """Edge-aware refinement (guided filter on luminance) followed by feathering."""
    if settings.guided_filter_radius > 0:
        guide = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        mask = cv2.ximgproc.guidedFilter(
            guide=guide,
            src=mask,
            radius=int(settings.guided_filter_radius),
            eps=float(settings.guided_filter_eps),
        )
    if settings.feather_px > 0:
        mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=float(settings.feather_px))
    return np.clip(mask, 0.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------------------
# Segmentation model
# ---------------------------------------------------------------------------


def _load_model(model_name: str, device: str) -> tuple[SegformerForSemanticSegmentation, int, torch.device]:
    """Load (and cache) the SegFormer model and the index of its ``sky`` class."""
    key = (model_name, device)
    if key not in _MODEL_CACHE:
        if device == "auto":
            torch_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            torch_device = torch.device(device)
        logger.info("sky_mask: loading %s on %s", model_name, torch_device)
        model = SegformerForSemanticSegmentation.from_pretrained(model_name).to(torch_device).eval()
        _MODEL_CACHE[key] = (model, _sky_label_id(model.config.id2label, model_name), torch_device)
    return _MODEL_CACHE[key]


def _sky_label_id(id2label: dict, model_name: str) -> int:
    for index, label in id2label.items():
        if str(label).strip().lower() == "sky":
            return int(index)
    raise ValueError(f"segmentation model '{model_name}' has no 'sky' class")


def _model_sky_probability(image: np.ndarray, model_name: str, device: str) -> np.ndarray:
    """Sky probability map at the resolution of ``image`` (float32 BGR in [0, 1])."""
    model, sky_id, torch_device = _load_model(model_name, device)

    rgb = image[:, :, ::-1]
    normalized = (rgb - _IMAGENET_MEAN) / _IMAGENET_STD
    pixel_values = torch.from_numpy(np.ascontiguousarray(normalized.transpose(2, 0, 1)))[None].to(torch_device)

    with torch.inference_mode():
        logits = model(pixel_values=pixel_values).logits
        logits = F.interpolate(logits, size=image.shape[:2], mode="bilinear", align_corners=False)
        probability = logits.softmax(dim=1)[0, sky_id]

    return probability.cpu().numpy().astype(np.float32)


# ---------------------------------------------------------------------------
# Luminance heuristic
# ---------------------------------------------------------------------------


def _luminance_sky_probability(image: np.ndarray, texture_max: float) -> np.ndarray:
    """Binary sky estimate: bright, smooth regions connected to the top border.

    Brightness threshold is Otsu on Lab lightness; texture is the local standard
    deviation of lightness. Only components touching the top row are kept, which
    rejects bright walls, water and snow lower in the frame.
    """
    lightness = cv2.cvtColor(image, cv2.COLOR_BGR2Lab)[:, :, 0] / 100.0
    window = max(3, (image.shape[1] // 100) | 1)

    local_mean = cv2.blur(lightness, (window, window))
    local_sq_mean = cv2.blur(lightness * lightness, (window, window))
    texture = np.sqrt(np.clip(local_sq_mean - local_mean * local_mean, 0.0, None))

    lightness_u8 = np.clip(lightness * 255.0, 0, 255).astype(np.uint8)
    otsu_threshold, _ = cv2.threshold(lightness_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    candidate = ((lightness_u8 >= otsu_threshold) & (texture <= texture_max)).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (window, window))
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE, kernel)

    _, labels = cv2.connectedComponents(candidate)
    top_labels = np.unique(labels[0])
    top_labels = top_labels[top_labels != 0]
    return np.isin(labels, top_labels).astype(np.float32)
