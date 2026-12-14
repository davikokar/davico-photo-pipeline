"""Opacity-stack compositing of HDR merge results.

Layers are applied bottom to top with the standard "normal" blend mode:

    out = out * (1 - alpha) + layer * alpha

where ``alpha`` is the per-pixel opacity of the layer. Each layer has a ground and a
sky opacity; with a soft sky mask ``m`` in [0, 1] the per-pixel opacity is

    alpha = m * sky + (1 - m) * ground

Images are processed one at a time in float32 [0, 1] to keep peak memory at
roughly two full-resolution images regardless of the stack size.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


@dataclass(frozen=True)
class MixLayer:
    """One layer of the opacity stack (opacities in [0, 1])."""

    style: str
    ground: float
    sky: float

    @property
    def needs_sky_mask(self) -> bool:
        return self.ground != self.sky


def parse_stack(stack_cfg: list[dict] | None) -> list[MixLayer]:
    """Parse and validate the ``stack`` configuration (percentages, bottom -> top).

    :param stack_cfg: List of ``{style, ground, sky}`` dicts; ``sky`` defaults to ``ground``
    :return: Parsed layers with opacities in [0, 1]
    :rtype: list[MixLayer]
    :raises ValueError: If the stack is empty, malformed, has duplicate styles,
        out-of-range opacities, or a base layer that is not fully opaque
    """
    if not stack_cfg:
        raise ValueError("hdr_results_mixer: 'stack' must contain at least one layer")

    layers: list[MixLayer] = []
    seen: set[str] = set()
    for entry in stack_cfg:
        style = entry.get("style")
        if not style:
            raise ValueError(f"hdr_results_mixer: stack entry without 'style': {entry}")
        if style in seen:
            raise ValueError(f"hdr_results_mixer: style '{style}' appears twice in the stack")
        seen.add(style)

        ground = _parse_percent(entry.get("ground"), style, "ground")
        sky = _parse_percent(entry.get("sky", entry.get("ground")), style, "sky")
        layers.append(MixLayer(style=style, ground=ground, sky=sky))

    base = layers[0]
    # A semi-transparent base would composite over black.
    if base.ground != 1.0 or base.sky != 1.0:
        raise ValueError(
            f"hdr_results_mixer: base layer '{base.style}' must have ground and sky opacity 100"
        )
    return layers


def _parse_percent(value, style: str, field: str) -> float:
    if value is None:
        raise ValueError(f"hdr_results_mixer: layer '{style}' is missing '{field}' opacity")
    percent = float(value)
    if not 0.0 <= percent <= 100.0:
        raise ValueError(
            f"hdr_results_mixer: layer '{style}' {field} opacity {percent} is outside 0-100"
        )
    return percent / 100.0


def load_image(path: Path) -> tuple[np.ndarray, np.dtype]:
    """Load an image as float32 BGR in [0, 1].

    :param Path path: Image file
    :return: The normalised image and its original dtype (needed to save it back)
    :raises FileNotFoundError: If the image cannot be read
    """
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(f"Cannot read image: {path}")

    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.shape[2] == 4:
        image = image[:, :, :3]

    dtype = image.dtype
    scale = float(np.iinfo(dtype).max) if np.issubdtype(dtype, np.integer) else 1.0
    return image.astype(np.float32) / scale, dtype


def save_image(path: Path, image: np.ndarray, dtype: np.dtype, jpeg_quality: int = 100) -> Path:
    """Write a float32 [0, 1] image back with the given dtype.

    JPEGs are written by Pillow without chroma subsampling (4:4:4): OpenCV always halves the
    colour resolution (4:2:0). Other formats (e.g. 16-bit TIFF) are written losslessly by OpenCV.

    :param Path path: Destination file (format from extension)
    :param np.ndarray image: Float32 image in [0, 1]
    :param dtype: Target dtype (e.g. ``uint8`` for JPEG, ``uint16`` for TIFF)
    :param int jpeg_quality: JPEG quality, ignored for other formats
    :return: The written path
    :raises OSError: If the image cannot be written
    """
    if np.issubdtype(dtype, np.integer):
        max_value = float(np.iinfo(dtype).max)
        out = np.clip(image * max_value + 0.5, 0, max_value).astype(dtype)
    else:
        out = np.clip(image, 0.0, 1.0).astype(dtype)

    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() in (".jpg", ".jpeg") and out.dtype == np.uint8:
        rgb = cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
        Image.fromarray(rgb).save(path, "JPEG", quality=int(jpeg_quality), subsampling=0)
    elif not cv2.imwrite(str(path), out):
        raise OSError(f"Failed to write image: {path}")
    return path


def blend_layer(
    result: np.ndarray,
    layer_image: np.ndarray,
    layer: MixLayer,
    sky_mask: np.ndarray | None,
) -> None:
    """Composite ``layer_image`` over ``result`` in place.

    ``layer_image`` is used as scratch space and is overwritten.

    :param np.ndarray result: Accumulated float32 image (modified in place)
    :param np.ndarray layer_image: Float32 image of the layer, same shape as ``result``
    :param MixLayer layer: Layer opacities
    :param sky_mask: Float32 HxW mask (1 = sky); required only if the layer's
        ground and sky opacities differ
    :raises ValueError: On shape mismatch or missing mask
    """
    if layer_image.shape != result.shape:
        raise ValueError(
            f"hdr_results_mixer: layer '{layer.style}' has shape {layer_image.shape}, "
            f"expected {result.shape}"
        )

    if layer.needs_sky_mask:
        if sky_mask is None:
            raise ValueError(f"hdr_results_mixer: layer '{layer.style}' needs a sky mask")
        alpha = (layer.ground + (layer.sky - layer.ground) * sky_mask)[:, :, np.newaxis]
    else:
        if layer.ground == 0.0:
            return
        alpha = layer.ground

    # result += (layer - result) * alpha, without extra full-size allocations
    np.subtract(layer_image, result, out=layer_image)
    np.multiply(layer_image, alpha, out=layer_image)
    np.add(result, layer_image, out=result)
