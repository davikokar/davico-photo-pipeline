"""Pure image worker for sensor dust spot detection.

Each detected spot is described as a dict::

    {"x": int, "y": int, "radius": float, "confidence": float}

with ``x``/``y`` in pixel coordinates of the analysed image.
"""

from __future__ import annotations

from pathlib import Path


def detect_dust_spots(image_path: Path, params: dict) -> list[dict]:
    """Detect sensor dust spots in an image.

    :param Path image_path: Image to analyse
    :param dict params: ``steps.dust_removal`` configuration section
    :return: Detected spots (empty until the detection logic is implemented)
    """
    # TODO: implement dust spot detection
    return []
