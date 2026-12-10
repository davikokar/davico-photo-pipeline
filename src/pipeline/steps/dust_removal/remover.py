"""Pure image worker for sensor dust spot removal (retouching)."""

from __future__ import annotations

from pathlib import Path


def remove_dust_spots(
    image_path: Path,
    spots: list[dict],
    output_path: Path,
    params: dict,
) -> Path:
    """Retouch the given dust spots and write the cleaned image.

    :param Path image_path: Source image
    :param list[dict] spots: Spots returned by ``detect_dust_spots``
    :param Path output_path: Where to write the cleaned image
    :param dict params: ``steps.dust_removal`` configuration section
    :return: The output path
    """
    raise NotImplementedError("Dust spot removal is not implemented yet")
