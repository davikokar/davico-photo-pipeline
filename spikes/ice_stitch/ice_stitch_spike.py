"""Spike: headless panorama stitching with the Microsoft ICE engine.

Deliberately isolated from the pipeline — nothing in ``src/`` imports this.

``IceStitch/`` is a small .NET Framework 4.8 x64 console app (``ice_stitch.exe``) that loads
``StitchEngine.dll`` from the ICE install folder (it is not copied or redistributed) and drives
its public ``StitchEngineWrapper`` API: align -> composite -> project -> [complete] -> export.
This script writes the JSON job, runs the exe as a subprocess and reads the JSON result, which
is the contract the future pipeline step will use.

Build once (needs the .NET SDK; Windows only)::

    dotnet build -c Release IceStitch

Usage (stdlib only, any Python 3.10+)::

    python ice_stitch_spike.py C:/Temp/pano/*.jpg --output C:/Temp/pano/out.jpg
    python ice_stitch_spike.py C:/Temp/pano --output out.jpg --projection spherical --crop-mode fill
    python ice_stitch_spike.py C:/Temp/pano --previews cylindrical spherical perspective --preview-scale 0.2

Job fields (all optional except ``images``):

- ``projection``  — ``perspective``, ``cylindrical``, ``spherical``, ``mercator``, ``fisheye``,
  ``orthographic``, ``stereographic``, ``transverse_*``; omitted = ICE's automatic choice
  (reported as ``default_projection``). Only applies when the detected motion is ``Rotation3D``.
- ``crop_mode``   — ``crop`` (largest inscribed rectangle), ``none`` (full extent, white
  background), ``fill`` (full extent, ICE auto-completion of the empty areas).
- ``previews``    — low-res renders per projection, reusing one alignment (projection review).
- ``jpeg_quality``, ``scale``, ``cache_dir``, ``cache_memory_mb``, ``task_timeout_sec``, ``ice_dir``.

Camera motion is always auto-detected (reported as ``motion_model``).
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
import tempfile
from pathlib import Path

DEFAULT_EXE = Path(__file__).parent / "IceStitch" / "bin" / "Release" / "net48" / "ice_stitch.exe"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".tif", ".tiff", ".png"}

logger = logging.getLogger("ice_stitch_spike")


def collect_images(inputs: list[str]) -> list[Path]:
    """Expand files and folders into a sorted list of image paths.

    :param list[str] inputs: Image files and/or folders containing images
    :return: Image paths; folders contribute their images sorted by name
    :rtype: list[Path]
    """
    images: list[Path] = []
    for item in map(Path, inputs):
        if item.is_dir():
            images.extend(sorted(p for p in item.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES))
        else:
            images.append(item)
    return [p.resolve() for p in images]


def build_job(args: argparse.Namespace, images: list[Path]) -> dict:
    """Translate the CLI arguments into an ``ice_stitch.exe`` job.

    :param argparse.Namespace args: Parsed CLI arguments
    :param list[Path] images: Source images in stitching order
    :return: JSON-serialisable job
    :rtype: dict
    """
    job: dict = {
        "images": [str(p) for p in images],
        "projection": args.projection,
        "crop_mode": args.crop_mode,
        "jpeg_quality": args.quality,
    }
    if args.output:
        job["output"] = str(Path(args.output).resolve())
    if args.previews:
        preview_dir = Path(args.preview_dir or Path(args.output or images[0]).resolve().parent / "previews")
        job["previews"] = {
            "projections": args.previews,
            "scale": args.preview_scale,
            "dir": str(preview_dir.resolve()),
        }
    return job


def run_stitch(exe: Path, job: dict) -> dict:
    """Run ``ice_stitch.exe`` on a job and return its parsed result.

    The exe logs progress on stderr (passed through) and writes the result to a file rather than
    stdout, so native engine output can never corrupt it.

    :param Path exe: Path to ``ice_stitch.exe``
    :param dict job: Job as built by :func:`build_job`
    :return: Result JSON (``ok`` is false and ``error`` set on failure)
    :rtype: dict
    :raises FileNotFoundError: If the exe has not been built
    :raises RuntimeError: If the exe crashed without writing a result
    """
    if not exe.is_file():
        raise FileNotFoundError(f"{exe} not found - build it with: dotnet build -c Release IceStitch")

    with tempfile.TemporaryDirectory(prefix="ice_stitch_") as tmp:
        job_path = Path(tmp) / "job.json"
        result_path = Path(tmp) / "result.json"
        job_path.write_text(json.dumps(job, indent=2), encoding="utf-8")
        completed = subprocess.run([str(exe), str(job_path), str(result_path)], check=False)
        if not result_path.is_file():
            raise RuntimeError(f"ice_stitch.exe exited with code {completed.returncode} without a result")
        return json.loads(result_path.read_text(encoding="utf-8"))


def main() -> int:
    """CLI entry point.

    :return: Process exit code (0 on success)
    :rtype: int
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("images", nargs="+", help="image files and/or folders, in stitching order")
    parser.add_argument("--output", help="final panorama JPG (omit to only render previews)")
    parser.add_argument("--projection", help="projection; omit for ICE's automatic choice")
    parser.add_argument("--crop-mode", choices=["crop", "none", "fill"], default="crop")
    parser.add_argument("--quality", type=int, default=95, help="JPEG quality")
    parser.add_argument("--previews", nargs="*", help="projections to render as low-res previews")
    parser.add_argument("--preview-scale", type=float, default=0.2)
    parser.add_argument("--preview-dir")
    parser.add_argument("--exe", type=Path, default=DEFAULT_EXE)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")

    images = collect_images(args.images)
    if len(images) < 2:
        parser.error("at least 2 images are required")
    if not args.output and not args.previews:
        parser.error("nothing to do: pass --output and/or --previews")

    result = run_stitch(args.exe, build_job(args, images))
    logger.info("result:\n%s", json.dumps(result, indent=2))
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
