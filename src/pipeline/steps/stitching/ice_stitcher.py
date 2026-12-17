"""Worker around ``ice_stitch.exe`` (spikes/ice_stitch): builds jobs, runs the exe and reads its result.

The exe drives the stitching engine of Microsoft Image Composite Editor headlessly. It reads a JSON job,
writes a JSON result and logs progress on stderr. Has no awareness of session state or JSON persistence.
"""

from __future__ import annotations

import json
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path

from pipeline.utils.logger import get_logger

logger = get_logger(__name__)

CROP_MODES = ("crop", "none", "fill")
# Lower-case MapType names of the engine; "auto" is expressed as ``None``
PROJECTIONS = (
    "perspective",
    "cylindrical",
    "spherical",
    "mercator",
    "fisheye",
    "orthographic",
    "stereographic",
    "transverse",
    "transversecylindrical",
    "transversespherical",
    "transversemercator",
)
DEFAULT_PREVIEW_PROJECTIONS = ("cylindrical", "spherical", "perspective")
PREVIEW_JPEG_QUALITY = 90
# The full projected extent shows the real shape of each projection; the review page outlines the crop
PREVIEW_CROP_MODE = "none"
# A job runs one alignment, then composite + project + export (+ complete) per rendered image
_TASKS_PER_RENDER = 4


@dataclass(frozen=True)
class IceSettings:
    """Stitching settings, from the ``steps.stitching`` section of the pipeline config."""

    exe: Path
    ice_dir: str | None = None
    projection: str | None = None
    crop_mode: str = "crop"
    jpeg_quality: int = 95
    scale: float = 1.0
    preview_projections: tuple[str, ...] = DEFAULT_PREVIEW_PROJECTIONS
    preview_scale: float = 0.2
    task_timeout_sec: int = 3600

    @classmethod
    def from_config(cls, params: dict, config_dir: Path) -> IceSettings:
        """Build the settings from the ``steps.stitching`` config section.

        :param dict params: ``steps.stitching`` section
        :param Path config_dir: Folder of the config file, base of a relative ``ice_stitch_exe``
        :return: Validated settings
        :rtype: IceSettings
        :raises ValueError: If the exe is not configured or a value is invalid
        """
        exe_value = params.get("ice_stitch_exe")
        if not exe_value:
            raise ValueError("steps.stitching.ice_stitch_exe is not configured")
        exe = Path(str(exe_value))
        if not exe.is_absolute():
            exe = (Path(config_dir) / exe).resolve()

        crop_mode = str(params.get("crop_mode") or "crop").strip().lower()
        if crop_mode not in CROP_MODES:
            raise ValueError(f"steps.stitching.crop_mode '{crop_mode}' is invalid (expected one of {CROP_MODES})")

        jpeg_quality = int(params.get("jpeg_quality", 95))
        if not 1 <= jpeg_quality <= 100:
            raise ValueError(f"steps.stitching.jpeg_quality {jpeg_quality} is out of range (1-100)")

        previews = params.get("preview_projections") or DEFAULT_PREVIEW_PROJECTIONS
        preview_projections = tuple(dict.fromkeys(normalize_projection(name) for name in previews))

        return cls(
            exe=exe,
            ice_dir=str(params.get("ice_dir") or "").strip() or None,
            projection=normalize_projection(params.get("projection")),
            crop_mode=crop_mode,
            jpeg_quality=jpeg_quality,
            scale=float(params.get("scale", 1.0)),
            preview_projections=preview_projections,
            preview_scale=float(params.get("preview_scale", 0.2)),
            task_timeout_sec=int(params.get("task_timeout_sec", 3600)),
        )


def normalize_projection(name: str | None) -> str | None:
    """Return the canonical lower-case projection name, or ``None`` for "not set".

    :param name: Projection as written in the config (case, ``_``, ``-`` and spaces are ignored)
    :return: Canonical name from :data:`PROJECTIONS`, ``None`` for ``None`` or an empty string
    :raises ValueError: If the name is not a known projection
    """
    if name is None:
        return None
    key = str(name).strip().lower().replace("_", "").replace("-", "").replace(" ", "")
    if not key:
        return None
    if key not in PROJECTIONS:
        raise ValueError(f"Unknown projection '{name}' (expected one of {PROJECTIONS})")
    return key


def build_stitch_job(images: list[Path], settings: IceSettings, output: Path, projection: str | None) -> dict:
    """Job that renders the final panorama.

    :param list[Path] images: Source images
    :param IceSettings settings: Stitching settings
    :param Path output: Panorama JPG to write
    :param projection: Canonical projection name, or ``None`` for the engine's automatic choice
    :return: JSON-serialisable job
    :rtype: dict
    """
    job = _base_job(images, settings)
    job |= {"output": str(output), "jpeg_quality": settings.jpeg_quality, "scale": settings.scale}
    if projection:
        job["projection"] = projection
    return job


def build_preview_job(images: list[Path], settings: IceSettings, preview_dir: Path) -> dict:
    """Job that only renders low-resolution previews of the configured projections.

    :param list[Path] images: Source images
    :param IceSettings settings: Stitching settings
    :param Path preview_dir: Folder for ``preview_<projection>.jpg``
    :return: JSON-serialisable job
    :rtype: dict
    """
    job = _base_job(images, settings)
    job["jpeg_quality"] = PREVIEW_JPEG_QUALITY
    job["previews"] = {
        "projections": list(settings.preview_projections),
        "dir": str(preview_dir),
        "scale": settings.preview_scale,
        "crop_mode": PREVIEW_CROP_MODE,
    }
    return job


def _base_job(images: list[Path], settings: IceSettings) -> dict:
    job = {
        "images": [str(path) for path in images],
        "crop_mode": settings.crop_mode,
        "task_timeout_sec": settings.task_timeout_sec,
    }
    if settings.ice_dir:
        job["ice_dir"] = settings.ice_dir
    return job


def run_ice(settings: IceSettings, job: dict, work_dir: Path, name: str, log=None) -> dict:
    """Run ``ice_stitch.exe`` on a job and return its result.

    The job, the result and the exe's log are kept in ``work_dir`` as ``<name>_job.json``,
    ``<name>_result.json`` and ``<name>.log``.

    :param IceSettings settings: Stitching settings
    :param dict job: Job from :func:`build_stitch_job` or :func:`build_preview_job`
    :param Path work_dir: Folder for the job, result and log files
    :param str name: Base name of those files
    :param log: Optional logger
    :return: The exe's result (``ok`` is always true)
    :rtype: dict
    :raises FileNotFoundError: If the exe has not been built
    :raises TimeoutError: If the exe ran longer than the task timeout allows
    :raises RuntimeError: If the exe failed or exited without a result
    """
    log = log or logger
    if not settings.exe.is_file():
        raise FileNotFoundError(
            f"ice_stitch.exe not found at {settings.exe} — build it: dotnet build -c Release spikes/ice_stitch/IceStitch"
        )

    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    job_path = work_dir / f"{name}_job.json"
    result_path = work_dir / f"{name}_result.json"
    log_path = work_dir / f"{name}.log"
    # A stale result must never be mistaken for the outcome of this run
    result_path.unlink(missing_ok=True)
    job_path.write_text(json.dumps(job, indent=2), encoding="utf-8")

    renders = len(job.get("previews", {}).get("projections", [])) + ("output" in job)
    timeout_sec = settings.task_timeout_sec * (1 + _TASKS_PER_RENDER * max(renders, 1))
    log.info("ice_stitch: %s (%d image(s)) — log %s", name, len(job["images"]), log_path)

    timed_out = threading.Event()
    returncode = _run_process(
        [str(settings.exe), str(job_path), str(result_path)], timeout_sec, timed_out, log_path, log
    )
    if timed_out.is_set():
        raise TimeoutError(f"ice_stitch.exe did not finish within {timeout_sec} s — see {log_path}")
    if not result_path.is_file():
        raise RuntimeError(f"ice_stitch.exe exited with code {returncode} without a result — see {log_path}")

    result = json.loads(result_path.read_text(encoding="utf-8"))
    if not result.get("ok"):
        raise RuntimeError(f"ICE stitching failed: {result.get('error')} — see {log_path}")
    for warning in result.get("warnings", []):
        log.warning("ice_stitch: %s", warning)
    return result


def _run_process(command: list[str], timeout_sec: int, timed_out: threading.Event, log_path: Path, log) -> int:
    """Run the exe, mirroring its stderr to the log file and the logger. Returns the exit code."""
    process = subprocess.Popen(
        command,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    def _kill() -> None:
        timed_out.set()
        process.kill()

    watchdog = threading.Timer(timeout_sec, _kill)
    watchdog.start()
    try:
        with open(log_path, "w", encoding="utf-8") as log_file:
            for line in process.stderr:
                log_file.write(line)
                text = line.rstrip()
                # Percent lines make up most of the output
                (log.debug if text.endswith("%") else log.info)("ice_stitch: %s", text)
        return process.wait()
    finally:
        watchdog.cancel()
