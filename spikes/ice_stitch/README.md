# ICE stitch spike

Headless panorama stitching with the engine of Microsoft Image Composite Editor (ICE).

- `IceStitch/` - .NET Framework 4.8 x64 console app (`ice_stitch.exe`). It loads `StitchEngine.dll` from the ICE
  install folder at runtime and drives its public `StitchEngineWrapper` API: align, composite, project,
  optionally complete (fill), export. The DLL is not copied or redistributed.
- `ice_stitch_spike.py` - Python driver (stdlib only) that writes the job, runs the exe and prints the result.

Windows only. ICE must be installed.

## Build

Requires the .NET SDK.

```
dotnet build -c Release IceStitch
```

To compile against ICE installed elsewhere: `dotnet build -c Release IceStitch -p:IceDir="D:\Apps\ICE"`.

## Configure

The ICE folder is read from `IceStitch/bin/Release/net48/ice_stitch.exe.config` (generated from
`IceStitch/App.config`); edit it there without rebuilding:

```xml
<add key="IceDir" value="C:\Program Files\Microsoft Research\Image Composite Editor" />
```

A job's `ice_dir` field overrides the config value.

## Run

```
ice_stitch.exe job.json [result.json]
```

The job is a JSON file; the result is written to `result.json`, or to stdout when no path is given. Progress logs go
to stderr. Exit code: 0 on success, 1 on failure (`ok: false` and `error` in the result), 2 on bad arguments.

### Job fields

| Field | Description |
|---|---|
| `images` | Source images (at least 2), required |
| `output` | Final panorama JPG; omit to only render previews |
| `projection` | `perspective`, `cylindrical`, `spherical`, `mercator`, `fisheye`, `orthographic`, `stereographic`; omit for ICE's automatic choice |
| `crop_mode` | `crop` (default): largest inscribed rectangle. `none`: full extent, empty areas white. `fill`: full extent, empty areas auto-completed by ICE |
| `jpeg_quality` | Default 95 (previews 90) |
| `scale` | Output scale, default 1 |
| `previews` | `{ "projections": [...], "dir": "...", "scale": 0.2, "crop_mode": "..." }`: low-res renders per projection from one alignment |
| `cache_dir`, `cache_memory_mb` | Engine image cache folder (default temp) and memory limit (default 8192) |
| `task_timeout_sec` | Per-task timeout, default 3600 |
| `ice_dir` | Overrides `IceDir` from the config file |

Camera motion is always auto-detected. `projection` and `previews` only apply when it is detected as `Rotation3D`;
otherwise a warning is added to the result.

### Examples

Stitch with automatic projection, cropped to the largest rectangle:

```json
{
  "images": ["C:\\pano\\a.jpg", "C:\\pano\\b.jpg", "C:\\pano\\c.jpg"],
  "output": "C:\\pano\\out.jpg"
}
```

Spherical projection, full extent with auto-fill:

```json
{
  "images": ["C:\\pano\\a.jpg", "C:\\pano\\b.jpg", "C:\\pano\\c.jpg"],
  "output": "C:\\pano\\out.jpg",
  "projection": "spherical",
  "crop_mode": "fill",
  "jpeg_quality": 100
}
```

Previews only, to choose a projection (no `output`):

```json
{
  "images": ["C:\\pano\\a.jpg", "C:\\pano\\b.jpg", "C:\\pano\\c.jpg"],
  "previews": { "projections": ["cylindrical", "spherical", "perspective"], "dir": "C:\\pano\\previews", "scale": 0.2 }
}
```

Result (abridged):

```json
{
  "ok": true,
  "image_count": 3, "aligned_count": 3,
  "motion_model": "Rotation3D",
  "default_projection": "Cylindrical",
  "output": { "path": "C:\\pano\\out.jpg", "projection": "Cylindrical", "crop_mode": "crop",
              "projected_size": [16781, 5933], "export_rect": [126, 610, 16513, 4811] },
  "previews": [],
  "warnings": [],
  "timings_sec": { "align": 4.6, "output.composite": 17.7, "total": 31.0 }
}
```

### Python driver

```
python ice_stitch_spike.py C:/pano/a.jpg C:/pano/b.jpg C:/pano/c.jpg --output C:/pano/out.jpg
python ice_stitch_spike.py C:/pano --output C:/pano/out.jpg --projection spherical --crop-mode fill
python ice_stitch_spike.py C:/pano --previews cylindrical spherical perspective --preview-scale 0.2
```

Folders are expanded to their images, sorted by name.

## Notes

- Every projection render (previews included) composites at full resolution, so each costs a full render
  (about 10-40 s for 4 shots of 20 MP; perspective is the slowest).
- The output JPG has no EXIF; restore it afterwards with exiftool.
- The exe must be a separate process: the export reads the entry assembly's version, which is missing when the
  engine is loaded inside another host such as Python.
