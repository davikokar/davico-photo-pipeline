
# Davico Photo Pipeline

Automated post-processing pipeline for HDR and panoramic photography, built for
mixed **aerial (DJI)** and **terrestrial (Canon)** shoots.

Given a folder of photos, the pipeline detects how the shots relate to each other
(single, HDR bracket, panorama, or HDR-within-panorama), then drives them through
RAW conversion, alignment, ghost detection, HDR merging, ghost application,
sensor dust detection and removal, panorama stitching and final finishing (geometry, crop, optics, color, cleanup).

The pipeline is **session-based** and **resumable**: every step records its status in
`state.json`, so an interrupted run can be resumed and any single step can be
re-run without redoing the whole session. Selected checkpoints pause for **human
review** (grouping, post-HDR, final).

---

## Table of contents

- [Quick start](#quick-start)
- [Concepts](#concepts)
- [Pipeline steps](#pipeline-steps)
- [Group JSON model](#group-json-model)
- [CLI reference](#cli-reference)
- [Configuration](#configuration)
- [External tools](#external-tools)
- [Development setup](#development-setup)
- [Project layout](#project-layout)
- [Roadmap / TODO](#roadmap--todo)

---

## Quick start

```bash
# 1. Activate the environment (see Development setup)
source .venv/Scripts/activate

# 2. Process a folder of photos (JPGs). --raw-dir and --session-root are optional;
#    the timestamped session folder is created inside --session-root.
cd src
python run.py process /path/to/session_jpgs --raw-dir /path/to/session_raws --session-root /path/to/sessions

# 3. When the pipeline pauses at the grouping review point:
#    - open the generated 01_grouping_review.html in a browser
#    - adjust the grouping, export a corrected 01_grouping_NNN.json into the session dir
#    - return to the terminal: answer 'r' to reload and re-check, 'y' to continue
#      ('n' stops; `python run.py resume <session_dir>` brings you back to the review)
```

---

## Concepts

**Capture source** — each group is either `aerial` (DJI) or `terrestrial` (Canon).
This drives which steps run: RAW conversion, alignment and ghost detection are
Canon-only.

**Group types**

| Type           | Meaning                                    |
|----------------|--------------------------------------------|
| `single`       | one standalone shot                        |
| `hdr`          | 3–5 bracketed exposures                     |
| `panorama`     | 2–n adjacent shots to be stitched          |
| `hdr+panorama` | multiple HDR brackets forming a panorama   |

**Session** — a run against one input folder. Lives under `workspace/<session_id>/`
and contains `state.json`, versioned `01_grouping_NNN.json`, logs, and intermediate
outputs.

**Session artifacts** — all files and folders written by one step share a base name,
prefixed with a two-digit number that follows the execution order (defined in
`src/pipeline/artifacts.py`):

| Step / sub-step     | Artifacts                                                                 |
|---------------------|---------------------------------------------------------------------------|
| grouping            | `01_grouping_NNN.json`, `01_grouping_review.html`                         |
| raw_to_jpg          | `02_hdr_raw_conversion.json`, `02_hdr_raw_conversion/`                    |
| align, exif_restore | `03_hdr_alignment.json`, `03_hdr_alignment/`                              |
| ghost_detection     | `04_hdr_ghost_detection.json`, `04_hdr_ghost_detection/`                  |
| hdr_merge           | `05_hdr_merging.json`, `05_hdr_merging/`                                  |
| ghost_application   | `06_hdr_ghost_removal.json`, `06_hdr_ghost_removal/`                      |
| hdr_mix_prepare, hdr_results_mixer | `07_hdr_mixing.json`, `07_hdr_mixing/`, `07_hdr_mixing_settings.json`, `07_hdr_mixing_settings_NNN.json`, `07_hdr_mixing_review.html` |
| sensor_dust         | `08_dust_detection.json`, `08_dust_detection/`, `08_dust_detection_NNN.json`, `08_dust_detection_review.html` |
| dust_removal        | `09_dust_removal.json`, `09_dust_removal/`, `09_dust_removal_review.html` |

**Review points** — the pipeline stops for manual confirmation at:
`after_grouping`, `after_hdr`, `after_final`.

---

## Pipeline steps

The overall flow (steps are skipped when not applicable to a group):

```
grouping
  └─ human review
raw_to_jpg          (terrestrial + RAW available)
align               (terrestrial HDR + RAW available)
exif_restore        (groups that were aligned)
ghost_detection     (terrestrial HDR + RAW available)
hdr_merge           (HDR groups only)
ghost_application   (HDR groups with a ghost map)
hdr_mix_prepare     (HDR groups; sky detection + previews for the mix review)
  └─ human review (07_hdr_mixing_review.html: ground/sky opacity per style, per image)
hdr_results_mixer   (HDR groups; blends styles with the reviewed opacities)
sensor_dust         (terrestrial groups; dust detection on reference images)
  └─ human review (08_dust_detection_review.html: dust / not dust per spot)
dust_removal        (groups with spots confirmed as dust; 09_dust_removal_review.html to check the result)
stitch_prepare      (panorama groups, only if steps.stitching.projection is null; projection previews)
  └─ human review (10_stitching_review.html: projection per panorama)
stitch              (panorama groups only)
  └─ human review (post-HDR)
geometry → crop → optics → color → cleanup
  └─ human review (final)
```

### 1. Grouping

A folder of JPGs is analysed and grouped into `single`, `panorama`, `hdr` or
`hdr+panorama` groups. For HDR groups the per-shot exposure is recorded and the
central (middle-exposure / reference) shot is identified.

Grouping uses EXIF timing, focal length and EV variation, plus an optional visual
panorama check (LoFTR feature matching + MAGSAC++ homography) to confirm overlap.
A new bracket joins a panorama when it overlaps any bracket already in it, so any
shooting order is recognised (centre-left-right, several rows, zig-zag). Each bracket
of a visually confirmed panorama gets a `pano_info` entry with its `row`/`col` grid
position and centre `offset_x`/`offset_y` (fractions of the image size); brackets
keep their shooting order.

The step writes a versioned `01_grouping_NNN.json` and an interactive
`01_grouping_review.html`. The pipeline pauses so the user can correct the grouping and
drop a new `01_grouping_NNN.json` into the session directory; the highest-numbered file
is used downstream.

### 2. RAW → JPG conversion

Skipped for aerial DJI shots. For Canon shots with RAW files, DPP4 CLI renders each
RAW through multiple exposure recipes (`0`, `-2`, `+2`) to synthesise the exposures
needed for HDR and ghost handling.

- **Non-HDR shot** → converted with all recipes to produce 3 exposures.
- **HDR bracket** → each shot converted with recipe `0`; the reference shot is also
  rendered at `-2`/`+2` (the *noghost* set), and the under/over-exposed shots are
  rendered with the opposite recipe to produce exposure-*normalized* copies.

| Image      | Exposure | Recipe 0 | Recipe -1 | Recipe +1 | Recipe -2 | Recipe +2 |
|------------|----------|----------|-----------|-----------|-----------|-----------|
| IMG_01.CR2 |    0     |    x     |    x      |    x      |    x      |    x      |
| IMG_02.CR2 |   -1     |    x     |           |    x      |           |           |
| IMG_03.CR2 |   +1     |    x     |    x      |           |           |           |
| IMG_04.CR2 |   -2     |    x     |           |           |           |    x      |
| IMG_05.CR2 |   +2     |    x     |           |           |    x      |           |

A 3-shot HDR group yields 7 converted images; a 5-shot group yields 13.

### 3. Alignment & ghost detection

Runs only for **terrestrial HDR groups with RAW available**. It aligns the bracket
and produces a ghost map used later to blend a high-dynamic-range merge with a
ghost-free merge.

Skipped for aerial HDR (long shooting distance minimises ghosts; alignment is left
to the HDR merge) and for HDR groups without RAW (no exposure-normalized images, so
detection would be unreliable).

### 4. HDR merge

Runs for HDR groups via Photomatix CLI. Two scenarios:

- **With ghost map** — a "normal" merge (best dynamic range, worst ghosting) and a
  "noghost" merge (single-RAW, ghost-free) are both generated and blended using the
  ghost map for best dynamic range with minimal ghosting.
- **Without ghost map** — a single merge from the bracketed shots.

By default three styles are generated per group: **natural**, **realistic** and
**photographic** (styles are configurable in `pipeline.yaml`).

### 5. Ghost application

Blends the "normal" and "noghost" merges using the ghost map produced in step 3.

The **HDR mix** (`hdr_results_mixer`) then blends the styles with the reviewed opacities. JPEG
results are written at `jpeg_quality` without chroma subsampling (4:4:4), and the camera
metadata of the bracket's original reference shot (camera, lens, exposure, date, GPS) is
copied onto them with exiftool, with the orientation set to normal and without the embedded
thumbnail of the single exposure.

### 6. Sensor dust

Detects spots caused by dust on the camera sensor (interchangeable-lens cameras;
aerial groups are skipped via `capture_sources`), then removes the spots confirmed in the review.

Detection runs on the **reference images**: the reference shot of each HDR bracket,
and every shot of single and panorama groups. The reference shot is never warped by
alignment, so spot coordinates are also valid on the HDR outputs.

The detector is the [KlarSky](https://huggingface.co/fujiba/klarsky-dust-spot-detector-experimental)
model (fine-tuned YOLOv8, AGPL-3.0), bundled in `src/models/klarsky/`. It only
recognises spots that are roughly 10–25 px wide in its input, so each image is analysed
at the inference sizes (`imgsz`) configured for its camera model, and the detections are
merged.

Outputs in the session directory:

- `08_dust_detection.json` — per group and image: camera, `imgsz`, and the spots (centre,
  size, confidence, which `imgsz` found them, review status).
- `08_dust_detection/` — one overlay per image (numbered circles) and, in `crops/`, one
  crop per spot: original on the left, contrast-stretched on the right.
- `08_dust_detection_review.html` — review page: mark each spot as dust / not dust and export
  `08_dust_detection_NNN.json` into the session directory.

The pipeline pauses after detection. Export the decisions from the review page, then answer
`y` to remove the spots confirmed as dust (`r` re-reads the exported file, `n` stops).

**Removal** (`dust_removal`) cleans the image the spots belong to in the final result: the HDR
mix output (`07_hdr_mixing/`) for HDR brackets, the original image for single and panorama shots.
Dust only dims the scene by a few percent, so each spot is removed by **gain correction**
rather than repainted:

1. the spot-free background is estimated from the surroundings (a quadratic surface for the
   gradient plus a blur that ignores the spot);
2. the spot's shape is taken from the measured darkening, so rings and crescents are followed
   (limited to 0.75× the detected box size, so nearby dark clouds are not treated as dust);
3. the smooth darkening is divided out, keeping the grain and texture under the spot.

Spots that darken the image by less than `min_darkening` on average are left untouched and
reported as `skipped`. Inpainting (OpenCV, LaMa) was compared in the
[dust removal spike](#dust-removal-spike) and left visible patches.

JPEGs are re-encoded with the source's own quantization tables and chroma subsampling, and
keep its EXIF and ICC profile, so the areas outside the spots stay almost unchanged; 16-bit
TIFF mixes are written losslessly.

Outputs in the session directory:

- `09_dust_removal.json` — per group and image: the cleaned source, the output, and per spot
  its status (`removed` / `skipped`), radius and mean darkening before and after.
- `09_dust_removal/<group_id>/<stem>_dedusted.<ext>` — the cleaned images.
- `09_dust_removal/crops/` — one crop per spot: before | after on top, the same
  contrast-stretched below.
- `09_dust_removal/review/` — a high-contrast copy of each cleaned image.
- `09_dust_removal_review.html` — review page: each cleaned image at full window width (drag
  right/left to zoom), split by a draggable line from its high-contrast copy where leftovers
  stand out, with circles around the removed spots (`Circles: on/off` button or the `C` key).
  Its path is printed at the next review point.

### 7. Stitching & finishing

Panorama groups (`panorama`, `hdr+panorama`) are stitched with the engine of **Microsoft Image
Composite Editor (ICE)**, driven headlessly by `ice_stitch.exe` (see
[`spikes/ice_stitch`](spikes/ice_stitch/README.md); Windows only). It is followed by `geometry`,
`crop`, `optics`, `color` and `cleanup` finishing steps before the final review point.

**Images.** Each bracket contributes one image, in shooting order: its dust-removed image
(`09_dust_removal/`) if spots were removed, else its HDR mix output (`07_hdr_mixing/`), else the
original shot (non-HDR panoramas). An HDR bracket without a mix output is an error rather than a
silent fallback to a single exposure. The camera motion is detected automatically.

**Projection.** If `steps.stitching.projection` is set it is used as is. If it is `null`, the pipeline
prepares a review (`stitch_prepare`): one low-resolution preview per `preview_projections` entry is
rendered from a single alignment, and the run pauses at `10_stitching_review.html`, which shows every
projection of every panorama with the area kept by the `crop` mode outlined. ICE's own choice is
pre-selected. Choose a projection per panorama, export `10_stitching_settings_NNN.json` into the
session directory and answer `y` (`r` re-reads the exported file, `n` stops); without an export the
pre-selected projections are used. If the engine finds no projection choice (the camera motion is not
a rotation), the group is stitched without review.

**Crop** (`crop_mode`):

- `crop` — the largest rectangle without empty areas;
- `none` — the full projected extent, the empty areas stay white;
- `fill` — the full projected extent, the empty areas are filled in by ICE.

The panorama is written as JPEG and gets the camera metadata (exiftool) of the first original shot.

Outputs in the session directory:

- `10_stitching.json` — per group: the input images and where each came from, the camera motion,
  the projection and whether it came from the config, the review or the defaults, the crop mode,
  size, warnings (e.g. not all images aligned) and timings.
- `10_stitching/<group_id>/<group_id>_panorama.jpg` — the panorama.
- `10_stitching/<group_id>/preview/` — the projection previews.
- `10_stitching/<group_id>/*_job.json`, `*_result.json`, `*.log` — what was passed to `ice_stitch.exe`,
  what it returned and its log.
- `10_stitching_settings.json` / `10_stitching_review.html` — previews and the review page.

---

## Group JSON model

Each processing stage augments the versioned group JSON. An HDR group looks like:

```jsonc
{
  "id": "group_003",
  "type": "hdr",
  "brackets": [
    {
      "index": 0,
      "shots": [
        { "filename": "0H8A4495.JPG", "ev": 13.88, "shutter": 0.008,  "step_offset":  0, "reference_shot": true  },
        { "filename": "0H8A4496.JPG", "ev": 15.88, "shutter": 0.002,  "step_offset": -2, "reference_shot": false },
        { "filename": "0H8A4497.JPG", "ev": 11.92, "shutter": 0.0125, "step_offset":  2, "reference_shot": false }
      ],
      "noghost": [
        { "filename": "0H8A4495_+2.JPG" },
        { "filename": "0H8A4495_-2.JPG" }
      ],
      "normalized": [
        { "filename": "0H8A4496_-2.JPG" },
        { "filename": "0H8A4497_+2.JPG" }
      ]
    }
  ]
}
```

More examples live in [`docs/json_examples/`](docs/json_examples).

---

## CLI reference

Run from the `src/` directory. All commands accept `--config <path>` (defaults to
`config/pipeline.yaml`).

| Command   | Description                              | Example |
|-----------|------------------------------------------|---------|
| `process` | Start a new session from source folders  | `python run.py process ./session_jpgs --raw-dir ./session_raws --session-root ./sessions` |
| `resume`  | Resume an interrupted session            | `python run.py resume ./workspace/20250306_101500` |
| `rerun`   | Re-run one step for one group            | `python run.py rerun ./workspace/20250306_101500 --group group_001 --step color` |
| `status`  | Print the session state summary          | `python run.py status ./workspace/20250306_101500` |

Notes:
- `process` takes the JPG input folder plus two optional named arguments:
  `--raw-dir` (if omitted, RAW steps are skipped) and `--session-root` (a
  `<YYYYMMDD_HHMMSS>` subfolder is created there and all session files are written
  into it; if omitted, `pipeline.workspace` is used).
- Valid `--step` values match the pipeline steps: `grouping`, `raw_to_jpg`,
  `align`, `exif_restore`, `ghost_detection`, `hdr_merge`, `ghost_application`,
  `hdr_mix_prepare`, `hdr_results_mixer`, `sensor_dust`, `dust_removal`, `stitch_prepare`, `stitch`, `geometry`, `crop`,
  `optics`, `color`, `cleanup`.

---

## Configuration

All behaviour is driven by [`src/config/pipeline.yaml`](src/config/pipeline.yaml).
Key sections:

- `pipeline` — workspace/output folders and whether intermediates are kept.
- `steps.grouping` — exiftool path, HDR/panorama gap thresholds, focal-length tolerance and
  the optional visual panorama check (`pano_visual_check`, `pano_check`).
- `steps.hdr.raw_to_jpg` — DPP4 CLI path, JPEG quality, RAW extensions and recipe
  file mapping.
- `steps.hdr.aligner` / `ghost_detector` — alignment diagnostics and ghost-detection
  tuning (thresholds, SSIM scales, chroma weighting, clipping).
- `steps.hdr.merger` — Photomatix executable, styles to generate, ghost thresholds
  and per-style tone parameters.
- `steps.hdr.hdr_results_mixer` — default opacity stack (ground/sky % per style),
  source preference, preview size and sky detection (`hybrid` SegFormer + guided
  filter, `luminance`, `none`).
- `steps.sensor_dust.dust_detection` — enable/disable, capture sources to analyse,
  model path, confidence threshold, and the inference sizes (`imgsz`) per camera model
  (`cameras`, keyed by EXIF model; `default_imgsz` for unlisted cameras).
- `steps.sensor_dust.dust_removal` — enable/disable and the gain-correction tuning: search
  radius, spot edge level, feather, attenuation blur (`gain_sigma`) and the minimum darkening
  below which a spot is left untouched.
- `steps.stitching` — path of `ice_stitch.exe`, optional ICE folder (`ice_dir`), projection (`null` = choose
  in the review page), `crop_mode`, `jpeg_quality`, `scale`, and the previews of the review
  (`preview_projections`, `preview_scale`).
- `geometry`, `crop`, `optics`, `color`, `cleanup` — finishing options.
- `notifications`, `review_points` — completion notifications and which review
  checkpoints are active.

Recipe/preset files referenced by the config live in
[`src/config/hdr/`](src/config/hdr).

---

## External tools

These must be installed and their paths set in `pipeline.yaml`.

| Tool | Purpose | Config key |
|------|---------|------------|
| **exiftool** | Read EXIF for grouping/exposure | `steps.grouping.exitool_exe` |
| **Canon DPP4 CLI** (`dpp4cli`) | RAW → JPG with exposure recipes | `steps.hdr.raw_to_jpg.dpp4cli_exe` |
| **Photomatix Pro CLI** | HDR merging | `steps.hdr.merger.photomatix_exe` |
| **Image Composite Editor** + `ice_stitch.exe` | Panorama stitching | `steps.stitching.ice_stitch_exe`, `steps.stitching.ice_dir` |

**ice_stitch.exe** is built once from this repository (needs the .NET SDK; ICE itself must be
installed, its folder is set in `ice_stitch.exe.config` or `steps.stitching.ice_dir`):

```bash
dotnet build -c Release spikes/ice_stitch/IceStitch
```

**RawTherapee** is a supported alternative RAW converter. Example CLI usage:

```bash
rawtherapee-cli -p profile_exposure_0.pp3  -o 0H8A4482_0.jpg  -c 0H8A4482.CR3
rawtherapee-cli -p profile_exposure_-2.pp3 -o 0H8A4482_-2.jpg -c 0H8A4482.CR3
rawtherapee-cli -p profile_exposure_+2.pp3 -o 0H8A4482_+2.jpg -c 0H8A4482.CR3
```

Photomatix CLI examples for each style:

```bash
# Realistic
PhotomatixCL -a2 -ca -no2 -md -n 0 -d "c:\temp\\" -5 -5a 0.0 -5c 0.0 -5h 2.0 img1.jpg img2.jpg img3.jpg

# Photographic (requires an .xmp preset)
PhotomatixCL -a2 -ca -no2 -md -n 0 -d "c:\temp\\" -3 -t2 -x2 photographic.xmp img1.jpg img2.jpg img3.jpg

# Adjusted / Natural
PhotomatixCL -a2 -ca -no2 -md -n 0 -d "c:\temp\\" -2 -2a 5.0 -2b -6.0 -2c 2.0 -2h 5.0 -2k 6.0 -2m 2.0 -2s 6.0 -2w 6.0 img1_s.jpg img2_s.jpg img3_s.jpg
```

---

## Development setup

Requires Python 3.11+ and [uv](https://github.com/astral-sh/uv).

```bash
# create and activate a virtual environment
python -m venv .venv
source .venv/Scripts/activate      # Windows (Git Bash); use .venv/bin/activate on Linux/macOS

# install uv and sync dependencies from src/pyproject.toml
pip install uv
cd src
uv sync --active
```

Run the tests (config in [`pytest.ini`](pytest.ini)):

```bash
pytest              # all tests
pytest test/unit    # unit tests only
```

Lint/format with ruff:

```bash
ruff check .
ruff format .
```

---

## Project layout

```
src/
  run.py                 # CLI entry point (process / resume / rerun / status)
  config/pipeline.yaml   # all pipeline configuration
  config/hdr/            # DPP4 recipes + Photomatix presets
  pipeline/
    orchestrator.py      # step scheduling + review points
    state.py             # session state (state.json) model
    steps/
      grouping/          # detection, HTML review, IO
      hdr/               # raw_to_jpg, aligner, ghost_detector, merger,
                         # ghost_application, exif_restore
      sensor_dust/
        dust_detection/  # KlarSky detector, IO, review HTML
        dust_removal/    # gain-correction retouching, IO
      stitching/         # ICE runner (ice_stitch.exe), projection review HTML, IO
    utils/               # exif, logging
  models/klarsky/        # bundled KlarSky weights + licence (AGPL-3.0)
docs/json_examples/      # sample group JSON per step
test/                    # unit + integration tests
```

---

## Roadmap / TODO

- Improve panorama grouping for terrestrial shots (use focal length + GPS) with
  easy manual correction in the review UI.
- Add a "raw conversion check" step that verifies all planned conversions exist and
  re-runs a whole group if any are missing.
- Make group JSON creation fully incremental (each step appends its section and
  saves a new version), enabling clean rollbacks.
- Add a flag to skip recipe-`0` RAW conversion when JPGs already exist.
- Consider merging ghost-map creation and HDR result blending into one step.
- Offer blended outputs across styles (e.g. 60% photographic / 40% adjusted) and
  sky-aware region-specific blending.


## How to test the application during development

You can test the singles steps one after the other by using the integration tests located in the `test/integration` directory.
Each test corresponds to a specific step in the pipeline, allowing you to verify the functionality and correctness of individual components before running the full pipeline.

The integration tests are designed to be run in sequence, reflecting the order of steps in the pipeline. This allows you to catch issues early and ensures that each step produces the expected output before proceeding to the next one.

The first step is the grouping step, tested in `test/integration/test_grouper_integration.py`.

The grouping integration test requires two parameters to be set:
- input_folder: where the jpg files that need to be grouped are located.
- output_folder: where the grouping output should be saved.

The output of this integration test will consists of:
- 01_grouping_001.json: contains the grouped images information in JSON format.
- 01_grouping_review.html: an HTML file for reviewing the grouped images.
- state.json: a JSON file representing the current state of the session.

The second step is the HDR processing step, that consists in multiple sub-steps:
- raw_to_jpg: converts RAW images to JPG format.
- aligner: aligns the images for HDR processing.
- ghost_detector: detects ghosting artifacts in the images.
- merger: merges the aligned images into an HDR image.
- ghost_application: applies ghost removal to the merged HDR image.
- hdr_mix_prepare: prepares HDR groups for mixing, including sky detection and generating previews for human review.
- hdr_mix_apply: applies the HDR mix to the prepared groups.
- exif_restore: restores the original EXIF metadata to the processed images.

Each sub-step in the HDR processing step has its own integration test located in the `test/integration` directory, named accordingly (e.g., `test_raw_to_jpg_integration.py`, `test_aligner_integration.py`, etc.).

The raw_to_jpg sub-step:
- raw_dir: where the RAW images are located.
- session_dir: where the current session data is stored.

The output of this sub-step will consist of the converted JPG images in the specified output folder.

The third step is the sensor dust step, tested in `test/integration/test_sensor_dust_detection.py`.
It requires `session_dir` to point to a session with a `01_grouping_NNN.json` whose `input_dir`
still contains the JPGs. It runs the real model by default; with `mock_detector=True` the
inference is replaced by one fake spot per image. The output consists of
`08_dust_detection.json`, `08_dust_detection_review.html` and the overlays and crops in `08_dust_detection/`.

Dust removal is tested in `test/integration/test_sensor_dust_removal.py`. It needs
`08_dust_detection.json` and a reviewed `08_dust_detection_NNN.json` in the session (with
`confirm_all=True` every detected spot is treated as dust instead), plus `07_hdr_mixing.json`
for HDR groups. `test_sensor_dust_removal_single_image` cleans one image using the
`<stem>_dust_spots.json` written by the single-image detection test and writes
`<stem>_dedusted.jpg` next to it.

### Run the whole process

python run.py --config config/pipeline.yaml process C:/Temp/pipeline_tests/canon/original --raw-dir C:/Temp/pipeline_tests/canon/raw --session-root C:/Temp/pipeline_tests/output

The arguments correspond to:
- input_folder (required): the folder containing the original JPG images to be processed.
- --raw-dir (optional): the folder containing the RAW images corresponding to the original JPGs.
- --session-root (optional): the folder where the session subfolder with all intermediate results will be created.
- --config (optional): the path to the pipeline configuration file. Must come before the `process` command. If omitted, defaults to `config/pipeline.yaml`.
  
## Klarsky Dust Spot Detector Spike

The KlarSky dust spot detector spike is a standalone test for evaluating the dust spot detection model on images with known dust spots.

- `klarsky_spike.py` downloads the weights from Hugging Face and runs two modes:
  - `full`: the standard YOLO run, with the whole image shrunk to 640 px.
  - `tiled`: the image is cut into overlapping full-resolution tiles and duplicate detections are merged. This tests whether small spots get lost in the downscale.
- For each image and mode it writes:
  - an overlay (red boxes are detections, green circles are known spots);
  - enlarged crops of each detection;
  - a JSON file with the detections.
- `requirements.txt` lists the extra packages.

To compare against your known spots, pass a `--truth` file giving each image's spot centres in pixels:

```json
{"IMG_0001.JPG": [[1520, 830], [4012, 2210]]}
```

The JSON then shows how many known spots were found, which were missed, and how many detections matched no known spot.

Use a separate virtual environment so the pipeline's environment stays clean:

```bash
cd spikes/klarsky_dust_detector
python -m venv .venv && source .venv/Scripts/activate
pip install -r requirements.txt
python klarsky_spike.py C:/path/to/IMG_0001.JPG --truth truth.json --mode both --output-dir ./out --imgsz 2560
```

## Dust Removal Spike

`spikes/dust_removal/dust_removal_spike.py` is a standalone comparison of removal methods on
known dust spots. It uses the same `--truth` format as the KlarSky spike. Spot coordinates of a
reference image are also valid on its HDR mix output, so the same points can be listed under
the `*_mixed.jpg` name.

For each spot it estimates the spot-free background, finds the spot's shape (`--mask shape`,
the default, follows rings and crescents; `--mask disc` uses a simple disc), then runs:

- `gain`: divides out the dust's darkening and keeps the grain underneath;
- `telea` / `ns`: OpenCV inpainting;
- `lama`: LaMa deep inpainting. The `big-lama.pt` TorchScript model is downloaded on first use.

Outputs: one comparison panel per spot (top row as-is, bottom row contrast-stretched), a
`report.json` with the remaining darkening (`residual`) and the grain ratio against the
surroundings (`grain`, 1 = unchanged), and with `--save-full` one cleaned full-size image per
method. The cleaned images reuse the original's JPEG quantization tables, chroma subsampling,
EXIF and ICC profile, so the untouched areas are almost unchanged.

```bash
cd spikes/dust_removal
python -m venv .venv && source .venv/Scripts/activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
python dust_removal_spike.py C:/path/to/IMG_0001.JPG --truth truth.json --output-dir ./out
```