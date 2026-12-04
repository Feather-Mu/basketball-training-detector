# Web Workbench

Select models and a local video in a browser, run person tracking, 2D pose, or
CoMotion, and preview/download the results. The server and model workers use
the same Python interpreter. No frontend build or Node.js installation is required.

## Examples

For the WSL conda `boxmot` environment, run from the repository root:

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate boxmot
python -m pip install 'fastapi>=0.135.1,<1' 'uvicorn>=0.44.0,<1' 'pydantic>=2.5,<2.12'
python -m boxmot.engine.cli web --port 7860
```

Open `http://localhost:7860` in your Windows browser. Keep the terminal running;
Ctrl+C stops the server and its active worker. For uv-managed environments,
select the existing Torch profile plus `service` and any model extras before
running `uv run --no-sync python -m boxmot.engine.cli web`.

## What it controls

- **Person tracking:** any BoxMOT AABB person detector, a compatible tracker,
  and optional ReID. ByteTrack/OC-SORT/SFSORT do not use ReID; StrongSORT requires it.
- **2D pose:** YOLO-Pose supplies both boxes and keypoints, so its independent
  detector control is hidden. RTMPose/ViTPose show the detector dropdown and
  estimate keypoints on the selected detector's tracked boxes.
- **CoMotion:** use its native detection head or a BoxMOT detector; CoMotion
  owns 3D pose and identity. Its patched checkout, checkpoints and neutral SMPL
  model must already be available; see [CoMotion](comotion.md).
- Device, confidence, image size, frame limit, video export, SMPL export and
  common CoMotion initialization settings.

Models are discovered under `models/` and videos under `videos/`. The person
detector dropdown lists downloaded YOLO/YOLOX/RT-DETR checkpoints, including
`yolox_x_mot17_test.pt`. The pose-weight and ReID dropdowns also list downloaded
models, including `lmbn-n-duke` (`models/lmbn_n_duke.pt`) and OSNet. Select
**自定义模型 / 路径…** to enter another reference, configuration or weight path.
YOLO-Pose uses its own detection head; select RTMPose or ViTPose to choose an
independent detector such as YOLOX. Video paths must
be within `--workspace` (default: current directory), or uploaded through the
page (2 GB maximum). Use Linux paths when the server runs in WSL. Supported
uploads are MP4, MOV, AVI, MKV, M4V and WebM. First use may download model weights.

YOLOX weights require the `yolox` Python backend in the server's environment.
For an existing conda environment whose Torch/ONNXRuntime versions should be
kept, install `yolox==0.3.0` with `--no-deps --no-build-isolation` and provide
its runtime dependencies, including `tabulate` and `loguru`, separately.

For small or distant people, keep the default 1280 input size. The detector's
confidence and the selected tracker's own confirmation thresholds both affect
whether a detection becomes an output track.

## Outputs

Each run is stored in `runs/web/<job-id>/`, including `config.json`, worker logs,
progress, and a `results/` directory. The browser shows live JPEG frames and
offers results after completion. Completed jobs remain available after restart.
One task runs at a time; stopping terminates its isolated worker and releases
model memory. An interrupted task is marked as interrupted on restart.

Pose/track output MP4s preserve the input FPS (image sequences default to 30).
A VP8 WebM preview is also produced for browser playback; if VP8 encoding is
unavailable, frame preview and the original MP4 download remain available.
CoMotion previews source frames during inference and rendered meshes during
the separate rendering phase. Cancellation can leave partial output files.

The default server binds to loopback and is intended for local use. It has no
authentication. Output files and uploads persist until removed locally.

## Fixed-camera basketball positioning

Select a basketball video, enable **篮球场定位**, and open **球场标定**.
Choose a 15 x 14 m ordinary half-court, 15 x 11 m 3x3 court, or custom dimensions.
The diagram's baseline is at the top; coordinates use meters, x across the width
and y towards the center line. These templates assume standard FIBA markings.

1. Load a frame with clear floor markings. **自动找线** proposes painted-line
   quadrilaterals; choose a candidate and check that it is the desired court.
2. Click/drag four corners in the displayed reference order: baseline left,
   baseline right, far right, far left. If half-court corners are not visible,
   choose the 4.9 x 5.8 m **罚球区四角** reference instead. Candidate rotation and
   reversal controls correct automatic point order.
3. Confirm the calibration. It remains fixed for this video; changing videos or
   dimensions requires confirmation again. Export/import the calibration JSON
   to reuse it with the same video. Keep the camera, zoom and framing fixed.
4. Run tracking or pose analysis. The result shows a metric court diagram on
   the **left** and the annotated source video on the **right**. Visible players
   have matching IDs/colors, with configurable recent movement trails.
5. After completion, choose an ID under **场上位置对比** and click
   **重新生成对比视频**. This starts a new isolated job using cached tracks,
   preserving the original results and skipping model inference.

New output files are `basketball_compare.mp4`, `basketball_positions.jsonl`,
`court_calibration.json` (including the homography), and `court_summary.json`.
Positions record `xy` and `raw_xy` in meters, `image_point`, `method`,
`confidence`, and `inside` for each ID/frame. Players outside the calibrated
court are retained in data but omitted from the diagram. ID 0 is valid.

Ankle keypoints provide the preferred floor anchor; without usable ankles,
the box-bottom center is marked as a lower-confidence fallback. Short-gap
EMA smoothing reduces jitter. This estimates a ground-plane position, not
measured foot contact: jumping, occlusion, perspective distortion and ID switches
can introduce error. Missing players are not extrapolated. CoMotion can use
its exported 2D boxes as a fallback; SMPL translation is not treated as court
coordinates. Automatic boundary detection is a classical color/line heuristic,
not a trained court detector, and always requires human confirmation.

## Arguments

::: mkdocs-click
    :module: boxmot.engine.commands.web
    :command: web
    :prog_name: boxmot web
    :depth: 0
