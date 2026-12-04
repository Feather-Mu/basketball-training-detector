# Pose

Run a person detector, a BoxMOT tracker with optional ReID, and a 2D pose
model. The tracker owns identities; the pose model only estimates keypoints.

## Examples

YOLO-pose supplies both boxes and COCO-17 keypoints:

```bash
boxmot pose \
  --source video.mp4 \
  --pose-model yolo \
  --pose-weights models/yolo26s-pose.pt \
  --tracker botsort \
  --save
```

`--save` writes `pose_tracks.mp4`; `--save-video` is an alias. The repository
runner is `uv run --active --no-sync python -m boxmot.engine.cli ...`; install
pose dependencies with `uv sync --extra pose`.

RTMPose and ViTPose are top-down: BoxMOT detects and tracks people, then
rtmlib estimates keypoints on the track boxes.

```bash
boxmot pose \
  --source video.mp4 \
  --pose-model rtmpose \
  --detector models/yolo26n.pt \
  --tracker botsort

boxmot pose \
  --source video.mp4 \
  --pose-model vitpose \
  --detector models/yolo26n.pt \
  --pose-weights /path/to/vitpose-b-coco.onnx \
  --tracker botsort
```

ViTPose defaults to `vitpose-b-coco.onnx`, downloaded to rtmlib's checkpoint
cache on first use (~344MB). Pass `--pose-weights` to use a local file or the
larger `vitpose-l-coco` URL.

Disable the tracker's appearance branch with `--no-reid`.

## Outputs

`runs/pose/pose_tracks.jsonl` contains one record per frame:

```json
{"frame": 1, "tracks": [{"id": 1, "box": [x1, y1, x2, y2], "score": 0.9,
  "keypoints": [[x, y, confidence], ...]}]}
```

`--save-video` writes `pose_tracks.mp4`.

## What it controls

- `--pose-model` selects the pose backend: `yolo`, `rtmpose`, or `vitpose`.
- `--detector` selects the person detector for top-down RTMPose/ViTPose.
- `--pose-weights` selects a YOLO-Pose checkpoint or RTMPose/ViTPose ONNX/URL.
- `--tracker` and `--reid-weights` configure BoxMOT association.
- `--imgsz` and `--conf` apply to the detector/pose model.
- `--box-thickness` (default `1`) and `--keypoint-radius` (default `2`) control
  the overlay; each track ID gets its own color to reduce visual clutter.

Pose backends are optional dependencies: `ultralytics` for YOLO-pose and
`rtmlib`/`onnxruntime` for RTMPose/ViTPose. ViTPose downloads
`vitpose-b-coco.onnx` (~344MB) on first use. Import/download errors are
reported by the command.

Top-down pose models run through ONNXRuntime. They use CUDA automatically when
`onnxruntime-gpu` is installed and `--device 0`/`cuda:0` is selected; otherwise
they fall back to CPU with a warning. For CUDA 13 PyTorch environments:

```bash
uv pip install "onnxruntime-gpu==1.32.0"
```

The command preloads pip-installed `nvidia/*/lib` libraries, so an exported
`LD_LIBRARY_PATH` is not required.

## Related pages

- [Track](track.md)
- [CoMotion](comotion.md)
