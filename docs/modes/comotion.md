# CoMotion

Run CoMotion's 3D multi-person motion tracker, optionally using a BoxMOT
detector to decide which people exist. CoMotion's tracker and pose-update
modules are unchanged.

## Prerequisites

CoMotion is not bundled with BoxMOT. Clone it (and its checkpoints) under
`external/comotion` or point `COMOTION_ROOT` at the checkout:

```bash
git clone https://github.com/apple-aiml-research/ml-comotion external/comotion
```

CoMotion also requires the neutral SMPL body model at
`external/comotion/src/comotion_demo/data/smpl/SMPL_NEUTRAL.pkl`, or pass it
with `--smpl-model` / `SMPL_MODEL_PATH`.

## Examples

External detector driven:

```bash
boxmot comotion \
  --source video.mp4 \
  --detector models/yolo26s.pt \
  --imgsz 1280 --conf 0.05 \
  --init-conf-thr 0.05 --init-match-thr 0.3 \
  --save --save-mesh --output runs/comotion
```

`--save` renders **3D SMPL meshes over the original video** to
`comotion_meshes.mp4` (pyrender/trimesh, EGL headless). 2D boxes/keypoints are
not drawn; only the meshes are composited on the source frame. `--save-mesh`
separately writes the mesh data NPZ. Install CoMotion runtime dependencies with
`uv sync --extra comotion`; the repository runner is
`uv run --active --no-sync python -m boxmot.engine.cli ...`.

Native CoMotion detection head as a baseline:

```bash
boxmot comotion --source video.mp4 --native --output runs/comotion-native
```

## Outputs

- `comotion_meshes.mp4`: optional 3D SMPL mesh overlay video (`--save`; meshes
  composited over the source video, no 2D boxes/keypoints).
- `comotion_meshes.npz`: optional 3D SMPL mesh output (`--save-mesh`). Arrays:
  `frames`, `track_ids`, `vertices [M, 6890, 3]`, `faces [13776, 3]`,
  `betas`, `pose`, `trans`, `K`, `image_size`; vertices are in camera
  coordinates and already include translation, so `K` projects them back to
  the input image.
- `comotion_tracks.jsonl`: per-frame track IDs, 2D boxes, SMPL `betas`, `pose`,
  and `trans`.
- `comotion_tracks_raw.txt`: MOT rows from every emitted track.
- `comotion_tracks.pt`: stacked track tensors.
- `comotion_tracks.txt`: only with `--cleanup`; `cleanup_tracks` matching is
  strict and can drop small/far tracks, so raw MOT is the default.

## What it controls

- `--native` uses CoMotion's own detection head; otherwise external boxes drive
  recall and CoMotion candidates supply poses.
- `--min-match-iou` selects a CoMotion pose candidate per external box;
  `1.01` forces default-SMPL fallback initialization.
- `--init-conf-thr`, `--init-match-thr`, and `--max-tracks` relax or tighten
  track management.
- `--cleanup` and `--cleanup-min-match` enable the optional pose/2D match
  filter.
- `--save-mesh` writes `comotion_meshes.npz`; `--mesh-precision` selects
  `float16` (default) or `float32` vertices.

## Related pages

- [Track](track.md)
- [Pose](pose.md)
