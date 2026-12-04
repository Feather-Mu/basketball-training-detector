# Attribution and modification notice

This is a source-only derivative of **BoxMOT**, by Mikel Broström and contributors.

- Upstream: https://github.com/mikel-brostrom/boxmot
- Base commit: `060f85a059bd412004e8256139a6355ce346ed51`
- Upstream version metadata: `25.0.0`
- License: GNU Affero General Public License, version 3; see `LICENSE` and the notices in individual files.
- Modification maintainer: Feather-Mu (`3103671904@qq.com`).
- Modification date: **2026-12-04**.

The upstream source, original copyright headers, license and citation have been
retained. This project is not endorsed by the upstream authors, Apple or model
providers. The `boxmot` Python package name remains for source compatibility; this
repository is not an official BoxMOT package release.

## Changes in this derivative

- Added local model/video workbench under `boxmot/engine/web/` and the `web` CLI.
- Added YOLO-Pose / RTMPose / ViTPose person workflows and optional CoMotion orchestration.
- Added fixed-camera basketball calibration, ground-plane coordinates, trails,
  court/video comparisons and cached track-ID re-rendering under `boxmot/engine/court/`.
- Updated CLI registration, optional dependencies, documentation and feature tests.
- Removed the workbench's decorative top branding bar.
- Added a source-code/license link in the application footer.

The publication omits downloaded models, SMPL files, videos, private recordings,
generated outputs, caches, the upstream large test fixtures, and local experimental
scripts/summaries. It contains the runnable BoxMOT source tree and focused tests,
not the entire upstream test-data distribution or Git history.
The copied upstream lockfile did not include the new `pose`/`comotion` extras,
so it is not published as a valid frozen environment. Dependencies are declared
in `pyproject.toml`; the quickstart uses pip, and uv users can generate a new lock.

## Optional CoMotion changes

CoMotion is obtained separately from `apple-aiml-research/ml-comotion` at commit
`04b035af79a68267f6bb722b61bf5f13cb2b0068`. Only a small integration patch and
upstream legal notices are distributed here. The patch adds external BoxMOT
person boxes, initialization overrides, configurable SMPL paths, and a Python
3.12/NumPy 2 compatibility helper. Upstream copyright notices remain in the patch.
Code and model terms are separate; see `THIRD_PARTY_NOTICES.md` and
`third_party/comotion/`.
