# Third-party components and model terms

This notice identifies important dependencies; it is not a grant of third-party
rights or a complete legal clearance. Keep the license and copyright notices
supplied with each component. Review the particular code, checkpoint, dataset and
deployment terms before distribution or commercial use.

## BoxMOT

The main source tree derives from [BoxMOT](https://github.com/mikel-brostrom/boxmot),
by Mikel Broström and contributors. Its AGPL-3.0 license is retained in `LICENSE`.
Original notices in individual files and upstream citation information are kept.
Publishing a modified copy requires preserving notices and meeting the license's
source-distribution terms. Network deployment of a modified version also has
source-availability obligations; the workbench footer links to this repository.

## Optional CoMotion

- Upstream: https://github.com/apple-aiml-research/ml-comotion
- Pinned version and patch: `third_party/comotion/upstream.json` and `integration.patch`.
- Code terms: [upstream LICENSE.md](https://github.com/apple-aiml-research/ml-comotion/blob/main/LICENSE.md), copied unmodified to `third_party/comotion/LICENSE.md`.
- Model terms: [upstream LICENSE_MODEL.md](https://github.com/apple-aiml-research/ml-comotion/blob/main/LICENSE_MODEL.md), copied unmodified to `third_party/comotion/LICENSE_MODEL.md`.
- Upstream acknowledgements are retained in `third_party/comotion/ACKNOWLEDGEMENTS.md`.

Apple's model license limits use and model derivatives to non-commercial scientific
research and academic development; it explicitly excludes product development and
commercial products/services. The AGPL license of this project does not remove
those restrictions. Apple does not endorse this project.

The repository includes no CoMotion checkpoint, SMPL body model or pretrained
reference tensor. The setup helper retrieves upstream code only; users must
review applicable terms and obtain model assets independently. Integration changes
are identified in `NOTICE.md` and the patch. Do not assume that an optional
CoMotion-enabled deployment can be commercially distributed under the main
project license alone.

## SMPL

SMPL is a separately licensed body model. Obtain it from
https://smpl.is.tue.mpg.de/ under the applicable terms. Files such as
`SMPL_NEUTRAL.pkl` must not be committed to this repository. No SMPL redistribution
or commercial-use permission is granted here.

## Detector, pose and ReID dependencies

- Ultralytics code/models have their own AGPL-3.0 / Enterprise licensing choices:
  https://www.ultralytics.com/license . A private closed-source deployment may need
  separate authorization; merely omitting checkpoint files does not remove license obligations.
- YOLOX: https://github.com/Megvii-BaseDetection/YOLOX . Check the selected
  checkpoint and training-dataset terms in addition to the code license.
- rtmlib / RTMPose: https://github.com/Tau-J/rtmlib and https://github.com/open-mmlab/mmpose .
- ViTPose: https://github.com/ViTAE-Transformer/ViTPose .
- OSNet / LMBN and other ReID checkpoints are referenced through retained BoxMOT
  configurations. Review each original code, model and dataset source separately.

These dependencies and downloaded weights are not re-licensed by this repository.

## Videos, personal data and outputs

No local recordings, player footage, screenshots of recordings, trained weights,
generated results or credentials are included. Users are responsible for obtaining
permission to process and share their own recordings and resulting data.
