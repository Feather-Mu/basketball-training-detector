"""Click adapter for the 2D pose + BoxMOT tracking workflow."""

from __future__ import annotations

from pathlib import Path

import click

@click.command(help="Run a person detector, BoxMOT tracker/ReID, and a 2D pose model.")
@click.option(
    "--source",
    required=True,
    type=click.Path(exists=True, path_type=Path),
    help="Video file or directory of images.",
)
@click.option(
    "--output",
    type=click.Path(path_type=Path),
    default=Path("runs/pose"),
    show_default=True,
    help="Output directory for pose_tracks.jsonl (and optional video).",
)
@click.option("--detector", type=str, default=None, help="Person detector for RTMPose/ViTPose.")
@click.option(
    "--pose-model",
    type=click.Choice(("yolo", "rtmpose", "vitpose")),
    default="yolo",
    show_default=True,
    help="Pose backend. 'yolo' is detector+pose; 'rtmpose'/'vitpose' are top-down on tracked boxes.",
)
@click.option(
    "--pose-weights",
    type=str,
    default=None,
    help="Pose checkpoint/URL for YOLO-Pose, RTMPose or ViTPose.",
)
@click.option("--tracker", type=str, default="botsort", show_default=True, help="BoxMOT tracker name.")
@click.option("--reid-weights", type=str, default=None, help="ReID checkpoint for tracker association.")
@click.option("--no-reid", is_flag=True, default=False, help="Disable the tracker's ReID branch.")
@click.option("--device", type=str, default="cuda:0", show_default=True, help="Inference device.")
@click.option("--imgsz", type=int, default=1280, show_default=True, help="Detector/pose input size.")
@click.option("--conf", type=float, default=0.2, show_default=True, help="Person confidence threshold.")
@click.option("--max-frames", type=int, default=0, show_default=True, help="Stop after N frames (0 = all).")
@click.option("--save", is_flag=True, default=False, help="Write an annotated pose video.")
@click.option("--save-video", is_flag=True, default=False, help="Alias for --save.")
@click.option("--box-thickness", type=int, default=1, show_default=True, help="Track box line thickness.")
@click.option("--keypoint-radius", type=int, default=2, show_default=True, help="Keypoint dot radius.")
@click.option("--verbose", is_flag=True, default=False, help="Print detailed logs.")
def pose(
    source: Path,
    output: Path,
    detector: str | None,
    pose_model: str,
    pose_weights: str | None,
    tracker: str,
    reid_weights: str | None,
    no_reid: bool,
    device: str,
    imgsz: int,
    conf: float,
    max_frames: int,
    save: bool,
    save_video: bool,
    box_thickness: int,
    keypoint_radius: int,
    verbose: bool,
) -> None:
    """Run the 2D pose cascade and print the output path."""
    if verbose:
        from boxmot.utils import logger as LOGGER

        LOGGER.setLevel("DEBUG")
    try:
        from boxmot.engine.pose.pipeline import run_pose_pipeline

        result = run_pose_pipeline(
            source,
            output,
            detector=detector,
            pose_model=pose_model,
            pose_weights=pose_weights,
            tracker_name=tracker,
            reid_weights=reid_weights,
            use_reid=not no_reid,
            device=device,
            image_size=imgsz,
            confidence=conf,
            max_frames=max_frames,
            save_video=save_video or save,
            box_thickness=box_thickness,
            keypoint_radius=keypoint_radius,
        )
    except ImportError as exc:
        raise click.ClickException(
            f"Pose dependencies are missing: {exc}. Install them with "
            "`uv sync --extra pose` (or `uv pip install rtmlib onnxruntime` for RTMPose)."
        ) from exc
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(f"Results: {result}")


__all__ = ("pose",)
