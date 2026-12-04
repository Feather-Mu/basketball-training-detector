"""Click adapter for CoMotion with an external BoxMOT person detector."""

from __future__ import annotations

from pathlib import Path

import click

@click.command(help="Run CoMotion 3D motion tracking, optionally driven by a BoxMOT detector.")
@click.option(
    "--source",
    required=True,
    type=click.Path(exists=True, path_type=Path),
    help="Video file or directory of images.",
)
@click.option(
    "--output",
    type=click.Path(path_type=Path),
    default=Path("runs/comotion"),
    show_default=True,
    help="Output directory for CoMotion tracks.",
)
@click.option("--detector", type=str, default=None, help="External person detector checkpoint.")
@click.option("--native", is_flag=True, default=False, help="Use CoMotion's own detection head (baseline).")
@click.option("--device", type=str, default="cuda:0", show_default=True, help="Inference device.")
@click.option("--imgsz", type=int, default=1280, show_default=True, help="External detector input size.")
@click.option("--conf", type=float, default=0.2, show_default=True, help="External detector confidence.")
@click.option("--max-frames", type=int, default=0, show_default=True, help="Stop after N frames (0 = all).")
@click.option("--init-conf-thr", type=float, default=0.05, show_default=True, help="Track initialization confidence.")
@click.option("--init-match-thr", type=float, default=0.5, show_default=True, help="New-track self-consistency match.")
@click.option("--max-tracks", type=int, default=100, show_default=True, help="Maximum output tracks.")
@click.option("--min-match-iou", type=float, default=0.05, show_default=True,
              help="External box to CoMotion pose-candidate IoU; 1.01 forces fallback initialization.")
@click.option("--person-height", type=float, default=1.70, show_default=True,
              help="Fallback person height in meters for depth initialization.")
@click.option("--cleanup", is_flag=True, default=False,
              help="Also run cleanup_tracks (may drop small/far tracks).")
@click.option("--cleanup-min-match", type=float, default=0.6, show_default=True,
              help="cleanup_tracks minimum pose/2D match score.")
@click.option("--smpl-model", type=click.Path(exists=True, path_type=Path), default=None,
              help="Path to SMPL_NEUTRAL.pkl; otherwise COMOTION_ROOT/SMPL_MODEL_PATH is used.")
@click.option("--focal", type=float, default=None, help="Override camera focal length (pixels).")
@click.option("--save", is_flag=True, default=False, help="Write an annotated overlay video.")
@click.option("--save-video", is_flag=True, default=False, help="Alias for --save.")
@click.option("--save-mesh", is_flag=True, default=False,
              help="Write SMPL vertices/faces to comotion_meshes.npz.")
@click.option("--mesh-precision", type=click.Choice(("float16", "float32")), default="float16",
              show_default=True, help="Vertex dtype for the mesh NPZ.")
@click.option("--verbose", is_flag=True, default=False, help="Print detailed logs.")
def comotion(
    source: Path,
    output: Path,
    detector: str | None,
    native: bool,
    device: str,
    imgsz: int,
    conf: float,
    max_frames: int,
    init_conf_thr: float,
    init_match_thr: float,
    max_tracks: int,
    min_match_iou: float,
    person_height: float,
    cleanup: bool,
    cleanup_min_match: float,
    smpl_model: Path | None,
    focal: float | None,
    save: bool,
    save_video: bool,
    save_mesh: bool,
    mesh_precision: str,
    verbose: bool,
) -> None:
    """Run CoMotion and print the output directory."""
    if verbose:
        from boxmot.utils import logger as LOGGER

        LOGGER.setLevel("DEBUG")
    try:
        from boxmot.engine.pose.comotion import run_comotion_pipeline

        result = run_comotion_pipeline(
            source,
            output,
            detector=detector,
            native=native,
            device=device,
            image_size=imgsz,
            confidence=conf,
            max_frames=max_frames,
            init_conf_thr=init_conf_thr,
            init_match_thr=init_match_thr,
            max_tracks=max_tracks,
            min_match_iou=min_match_iou,
            person_height=person_height,
            cleanup=cleanup,
            cleanup_min_match=cleanup_min_match,
            smpl_model=smpl_model,
            focal=focal,
            save_video=save_video or save,
            save_mesh=save_mesh,
            mesh_precision=mesh_precision,
        )
    except (ImportError, FileNotFoundError, RuntimeError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(f"Results: {result}")


__all__ = ("comotion",)
