"""CoMotion integration: external BoxMOT detector + CoMotion 3D tracking."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from boxmot.engine.pose.media import ProgressCallback, source_metadata
from boxmot.engine.pose.pipeline import iter_frames
from boxmot.pose.detector import PersonDetector
from boxmot.utils import logger as LOGGER
from boxmot.utils.devices import normalize_device, resolve_device

REPO = Path(__file__).resolve().parents[3]

def find_comotion_src() -> Path:
    """Return the directory containing the ``comotion_demo`` package."""
    configured = os.environ.get("COMOTION_ROOT")
    candidates: list[Path] = []
    if configured:
        root = Path(configured)
        candidates.extend((root, root / "src"))
    candidates.extend((REPO / "external" / "comotion" / "src", REPO / "external" / "comotion"))
    for candidate in candidates:
        if (candidate / "comotion_demo").is_dir():
            return candidate
    raise FileNotFoundError(
        "Cannot find the CoMotion checkout. Set COMOTION_ROOT or clone it to "
        f"{REPO / 'external' / 'comotion'}."
    )


def _default_K(image: torch.Tensor, focal: float | None) -> torch.Tensor:
    from comotion_demo.utils import dataloading

    if focal is None:
        return dataloading.get_default_K(image)
    height, width = image.shape[-2:]
    return torch.tensor([[float(focal), 0.0, width / 2], [0.0, float(focal), height / 2]])


def _render_mesh_video(
    output: Path,
    model,
    track_states: list[torch.Tensor],
    K: torch.Tensor,
    image_size: tuple[int, int],
    fps: float,
    source: Path,
    progress: ProgressCallback | None = None,
) -> Path:
    """Render SMPL meshes over the source video and write an mp4."""
    if sys.platform.startswith("linux"):
        os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    try:
        import pyrender
        import trimesh
    except ImportError as exc:
        raise RuntimeError(
            "Mesh video requires pyrender and trimesh. Install them with "
            "`uv sync --extra comotion` (or `pip install pyrender trimesh`)."
        ) from exc

    height, width = image_size
    fx = float(K[0, 0])
    fy = float(K[1, 1])
    cx = float(K[0, 2])
    cy = float(K[1, 2])
    camera = pyrender.IntrinsicsCamera(fx, fy, cx, cy, znear=0.05, zfar=200.0)
    # SMPL output is OpenCV camera coordinates (x right, y down, z forward).
    camera_pose = np.eye(4, dtype=np.float64)
    camera_pose[1, 1] = -1.0
    camera_pose[2, 2] = -1.0

    scene = pyrender.Scene(
        bg_color=[0.0, 0.0, 0.0, 0.0],
        ambient_light=[0.4, 0.4, 0.4],
    )
    scene.add(camera, pose=camera_pose)
    scene.add(pyrender.DirectionalLight(color=[1.0, 1.0, 1.0], intensity=4.0))

    renderer = pyrender.OffscreenRenderer(width, height)
    path = output / "comotion_meshes.mp4"
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        max(float(fps), 1.0),
        (width, height),
    )
    if not writer.isOpened():
        renderer.delete()
        raise RuntimeError("Cannot create CoMotion output video writer.")
    faces = getattr(model.smpl_decoder, "faces", None)
    if faces is None:
        writer.release()
        renderer.delete()
        raise RuntimeError("SMPL model has no faces; cannot render mesh video.")
    faces = faces.detach().cpu().numpy().astype(np.int32)
    device = model.smpl_decoder.v_template.device
    mesh_nodes = []

    frame_iterator = iter_frames(source)
    try:
        for frame_index, state in enumerate(track_states, start=1):
            try:
                frame_bgr = next(frame_iterator)
            except StopIteration:
                break
            for node in mesh_nodes:
                scene.remove_node(node)
            mesh_nodes = []
            ids = state.id[0].squeeze(-1).long()
            valid = ids > 0
            if bool(valid.any()):
                betas = state.betas[0][valid].to(device)
                pose = state.pose[0][valid].to(device)
                trans = state.trans[0][valid].to(device)
                meshes = model.smpl_decoder(
                    betas,
                    pose,
                    trans,
                    output_format="mesh",
                ).detach().float().cpu().numpy()
                for track_id, vertices in zip(ids[valid].tolist(), meshes):
                    color = (
                        0.25 + ((37 * track_id) % 160) / 255.0,
                        0.25 + ((91 * track_id) % 160) / 255.0,
                        0.25 + ((151 * track_id) % 160) / 255.0,
                        1.0,
                    )
                    mesh = trimesh.Trimesh(
                        vertices=np.asarray(vertices, dtype=np.float32),
                        faces=faces,
                        process=False,
                    )
                    material = pyrender.MetallicRoughnessMaterial(
                        baseColorFactor=color,
                        metallicFactor=0.0,
                        roughnessFactor=0.85,
                    )
                    mesh_nodes.append(
                        scene.add(pyrender.Mesh.from_trimesh(mesh, material=material, smooth=False))
                    )
            color_image, _ = renderer.render(scene, flags=pyrender.RenderFlags.RGBA)
            rgb = color_image[..., :3].astype(np.float32)
            alpha = (color_image[..., 3:4].astype(np.float32) / 255.0)
            source_rgb = frame_bgr[:, :, ::-1].astype(np.float32)
            composite = rgb * alpha + source_rgb * (1.0 - alpha)
            canvas = cv2.cvtColor(composite.clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
            writer.write(canvas)
            if progress is not None:
                progress({"stage": "render", "frame": frame_index,
                          "total": len(track_states), "tracks": int(valid.sum())}, canvas)
    finally:
        writer.release()
        renderer.delete()
    LOGGER.info("CoMotion mesh video: %s", path)
    return path


def _save_meshes(
    output: Path,
    model,
    track_states: list[torch.Tensor],
    *,
    precision: str = "float16",
    K: torch.Tensor | None = None,
    image_size: tuple[int, int] | None = None,
) -> Path | None:
    """Save SMPL vertices for every tracked person and frame to a compressed NPZ."""
    if not track_states:
        return None
    faces = getattr(model.smpl_decoder, "faces", None)
    if faces is None:
        LOGGER.warning("SMPL model has no faces; mesh export skipped")
        return None
    device = model.smpl_decoder.v_template.device
    dtype = np.float16 if precision == "float16" else np.float32

    frames: list[int] = []
    track_ids: list[int] = []
    vertices: list[np.ndarray] = []
    betas_out: list[np.ndarray] = []
    pose_out: list[np.ndarray] = []
    trans_out: list[np.ndarray] = []

    for frame_index, state in enumerate(track_states, start=1):
        ids = state.id[0].squeeze(-1).long()
        valid = ids > 0
        if not bool(valid.any()):
            continue
        betas = state.betas[0][valid].to(device)
        pose = state.pose[0][valid].to(device)
        trans = state.trans[0][valid].to(device)
        meshes = model.smpl_decoder(
            betas,
            pose,
            trans,
            output_format="mesh",
        ).detach().float().cpu().numpy()
        frames.extend([frame_index] * len(meshes))
        track_ids.extend(int(value) for value in ids[valid].tolist())
        vertices.extend(mesh.astype(dtype) for mesh in meshes)
        betas_out.extend(value for value in state.betas[0][valid].cpu().numpy())
        pose_out.extend(value for value in state.pose[0][valid].cpu().numpy())
        trans_out.extend(value for value in state.trans[0][valid].cpu().numpy())

    path = output / "comotion_meshes.npz"
    np.savez_compressed(
        path,
        frames=np.asarray(frames, dtype=np.int32),
        track_ids=np.asarray(track_ids, dtype=np.int32),
        vertices=np.stack(vertices) if vertices else np.zeros((0, 0, 3), dtype=dtype),
        faces=faces.cpu().numpy().astype(np.int32),
        betas=np.asarray(betas_out, dtype=np.float32),
        pose=np.asarray(pose_out, dtype=np.float32),
        trans=np.asarray(trans_out, dtype=np.float32),
        precision=np.asarray(precision),
        K=np.asarray(K.detach().cpu(), dtype=np.float32) if K is not None else np.zeros((2, 3), np.float32),
        image_size=np.asarray(image_size or (0, 0), dtype=np.int32),
    )
    LOGGER.info("CoMotion meshes: %s (%d meshes)", path, len(vertices))
    return path


def _write_mot(output: Path, raw: list[dict[str, object]]) -> None:
    lines = []
    for record in raw:
        for track in record["tracks"]:
            x1, y1, x2, y2 = track["box"]
            lines.append(
                f"{record['frame']},{track['id']},{x1:.2f},{y1:.2f},"
                f"{x2 - x1:.2f},{y2 - y1:.2f},1,0,0,0\n"
            )
    (output / "comotion_tracks_raw.txt").write_text("".join(lines), encoding="utf-8")


@torch.inference_mode()
def run_comotion_pipeline(
    source: str | Path,
    output: str | Path,
    *,
    detector: str | Path | None = None,
    native: bool = False,
    device: str = "cuda:0",
    image_size: int = 1280,
    confidence: float = 0.2,
    max_frames: int = 0,
    init_conf_thr: float = 0.05,
    init_match_thr: float = 0.5,
    max_tracks: int = 100,
    min_match_iou: float = 0.05,
    person_height: float = 1.70,
    cleanup: bool = False,
    cleanup_min_match: float = 0.6,
    smpl_model: str | Path | None = None,
    focal: float | None = None,
    save_video: bool = False,
    save_mesh: bool = False,
    mesh_precision: str = "float16",
    progress: ProgressCallback | None = None,
) -> Path:
    """Run CoMotion with an optional external person detector and write tracks."""
    if smpl_model is not None:
        os.environ["SMPL_MODEL_PATH"] = str(smpl_model)

    source_path = Path(source)
    fps, total = source_metadata(source_path, max_frames)
    output_path = Path(output)
    output_path.mkdir(parents=True, exist_ok=True)

    src = find_comotion_src()
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    try:
        from comotion_demo.models import comotion
        from comotion_demo.utils import track as track_utils
    except AssertionError as exc:
        raise RuntimeError(
            "CoMotion requires SMPL_NEUTRAL.pkl; place it at "
            f"{src / 'comotion_demo' / 'data' / 'smpl' / 'SMPL_NEUTRAL.pkl'} "
            "or pass --smpl-model."
        ) from exc
    except ImportError as exc:
        raise RuntimeError(
            "CoMotion runtime dependencies are missing (einops, pypose, tensordict, "
            "scenedetect<0.7, transformers, chumpy). Install them with "
            "`uv sync --extra comotion` or use the environment where CoMotion was set up."
        ) from exc

    device = normalize_device(device)
    try:
        torch_device = resolve_device(device)
    except RuntimeError:
        LOGGER.warning("Device %s unavailable; falling back to CPU", device)
        device = "cpu"
        torch_device = torch.device("cpu")
    person_detector = None
    if not native:
        person_detector = PersonDetector(
            detector,
            device=device,
            image_size=image_size,
            confidence=confidence,
        )

    model = comotion.CoMotion()
    model.to(torch_device).eval()

    initialized = False
    frame_count = 0
    track_states = []
    detections: dict[str, list[torch.Tensor]] = {"pred_2d": [], "conf": []}
    raw: list[dict[str, object]] = []
    K = None
    height = width = 0

    for bgr in iter_frames(source_path):
        if max_frames and frame_count >= max_frames:
            break
        frame_count += 1
        height, width = bgr.shape[:2]
        if not initialized:
            model.init_tracks(
                (height, width),
                init_conf_thr=init_conf_thr,
                init_match_thr=init_match_thr,
                max_output_tracks=max_tracks,
            )
            initialized = True

        image = torch.from_numpy(np.ascontiguousarray(bgr[:, :, ::-1])).permute(2, 0, 1)
        K = _default_K(image, focal)

        if person_detector is None:
            nms_out, tracks = model(image, K)
        else:
            boxes, scores = person_detector(bgr)
            nms_out, tracks = model(
                image,
                K,
                external_detections=(boxes, scores),
                external_min_match_iou=min_match_iou,
                external_person_height=person_height,
            )

        if cleanup:
            detections["pred_2d"].append(nms_out["pred_2d"].cpu())
            detections["conf"].append(nms_out["conf"].cpu())
        track_states.append(tracks.cpu())

        ids = tracks.id[0].squeeze(-1).long().cpu().numpy()
        boxes2d = tracks.pred_2d[0].cpu().numpy()
        records = []
        for index, track_id in enumerate(ids):
            if track_id <= 0:
                continue
            points = boxes2d[index][(boxes2d[index] != 0).any(axis=1)]
            if len(points):
                x1, y1 = points.min(axis=0)
                x2, y2 = points.max(axis=0)
                box = [float(x1), float(y1), float(x2), float(y2)]
            else:
                box = [0.0, 0.0, 0.0, 0.0]
            records.append(
                {
                    "id": int(track_id),
                    "box": box,
                    "betas": tracks.betas[0, index].cpu().numpy().round(4).tolist(),
                    "pose": tracks.pose[0, index].cpu().numpy().round(4).tolist(),
                    "trans": tracks.trans[0, index].cpu().numpy().round(4).tolist(),
                }
            )
        raw.append({"frame": frame_count, "tracks": records})
        if progress is not None:
            progress({"stage": "inference", "frame": frame_count,
                      "total": total, "tracks": len(records)}, bgr)

    if frame_count == 0:
        raise RuntimeError("no frames read")

    with (output_path / "comotion_tracks.jsonl").open("w", encoding="utf-8") as handle:
        for record in raw:
            handle.write(json.dumps(record) + "\n")
    _write_mot(output_path, raw)

    if track_states:
        stacked = {
            key: torch.stack([getattr(state, key) for state in track_states], dim=1)
            for key in ("id", "betas", "pose", "trans")
        }
        torch.save(stacked, output_path / "comotion_tracks.pt")

        if save_video:
            _render_mesh_video(
                output_path,
                model,
                track_states,
                K,
                (height, width),
                fps,
                source_path,
                progress=progress,
            )

        if save_mesh:
            _save_meshes(
                output_path,
                model,
                track_states,
                precision=mesh_precision,
                K=K,
                image_size=(height, width),
            )

        if cleanup:
            try:
                preds = {"tracks": stacked, "detections": detections}
                reference = track_utils.cleanup_tracks(
                    preds,
                    K,
                    model.smpl_decoder.cpu(),
                    min_matched_frames=1,
                    min_match_score=cleanup_min_match,
                )
                if reference:
                    frame_idxs, track_idxs = track_utils.convert_to_idxs(
                        reference, stacked["id"][0].squeeze(-1).long()
                    )
                    selected = {key: value[0, frame_idxs, track_idxs] for key, value in stacked.items()}
                    selected["id"] = selected["id"].squeeze(-1).long()
                    bboxes = track_utils.bboxes_from_smpl(
                        model.smpl_decoder,
                        {key: selected[key] for key in ("betas", "pose", "trans")},
                        (height, width),
                        K,
                    )
                    mot = track_utils.convert_to_mot(selected["id"], frame_idxs, bboxes)
                    (output_path / "comotion_tracks.txt").write_text(mot, encoding="utf-8")
            except Exception as exc:  # cleanup is optional diagnostics
                LOGGER.warning("cleanup_tracks skipped: %s", exc)

    LOGGER.info("CoMotion tracks: %s (%d frames)", output_path, frame_count)
    return output_path


__all__ = ("find_comotion_src", "run_comotion_pipeline")
