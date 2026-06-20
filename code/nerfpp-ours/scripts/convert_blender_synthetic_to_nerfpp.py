#!/usr/bin/env python3
"""Convert Blender synthetic NeRF data to the NeRF++ split-folder format.

The original NeRF++ Google Drive dataset links are not always reachable. This
converter lets us run a second-backbone probe on the already available Blender
synthetic scenes by writing rgb/intrinsics/pose folders expected by
data_loader_split.py.
"""

import argparse
import json
import math
import shutil
from pathlib import Path

import imageio.v2 as imageio
import numpy as np


SPLITS = {
    "train": "train",
    "test": "test",
    "val": "validation",
}


def read_image_rgb(path: Path, white_background: bool) -> np.ndarray:
    image = imageio.imread(path)
    if image.ndim == 2:
        image = np.repeat(image[..., None], 3, axis=-1)
    if image.shape[-1] == 4:
        rgb = image[..., :3].astype(np.float32)
        alpha = image[..., 3:4].astype(np.float32) / 255.0
        bg = 255.0 if white_background else 0.0
        image = rgb * alpha + bg * (1.0 - alpha)
        image = np.clip(image, 0, 255).astype(np.uint8)
    elif image.shape[-1] > 3:
        image = image[..., :3]
    return image


def load_blender_frames(scene_dir: Path):
    frames = []
    for split, out_split in SPLITS.items():
        meta_path = scene_dir / f"transforms_{split}.json"
        if not meta_path.exists():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        for frame in meta["frames"]:
            pose = np.array(frame["transform_matrix"], dtype=np.float32)
            frames.append((split, out_split, frame, pose, meta["camera_angle_x"]))
    if not frames:
        raise FileNotFoundError(f"No transforms_*.json files found under {scene_dir}")
    return frames


def normalized_pose_transform(frames, target_radius: float):
    centers = np.stack([pose[:3, 3] for _, _, _, pose, _ in frames], axis=0)
    center = centers.mean(axis=0)
    max_radius = np.linalg.norm(centers - center[None, :], axis=1).max()
    if max_radius <= 0:
        scale = 1.0
    else:
        scale = target_radius / max_radius
    return center.astype(np.float32), float(scale)


def convert_pose_to_nerfpp(blender_c2w: np.ndarray, center: np.ndarray, scale: float) -> np.ndarray:
    """Return normalized camera-to-world pose using OpenCV camera axes."""
    c2w = np.array(blender_c2w, dtype=np.float32, copy=True)
    c2w[:3, 3] = (c2w[:3, 3] - center) * scale

    # Blender/NeRF synthetic poses use OpenGL-style camera axes. NeRF++ expects
    # OpenCV-style camera axes, so flip y and z in camera coordinates.
    flip_yz = np.eye(4, dtype=np.float32)
    flip_yz[1, 1] = -1.0
    flip_yz[2, 2] = -1.0
    return c2w @ flip_yz


def resolve_frame_image(scene_dir: Path, frame_path: str) -> Path:
    rel = frame_path[2:] if frame_path.startswith("./") else frame_path
    path = scene_dir / rel
    if path.suffix:
        candidates = [path]
    else:
        candidates = [path.with_suffix(".png"), path.with_suffix(".jpg")]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Cannot find image for frame path {frame_path} under {scene_dir}")


def write_matrix(path: Path, matrix: np.ndarray):
    np.savetxt(path, matrix.reshape(4, 4), fmt="%.9g")


def convert_scene(args):
    input_scene = Path(args.input_scene).resolve()
    output_root = Path(args.output_root).resolve()
    output_scene = output_root / args.scene_name

    frames = load_blender_frames(input_scene)
    center, scale = normalized_pose_transform(frames, args.target_radius)
    print(f"Input scene: {input_scene}")
    print(f"Output scene: {output_scene}")
    print(f"Camera normalization: center={center.tolist()}, scale={scale:.8f}")

    if output_scene.exists() and args.force:
        shutil.rmtree(output_scene)

    converted = 0
    for split, out_split in SPLITS.items():
        for subdir in ("rgb", "intrinsics", "pose"):
            (output_scene / out_split / subdir).mkdir(parents=True, exist_ok=True)

    per_split_counts = {name: 0 for name in SPLITS.values()}
    for split, out_split, frame, pose, camera_angle_x in frames:
        image_path = resolve_frame_image(input_scene, frame["file_path"])
        image = read_image_rgb(image_path, args.white_background)
        height, width = image.shape[:2]
        focal = 0.5 * width / math.tan(0.5 * float(camera_angle_x))
        intrinsics = np.eye(4, dtype=np.float32)
        intrinsics[0, 0] = focal
        intrinsics[1, 1] = focal
        intrinsics[0, 2] = width * 0.5
        intrinsics[1, 2] = height * 0.5

        pose_cv = convert_pose_to_nerfpp(pose, center, scale)

        idx = per_split_counts[out_split]
        stem = f"{idx:04d}"
        imageio.imwrite(output_scene / out_split / "rgb" / f"{stem}.png", image)
        write_matrix(output_scene / out_split / "intrinsics" / f"{stem}.txt", intrinsics)
        write_matrix(output_scene / out_split / "pose" / f"{stem}.txt", pose_cv)
        per_split_counts[out_split] += 1
        converted += 1

    for out_split, count in per_split_counts.items():
        print(f"{out_split}: {count} views")
    print(f"Converted {converted} images.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_scene", default="../nerf-ours/data/nerf_datasets/nerf_synthetic/ship")
    parser.add_argument("--output_root", default="./data/nerfpp_blender")
    parser.add_argument("--scene_name", default="ship")
    parser.add_argument("--target_radius", type=float, default=0.85)
    parser.add_argument("--white_background", action="store_true", default=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    convert_scene(args)


if __name__ == "__main__":
    main()
