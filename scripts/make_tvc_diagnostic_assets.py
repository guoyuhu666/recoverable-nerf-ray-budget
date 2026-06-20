from __future__ import annotations

import argparse
import csv
import math
import pickle
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


METHODS = {
    "progressive": {
        "label": "Progressive quadtree",
        "expname": "tvc_runtime_lego_progressive_e18_seed0",
    },
    "static": {
        "label": "Soft pruning",
        "expname": "tvc_runtime_lego_static_d7_prune001_e18_seed0",
    },
    "splitonly": {
        "label": "Split-only recovery",
        "expname": "tvc_runtime_lego_splitonly_meanstd_e18_seed0",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build diagnostic error-map and quadtree-overlay assets for the TVC revision."
    )
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--base-dir",
        type=Path,
        default=Path("paper_materials/mandatory_experiments/logs_4090_halfres"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("paper_materials/mandatory_experiments/diagnostic_assets_halfres"),
    )
    parser.add_argument(
        "--figure-out",
        type=Path,
        default=Path("paper_materials/figures/tvc_diagnostic_error_temporal_halfres_20260618.png"),
    )
    parser.add_argument(
        "--datadir",
        type=Path,
        default=Path("data/nerf_datasets/nerf_synthetic/lego"),
    )
    parser.add_argument("--epoch", type=int, default=18)
    parser.add_argument("--test-view", type=int, default=8)
    parser.add_argument("--train-view", type=int, default=0)
    parser.add_argument("--tree-index", type=int, default=0)
    parser.add_argument(
        "--methods",
        default="",
        help="Optional method specs: key|label|expname;key|label|expname",
    )
    parser.add_argument(
        "--temporal-expname",
        default="",
        help="Experiment name used for the temporal tree strip.",
    )
    parser.add_argument("--temporal-epochs", default="3,6,9,12,15,18")
    parser.add_argument("--testskip", type=int, default=8)
    parser.add_argument("--half-res", action="store_true", default=True)
    return parser.parse_args()


def parse_method_specs(text: str) -> dict[str, dict[str, str]]:
    if not text.strip():
        return METHODS
    methods: dict[str, dict[str, str]] = {}
    for item in text.split(";"):
        item = item.strip()
        if not item:
            continue
        parts = item.split("|", 2)
        if len(parts) != 3:
            raise ValueError(f"Invalid method spec: {item!r}")
        key, label, expname = parts
        methods[key] = {"label": label, "expname": expname}
    if not methods:
        raise ValueError("No valid method specs were provided.")
    return methods


def add_project_modules(project_root: Path):
    nerf_dir = project_root / "nerf-ours"
    sys.path.insert(0, str(nerf_dir))
    from load_blender import load_blender_data  # type: ignore

    return load_blender_data


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def to_8bit(image: np.ndarray) -> np.ndarray:
    return (np.clip(image, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def save_rgb(path: Path, image: np.ndarray) -> None:
    ensure_dir(path.parent)
    Image.fromarray(to_8bit(image)).save(path)


def load_scene_rgb(args: argparse.Namespace):
    load_blender_data = add_project_modules(args.project_root)
    images, _poses, _render_poses, _hwf, i_split = load_blender_data(
        str(args.project_root / args.datadir), args.half_res, args.testskip
    )
    if images.shape[-1] == 4:
        rgb = images[..., :3] * images[..., -1:] + (1.0 - images[..., -1:])
    else:
        rgb = images[..., :3]
    return rgb.astype(np.float32), i_split


def colorize_error(error: np.ndarray) -> np.ndarray:
    vmax = float(np.percentile(error, 99.0))
    if not math.isfinite(vmax) or vmax <= 1e-8:
        vmax = float(np.max(error) + 1e-8)
    x = np.clip(error / vmax, 0.0, 1.0)
    try:
        import matplotlib.cm as cm

        colored = cm.get_cmap("magma")(x)[..., :3]
        return to_8bit(colored)
    except Exception:
        red = np.clip(2.0 * x, 0.0, 1.0)
        green = np.clip(1.0 - np.abs(x - 0.5) * 2.0, 0.0, 1.0)
        blue = np.clip(1.0 - 2.0 * x, 0.0, 1.0)
        return to_8bit(np.stack([red, green, blue], axis=-1))


def copy_render_and_error(exp_dir: Path, gt: np.ndarray, method_dir: Path, test_view: int):
    render_path = exp_dir / f"renderonly_test_018/{test_view:03d}.png"
    if not render_path.exists():
        render_path = exp_dir / f"renderonly_test_004/{test_view:03d}.png"
    if not render_path.exists():
        return None

    ensure_dir(method_dir)
    render = np.asarray(Image.open(render_path).convert("RGB")).astype(np.float32) / 255.0
    if render.shape[:2] != gt.shape[:2]:
        gt_img = Image.fromarray(to_8bit(gt)).resize((render.shape[1], render.shape[0]), Image.BICUBIC)
        gt = np.asarray(gt_img).astype(np.float32) / 255.0
    error = np.mean(np.abs(render - gt), axis=-1)

    copied_render = method_dir / f"render_test_{test_view:03d}.png"
    error_out = method_dir / f"error_test_{test_view:03d}.png"
    shutil.copyfile(render_path, copied_render)
    Image.fromarray(colorize_error(error)).save(error_out)
    return copied_render, error_out


def node_children(node) -> list:
    children = getattr(node, "children", [])
    return list(children) if children else []


def collect_leaves_with_depth(root) -> list[tuple[object, int]]:
    leaves: list[tuple[object, int]] = []
    stack = [(root, 0)]
    while stack:
        node, depth = stack.pop()
        children = node_children(node)
        if children:
            for child in children:
                stack.append((child, depth + 1))
        else:
            leaves.append((node, depth))
    return leaves


def load_tree_pickle(path: Path):
    with path.open("rb") as f:
        return pickle.load(f)


def draw_tree_assets(tree_path: Path, base_rgb: np.ndarray, method_dir: Path, suffix: str, tree_index: int):
    if not tree_path.exists():
        return None
    trees = load_tree_pickle(tree_path)
    if tree_index >= len(trees):
        tree_index = 0
    tree = trees[tree_index]
    root = getattr(tree, "root", None)
    if root is None:
        return None

    h, w = base_rgb.shape[:2]
    leaves = collect_leaves_with_depth(root)
    if not leaves:
        return None

    depth_map = np.zeros((h, w), dtype=np.float32)
    coarse_mask = np.zeros((h, w), dtype=np.float32)
    min_area = float(getattr(tree, "minArea", 1.0))
    max_depth = max(depth for _node, depth in leaves)

    for node, depth in leaves:
        x0 = max(0, min(h, int(math.floor(float(getattr(node, "x0", 0))))))
        x1 = max(0, min(h, int(math.ceil(float(getattr(node, "x1", h))))))
        y0 = max(0, min(w, int(math.floor(float(getattr(node, "y0", 0))))))
        y1 = max(0, min(w, int(math.ceil(float(getattr(node, "y1", w))))))
        if x1 <= x0 or y1 <= y0:
            continue
        depth_map[x0:x1, y0:y1] = depth
        area = float(getattr(node, "area", (x1 - x0) * (y1 - y0)))
        if area > min_area + 1e-6:
            coarse_mask[x0:x1, y0:y1] = 1.0

    depth_norm = depth_map / max(float(max_depth), 1.0)
    try:
        import matplotlib.cm as cm

        depth_color = cm.get_cmap("viridis")(depth_norm)[..., :3]
    except Exception:
        depth_color = np.stack([depth_norm, 1.0 - depth_norm, 0.5 * depth_norm], axis=-1)

    base = np.clip(base_rgb, 0.0, 1.0)
    depth_overlay = np.clip(0.45 * base + 0.55 * depth_color, 0.0, 1.0)

    mask_color = np.zeros_like(base)
    mask_color[..., 0] = 1.0
    mask_color[..., 1] = 0.25
    coarse_overlay = np.where(
        coarse_mask[..., None] > 0.0,
        np.clip(0.35 * base + 0.65 * mask_color, 0.0, 1.0),
        np.clip(0.85 * base, 0.0, 1.0),
    )

    ensure_dir(method_dir)
    depth_out = method_dir / f"leaf_depth_train{tree_index:03d}_{suffix}.png"
    coarse_out = method_dir / f"coarse_mask_train{tree_index:03d}_{suffix}.png"
    Image.fromarray(to_8bit(depth_overlay)).save(depth_out)
    Image.fromarray(to_8bit(coarse_overlay)).save(coarse_out)
    return depth_out, coarse_out


def write_manifest(out_dir: Path, rows: list[dict[str, str]]) -> None:
    if not rows:
        return
    manifest = out_dir / "diagnostic_assets_manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=sorted(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def font(size: int):
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            continue
    return ImageFont.load_default()


def thumb(path: Path, size: int = 300) -> Image.Image:
    img = Image.open(path).convert("RGB")
    img.thumbnail((size, size), Image.LANCZOS)
    canvas = Image.new("RGB", (size, size), "white")
    canvas.paste(img, ((size - img.width) // 2, (size - img.height) // 2))
    return canvas


def make_composite(figure_out: Path, rows: list[tuple[str, Path, Path, Path, Path]], temporal: list[tuple[str, Path]]) -> None:
    if not rows:
        return
    cell = 300
    label_w = 250
    header_h = 56
    row_h = cell + 28
    temporal_h = cell + 82 if temporal else 0
    width = label_w + 4 * cell
    height = header_h + row_h * len(rows) + temporal_h
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    f_title = font(22)
    f_label = font(19)
    f_small = font(16)

    headers = ["Rendered test view", "Error map", "Leaf-depth overlay", "Coarse-leaf mask"]
    for col, text in enumerate(headers):
        draw.text((label_w + col * cell + 12, 18), text, fill=(25, 25, 25), font=f_small)
    draw.line((0, header_h - 1, width, header_h - 1), fill=(210, 210, 210), width=1)

    y = header_h
    for label, render_path, err_path, depth_path, coarse_path in rows:
        draw.text((18, y + 110), label, fill=(0, 60, 85), font=f_label)
        for col, path in enumerate((render_path, err_path, depth_path, coarse_path)):
            canvas.paste(thumb(path, cell), (label_w + col * cell, y + 14))
        draw.line((0, y + row_h - 1, width, y + row_h - 1), fill=(225, 225, 225), width=1)
        y += row_h

    if temporal:
        draw.text((18, y + 16), "Split-only temporal tree states", fill=(0, 60, 85), font=f_title)
        x = label_w
        for label, path in temporal[:4]:
            draw.text((x + 12, y + 48), label, fill=(35, 35, 35), font=f_small)
            canvas.paste(thumb(path, cell), (x, y + 76))
            x += cell

    ensure_dir(figure_out.parent)
    canvas.save(figure_out)


def main() -> None:
    args = parse_args()
    args.project_root = args.project_root.resolve()
    if not args.base_dir.is_absolute():
        args.base_dir = (args.project_root / args.base_dir).resolve()
    if not args.out_dir.is_absolute():
        args.out_dir = (args.project_root / args.out_dir).resolve()
    if not args.figure_out.is_absolute():
        args.figure_out = (args.project_root / args.figure_out).resolve()
    ensure_dir(args.out_dir)

    rgb_images, i_split = load_scene_rgb(args)
    methods = parse_method_specs(args.methods)
    i_train, _i_val, i_test = i_split
    test_index = int(i_test[min(args.test_view, len(i_test) - 1)])
    train_index = int(i_train[min(args.train_view, len(i_train) - 1)])
    gt_test = rgb_images[test_index]
    train_rgb = rgb_images[train_index]

    save_rgb(args.out_dir / f"gt_test_{args.test_view:03d}.png", gt_test)
    save_rgb(args.out_dir / f"gt_train_{args.tree_index:03d}.png", train_rgb)

    manifest_rows: list[dict[str, str]] = []
    composite_rows: list[tuple[str, Path, Path, Path, Path]] = []

    for method_key, spec in methods.items():
        expname = spec["expname"]
        exp_dir = args.base_dir / expname
        method_dir = args.out_dir / method_key
        render_pair = copy_render_and_error(exp_dir, gt_test, method_dir, args.test_view)
        tree_pair = draw_tree_assets(
            exp_dir / f"treeDivide_{args.epoch:04d}.pkl",
            train_rgb,
            method_dir,
            f"e{args.epoch:03d}",
            args.tree_index,
        )
        if render_pair and tree_pair:
            composite_rows.append((spec["label"], render_pair[0], render_pair[1], tree_pair[0], tree_pair[1]))
        manifest_rows.append(
            {
                "method": method_key,
                "expname": expname,
                "render_found": str(bool(render_pair)),
                "tree_found": str(bool(tree_pair)),
                "exp_dir": str(exp_dir),
            }
        )

    temporal_assets: list[tuple[str, Path]] = []
    if args.temporal_expname:
        temporal_expname = args.temporal_expname
    elif "splitonly" in methods:
        temporal_expname = methods["splitonly"]["expname"]
    else:
        temporal_expname = next(iter(methods.values()))["expname"]
    split_exp = args.base_dir / temporal_expname
    for epoch_text in args.temporal_epochs.split(","):
        epoch_text = epoch_text.strip()
        if not epoch_text:
            continue
        epoch = int(epoch_text)
        tree_pair = draw_tree_assets(
            split_exp / f"treeDivide_{epoch:04d}.pkl",
            train_rgb,
            args.out_dir / "splitonly_temporal",
            f"e{epoch:03d}",
            args.tree_index,
        )
        if tree_pair:
            temporal_assets.append((f"epoch {epoch}", tree_pair[0]))

    write_manifest(args.out_dir, manifest_rows)
    make_composite(args.figure_out, composite_rows, temporal_assets)

    print(f"Wrote diagnostic assets to {args.out_dir}")
    if args.figure_out.exists():
        print(f"Wrote composite figure to {args.figure_out}")
    else:
        print("Composite figure was not created because required render/tree assets were missing.")


if __name__ == "__main__":
    main()
