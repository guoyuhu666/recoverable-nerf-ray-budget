import argparse
import csv
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LOG_ROOTS = [
    ROOT / "nerf-ours" / "logs",
    ROOT / "paper_materials" / "vis_data",
]
OUT = ROOT / "paper_materials" / "data" / "required_supplement_results.csv"


EXPERIMENTS = [
    ("Chair", "Static soft pruning", "chair_l7_prune001_static_e18"),
    ("Chair", "Split-only mean-std", "chair_l7_prune001_dynamic_splitonly_meanstd_e18"),
    ("Ficus", "Static soft pruning", "ficus_l7_prune001_static_e18"),
    ("Ficus", "Split-only mean-std", "ficus_l7_prune001_dynamic_splitonly_meanstd_e18"),
    ("Lego", "Split-only mean", "lego_l7_prune001_dynamic_splitonly_mean_e18"),
    ("Lego", "Split-only max", "lego_l7_prune001_dynamic_splitonly_max_e18"),
    ("Lego", "Split-only mean-std every1", "lego_l7_prune001_dynamic_splitonly_meanstd_e18"),
    ("Lego", "Split-only mean-std every3", "lego_l7_prune001_dynamic_splitonly_meanstd_every3_e18"),
    ("Lego", "Split-only mean-std every6", "lego_l7_prune001_dynamic_splitonly_meanstd_every6_e18"),
]


def find_exp_dir(expname, roots):
    candidates = []
    for root in roots:
        if not root.exists():
            continue
        direct = root / expname
        if direct.exists():
            candidates.append(direct)
        candidates.extend(root.rglob(expname))
    candidates = [p for p in candidates if p.is_dir()]
    if not candidates:
        return None
    return sorted(candidates, key=lambda p: p.stat().st_mtime, reverse=True)[0]


def read_last_stats(exp_dir):
    path = exp_dir / "quadtree_stats.csv"
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    return rows[-1] if rows else {}


def read_metrics(exp_dir):
    path = exp_dir / "renderonly_test_018" / "results.txt"
    if not path.exists():
        return {}
    text = path.read_text(encoding="utf-8", errors="ignore")
    metrics = {}
    for key in ["PSNR", "SSIM", "LPIPS"]:
        m = re.search(rf"{key}\s*:\s*([0-9.]+)", text, re.IGNORECASE)
        if m:
            metrics[key.lower()] = m.group(1)
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log-root", action="append", type=Path, default=[])
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    roots = args.log_root or DEFAULT_LOG_ROOTS
    rows = []
    for scene, method, expname in EXPERIMENTS:
        exp_dir = find_exp_dir(expname, roots)
        stats = read_last_stats(exp_dir) if exp_dir else {}
        metrics = read_metrics(exp_dir) if exp_dir else {}
        rows.append(
            {
                "scene": scene,
                "method": method,
                "expname": expname,
                "found_dir": str(exp_dir) if exp_dir else "",
                "train_time_s": "",
                "psnr": metrics.get("psnr", ""),
                "ssim": metrics.get("ssim", ""),
                "lpips": metrics.get("lpips", ""),
                "final_rays": stats.get("rays", ""),
                "leaf_num": stats.get("leaf_num", ""),
                "deep_leaf_num": stats.get("deep_leaf_num", ""),
                "coarse_leaf_num": stats.get("coarse_leaf_num", ""),
                "dynamic_update_every": stats.get("dynamic_update_every", ""),
                "dynamic_split_metric": stats.get("dynamic_split_metric", ""),
                "dynamic_split_added_epoch18": stats.get("dynamic_split_added", ""),
                "dynamic_pruned_epoch18": stats.get("dynamic_pruned", ""),
                "train_rgb_mse_epoch18": stats.get("train_rgb_mse", ""),
                "status": "complete" if exp_dir and metrics and stats else "missing_or_partial",
            }
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote: {args.out}")


if __name__ == "__main__":
    main()
