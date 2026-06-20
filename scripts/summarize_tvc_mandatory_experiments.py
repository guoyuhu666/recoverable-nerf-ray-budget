from __future__ import annotations

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LOG_ROOT = ROOT / "paper_materials" / "mandatory_experiments" / "logs_4090_halfres"
OUT_DIR = ROOT / "paper_materials" / "mandatory_experiments" / "summary_halfres"


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def fnum(value: str | float | int | None) -> float:
    try:
        if value in (None, ""):
            return 0.0
        return float(value)
    except ValueError:
        return 0.0


def read_metrics(exp_dir: Path) -> dict[str, float]:
    candidates = sorted(exp_dir.glob("renderonly_test_*"), key=lambda p: p.name)
    if not candidates:
        return {}
    result = candidates[-1] / "results.txt"
    if not result.exists():
        return {}
    text = result.read_text(encoding="utf-8", errors="ignore")
    metrics: dict[str, float] = {}
    for key in ["PSNR", "SSIM", "LPIPS"]:
        m = re.search(rf"{key}\s*:\s*([0-9.]+)", text, re.IGNORECASE)
        if m:
            metrics[key.lower()] = float(m.group(1))
    return metrics


def summarize_runtime(exp_dir: Path) -> dict[str, object] | None:
    runtime = read_csv(exp_dir / "runtime_breakdown.csv")
    stats = read_csv(exp_dir / "quadtree_stats.csv")
    if not runtime or not stats:
        return None
    metrics = read_metrics(exp_dir)
    sums = {
        "ray_list_generation_s": sum(fnum(r.get("ray_list_generation_s")) for r in runtime),
        "data_shuffling_s": sum(fnum(r.get("data_shuffling_s")) for r in runtime),
        "l0_pdf_s": sum(fnum(r.get("l0_pdf_s")) for r in runtime),
        "network_optimization_s": sum(fnum(r.get("network_optimization_s")) for r in runtime),
        "tensor_collect_concat_s": sum(fnum(r.get("tensor_collect_concat_s")) for r in runtime),
        "error_accumulation_s": sum(fnum(r.get("error_accumulation_s")) for r in runtime),
        "tree_maintenance_s": sum(fnum(r.get("tree_maintenance_s")) for r in runtime),
        "stats_csv_s": sum(fnum(r.get("stats_csv_s")) for r in runtime),
        "checkpoint_io_s": sum(fnum(r.get("checkpoint_io_s")) for r in runtime),
    }
    final = stats[-1]
    total_before_checkpoint = sum(fnum(r.get("epoch_seconds_before_checkpoint")) for r in runtime)
    total_with_checkpoint = total_before_checkpoint + sums["checkpoint_io_s"]
    return {
        "expname": exp_dir.name,
        "epochs": len(runtime),
        "total_before_checkpoint_s": round(total_before_checkpoint, 3),
        "total_with_checkpoint_s": round(total_with_checkpoint, 3),
        **{k: round(v, 3) for k, v in sums.items()},
        "final_rays": final.get("rays", ""),
        "leaf_num": final.get("leaf_num", ""),
        "deep_leaf_num": final.get("deep_leaf_num", ""),
        "coarse_leaf_num": final.get("coarse_leaf_num", ""),
        "psnr": metrics.get("psnr", ""),
        "ssim": metrics.get("ssim", ""),
        "lpips": metrics.get("lpips", ""),
    }


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def std(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    m = mean(values)
    return (sum((v - m) ** 2 for v in values) / (len(values) - 1)) ** 0.5


def summarize_multiseed(runtime_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    groups: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in runtime_rows:
        exp = str(row["expname"])
        if exp.startswith("tvc_seed"):
            if "progressive" in exp:
                method = "Progressive D5"
            elif "soft_t010_r020" in exp:
                method = "Soft pruning tau=0.010 rho=0.20"
            else:
                method = "Other"
            groups[method].append(row)

    out = []
    for method, rows in sorted(groups.items()):
        psnr = [float(r["psnr"]) for r in rows if r.get("psnr") != ""]
        ssim = [float(r["ssim"]) for r in rows if r.get("ssim") != ""]
        lpips = [float(r["lpips"]) for r in rows if r.get("lpips") != ""]
        time_s = [float(r["total_with_checkpoint_s"]) for r in rows if r.get("total_with_checkpoint_s") != ""]
        out.append(
            {
                "method": method,
                "n": len(rows),
                "train_time_mean_s": round(mean(time_s), 3),
                "train_time_std_s": round(std(time_s), 3),
                "psnr_mean": round(mean(psnr), 6),
                "psnr_std": round(std(psnr), 6),
                "ssim_mean": round(mean(ssim), 6),
                "ssim_std": round(std(ssim), 6),
                "lpips_mean": round(mean(lpips), 6),
                "lpips_std": round(std(lpips), 6),
            }
        )
    return out


def summarize_pareto(runtime_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    out = []
    for row in runtime_rows:
        exp = str(row["expname"])
        if not (exp.startswith("tvc_sens") or "soft_t010_r020_e4" in exp or "progressive_e4" in exp):
            continue
        out.append(
            {
                "expname": exp,
                "train_time_s": row.get("total_with_checkpoint_s", ""),
                "psnr": row.get("psnr", ""),
                "ssim": row.get("ssim", ""),
                "lpips": row.get("lpips", ""),
                "final_rays": row.get("final_rays", ""),
                "leaf_num": row.get("leaf_num", ""),
            }
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log-root", type=Path, default=DEFAULT_LOG_ROOT)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    exp_dirs = sorted([p for p in args.log_root.glob("tvc_*") if p.is_dir()])
    runtime_rows = []
    for exp_dir in exp_dirs:
        row = summarize_runtime(exp_dir)
        if row is not None:
            runtime_rows.append(row)

    write_csv(args.out_dir / "tvc_runtime_breakdown_summary.csv", runtime_rows)
    write_csv(args.out_dir / "tvc_multiseed_summary.csv", summarize_multiseed(runtime_rows))
    write_csv(args.out_dir / "tvc_pareto_sensitivity.csv", summarize_pareto(runtime_rows))
    print(f"Found complete profiled experiments: {len(runtime_rows)}")
    print(f"Wrote summaries to: {args.out_dir}")


if __name__ == "__main__":
    main()
