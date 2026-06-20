#!/usr/bin/env bash
set -euo pipefail

MODE="${1:-runtime}"
PYTHON_BIN="${PYTHON_BIN:-python}"
ALLOW_LOW_MEMORY_GPU="${ALLOW_LOW_MEMORY_GPU:-0}"

case "$MODE" in
  runtime|seeds|sensitivity|cross_scene_baselines|all) ;;
  *)
    echo "Usage: bash paper_materials/scripts/run_tvc_mandatory_experiments.sh [runtime|seeds|sensitivity|cross_scene_baselines|all]"
    exit 1
    ;;
esac

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
NERF_DIR="$PROJECT_ROOT/nerf-ours"
BASE_DIR="$PROJECT_ROOT/paper_materials/mandatory_experiments/logs_4090_halfres"
STDOUT_DIR="$PROJECT_ROOT/paper_materials/mandatory_experiments/stdout_halfres"
mkdir -p "$BASE_DIR" "$STDOUT_DIR"

gpu_mem=0
if command -v nvidia-smi >/dev/null 2>&1; then
  gpu_mem="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | tr -d ' ')"
fi
gpu_mem="${gpu_mem:-0}"
if [[ "$gpu_mem" -lt 16000 && "$ALLOW_LOW_MEMORY_GPU" != "1" ]]; then
  echo "Detected GPU memory: ${gpu_mem} MiB"
  echo "This queue is intended for the RTX 4090 / 24 GB environment used by the manuscript."
  echo "For smoke tests only, run: ALLOW_LOW_MEMORY_GPU=1 bash paper_materials/scripts/run_tvc_mandatory_experiments.sh runtime"
  exit 2
fi

COMMON_LEGO=(
  --config configs/lego.txt
  --datadir data/nerf_datasets/nerf_synthetic/lego
  --basedir "$BASE_DIR"
  --no_reload
  --profile_runtime
  --half_res
  --N_rand 4096
  --N_samples 64
  --N_importance 128
  --seed 0
)

run_job() {
  local stage="$1"; shift
  local expname="$1"; shift
  local train_out="$STDOUT_DIR/${expname}_train.txt"
  local render_out="$STDOUT_DIR/${expname}_render.txt"
  local done_file="$BASE_DIR/${expname}.done"

  if [[ -f "$done_file" && "${FORCE:-0}" != "1" ]]; then
    echo "Skipping completed job: $expname"
    return
  fi

  echo "Running train: $expname"
  (cd "$NERF_DIR" && PYTHONUNBUFFERED=1 "$PYTHON_BIN" run_nerf.py "${COMMON_LEGO[@]}" --expname "$expname" "$@") >"$train_out" 2>&1

  echo "Rendering test set: $expname"
  (cd "$NERF_DIR" && "$PYTHON_BIN" run_nerf.py \
    --config configs/lego.txt \
    --datadir data/nerf_datasets/nerf_synthetic/lego \
    --basedir "$BASE_DIR" \
    --expname "$expname" \
    --half_res \
    --render_only \
    --render_test) >"$render_out" 2>&1

  printf "%s\t%s\t%s\n" "$(date -Iseconds)" "$stage" "$expname" >"$done_file"
}

run_runtime() {
  run_job runtime tvc_runtime_lego_progressive_e18_seed0 \
    --n_epoch 18 \
    --init_level 2 \
    --subdivide_every 3 \
    --subdivide_thres 0.001 \
    --randSamp_perc 1.0

  run_job runtime tvc_runtime_lego_static_d7_prune001_e18_seed0 \
    --n_epoch 18 \
    --init_level 7 \
    --subdivide_every 999 \
    --prune_after_epoch 3 \
    --prune_loss_thres 0.001 \
    --coarse_ray_ratio 0.20 \
    --coarse_min_rays 10 \
    --randSamp_perc 1.0

  run_job runtime tvc_runtime_lego_splitonly_meanstd_e18_seed0 \
    --n_epoch 18 \
    --init_level 7 \
    --subdivide_every 999 \
    --prune_after_epoch 3 \
    --prune_loss_thres 0.001 \
    --coarse_ray_ratio 0.20 \
    --coarse_min_rays 10 \
    --dynamic_tree_update \
    --dynamic_update_after_epoch 4 \
    --dynamic_update_every 1 \
    --dynamic_merge_loss_thres 0.005 \
    --dynamic_split_only \
    --dynamic_split_loss_thres 0.001 \
    --dynamic_split_metric mean_std \
    --dynamic_split_std_weight 1.0 \
    --dynamic_split_max_depth 1 \
    --randSamp_perc 1.0
}

run_seed_job() {
  local seed="$1"
  COMMON_LEGO=("${COMMON_LEGO[@]}")
  for i in "${!COMMON_LEGO[@]}"; do
    if [[ "${COMMON_LEGO[$i]}" == "--seed" ]]; then
      COMMON_LEGO[$((i + 1))]="$seed"
      break
    fi
  done
  run_job seeds "tvc_seed${seed}_lego_progressive_e4" \
    --n_epoch 4 \
    --init_level 5 \
    --subdivide_every 999 \
    --randSamp_perc 1.0

  run_job seeds "tvc_seed${seed}_lego_soft_t010_r020_e4" \
    --n_epoch 4 \
    --init_level 5 \
    --subdivide_every 999 \
    --prune_after_epoch 1 \
    --prune_loss_thres 0.010 \
    --coarse_ray_ratio 0.20 \
    --coarse_min_rays 10 \
    --randSamp_perc 1.0
}

run_seeds() {
  local base_common=("${COMMON_LEGO[@]}")
  for seed in 0 1 2; do
    COMMON_LEGO=("${base_common[@]}")
    run_seed_job "$seed"
  done
  COMMON_LEGO=("${base_common[@]}")
}

run_sensitivity() {
  run_job sensitivity tvc_sens_lego_soft_t015_r020_e4 \
    --n_epoch 4 \
    --init_level 5 \
    --subdivide_every 999 \
    --prune_after_epoch 1 \
    --prune_loss_thres 0.015 \
    --coarse_ray_ratio 0.20 \
    --coarse_min_rays 10 \
    --randSamp_perc 1.0

  run_job sensitivity tvc_sens_lego_soft_t010_r010_e4 \
    --n_epoch 4 \
    --init_level 5 \
    --subdivide_every 999 \
    --prune_after_epoch 1 \
    --prune_loss_thres 0.010 \
    --coarse_ray_ratio 0.10 \
    --coarse_min_rays 10 \
    --randSamp_perc 1.0

  run_job sensitivity tvc_sens_lego_soft_t010_r040_e4 \
    --n_epoch 4 \
    --init_level 5 \
    --subdivide_every 999 \
    --prune_after_epoch 1 \
    --prune_loss_thres 0.010 \
    --coarse_ray_ratio 0.40 \
    --coarse_min_rays 10 \
    --randSamp_perc 1.0
}

run_scene_progressive_job() {
  local scene="$1"
  local expname="tvc_crossscene_${scene}_progressive_e18_seed0"
  local train_out="$STDOUT_DIR/${expname}_train.txt"
  local render_out="$STDOUT_DIR/${expname}_render.txt"
  local done_file="$BASE_DIR/${expname}.done"

  if [[ -f "$done_file" && "${FORCE:-0}" != "1" ]]; then
    echo "Skipping completed job: $expname"
    return
  fi

  echo "Running cross-scene progressive baseline: $expname"
  (cd "$NERF_DIR" && PYTHONUNBUFFERED=1 "$PYTHON_BIN" run_nerf.py \
    --config "configs/${scene}.txt" \
    --datadir "data/nerf_datasets/nerf_synthetic/${scene}" \
    --basedir "$BASE_DIR" \
    --no_reload \
    --profile_runtime \
    --half_res \
    --N_rand 4096 \
    --N_samples 64 \
    --N_importance 128 \
    --seed 0 \
    --expname "$expname" \
    --n_epoch 18 \
    --init_level 2 \
    --subdivide_every 3 \
    --subdivide_thres 0.001 \
    --randSamp_perc 1.0) >"$train_out" 2>&1

  echo "Rendering test set: $expname"
  (cd "$NERF_DIR" && "$PYTHON_BIN" run_nerf.py \
    --config "configs/${scene}.txt" \
    --datadir "data/nerf_datasets/nerf_synthetic/${scene}" \
    --basedir "$BASE_DIR" \
    --expname "$expname" \
    --half_res \
    --render_only \
    --render_test) >"$render_out" 2>&1

  printf "%s\t%s\t%s\n" "$(date -Iseconds)" "cross_scene_baselines" "$expname" >"$done_file"
}

run_cross_scene_baselines() {
  run_scene_progressive_job chair
  run_scene_progressive_job ficus
}

case "$MODE" in
  runtime) run_runtime ;;
  seeds) run_seeds ;;
  sensitivity) run_sensitivity ;;
  cross_scene_baselines) run_cross_scene_baselines ;;
  all) run_runtime; run_seeds; run_sensitivity; run_cross_scene_baselines ;;
esac

echo "Experiment queue finished. Logs: $BASE_DIR"
