#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
BASE_DIR="${BASE_DIR:-$PROJECT_ROOT/paper_materials/mandatory_experiments/logs_4090_halfres}"
STDOUT_DIR="${STDOUT_DIR:-$PROJECT_ROOT/paper_materials/mandatory_experiments/stdout_diag}"
DATA_DIR="${DATA_DIR:-data/nerf_datasets/nerf_synthetic/lego}"

mkdir -p "$BASE_DIR" "$STDOUT_DIR"
cd "$PROJECT_ROOT"

run_job() {
  local exp="$1"
  shift
  local ckpt="$BASE_DIR/$exp/004.tar"
  local tree="$BASE_DIR/$exp/treeDivide_0004.pkl"
  local log="$STDOUT_DIR/${exp}_train.txt"

  if [[ -f "$ckpt" && -f "$tree" ]]; then
    echo "[$(date '+%F %T')] Skip $exp; checkpoint and tree pickle already exist."
    return 0
  fi

  echo "[$(date '+%F %T')] Running $exp"
  (
    cd "$PROJECT_ROOT/nerf-ours"
    python run_nerf.py \
      --config configs/lego.txt \
      --datadir "$DATA_DIR" \
      --basedir "$BASE_DIR" \
      --no_reload \
      --profile_runtime \
      --half_res \
      --N_rand 4096 \
      --N_samples 64 \
      --N_importance 128 \
      --expname "$exp" \
      "$@"
  ) > "$log" 2>&1

  if [[ ! -f "$ckpt" || ! -f "$tree" ]]; then
    echo "Expected diagnostic files were not produced for $exp."
    echo "Check log: $log"
    exit 3
  fi
  echo "[$(date '+%F %T')] Finished $exp"
}

run_job "tvc_seed0_lego_progressive_e4" \
  --seed 0 \
  --n_epoch 4 \
  --init_level 5 \
  --subdivide_every 999 \
  --randSamp_perc 1.0

run_job "tvc_seed0_lego_soft_t010_r020_e4" \
  --seed 0 \
  --n_epoch 4 \
  --init_level 5 \
  --subdivide_every 999 \
  --prune_after_epoch 1 \
  --prune_loss_thres 0.010 \
  --coarse_ray_ratio 0.20 \
  --coarse_min_rays 10 \
  --randSamp_perc 1.0

run_job "tvc_sens_lego_soft_t010_r040_e4" \
  --seed 0 \
  --n_epoch 4 \
  --init_level 5 \
  --subdivide_every 999 \
  --prune_after_epoch 1 \
  --prune_loss_thres 0.010 \
  --coarse_ray_ratio 0.40 \
  --coarse_min_rays 10 \
  --randSamp_perc 1.0

echo "[$(date '+%F %T')] Exporting diagnostic assets"
DIAGNOSTIC_SET=short FORCE_RENDER="${FORCE_RENDER:-1}" bash "$PROJECT_ROOT/paper_materials/scripts/export_tvc_diagnostic_assets.sh"
echo "[$(date '+%F %T')] Done. Archive should be in: $PROJECT_ROOT/tvc_diagnostic_assets_halfres_short_20260618.7z"
