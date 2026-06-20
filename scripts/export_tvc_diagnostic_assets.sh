#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
BASE_DIR="${BASE_DIR:-$PROJECT_ROOT/paper_materials/mandatory_experiments/logs_4090_halfres}"
OUT_DIR="${OUT_DIR:-$PROJECT_ROOT/paper_materials/mandatory_experiments/diagnostic_assets_halfres}"
DATA_DIR="${DATA_DIR:-data/nerf_datasets/nerf_synthetic/lego}"
EPOCH="${EPOCH:-}"
TEST_VIEW="${TEST_VIEW:-8}"
TRAIN_VIEW="${TRAIN_VIEW:-0}"
DIAGNOSTIC_SET="${DIAGNOSTIC_SET:-auto}"

cd "$PROJECT_ROOT"

runtime_methods="progressive|Progressive quadtree|tvc_runtime_lego_progressive_e18_seed0;static|Soft pruning|tvc_runtime_lego_static_d7_prune001_e18_seed0;splitonly|Split-only recovery|tvc_runtime_lego_splitonly_meanstd_e18_seed0"
short_methods="progressive|Progressive D5|tvc_seed0_lego_progressive_e4;soft_r020|Soft pruning tau=0.010 rho=0.20|tvc_seed0_lego_soft_t010_r020_e4;soft_r040|Soft pruning tau=0.010 rho=0.40|tvc_sens_lego_soft_t010_r040_e4"

has_required_files() {
  local methods_arg="$1"
  local epoch="$2"
  local item exp ckpt tree
  IFS=';' read -ra items <<< "$methods_arg"
  for item in "${items[@]}"; do
    IFS='|' read -r _key _label exp <<< "$item"
    ckpt="$BASE_DIR/$exp/$(printf "%03d" "$epoch").tar"
    tree="$BASE_DIR/$exp/treeDivide_$(printf "%04d" "$epoch").pkl"
    [[ -f "$ckpt" && -f "$tree" ]] || return 1
  done
  return 0
}

if [[ "$DIAGNOSTIC_SET" == "auto" ]]; then
  if has_required_files "$runtime_methods" 18; then
    DIAGNOSTIC_SET="runtime"
  elif has_required_files "$short_methods" 4; then
    DIAGNOSTIC_SET="short"
  else
    DIAGNOSTIC_SET="runtime"
  fi
fi

if [[ "$DIAGNOSTIC_SET" == "short" ]]; then
  METHODS_ARG="$short_methods"
  EPOCH="${EPOCH:-4}"
  TEMPORAL_EXP="${TEMPORAL_EXP:-tvc_seed0_lego_soft_t010_r020_e4}"
  TEMPORAL_EPOCHS="${TEMPORAL_EPOCHS:-1,2,3,4}"
else
  METHODS_ARG="$runtime_methods"
  EPOCH="${EPOCH:-18}"
  TEMPORAL_EXP="${TEMPORAL_EXP:-tvc_runtime_lego_splitonly_meanstd_e18_seed0}"
  TEMPORAL_EPOCHS="${TEMPORAL_EPOCHS:-3,6,9,12,15,18}"
fi

ARCHIVE_NAME="${ARCHIVE_NAME:-tvc_diagnostic_assets_halfres_${DIAGNOSTIC_SET}_20260618.7z}"

echo "Using diagnostic set: $DIAGNOSTIC_SET"
echo "Checking diagnostic prerequisites under $BASE_DIR"
missing=0
IFS=';' read -ra METHOD_ITEMS <<< "$METHODS_ARG"
for item in "${METHOD_ITEMS[@]}"; do
  IFS='|' read -r key _label exp <<< "$item"
  ckpt="$BASE_DIR/$exp/$(printf "%03d" "$EPOCH").tar"
  tree="$BASE_DIR/$exp/treeDivide_$(printf "%04d" "$EPOCH").pkl"
  if [[ ! -f "$ckpt" ]]; then
    echo "MISSING checkpoint: $ckpt"
    missing=1
  fi
  if [[ ! -f "$tree" ]]; then
    echo "MISSING tree pickle: $tree"
    missing=1
  fi
done

if [[ "$missing" -ne 0 ]]; then
  cat <<'MSG'

Some required checkpoint/tree files are missing. This usually happens if *.tar
or treeDivide_*.pkl files were deleted after summary extraction.

To create true error maps and temporal quadtree overlays, keep the final
checkpoint and tree pickle for the three runtime experiments, then rerun this
script. If they were deleted, rerun the runtime experiment set or only the
missing experiment(s), and do not delete *.tar/treeDivide_*.pkl before exporting
diagnostic assets.
MSG
  exit 2
fi

for item in "${METHOD_ITEMS[@]}"; do
  IFS='|' read -r key _label exp <<< "$item"
  render_png="$BASE_DIR/$exp/renderonly_test_$(printf "%03d" "$EPOCH")/$(printf "%03d" "$TEST_VIEW").png"
  if [[ "${FORCE_RENDER:-0}" == "1" || ! -f "$render_png" ]]; then
    echo "Rendering diagnostic test views for $exp"
    (
      cd nerf-ours
      python run_nerf.py \
        --config configs/lego.txt \
        --datadir "$PROJECT_ROOT/$DATA_DIR" \
        --basedir "$BASE_DIR" \
        --expname "$exp" \
        --half_res \
        --render_only \
        --render_test
    )
  else
    echo "Render already exists for $exp: $render_png"
  fi
done

echo "Building diagnostic assets"
python paper_materials/scripts/make_tvc_diagnostic_assets.py \
  --project-root "$PROJECT_ROOT" \
  --base-dir "$BASE_DIR" \
  --out-dir "$OUT_DIR" \
  --datadir "$DATA_DIR" \
  --epoch "$EPOCH" \
  --test-view "$TEST_VIEW" \
  --train-view "$TRAIN_VIEW" \
  --methods "$METHODS_ARG" \
  --temporal-expname "$TEMPORAL_EXP" \
  --temporal-epochs "$TEMPORAL_EPOCHS"

7z a -t7z -y "$ARCHIVE_NAME" \
  paper_materials/mandatory_experiments/diagnostic_assets_halfres \
  paper_materials/figures/tvc_diagnostic_error_temporal_halfres_20260618.png

echo "Created $PROJECT_ROOT/$ARCHIVE_NAME"
