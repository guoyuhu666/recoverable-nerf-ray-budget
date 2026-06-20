#!/usr/bin/env bash
set -euo pipefail

# Run the NeRF++-style Ship transfer probe used in the TVC resubmission.
# Execute from the repository root after placing the Blender synthetic Ship
# scene under data/nerf_synthetic/ship.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NERFPP_DIR="$ROOT_DIR/code/nerfpp-ours"
SRC_SCENE="${1:-$ROOT_DIR/data/nerf_synthetic/ship}"
OUT_ROOT="$NERFPP_DIR/data/nerfpp_blender"
LOG_ROOT="$ROOT_DIR/outputs/nerfpp_ship"

if [[ ! -d "$SRC_SCENE" ]]; then
  echo "Missing Blender synthetic Ship scene: $SRC_SCENE" >&2
  echo "Usage: bash scripts/run_nerfpp_ship_transfer.sh /path/to/nerf_synthetic/ship" >&2
  exit 1
fi

mkdir -p "$OUT_ROOT" "$LOG_ROOT"

python "$NERFPP_DIR/scripts/convert_blender_synthetic_to_nerfpp.py" \
  --input_scene "$SRC_SCENE" \
  --output_root "$OUT_ROOT" \
  --scene_name ship \
  --force

pushd "$NERFPP_DIR" >/dev/null

python ddp_train_nerf.py \
  --config "$ROOT_DIR/configs/nerfpp-blender-ship/ship_baseline_e18.txt" \
  --basedir "$LOG_ROOT" \
  --no_reload

python ddp_train_nerf.py \
  --config "$ROOT_DIR/configs/nerfpp-blender-ship/ship_splitonly_meanstd_e18.txt" \
  --basedir "$LOG_ROOT" \
  --no_reload

popd >/dev/null

echo "NeRF++ Ship transfer logs written to $LOG_ROOT"
