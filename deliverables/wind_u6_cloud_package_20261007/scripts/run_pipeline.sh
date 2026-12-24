#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

MODE="${1:-all}"
RUN_ID="${RUN_ID:-wind_u6_$(date -u +%Y%m%dT%H%M%SZ)}"
RUN_ROOT="${RUN_ROOT:-$ROOT/runs/$RUN_ID}"
RAW_DATA="${RAW_DATA:-$ROOT/data/cnc_merged_raw.csv}"
PYTHON="${PYTHON:-$ROOT/.venv/bin/python}"

SCREENING_DIR="$RUN_ROOT/screening"
DAILY_DIR="$RUN_ROOT/daily_training"
MODEL_DIR="$RUN_ROOT/model"
CALIBRATION_DIR="$RUN_ROOT/calibration"
EVALUATION_DIR="$RUN_ROOT/evaluation"
LOG_DIR="$RUN_ROOT/logs"
RUN_CONFIG="$RUN_ROOT/wind_u6.yaml"

mkdir -p "$LOG_DIR"

if [[ ! -x "$PYTHON" ]]; then
  echo "Python environment not found: $PYTHON" >&2
  echo "Run ./scripts/setup_cloud.sh first, or set PYTHON=/path/to/python." >&2
  exit 2
fi

run_logged() {
  local name="$1"
  shift
  echo "[$(date -u +%FT%TZ)] $name"
  "$@" 2>&1 | tee "$LOG_DIR/$name.log"
}

render_config() {
  "$PYTHON" scripts/render_run_config.py \
    --base configs/wind_u6.yaml \
    --output "$RUN_CONFIG" \
    --data-dir "$DAILY_DIR" \
    --model-dir "$MODEL_DIR"
}

preprocess() {
  [[ -f "$RAW_DATA" ]] || { echo "Raw CSV not found: $RAW_DATA" >&2; exit 3; }
  run_logged 01_screen "$PYTHON" src/prepare_uncertainty_data.py \
    --input "$RAW_DATA" --output "$SCREENING_DIR" --gap-minutes 60
  run_logged 02_build_daily "$PYTHON" src/build_uncertainty_training_data.py \
    --input-dir "$SCREENING_DIR" --output-dir "$DAILY_DIR" \
    --gap-minutes 60 --fitted-target-weight 0.5
  render_config
}

dry_run() {
  [[ -f "$DAILY_DIR/daily_samples.csv" ]] || { echo "Prepared daily data not found: $DAILY_DIR" >&2; exit 4; }
  render_config
  run_logged 03_train_dry_run "$PYTHON" src/train_uncertainty_model.py \
    --config "$RUN_CONFIG" --dry-run
}

train_model() {
  [[ -f "$DAILY_DIR/daily_samples.csv" ]] || { echo "Prepared daily data not found: $DAILY_DIR" >&2; exit 4; }
  render_config
  run_logged 04_train "$PYTHON" src/train_uncertainty_model.py --config "$RUN_CONFIG"
}

calibrate_model() {
  [[ -f "$MODEL_DIR/best.pt" ]] || { echo "Checkpoint not found: $MODEL_DIR/best.pt" >&2; exit 5; }
  run_logged 05_calibrate_dry_run "$PYTHON" src/calibrate_uncertainty_model.py \
    --checkpoint "$MODEL_DIR/best.pt" --output-dir "$CALIBRATION_DIR" --dry-run
  run_logged 06_calibrate "$PYTHON" src/calibrate_uncertainty_model.py \
    --checkpoint "$MODEL_DIR/best.pt" --output-dir "$CALIBRATION_DIR"
}

evaluate_model() {
  [[ -f "$CALIBRATION_DIR/calibrated.pt" ]] || { echo "Calibrated checkpoint not found: $CALIBRATION_DIR/calibrated.pt" >&2; exit 6; }
  run_logged 07_evaluate_dry_run "$PYTHON" src/evaluate_uncertainty_model.py \
    --checkpoint "$CALIBRATION_DIR/calibrated.pt" --output-dir "$EVALUATION_DIR" --dry-run
  run_logged 08_evaluate "$PYTHON" src/evaluate_uncertainty_model.py \
    --checkpoint "$CALIBRATION_DIR/calibrated.pt" --output-dir "$EVALUATION_DIR"
}

case "$MODE" in
  preflight)
    run_logged 00_preflight "$PYTHON" scripts/preflight.py --raw-data "$RAW_DATA"
    ;;
  preprocess)
    preprocess
    ;;
  dry-run)
    dry_run
    ;;
  train)
    train_model
    ;;
  calibrate)
    calibrate_model
    ;;
  evaluate)
    evaluate_model
    ;;
  all)
    run_logged 00_preflight "$PYTHON" scripts/preflight.py --raw-data "$RAW_DATA"
    preprocess
    dry_run
    train_model
    calibrate_model
    evaluate_model
    ;;
  *)
    echo "Usage: $0 {preflight|preprocess|dry-run|train|calibrate|evaluate|all}" >&2
    exit 64
    ;;
esac

echo "Run complete: $RUN_ID"
echo "Outputs: $RUN_ROOT"
