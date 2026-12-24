#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

BOOTSTRAP_PYTHON="${BOOTSTRAP_PYTHON:-python3}"
VENV_DIR="${VENV_DIR:-$ROOT/.venv}"

"$BOOTSTRAP_PYTHON" -m venv "$VENV_DIR"
source "$VENV_DIR/bin/activate"
python -m pip install --upgrade pip wheel setuptools

if [[ -n "${TORCH_INDEX_URL:-}" ]]; then
  python -m pip install "torch>=2.2" --index-url "$TORCH_INDEX_URL"
fi
python -m pip install -r requirements.txt
python scripts/preflight.py

cat <<EOF
Environment ready.
Activate it with:
  source "$VENV_DIR/bin/activate"
EOF
