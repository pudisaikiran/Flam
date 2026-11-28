#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 2 ]; then
  echo "Usage: ./run.sh <raw_dir> <out_dir> [extra_args...]" >&2
  exit 1
fi

RAW_DIR="$1"
OUT_DIR="$2"
shift 2

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if command -v python3 >/dev/null 2>&1; then
  PY_BIN="python3"
elif command -v python >/dev/null 2>&1; then
  PY_BIN="python"
else
  echo "Error: python3/python not found in PATH" >&2
  exit 1
fi

exec "$PY_BIN" "$SCRIPT_DIR/run_pipeline.py" "$RAW_DIR" "$OUT_DIR" "$@"

