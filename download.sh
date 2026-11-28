#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RAW_DIR="${1:-$SCRIPT_DIR/raw}"

if command -v python3 >/dev/null 2>&1; then
  PY_BIN="python3"
elif command -v python >/dev/null 2>&1; then
  PY_BIN="python"
else
  echo "Error: python3/python not found in PATH" >&2
  exit 1
fi

shift || true
exec "$PY_BIN" "$SCRIPT_DIR/scripts/download_data.py" --raw-dir "$RAW_DIR" "$@"

