#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RK2_PYTHON="${PYTHON:-${RK2_PYTHON:-python3}}"
exec "$RK2_PYTHON" -u "$SCRIPT_DIR/run_pod.py" "$@"
