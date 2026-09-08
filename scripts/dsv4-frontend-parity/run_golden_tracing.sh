#!/bin/bash
# Reproduce the DSV4 tracing-side on-device golden run (2026-09: PASS).
#
# Stage 1 — host compile-only smoke (no NPU; ptoas runs on the host).
# Stage 2 — device golden run via task-submit (EP=2 → borrows 2 cards).
#
# Usage:
#   ./run_golden_tracing.sh                     # both stages
#   ./run_golden_tracing.sh --compile-only      # stage 1 only (passthrough)
#   ./run_golden_tracing.sh -- --layer-id 1     # extra args to golden_tracing.py
#
# Environment:
#   PYPTO_VENV   pypto worktree venv (default: ~/workspace/subprojects/pypto-2/.venv)
#   MAX_TIME     task-submit per-task cap in seconds (default 1200)
# Everything else (ptoas shim, simpler runtime, pto-isa seed, device ids) is
# bootstrapped by golden_tracing.py itself — no other setup steps.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYPTO_VENV="${PYPTO_VENV:-$HOME/workspace/subprojects/pypto-2/.venv/bin/python}"
MAX_TIME="${MAX_TIME:-1200}"
BUILD_DIR="${PYPTO_PROG_BUILD_DIR:-/tmp/dsv4-golden-build}"
GOLDEN_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --) shift; GOLDEN_ARGS+=("$@"); break ;;
        *) GOLDEN_ARGS+=("$1"); shift ;;
    esac
done

echo "=== [1/2] host compile-only smoke ==="
"$PYPTO_VENV" "$SCRIPT_DIR/golden_tracing.py" --compile-only "${GOLDEN_ARGS[@]+"${GOLDEN_ARGS[@]}"}"

if [[ " ${GOLDEN_ARGS[*]-} " == *" --compile-only "* ]]; then
    echo "=== --compile-only requested: skipping device stage ==="
    exit 0
fi

echo "=== [2/2] device golden run (task-submit, 2 cards) ==="
# task-submit takes a single-line command; PYPTO_PROG_BUILD_DIR keeps build
# artifacts out of the repo. Devices are picked by --device auto and reach the
# script via \$TASK_DEVICE.
task-submit --device auto --device-num 2 --timeout $((MAX_TIME + 300)) --max-time "$MAX_TIME" --run \
    "PYPTO_PROG_BUILD_DIR=$BUILD_DIR $PYPTO_VENV $SCRIPT_DIR/golden_tracing.py ${GOLDEN_ARGS[*]-}"
