#!/usr/bin/env bash
# Run a command on this Mac, in the repo root, inside the Mac .venv (PyTorch
# with MPS, see scripts/setup_env_mac.sh). The Mac twin of scripts/cpu.sh: no
# sync, no ssh, the GPU is this Mac's own.
#
#   scripts/mac.sh 'python -m pytest -q tests/mps'
#
# PYTORCH_ENABLE_MPS_FALLBACK=0: an operation with no MPS implementation is an
# error, never a silent round trip through the CPU (plan 3, rule 3.4).
set -euo pipefail
[ $# -ge 1 ] || { echo "usage: scripts/mac.sh 'COMMAND'" >&2; exit 2; }
[ "$(uname -s)" = Darwin ] || { echo "scripts/mac.sh: macOS only" >&2; exit 2; }
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
[ -f .venv/bin/activate ] || { echo "scripts/mac.sh: no .venv (run scripts/setup_env_mac.sh)" >&2; exit 2; }
. .venv/bin/activate
export PYTORCH_ENABLE_MPS_FALLBACK=0
exec /bin/bash -c "$*"
