#!/usr/bin/env bash
# Create/refresh .venv with PyTorch (MPS backend) on an Apple Silicon Mac. Run
# from the repo root on the Mac. The PC has its own .venv (scripts/setup_env.sh);
# scripts/remote.sh never copies .venv/, so the two do not meet.
#
#   scripts/setup_env_mac.sh
#
# Env: PYI_PYTHON (default ~/miniforge3/bin/python3.13), the interpreter the
# venv is built from. Downloads torch and the packages of requirements.txt.
set -euo pipefail

if [ "$(uname -s)" != Darwin ] || [ "$(uname -m)" != arm64 ]; then
    echo "scripts/setup_env_mac.sh: Apple Silicon macOS only" >&2
    exit 1
fi

PY="${PYI_PYTHON:-$HOME/miniforge3/bin/python3.13}"

[ -d .venv ] || "$PY" -m venv .venv
. .venv/bin/activate

python -m pip install -q -U pip
python -m pip install -q torch            # the macOS arm64 wheel includes MPS
python -m pip install -q -r requirements.txt
python -m pip install -q "gguf==0.19.0"   # same reader as the PC (quant/ref.py)

python - <<'PY'
import torch
print("torch", torch.__version__,
      "| mps built:", torch.backends.mps.is_built(),
      "| mps available:", torch.backends.mps.is_available())
if torch.backends.mps.is_available():
    print("recommended max memory: %.1f GiB" % (torch.mps.recommended_max_memory() / 2**30))
PY
