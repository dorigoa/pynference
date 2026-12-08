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
# gguf-py from llama.cpp at the PC's commit: the PyPI 0.19.0 lacks Q2_0 (id 42),
# which quant/ref.py and the CPU tests compare against. --force-reinstall replaces
# a PyPI gguf of the same version; --no-deps leaves torch and numpy alone, so its
# own dependencies come first.
python -m pip install -q pyyaml requests tqdm
python -m pip install -q --force-reinstall --no-deps \
  "gguf @ git+https://github.com/ggml-org/llama.cpp@2d8a32502909ca065c41c4cf5f2fb1c427c047fc#subdirectory=gguf-py"

python - <<'PY'
import torch
print("torch", torch.__version__,
      "| mps built:", torch.backends.mps.is_built(),
      "| mps available:", torch.backends.mps.is_available())
if torch.backends.mps.is_available():
    print("recommended max memory: %.1f GiB" % (torch.mps.recommended_max_memory() / 2**30))
PY
