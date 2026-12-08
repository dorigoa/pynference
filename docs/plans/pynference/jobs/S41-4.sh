#!/usr/bin/env bash
# job: S41-4
# timeout: 60
# scopo: verifica del passo 6 dopo la correzione dell'ambiente (CCL_KVS_IFACE=lo
#   in gpu-window.sh, commit f77e549): canaro xccl nudo a 2 rank come termometro,
#   poi tests/gpu e le due regressioni. Il canaro non blocca il resto: se xccl è
#   ancora rotto, i test sotto danno la stessa firma di S41-1/2/3.
set -uo pipefail
echo "== start $(date +%T)"

echo "== canary xccl 2 rank (senza modelli)"
cat > /tmp/pynference-s41-canary.py <<'PYEOF'
"""Bare two-rank xccl canary, no model (job S41-4)."""
import os
import sys

sys.path.insert(0, os.getcwd())
import torch  # noqa: E402
from pynference import backend  # noqa: E402
from pynference.parallel import TP  # noqa: E402

tp = TP()
free, total = torch.xpu.mem_get_info(tp.device)
print(f"[canary] rank={tp.rank} world={tp.world} LOCAL_RANK={os.environ.get('LOCAL_RANK')} "
      f"device={tp.device} type={backend.device_type()} "
      f"free={free / 2**30:.2f}/{total / 2**30:.2f} GB", flush=True)
t = torch.full((1 << 20,), 1.0, device=tp.device)   # la size dei buffer del modello
for i in range(3):
    tp.all_reduce(t)
    tp.all_gather(t)
    tp.broadcast(t)
    tp.broadcast_obj({"round": i})
    torch.xpu.synchronize(tp.device)
    print(f"[canary] rank {tp.rank} round {i} ok first={t[0].item():.0f}", flush=True)
tp.close()
print(f"[canary] rank {tp.rank} ALL OK", flush=True)
PYEOF
PYTHONPATH="$PWD" timeout -k 30 300 torchrun --standalone --nproc_per_node=2 \
    /tmp/pynference-s41-canary.py 2>&1 | grep -v -E "CCL_WARN|^W1" | tail -n 30
echo "== canary exit ${PIPESTATUS[0]}"

echo "== tests/gpu"
GEMMA_VERIFY_LEVEL=short python -m pytest -q tests/gpu 2>&1 | tail -n 80
echo "== tests/gpu exit ${PIPESTATUS[0]}"

echo "== regress gemma4"
scripts/regress.sh gemma4 2>&1 | grep -v -E "CCL_WARN|^W1" | tail -n 25
echo "== regress gemma4 exit ${PIPESTATUS[0]}"

echo "== regress qwen35-27b"
scripts/regress.sh qwen35-27b 2>&1 | grep -v -E "CCL_WARN|^W1" | tail -n 25
echo "== regress qwen35-27b exit ${PIPESTATUS[0]}"

echo "== end $(date +%T)"