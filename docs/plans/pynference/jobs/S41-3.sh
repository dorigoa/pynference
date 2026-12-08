#!/usr/bin/env bash
# job: S41-3
# timeout: 45
# scopo: diagnostica del rosso di S41-1/S41-2. In entrambi i job tutti i test che
#   avviano un worker a 2 rank (torchrun + xccl) muoiono, i single-process passano,
#   e le due regressioni escono 1; i log persero i dettagli (tail + repr tronco da
#   pytest). Le tre prove, dalla più semplice:
#   1. stato dell'ambiente: uptime, xpu-smi (memoria e processi), ultime righe di
#      journalctl -k;
#   2. canaro xccl nudo a 2 rank, SENZA modelli: TP() + all_reduce/all_gather/
#      broadcast/broadcast_obj per 3 round, con device e memoria libera per rank.
#      Se muore qui, xccl è rotto a prescindere dal codice pynference;
#   3. tests/gpu/test_qwen35_spec.py con QWEN_SPEC_LOG: l'output GREZZO del worker
#      va in $PYI_JOB_OUT (torna in jobs/S41-3.out/ sul Mac), il pytest completo
#      pure; in coda le ultime 30 righe del log del worker sono anche nel log del job.
set -uo pipefail
echo "== start $(date +%T)"
uptime
xpu-smi 2>/dev/null | sed -n '1,14p'
echo "== journalctl -k (ultime 10)"
journalctl -k --no-pager -n 10 2>/dev/null

echo "== canary xccl 2 rank (senza modelli)"
cat > /tmp/pynference-s41-canary.py <<'PYEOF'
"""Bare two-rank xccl canary, no model (job S41-3)."""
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

echo "== test_qwen35_spec con QWEN_SPEC_LOG (log grezzo del worker)"
mkdir -p "$PYI_JOB_OUT"
QWEN_SPEC_LOG="$PYI_JOB_OUT/spec_worker.log" \
    timeout -k 60 1500 python -m pytest -q tests/gpu/test_qwen35_spec.py \
    > "$PYI_JOB_OUT/pytest_spec.log" 2>&1
echo "== pytest spec exit $?"
tail -n 25 "$PYI_JOB_OUT/pytest_spec.log"
echo "== spec_worker.log: prime 30 righe"
head -n 30 "$PYI_JOB_OUT/spec_worker.log" 2>/dev/null
echo "== spec_worker.log: ultime 30 righe"
tail -n 30 "$PYI_JOB_OUT/spec_worker.log" 2>/dev/null

echo "== xpu-smi finale"
xpu-smi 2>/dev/null | sed -n '1,14p'
echo "== end $(date +%T)"