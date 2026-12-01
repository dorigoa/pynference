#!/usr/bin/env bash
# job: S29-4
# timeout: 60
# scopo: chiudere S29 (2.9.2: l'ultimo job della sezione deve essere verde su
#        `tests/gpu` e sul canaro gemma4) e capire perche' il canaro e' rosso da
#        tre esecuzioni. Fasi, nell'ordine:
#        1) canaro gemma4 freschi (try2 solo se try1 e' rosso);
#        2) quale tile elegge l'autotune di _q8_gemv, 3 processi separati (la
#           scelta e' a tempo: se cambia fra processi, cambiano i logit);
#        3) ppl di Gemma con il gemv fissato a 3 tile diversi: se uno becca il
#           golden (10064,7540) l'autotune e' la causa, se tutti e 3 stanno su
#           10098,77 e' la macchina;
#        4) regress.sh qwen35-27b: stesso tipo di canaro su un altro modello e
#           altri golden -> se si muove pure lui non e' S29;
#        5) pytest tests/gpu (verifica del fix 2a449eb, 5 fallimenti di S29-3);
#        6) canaro di nuovo DOPO pytest, per testare l'ipotesi "la GPU scaldata
#           da pytest sposta i logiti" dentro lo stesso job.
#        Nessun torchrun senza `timeout` proprio; nessuna misura di c(T) o
#        generazione (i dati ci sono, la finestra serve verde).
set -uo pipefail
OUT="$PYI_JOB_OUT"
echo "== start $(date +%T)"

# 1. canaro per primo, come in S28 (che ha sempre passato)
scripts/regress.sh gemma4 > "$OUT/canary1.log" 2>&1; RC=$?
echo "== canary gemma4 try1 exit $RC ($(date +%T))"
grep -vE "CCL_WARN|^W1" "$OUT/canary1.log" | tail -n 14
if [ $RC -ne 0 ]; then
  scripts/regress.sh gemma4 > "$OUT/canary2.log" 2>&1; RC2=$?
  echo "== canary gemma4 try2 exit $RC2 ($(date +%T))"
  grep -vE "CCL_WARN|^W1" "$OUT/canary2.log" | tail -n 14
fi

# 2. quale tile sceglie l'autotune, in processi separati: `key=["N","K"]`, quindi
#    ogni processo rielegge a tempo e la cache non passa da un processo all'altro.
cat > "$OUT/gemv_tile.py" <<'PYEOF'
"""Print the tile the `_q8_gemv` autotuner picks on a Gemma shape (S29-4 diagnostic)."""
import os
import sys
import time

sys.path.insert(0, os.getcwd())
import torch                                    # noqa: E402
from pynference.quant import q8_0               # noqa: E402

dev = torch.device("xpu", 0)
torch.manual_seed(0)
n, k = 8192, 5376
w = torch.randn(n, k, device=dev) * 0.02
d = (w.view(n, k // 32, 32).abs().amax(-1) / 127).clamp(min=1e-8).half()
qs = torch.round(w.view(n, k // 32, 32) / d.float()[..., None]).clamp(-127, 127).to(torch.int8)
lin = q8_0.QLinear(qs.view(n, k), d)
x = torch.randn(1, k, device=dev)
t = time.perf_counter()
while time.perf_counter() - t < 5.0:            # let the autotune finish and settle
    lin(x)
torch.xpu.synchronize()
print(f"[gemv] pid {os.getpid()} chosen {q8_0._q8_gemv.best_config}", flush=True)
PYEOF
GEMMA=/nvme/gguf/gemma-4/gemma-4-31B-it-Q8_0.gguf
for i in 1 2 3; do
  timeout -k 30 300 python "$OUT/gemv_tile.py" > "$OUT/gemv-tile$i.log" 2>&1
  echo "== gemv tile try$i exit $? ($(date +%T))"
  grep -E '^\[gemv\]|Error|Traceback' "$OUT/gemv-tile$i.log" | tail -n 3
done

# 3. ppl con il gemv fissato: `Autotuner.configs` ridotto a uno, fatto dal
#    runner prima di caricare il modello (nessun file del repo toccato).
cat > "$OUT/pin_gemv.py" <<'PYEOF'
"""Pin `_q8_gemv`'s autotune to one config, then run a bench/ script (S29-4 diagnostic).

Usage: torchrun --nproc_per_node=2 pin_gemv.py <config_index> bench/ppl.py <args...>
Setting `configs` to a single entry leaves the autotuner nothing to choose, so
the fp32 accumulation order becomes deterministic across runs and ranks.
"""
import os
import runpy
import sys

sys.path.insert(0, os.getcwd())
from pynference.quant import q8_0               # noqa: E402

idx, script = int(sys.argv[1]), sys.argv[2]
all_cfgs = list(q8_0._q8_gemv.configs)
q8_0._q8_gemv.configs = [all_cfgs[idx]]
sys.argv = [script] + sys.argv[3:]
print(f"[pin] gemv config {idx} = {all_cfgs[idx]}, argv {sys.argv}", flush=True)
runpy.run_path(script, run_name="__main__")
PYEOF
for i in 0 4 7; do
  timeout -k 30 900 torchrun --nproc_per_node=2 "$OUT/pin_gemv.py" "$i" bench/ppl.py \
      -m "$GEMMA" -c 512 --chunks 8 > "$OUT/ppl-pin$i.log" 2>&1
  echo "== ppl pinned gemv cfg $i exit $? ($(date +%T))"
  grep -E '^\[pin\]|Final estimate|PPL = |Error|Traceback' "$OUT/ppl-pin$i.log" | tail -n 4
done

# 4. un altro modello, altri golden: se si muove anche lui la macchina e' mossa
timeout -k 30 1800 scripts/regress.sh qwen35-27b > "$OUT/canary-qwen35-27b.log" 2>&1
echo "== canary qwen35-27b exit $? ($(date +%T))"
grep -vE "CCL_WARN|^W1" "$OUT/canary-qwen35-27b.log" | tail -n 14

# 5. tests/gpu: deve essere verde (i 5 fallimenti di S29-3 erano una mia
#    asserzione sbagliata, corretta in 2a449eb)
python -m pytest -q -rf --tb=line tests/gpu > "$OUT/pytest-gpu.log" 2>&1; RC=$?
echo "== tests/gpu exit $RC ($(date +%T))"
grep -E "^(FAILED|ERROR)" "$OUT/pytest-gpu.log" | head -n 40
tail -n 4 "$OUT/pytest-gpu.log"

# 6. canaro a GPU "calda": in S29-2 era rosso DOPO pytest, in S29-3 rosso anche
#    prima; se qui passa e prima no, il colpevole e' lo stato della macchina.
scripts/regress.sh gemma4 > "$OUT/canary3-after-pytest.log" 2>&1
echo "== canary gemma4 after pytest exit $? ($(date +%T))"
grep -vE "CCL_WARN|^W1" "$OUT/canary3-after-pytest.log" | tail -n 14

uptime
ls -l "$OUT"
echo "== end $(date +%T)"
