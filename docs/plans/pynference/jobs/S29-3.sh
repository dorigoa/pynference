#!/usr/bin/env bash
# job: S29-3
# timeout: 100
# scopo: S29 passi 4+5, rerun di S29-2 (che e morto su un DEVICE_LOST appeso):
#        canaro gemma4 per primo (in S29-2 girava dopo pytest) con secondo tentativo
#        se rosso; pytest tests/gpu con log completo su file (24 fallimenti THREE_D
#        risolti + 5 da identificare); sweep gemm M=1,2,4,8 (6 tile x 2 percorsi
#        scala) vs gemv e vs dequant+matmul; c(T) dei 4 modelli ctx 512
#        (decode fused/graph, forward(T) T=2,4,8); generazione 256 token greedy x
#        6 prompt x 4 modelli ctx 2048 (spec_gen_*.json, per bench/spec_sim.py).
#        Ogni torchrun ha un `timeout` proprio: un rank appeso non si mangia il job.
set -uo pipefail
OUT="$PYI_JOB_OUT"
echo "== start $(date +%T)"

# 1. canaro prima di tutto: in S28 era sempre la prima cosa e ha sempre passato
scripts/regress.sh gemma4 > "$OUT/canary1.log" 2>&1; RC=$?
echo "== canary gemma4 try1 exit $RC ($(date +%T))"
grep -vE "CCL_WARN|^W1" "$OUT/canary1.log" | tail -n 14
if [ $RC -ne 0 ]; then
  scripts/regress.sh gemma4 > "$OUT/canary2.log" 2>&1; RC2=$?
  echo "== canary gemma4 try2 exit $RC2 ($(date +%T))"
  grep -vE "CCL_WARN|^W1" "$OUT/canary2.log" | tail -n 14
fi

# 2. tests/gpu: log intero su file (S29-2 ne mostrava solo il tail), poi i nomi
python -m pytest -q -rf --tb=line tests/gpu > "$OUT/pytest-gpu.log" 2>&1; RC=$?
echo "== tests/gpu exit $RC ($(date +%T))"
grep -E "^(FAILED|ERROR)" "$OUT/pytest-gpu.log" | head -n 40
tail -n 4 "$OUT/pytest-gpu.log"

# 3. banda gemm (in S29-2 la sweep era morta su un NameError dopo 4 s)
python bench/spec_cost.py --gemm > "$OUT/gemm.log" 2>&1
echo "== gemm sweep exit $? ($(date +%T))"
grep -E "^(gemv|call|BEST|== )" "$OUT/gemm.log" | tail -n 40

MODELS="/nvme/gguf/gemma-4/gemma-4-31B-it-Q8_0.gguf
/nvme/gguf/qwen3.8/Qwen3.8-27B-Q8_0.gguf
/nvme/Strata-data/models/unsloth-UD-IQ4_XS-v31/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf
/nvme/gguf/gpt-oss-120b/gpt-oss-120b-MXFP4.gguf"

# 4. c(T): decode fused / decode graph / forward(T, all_logits) T=2,4,8, ctx 512
for m in $MODELS; do
  tag=$(basename "$m" .gguf)
  timeout -k 30 360 torchrun --nproc_per_node=2 bench/spec_cost.py -m "$m" \
      --ctx 512 --t 2 4 8 > "$OUT/cost-$tag.log" 2>&1
  echo "== cost $tag exit $? ($(date +%T))"
  grep -E "^\[|Error|Traceback" "$OUT/cost-$tag.log" | tail -n 15
done

# 5. generazioni greedy per la simulazione n-gram (bench/spec_sim.py, sul Mac)
for m in $MODELS; do
  tag=$(basename "$m" .gguf)
  timeout -k 30 780 torchrun --nproc_per_node=2 bench/spec_cost.py -m "$m" \
      --ctx 2048 --generate > "$OUT/gen-$tag.log" 2>&1
  echo "== gen $tag exit $? ($(date +%T))"
  grep -E "^\[|Error|Traceback" "$OUT/gen-$tag.log" | tail -n 15
done
ls -l "$OUT"
echo "== end $(date +%T)"
