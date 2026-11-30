#!/usr/bin/env bash
# job: S29-2
# timeout: 110
# scopo: S29 passi 4+5 - pytest tests/gpu e canaro gemma4 (q8_0.py toccato); sweep
#        gemm M=1,2,4,8 (6 tile x 2 percorsi scala) vs gemv e vs dequant+matmul;
#        c(T) dei 4 modelli ctx 512 (decode fused/graph, forward(T) T=2,4,8);
#        generazione 256 token greedy x 6 prompt x 4 modelli ctx 2048 (spec_gen_*.json)
set -uo pipefail
echo "== start $(date +%T)"
python -m pytest -q tests/gpu 2>&1 | tail -n 25
echo "== tests/gpu exit ${PIPESTATUS[0]} ($(date +%T))"
scripts/regress.sh gemma4 2>&1 | grep -v -E "CCL_WARN|^W1" | tail -n 12
echo "== regress exit ${PIPESTATUS[0]} ($(date +%T))"
python bench/spec_cost.py --gemm > "$PYI_JOB_OUT/gemm.log" 2>&1
echo "== gemm sweep exit $? ($(date +%T))"
grep -E "^(gemv|call|BEST|== )" "$PYI_JOB_OUT/gemm.log" | tail -n 40
MODELS="/nvme/gguf/gemma-4/gemma-4-31B-it-Q8_0.gguf
/nvme/gguf/qwen3.8/Qwen3.8-27B-Q8_0.gguf
/nvme/Strata-data/models/unsloth-UD-IQ4_XS-v31/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf
/nvme/gguf/gpt-oss-120b/gpt-oss-120b-MXFP4.gguf"
for m in $MODELS; do
  tag=$(basename "$m" .gguf)
  torchrun --nproc_per_node=2 bench/spec_cost.py -m "$m" --ctx 512 --t 2 4 8 \
      > "$PYI_JOB_OUT/cost-$tag.log" 2>&1
  echo "== cost $tag exit $? ($(date +%T))"
  grep -E "^\[|Error|Traceback" "$PYI_JOB_OUT/cost-$tag.log" | tail -n 15
done
for m in $MODELS; do
  tag=$(basename "$m" .gguf)
  torchrun --nproc_per_node=2 bench/spec_cost.py -m "$m" --ctx 2048 --generate \
      > "$PYI_JOB_OUT/gen-$tag.log" 2>&1
  echo "== gen $tag exit $? ($(date +%T))"
  grep -E "^\[|Error|Traceback" "$PYI_JOB_OUT/gen-$tag.log" | tail -n 15
done
echo "== end $(date +%T)"
