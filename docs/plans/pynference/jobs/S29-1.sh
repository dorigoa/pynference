#!/usr/bin/env bash
# job: S29-1
# timeout: 90
# scopo: S29 passo 4 - test gemm; banda gemm vs gemv; c(T): decode e forward(T) sui 4 modelli (ctx 512)
set -uo pipefail
echo "== start $(date +%T)"
python -m pytest -q tests/gpu/test_q8_gemm.py 2>&1 | tail -n 4
echo "== q8_gemm tests exit ${PIPESTATUS[0]} ($(date +%T))"
python bench/spec_cost.py --gemm > "$PYI_JOB_OUT/gemm.log" 2>&1
echo "== gemm bench exit $? ($(date +%T))"
tail -n 40 "$PYI_JOB_OUT/gemm.log"
for m in /nvme/gguf/gemma-4/gemma-4-31B-it-Q8_0.gguf \
         /nvme/gguf/qwen3.8/Qwen3.8-27B-Q8_0.gguf \
         /nvme/Strata-data/models/unsloth-UD-IQ4_XS-v31/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf \
         /nvme/gguf/gpt-oss-120b/gpt-oss-120b-MXFP4.gguf; do
  tag=$(basename "$m" .gguf)
  torchrun --nproc_per_node=2 bench/spec_cost.py -m "$m" --ctx 512 --t 2 4 8 \
      > "$PYI_JOB_OUT/cost-$tag.log" 2>&1
  echo "== cost $tag exit $? ($(date +%T))"
  grep -E "^\[|Error|Traceback" "$PYI_JOB_OUT/cost-$tag.log" | tail -n 15
done
echo "== end $(date +%T)"
