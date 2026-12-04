#!/usr/bin/env bash
# job: S37-1
# timeout: 95
# purpose: plan S37 step 2, the measurement that decides the MoE question: on the
#   6 golden prompts, how many distinct experts a verify of T = 1, 2, 4, 8
#   consecutive tokens needs against T single decodes, how many of them are
#   already resident, and how many MB the expert store would copy (bench/
#   spec_cost.py --experts, a SlotMap replay of the real routing).
#   Input: the S29-6 generations (spec_gen_*.json, 256 greedy tokens x 6
#   prompts). Those files are job outputs, not repo files, so when the previous
#   window's directory is gone the job regenerates them first: the generation is
#   greedy and the prompts are the golden ones, so the two branches are equal.
#   Traps: GPT-OSS blocks with long prompts (E7) -> ctx 2048 with prompts <= 527
#   tokens, and every command gets its own `timeout` (lesson S29-2).
set -uo pipefail
OUT="$PYI_JOB_OUT"
PREV=docs/plans/pynference/jobs/S29-6.out
echo "== start $(date +%T)"
uptime

MODELS="/nvme/Strata-data/models/unsloth-UD-IQ4_XS-v31/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf
/nvme/gguf/gpt-oss-120b/gpt-oss-120b-MXFP4.gguf"

for m in $MODELS; do
  tag=$(basename "$m" .gguf)

  # 1. the recorded generation for this model (regenerate if the old window is gone)
  GEN="$PREV/spec_gen_$tag.json"
  if [ -f "$GEN" ]; then
    cp "$GEN" "$OUT/spec_gen_$tag.json"; GEN="$OUT/spec_gen_$tag.json"
    echo "== gen $tag reused from S29-6 ($(date +%T))"
  else
    echo "== gen $tag missing in $PREV, generating ($(date +%T))"
    timeout -k 30 900 torchrun --nproc_per_node=2 bench/spec_cost.py -m "$m" \
        --ctx 2048 --generate > "$OUT/gen-$tag.log" 2>&1
    echo "== gen $tag exit $? ($(date +%T))"
    grep -E "^\[|Error|Traceback" "$OUT/gen-$tag.log" | tail -n 15
    GEN="$OUT/spec_gen_$tag.json"
    [ -f "$GEN" ] || { echo "== $tag: no generation JSON, experts skipped"; continue; }
  fi

  # 2. the decisive measure: distinct experts per verify, residency, copies
  timeout -k 30 1800 torchrun --nproc_per_node=2 bench/spec_cost.py -m "$m" \
      --ctx 2048 --experts "$GEN" > "$OUT/experts-$tag.log" 2>&1
  echo "== experts $tag exit $? ($(date +%T))"
  grep -E "^\[|^    |Error|Traceback" "$OUT/experts-$tag.log" | tail -n 60
done

ls -l "$OUT"
echo "== end $(date +%T)"
