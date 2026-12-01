#!/usr/bin/env bash
# job: S29-6
# timeout: 75
# purpose: rerun of the step-5 generations on the repaired PC (a bad RAM module
#   had corrupted the model files; they were re-downloaded and verified against
#   the official LFS oid sha256 on 2026-12-01). The golden data of the previous
#   runs came from corrupted bytes, so all four models are generated again, and
#   this job is also the last GPU job of the section: it must leave
#   `pytest -q tests/gpu` and the Gemma regression (C10) green (2.9.2).
#   Order: file fingerprints (read-only) -> gemma4 canary (try2 only if try1 is
#   red) -> generations (Gemma first: its previous run was the degenerate one)
#   -> tests/gpu -> canary again, to have the pair inside one window ->
#   fingerprints again, to prove no file moved while the job ran.
#   Every torchrun gets its own `timeout` (lesson S29-2).
set -uo pipefail
OUT="$PYI_JOB_OUT"
GEMMA=/nvme/gguf/gemma-4/gemma-4-31B-it-Q8_0.gguf
MTP=/nvme/gguf/gemma-4/mtp-gemma-4-31B-it-Q8_0.gguf
echo "== start $(date +%T)"

# 1. fingerprints of the files the canary and the generations read
sha256sum "$GEMMA" "$MTP" | tee "$OUT/sha-start.log"
stat -c "%n %s %y" "$GEMMA"

MODELS="/nvme/gguf/gemma-4/gemma-4-31B-it-Q8_0.gguf
/nvme/gguf/qwen3.8/Qwen3.8-27B-Q8_0.gguf
/nvme/Strata-data/models/unsloth-UD-IQ4_XS-v31/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf
/nvme/gguf/gpt-oss-120b/gpt-oss-120b-MXFP4.gguf"

# 2. Gemma regression (C10), cold machine, second try only if the first is red
scripts/regress.sh gemma4 > "$OUT/canary1.log" 2>&1; RC=$?
echo "== canary gemma4 try1 exit $RC ($(date +%T))"
grep -vE "CCL_WARN|^W1" "$OUT/canary1.log" | tail -n 14
if [ $RC -ne 0 ]; then
  scripts/regress.sh gemma4 > "$OUT/canary2.log" 2>&1; RC2=$?
  echo "== canary gemma4 try2 exit $RC2 ($(date +%T))"
  grep -vE "CCL_WARN|^W1" "$OUT/canary2.log" | tail -n 14
fi

# 3. step 5: 256 greedy tokens x 6 prompts per model, ctx 2048
for m in $MODELS; do
  tag=$(basename "$m" .gguf)
  timeout -k 30 900 torchrun --nproc_per_node=2 bench/spec_cost.py -m "$m" \
      --ctx 2048 --generate > "$OUT/gen-$tag.log" 2>&1
  echo "== gen $tag exit $? ($(date +%T))"
  grep -E "^\[|Error|Traceback" "$OUT/gen-$tag.log" | tail -n 15
done

# 4. GPU suite of the section (kernel _q8_gemm up to M = 8 on the Gemma shapes)
python -m pytest -q -rf --tb=line tests/gpu > "$OUT/pytest-gpu.log" 2>&1; RC=$?
echo "== tests/gpu exit $RC ($(date +%T))"
grep -E "^(FAILED|ERROR)" "$OUT/pytest-gpu.log" | head -n 40
tail -n 4 "$OUT/pytest-gpu.log"

# 5. canary again, after the GPU has been used
scripts/regress.sh gemma4 > "$OUT/canary-after-pytest.log" 2>&1
echo "== canary gemma4 after pytest exit $? ($(date +%T))"
grep -vE "CCL_WARN|^W1" "$OUT/canary-after-pytest.log" | tail -n 14

# 6. same files as at the start?
sha256sum "$GEMMA" "$MTP" | tee "$OUT/sha-end.log"
diff <(awk '{print $1}' "$OUT/sha-start.log") <(awk '{print $1}' "$OUT/sha-end.log") \
  && echo "== files unchanged during the job" || echo "== FILES CHANGED DURING THE JOB"
uptime
ls -l "$OUT"
echo "== end $(date +%T)"
