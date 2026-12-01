#!/usr/bin/env bash
# job: S31-3
# timeout: 100
# purpose: S31 step 4 retry of S31-2 (same battery, same files). Two things
#   changed since S31-2: the worker now runs the whole battery under
#   @torch.inference_mode() (the S31-2 pytest failure: TP buffers born as
#   inference tensors in `forward`, then written by `decode` outside the
#   mode), and we re-check the transient `UR_RESULT_ERROR_OUT_OF_RESOURCES`
#   oneCCL crash that killed the S31-2 full battery at its first all_gather
#   (canary + suite were green minutes later -> suspected backend flake).
#   Order: battery + timings (full: lengths 5, 500, 1000, 1020, 1023, 1024,
#   1500; 20 verify+rollback rounds each; 32-step C12 check; c(T) for
#   T = 2, 4, 8) -> Gemma regression (C10) -> whole GPU suite (the file's
#   worker runs the short battery there).
#   Nothing is written outside $PYI_JOB_OUT; no model file is touched.
set -uo pipefail
OUT="$PYI_JOB_OUT"
echo "== start $(date +%T)"

# 1. the battery, full level, with the timings (one load: 7 lengths)
GEMMA_VERIFY_LEVEL=full timeout 5400 torchrun --standalone --nproc_per_node=2 \
    tests/gpu/_gemma_verify_worker.py > "$OUT/gemma-verify.log" 2>&1
echo "== verify battery exit $? ($(date +%T))"
grep -aE "^\[gemma4\]|^RES |^TIME |^    step |^ALL OK|Traceback|Error|error:" \
    "$OUT/gemma-verify.log" | head -n 60
tail -n 10 "$OUT/gemma-verify.log"

# 2. Gemma regression (C10): verify/rollback are new code, nothing else moved
scripts/regress.sh gemma4 > "$OUT/canary.log" 2>&1
echo "== canary gemma4 exit $? ($(date +%T))"
grep -vE "CCL_WARN|^W1" "$OUT/canary.log" | tail -n 14

# 3. the whole GPU suite (this file's worker runs the short battery)
export GEMMA_VERIFY_LEVEL=short
python -m pytest -q -rf --tb=line tests/gpu > "$OUT/pytest-gpu.log" 2>&1
echo "== tests/gpu exit $? ($(date +%T))"
grep -E "^(FAILED|ERROR)" "$OUT/pytest-gpu.log" | head -n 40
tail -n 4 "$OUT/pytest-gpu.log"

uptime
ls -l "$OUT"
echo "== end $(date +%T)"
