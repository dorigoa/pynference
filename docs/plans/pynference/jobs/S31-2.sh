#!/usr/bin/env bash
# job: S31-2
# timeout: 100
# purpose: S31 steps 3-4 with the real weights. One model load runs the whole
#   battery (tests/gpu/_gemma_verify_worker.py under torchrun, world 2): for
#   prompt length 5, 500, 1000, 1020, 1023, 1024, 1500 -- the 1024-slot ring
#   crossed from both sides -- 20 rounds of verify (T = 2..8, random) with
#   rollback to a random point, then the logits of the 32 greedy steps taken
#   from the rolled-back state against the same 32 steps on a model that only
#   ever received the kept tokens (C12); then the cost of verify for T = 2, 4, 8
#   against a decode step (c(T), the S31 target c(4) <= 1.6). Level `short`
#   (one length, 3 rounds, no timings) is what the suite run below uses, so the
#   file stays covered there without a second full battery.
#   Order: battery + timings -> Gemma regression (C10) -> whole GPU suite.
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
