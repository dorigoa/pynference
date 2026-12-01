#!/usr/bin/env bash
# job: S31-4
# timeout: 70
# purpose: S31 step 4, third run of the same battery, with the C12 reference
#   fixed. S31-3 ran clean (no oneCCL flake -> S31-2's crash was transient) and
#   failed C12 everywhere: dmax 0.15 (ctx 99) up to 9.3 (ctx 1094) with the
#   greedy token identical at every one of the 32 steps. Cause: the clean model
#   was rebuilt with one bulk `forward(kept)`, i.e. the *prefill* path, where
#   `QLinear.__call__` dequantizes the weights to bf16 and calls oneDNN, while
#   `decode`/`verify` read the int8 weights in fp32 -- a different
#   implementation, ~4e-3 on every row, and that alone breaks C12 long before
#   any rollback bug. Now the reference is replayed the production way (one
#   `forward([t])` = one `decode` per kept token), so only `verify` differs from
#   `decode`; the old bulk comparison is still printed as `PRE` (info, not a
#   gate) to document the gap. New gate: the cache is compared slot by slot
#   (`CACHE`) -- slots holding a position < len(prompt) were never touched by a
#   `verify`, so `rollback` must leave them bit-identical (max |d| <= 1e-3,
#   expected 0.00e+00): that is what a lost or misplaced restored row shows up
#   in, whatever the logit noise does. `CURVE` prints all 32 deltas per length.
#   Order: battery + timings (full: lengths 5, 500, 1000, 1020, 1023, 1024,
#   1500; 20 verify+rollback rounds each; 32-step C12 check; c(T) for T = 2,
#   4, 8) -> Gemma regression (C10) -> whole GPU suite (short battery there).
#   Nothing is written outside $PYI_JOB_OUT; no model file is touched.
set -uo pipefail
OUT="$PYI_JOB_OUT"
echo "== start $(date +%T)"

# 1. the battery, full level, with the timings (one load: 7 lengths)
GEMMA_VERIFY_LEVEL=full timeout 3600 torchrun --standalone --nproc_per_node=2 \
    tests/gpu/_gemma_verify_worker.py > "$OUT/gemma-verify.log" 2>&1
echo "== verify battery exit $? ($(date +%T))"
grep -aE "^\[gemma4\]|^RES |^TIME |^CACHE |^PRE |^    step |^ALL OK|Traceback|Error|error:" \
    "$OUT/gemma-verify.log" | head -n 70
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
