#!/usr/bin/env bash
# job: S31-6
# timeout: 70
# purpose: S31 step 4, fifth run of the battery -- S31-5 measured nothing, and it was the
#   harness, not the model: restructuring the worker (commit 48dfa31) dropped the
#   `if __name__ == "__main__": main()` line at the bottom of
#   tests/gpu/_gemma_verify_worker.py, so `torchrun` imported the file, defined every
#   function and exited **0** after two seconds. Both battery runs (the job's own `full`
#   one and the `short` one inside `pytest tests/gpu`) produced an empty log; the only real
#   result of that window was the Gemma canary (C10): PASS, max |dp| 3.30e-04 on the
#   top-10, ppl 10064.7540 identical. The guard is restored, the worker now prints
#   "[gemma4] ranks up" *before* loading the 60 GB of weights so a load-time death is
#   distinguishable from a silent no-op, and tests/cpu/test_gemma_verify_flow.py checks the
#   entry point in the syntax tree (importing the module, which is what a CPU test does,
#   cannot see a missing guard).
#   What runs is exactly the S31-5 battery, unchanged: `SAME` (the C12 clause-1 gate:
#   `verify` rows vs `decode` rows on one and the same state, `pure` and `cont` after
#   `rollback(pos0+1)`, T = 2, 4, 8), `TEXT` (clause 2, the greedy sequence, a divergence
#   forgiven only at a near tie), `CACHE` (clean slots bit-identical, grown slots in fp16
#   ulp), `CHAOS`/`REP` (how much this model amplifies one fp16 ulp of one K element over
#   the 32 steps), `RES`/`CURVE` (the free 32-step run, drift informational), `PRE`
#   (bulk-prefill reference, informational) and the `TIME` c(T) against a decode step.
#   Hardened on top: the in-place retry now fires on "the log holds no `RES len=` line and
#   no Traceback" instead of only on the oneCCL string, so a silent no-op or a
#   backend-side death is retried (max 3) while a genuine C12 red or a code traceback
#   fails fast; the job prints a loud line if a run leaves no result to read.
#   Order: battery + timings (full: lengths 5, 500, 1000, 1020, 1023, 1024, 1500) ->
#   Gemma regression (C10) -> whole GPU suite (short battery). Nothing is written outside
#   $PYI_JOB_OUT.
set -uo pipefail
OUT="$PYI_JOB_OUT"
echo "== start $(date +%T)"

# 1. the battery, full level, with the timings (one load: 7 lengths)
rc=1
for try in 1 2 3; do
    GEMMA_VERIFY_LEVEL=full timeout 1500 torchrun --standalone --nproc_per_node=2 \
        tests/gpu/_gemma_verify_worker.py > "$OUT/gemma-verify.log" 2>&1
    rc=$?
    # retry a run that measured nothing (the oneCCL deaths of S31-2/S31-4, and any silent
    # early exit like S31-5's); never retry a C12 red or a traceback -- those are a fact
    if [ "$rc" -eq 0 ] || grep -aq "RES len=" "$OUT/gemma-verify.log" \
            || grep -aq "Traceback" "$OUT/gemma-verify.log"; then
        break
    fi
    echo "== battery produced no RES line (exit $rc), retry $try/3 ($(date +%T))"
    grep -aE "oneccl|UR_RESULT|Error|error" "$OUT/gemma-verify.log" | tail -n 5
    mv "$OUT/gemma-verify.log" "$OUT/gemma-verify-crash$try.log"
    sleep 20
done
echo "== verify battery exit $rc (try $try, $(date +%T))"
grep -aE "^\[gemma4\]|^RES |^CURVE |^TEXT |^SAME |^CACHE |^CHAOS |^PRE |^TIME |^    SAME |^    step |^ALL OK|Traceback|Error|error:" \
    "$OUT/gemma-verify.log" | head -n 90
grep -aq "RES len=" "$OUT/gemma-verify.log" || echo "== NO RESULT: the battery ran no round at all"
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
grep -aE "^(FAILED|RES |CURVE |TEXT |SAME |CACHE |CHAOS |PRE |TIME )" "$OUT/pytest-gpu.log" | head -n 30
tail -n 4 "$OUT/pytest-gpu.log"

uptime
ls -l "$OUT"
echo "== end $(date +%T)"
