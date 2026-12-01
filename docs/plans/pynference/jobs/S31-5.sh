#!/usr/bin/env bash
# job: S31-5
# timeout: 70
# purpose: S31 step 4, fourth run of the battery, with the C12 comparison decided
#   where the two paths really share a state. S31-4 ran clean of the oneCCL flake
#   only halfway (it still killed the full battery at the first all_gather) and
#   the short battery inside `pytest tests/gpu` failed C12: dmax 2.5e-1 over 32
#   steps at ctx 1033, with the greedy token identical at every step (gaps
#   11-16), the cache of the never-touched slots bit-identical (0.00e+00) and the
#   slots a `verify` had rewritten off by 7.8e-3 -- two fp16 steps of a row of
#   ~4. That is not a lost `rollback` row, it is the model amplifying a rounding
#   over 32 autoregressive steps, and the worker could not tell the two apart. So
#   the worker now decides with three measurements instead of one curve:
#   * `SAME` -- `verify` rows against `decode` rows starting from the *same*
#     prefill, T = 2, 4, 8, one step at a time (nothing accumulated), plus the
#     state the speculative loop keeps (`verify` + `rollback(pos0+1)`, then
#     decode): C12 clause 1 is gated on this.
#   * `CACHE` -- the grown group is now read in fp16 ulp (steps of the slot's own
#     exponent) next to the absolute value; the clean group stays bit-identical.
#   * `CHAOS` -- how much this model amplifies ONE fp16 ulp of one K element over
#     the 32 steps (`REP` says the replay is bit-identical first), so the drift of
#     the free run can be called noise or a bug with a number, not an opinion.
#   The 32-step free run is still printed (`RES`/`CURVE`, `drift` = the shared
#   prefix; `TEXT` gates C12 clause 2, the greedy sequence, which is what the
#   S32 loop is judged on); the bulk-prefill reference stays `PRE`, info only.
#   The battery is retried up to 3 times in place on the CCL crash specifically,
#   so a window is not spent on the backend; `tests/gpu/test_gemma_verify.py`
#   fails with that same reason spelled out. Order: battery + timings (full:
#   lengths 5, 500, 1000, 1020, 1023, 1024, 1500) -> Gemma regression (C10) ->
#   whole GPU suite (short battery). Nothing is written outside $PYI_JOB_OUT.
set -uo pipefail
OUT="$PYI_JOB_OUT"
echo "== start $(date +%T)"

# 1. the battery, full level, with the timings (one load: 7 lengths)
rc=1
for try in 1 2 3; do
    GEMMA_VERIFY_LEVEL=full timeout 1500 torchrun --standalone --nproc_per_node=2 \
        tests/gpu/_gemma_verify_worker.py > "$OUT/gemma-verify.log" 2>&1
    rc=$?
    if [ "$rc" -eq 0 ] || ! grep -aq "UR_RESULT_ERROR_OUT_OF_RESOURCES" "$OUT/gemma-verify.log"; then
        break
    fi
    echo "== battery died on oneCCL OUT_OF_RESOURCES, retry $try/3 ($(date +%T))"
    mv "$OUT/gemma-verify.log" "$OUT/gemma-verify-crash$try.log"
    sleep 20
done
echo "== verify battery exit $rc (try $try, $(date +%T))"
grep -aE "^\[gemma4\]|^RES |^CURVE |^TEXT |^SAME |^CACHE |^CHAOS |^PRE |^TIME |^    SAME |^    step |^ALL OK|Traceback|Error|error:" \
    "$OUT/gemma-verify.log" | head -n 90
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
