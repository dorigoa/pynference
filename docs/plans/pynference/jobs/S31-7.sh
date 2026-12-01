#!/usr/bin/env bash
# job: S31-7
# timeout: 70
# purpose: S31 step 4, sixth run of the same battery -- nothing about what is measured
#   changed, only how it survives this machine. S31-6 lost the battery for the third time
#   at one and the same place, the **first collective after the 60 GB load**: the worker
#   printed "[gemma4] level=full ... load=15s", one CCL topology warning, and then nothing
#   for 24 minutes until the job's own `timeout` killed it (exit 124, torchrun's "Received
#   15 death signal" and nothing else). S31-2 and S31-4 died there with
#   `onecclAllGather ... UR_RESULT_ERROR_OUT_OF_RESOURCES`. Everything else in that window
#   was healthy: the Gemma canary (C10) PASSed with max |dp| 0.00e+00 over the top-10 and
#   the ppl identical (10064.7540), and `pytest tests/gpu` was green (257 passed, 7
#   skipped) *including the short battery* -- so the worker's code path runs and gates OK,
#   and what is lost is the window.
#
#   Three changes, all in the harness:
#   * the worker now warms the collectives and sizes pynference.parallel's persistent
#     buffers at their widest message **before** the weights are resident, hands the
#     loader's cached blocks back (`xpu.empty_cache`) and runs its first real steps on a
#     5-token prompt. oneCCL registers every new buffer address it is given, and all three
#     failures happen asking for that room with the device full (see `parallel.py`'s own
#     comment on `_buf`).
#   * the worker re-arms a `faulthandler` watchdog per phase (C-level timer: fires even
#     with the main thread blocked in the backend; prints every thread's stack, exits 1)
#     and dumps on SIGTERM with chain=True. A hang now names itself instead of costing
#     24 minutes of silence.
#   * results are tracked **per length**, and the lengths with no `RES` line are rerun in
#     fresh processes under a wall-clock budget, so one bad length cannot cost the other
#     six. This also fixes my own retry guard, which is what really burned S31-6: it
#     treated "the log contains a Traceback" as a genuine failure, but a killed torchrun
#     always prints one, so the retry never fired and the window ended unused.
#
#   Order unchanged: battery + timings (`full`: lengths 5, 500, 1000, 1020, 1023, 1024,
#   1500; `SAME` = the C12 clause-1 gate on one shared state, `TEXT` = clause 2 the greedy
#   sequence, `CACHE` = clean slots bit-identical and grown slots in fp16 ulp, `CHAOS`/`REP`
#   = how much one ulp of one K element is worth over 32 steps, `RES`/`CURVE`/`PRE`
#   informational, `TIME` = c(T)) -> Gemma regression (C10) -> whole GPU suite (short
#   battery). Nothing is written outside $PYI_JOB_OUT.
set -uo pipefail
OUT="$PYI_JOB_OUT"
LOG="$OUT/gemma-verify.log"
LEN_ALL="5 500 1000 1020 1023 1024 1500"
END=$(( $(date +%s) + 3300 ))        # battery budget; the canary and the suite need the rest
fail=0
echo "== start $(date +%T), battery budget $(( (END - $(date +%s)) / 60 )) min"

run() {                              # run <outer-timeout-s> <lengths or "" for the default set>
    echo "-- battery lengths='${2:-default(all 7)}' start $(date +%T)"
    GEMMA_VERIFY_LEVEL=full GEMMA_VERIFY_LENGTHS="${2:-}" timeout "$1" \
        torchrun --standalone --nproc_per_node=2 \
        tests/gpu/_gemma_verify_worker.py >> "$LOG" 2>&1
    echo "-- battery exit $? ($(date +%T))"
}

# 1. the battery, full level, with the timings: one process for all seven lengths (one
#    model load), then one process per length that produced no `RES` line, until the budget
: > "$LOG"
run 1200 ""
for try in 1 2 3; do
    missing=""
    for L in $LEN_ALL; do
        grep -aq "RES len=$L " "$LOG" || missing="$missing $L"
    done
    [ -n "${missing# }" ] || break
    echo "== no result for:${missing} (pass ${try}/3, $(date +%T))"
    grep -aE "oneccl|UR_RESULT|Timeout \(|Error" "$LOG" | tail -n 4
    for L in $missing; do
        if [ $(( $(date +%s) + 620 )) -ge "$END" ]; then
            echo "== battery budget over, stopping the reruns ($(date +%T))"
            break 2
        fi
        run 600 "$L"
        sleep 10
    done
done
for L in $LEN_ALL; do
    grep -aq "RES len=$L " "$LOG" || { echo "== NO RESULT for len $L"; fail=1; }
done
grep -aE "^\[gemma4\]|^RES |^CURVE |^TEXT |^SAME |^CACHE |^CHAOS |^PRE |^TIME |^    SAME |^    step |^ALL OK|Timeout \(" \
    "$LOG" | head -n 120
grep -aE "Traceback|Error|error:" "$LOG" | tail -n 12
echo "== battery summary: $(grep -ac '^RES ' "$LOG") of 7 lengths reported ($(date +%T))"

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
echo "== end $(date +%T) job_rc=$fail"
exit $fail
