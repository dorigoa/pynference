#!/usr/bin/env bash
# job: S31-9
# timeout: 70
# purpose: S31 step 4, eighth run of the same battery, one phase order changed.
#
#   What S31-8 said: nothing about the backend, and it was the first window in this section
#   that died for a reason outside the code. Both ranks were healthy --
#   `collectives warmed` before the load (so the barrier fix of S31-7 worked: the warm-up
#   completed for the first time in the section), `load=49s`, `warm-up ok 18:44:26` -- and 8
#   seconds later, inside `timings` with a triton autotune in flight, torchrun got SIGTERM
#   and the *job script itself* died with it (the `echo "-- battery exit"` after `timeout`
#   never printed, exit 255, no `-- battery summary`, no canary, no suite). No
#   `UR_RESULT_ERROR_*`, no watchdog `Timeout (`, no hang: the window was cut short while
#   the run was working.
#
#   Nothing measured changes. One thing in the harness changes, and it is about what a
#   short window leaves behind: `timings` used to run before the battery (S31-7 reasoning:
#   "they are ~30 s"), so a kill in them cost the whole C12 verdict and left no c(T) either.
#   Now the battery runs first and `timings` last -- `battery` prints `RES len=L` per
#   length, so however much of the battery a window covers, that much of the verdict is on
#   disk. `timings` still runs only for the full default length set (`LEVEL=full` and the
#   whole list), so a rerun of a few missing lengths does not re-measure them. Locked by a
#   CPU test that compares the two call sites in `main`.
#
#   Order: battery + timings (`full`: lengths 5, 500, 1000, 1020, 1023, 1024, 1500; `SAME` =
#   the C12 clause-1 gate on one shared state, `TEXT` = clause 2 the greedy sequence,
#   `CACHE` = clean slots bit-identical and grown slots in fp16 ulp, `CHAOS`/`REP` = how much
#   one ulp of one K element is worth over 32 steps, `RES`/`CURVE`/`PRE` informational,
#   `TIME` = c(T)) -> Gemma regression (C10) -> whole GPU suite (short battery). If this
#   battery still loses every length to a collective (crash or hang), the answer is the
#   backend/transport and the section stops (2.4/8, 2.6); if the window is cut from outside
#   again with a healthy run inside it, that is not something the code can answer either, and
#   the section stops with that written down.
#   Nothing is written outside $PYI_JOB_OUT.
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

missing_of() {                       # lengths with no `RES len=L ` line in the log so far
    local L out=""
    for L in $LEN_ALL; do
        grep -aq "RES len=$L " "$LOG" || out="$out $L"
    done
    echo "${out# }"
}

# 1. the battery, full level: one process for all seven lengths (one model load), then one
#    process per attempt carrying only the lengths still missing. Inside a process the
#    battery now comes before the timings, so a killed attempt still reports what it ran.
: > "$LOG"
run 1500 ""
for try in 1 2 3; do
    missing=$(missing_of)
    [ -n "$missing" ] || break
    echo "== no result for: $missing (rerun ${try}/3, $(date +%T))"
    grep -aE "oneccl|UR_RESULT|Timeout \(|warm collectives FAILED|Error" "$LOG" | tail -n 4
    n=$(echo "$missing" | wc -w)
    left=$(( END - $(date +%s) ))
    # need: load (~60 s) + one 420 s watchdog phase per length, and 900 s of reserve for
    # the canary (1 min) and the GPU suite (4-5 min).
    if [ "$left" -lt $(( 900 + 60 + 480 * n )) ]; then
        echo "== battery budget too short for $n length(s) (left ${left}s), stopping the reruns ($(date +%T))"
        break
    fi
    run $(( left - 900 )) "$missing"
    sleep 10
done
for L in $(missing_of); do echo "== NO RESULT for len $L"; fail=1; done
grep -aE "^\[gemma4\]|^RES |^CURVE |^TEXT |^SAME |^CACHE |^CHAOS |^PRE |^TIME |^    SAME |^    step |^ALL OK|Timeout \(" \
    "$LOG" | head -n 160
grep -aE "Traceback|Error|error:" "$LOG" | tail -n 12
echo "== battery summary: $(grep -ac '^RES ' "$LOG") of 7 lengths reported ($(date +%T))"
echo "== TIME lines: $(grep -ac '^TIME ' "$LOG") ($(date +%T))"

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
