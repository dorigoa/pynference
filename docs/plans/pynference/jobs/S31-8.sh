#!/usr/bin/env bash
# job: S31-8
# timeout: 70
# purpose: S31 step 4, seventh run of the same battery. Nothing about what is measured
#   changed; S31-7 lost its window to a line its own harness had just added.
#
#   What S31-7 said: the battery never reached a round, because `warm_collectives` now ends
#   with `tp.barrier()` -- a `dist.barrier()` on the xccl group -- and that call died on
#   rank1 with `UR_RESULT_ERROR_DEVICE_LOST` (20) in 22 of its 23 attempts (and in the short
#   battery inside `pytest tests/gpu`, which S31-6 had left green), always *after* the
#   `all_reduce`/`all_gather` right before it had completed. Nothing else in the codebase
#   barriers that group (`TP.barrier` has no other caller), so this harness was the only
#   thing that could hit it. The first attempt also showed the older shape once: rank1
#   `onecclAllReduce ... OUT_OF_RESOURCES` (40) then `OUT_OF_DEVICE_MEMORY` on the copy,
#   with the device holding a few MB -- so the "ask for the room while the device is empty"
#   idea is neither disproved nor needed for safety here.
#   The window's other half was healthy and unchanged: canary (C10) PASS with max |dp|
#   2.32e-06/3.78e-07/3.12e-06/3.30e-04 over the top-10 and ppl 10064.7540 identical.
#
#   Two harness changes, no measurement changed:
#   * `tp.barrier()` is gone from the warm-up (`synchronize` per collective is enough), and
#     the warm-up call in `main` is wrapped: if it raises, the worker prints
#     `[gemma4] warm collectives FAILED ...` and carries on loading and measuring. A
#     mitigation must never be the reason a window measures nothing -- S31-3 ran the whole
#     full battery (all 7 lengths, 60 s) with no warm-up at all. Both properties are now
#     locked by CPU tests that read the worker's syntax tree, since a GPU job is the wrong
#     place to rediscover either.
#   * the reruns are cheaper: S31-7 spent 23 processes because it relaunched **one process
#     per missing length**, and a process that dies at its first collective leaves no length
#     behind whatever you relaunch. One process per attempt now carries all the still-missing
#     lengths (the worker prints `[gemma4] len L start/done` and a `RES len=L` per length, so
#     a later length still cannot cost the earlier ones), at most 3 reruns, and a rerun is
#     skipped when the budget cannot cover load + one 420 s phase per length + the 15 min
#     the canary and the suite need.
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

missing_of() {                       # lengths with no `RES len=L ` line in the log so far
    local L out=""
    for L in $LEN_ALL; do
        grep -aq "RES len=$L " "$LOG" || out="$out $L"
    done
    echo "${out# }"
}

# 1. the battery, full level, with the timings: one process for all seven lengths (one
#    model load), then one process per attempt carrying only the lengths still missing.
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
