#!/usr/bin/env bash
# job: S31-10
# timeout: 70
# purpose: S31 step 4, same battery as S31-8/S31-9, with the one thing that has now cost two
#   windows taken out of the worker, and the rerun loop fixed so a dead attempt cannot waste
#   the rest of the window.
#
#   What S31-9 said (exit 1): the worker died **inside its own defence**, before the weights.
#   `[gemma4] ranks up ... 18:59:43`, then 20 s later rank1 raised
#   `RuntimeError: level_zero backend failed with error: 20 (UR_RESULT_ERROR_DEVICE_LOST)` at
#   `torch.xpu.synchronize(tp.device)` in `warm_collectives` -- the warm-up with the barrier
#   removed, so the barrier was not the whole story -- and the `except` that was supposed to
#   make it non-fatal raised itself, on `torch.xpu.empty_cache()` (line 524), so the run died
#   anyway and `[gemma4] warm collectives FAILED` was never printed. Same window: the canary
#   was `PASS` (top-10 |dp| <= 5.5e-4, ppl 10064.7540 identical), `pytest tests/gpu` was 256
#   passed / 7 skipped, and the only red of the window was the worker's own short battery,
#   dead at the same line. So every collective taken **after** the load was healthy while the
#   only two processes that died were the two that talked **before** it. S31-3, with no
#   warm-up at all, ran the whole 7-length battery in 60 s.
#
#   Two changes, both in the harness, nothing measured changes:
#   (1) no device call before `load_model` -- `warm_collectives` is gone from the worker
#       (CPU test: `test_nothing_touches_the_device_before_the_weights_load`). Everything
#       else S31-6/7/8 added stays: `xpu.empty_cache()` after the load, first steps on a
#       5-token prompt, the per-phase `faulthandler` watchdog, `RES len=L` per length, the
#       battery before the timings.
#   (2) the rerun guard now estimates a rerun from the attempt that just died (helper
#       `tests/gpu/_gemma_verify_budget.sh`, table-tested on the CPU). S31-9's guard costed a
#       rerun of all seven lengths at 3480 s, saw 3277 s left and stopped -- after an attempt
#       that had died in 23 s -- so the window used one process out of four.
#
#   A third thing costs 5 s and answers a question the last windows left open: a pre-flight
#   `torch.zeros` on every device, single process, **no collective**, so a wedged device is
#   known before the battery instead of inferred from its log.
#
#   Order: battery + timings (`full`: lengths 5, 500, 1000, 1020, 1023, 1024, 1500; `SAME` =
#   the C12 clause-1 gate on one shared state, `TEXT` = clause 2 the greedy sequence,
#   `CACHE` = clean slots bit-identical and grown slots in fp16 ulp, `CHAOS`/`REP` = what one
#   ulp of one K element is worth over 32 steps, `RES`/`CURVE`/`PRE` informational, `TIME` =
#   c(T)) -> Gemma regression (C10) -> whole GPU suite (short battery). This is the last
#   window asked on the C12 question: if a battery with no pre-load collective still reports
#   no length at all, the answer is the backend/transport and the section stops (2.4/8, 2.6);
#   if it reports and `SAME` fails, the same, naming the kernel the data accuses.
#   Nothing is written outside $PYI_JOB_OUT.
set -uo pipefail
OUT="$PYI_JOB_OUT"
LOG="$OUT/gemma-verify.log"
LEN_ALL="5 500 1000 1020 1023 1024 1500"
END=$(( $(date +%s) + 3300 ))        # battery budget; the canary and the suite need the rest
. tests/gpu/_gemma_verify_budget.sh  # rerun_seconds, fits, BUDGET_RESERVE
fail=0
echo "== start $(date +%T), battery budget $(( (END - $(date +%s)) / 60 )) min"

# 0. is the device alive at all? one process, one small tensor per device, no collectives:
#    the pre-load collectives of S31-7/S31-9 are exactly what must not be tested this way.
timeout 180 python -c "import torch
n = torch.xpu.device_count()
print('devices', n, [float(torch.zeros(1 << 20, device=f'xpu:{i}').sum()) for i in range(n)])" \
    > "$OUT/preflight.log" 2>&1
echo "== preflight exit $? ($(date +%T)): $(tail -n 1 "$OUT/preflight.log")"

run() {                              # run <outer-timeout-s> <lengths or "" for the default set>
    local t0 before rc
    t0=$(date +%s)
    before=$(grep -ac '^RES ' "$LOG")
    echo "-- battery lengths='${2:-default(all 7)}' start $(date +%T)"
    GEMMA_VERIFY_LEVEL=full GEMMA_VERIFY_LENGTHS="${2:-}" timeout "$1" \
        torchrun --standalone --nproc_per_node=2 \
        tests/gpu/_gemma_verify_worker.py >> "$LOG" 2>&1
    rc=$?
    RAN_SECS=$(( $(date +%s) - t0 ))
    RAN_NEW=$(( $(grep -ac '^RES ' "$LOG") - before ))
    echo "-- battery exit $rc (${RAN_SECS}s, ${RAN_NEW} new RES, $(date +%T))"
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
    n=$(echo "$missing" | wc -w)
    cost=$(rerun_seconds "$n" "$RAN_NEW" "$RAN_SECS")
    left=$(( END - $(date +%s) ))
    echo "== no result for: $missing (rerun ${try}/3, cost ${cost}s, ${left}s left, $(date +%T))"
    grep -aE "oneccl|UR_RESULT|Timeout \(|Error" "$LOG" | tail -n 4
    if ! fits "$left" "$cost"; then
        echo "== a rerun would cost ${cost}s, ${left}s left (${BUDGET_RESERVE}s reserved for" \
             "canary+suite): stopping the reruns ($(date +%T))"
        break
    fi
    t=$(( left - BUDGET_RESERVE )); [ "$t" -gt 1500 ] && t=1500
    run "$t" "$missing"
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
