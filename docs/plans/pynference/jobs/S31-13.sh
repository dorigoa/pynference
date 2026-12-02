#!/usr/bin/env bash
# job: S31-13
# timeout: 70
# purpose: S31 step 4, third resume. The battery of S31-12 **unchanged** -- same seven lengths,
#   same 20 rounds, same seeds, same gates, same budget helper, same pre-flight, same
#   `prewarm_verify_buffers` -- because S31-12 worked: 7/7 lengths in 259 s with zero
#   `oneccl`/`UR_RESULT`/watchdog lines, `SAME ... bad=0` at all seven (worst dmax 8.9e-3 vs
#   `DLIM` 2e-2), `TEXT ... identical` at all seven, `clean=0.0e+00/0` at all seven, `grown`
#   within the scale gate (worst 2.2e-2 rel / 40 ulp), c(2) 1.14 / c(4) 1.31 / c(8) 2.21,
#   canary PASS, `pytest tests/gpu` 257/7. Two things are new, and both are the harness:
#
#   1. The `CACHE` gate is a **world** gate. The KV heads are split over the two ranks, so the
#      slots `cache_probe` measures are one rank's shard: S31-12's log is rank 0's log, and it
#      said `CACHE ... OK` and `ALL OK` at all seven lengths while **rank 1** raised `C12
#      violations` and exited 1 (`ChildFailedError ... rank 1, exitcode 1`, `error_file: N/A`).
#      `battery` now gathers the eight numbers of the probe (`cache_world`) and gates on the
#      worst reading of any shard, and prints `CACHE-ROWS` with one row per shard, so a red
#      line names the shard it came from. Those numbers have never been on paper in 12 jobs.
#   2. The failing rank prints its own line (`print`, not `say`, which is a no-op off rank 0),
#      and this job's exit code follows the **verdict lines**, not just the missing lengths:
#      S31-12 wrote `job_rc=0` for a window whose `battery exit 1`, because `fail` only looked
#      for lengths with no `RES` line. `FAIL` anywhere in `RES|TEXT|CACHE|SAME`, or no `ALL OK`
#      at all, is now a red job.
#
#   What this window must decide, pre-registered in the report: rank 1's `grown` group being
#   out of the scale gate is tolerable (reading (c) of S31-12, and `CHAOS` there measures the
#   amplification: one fp16 ulp becomes |d| 1.4e-1 over 32 steps); `clean` not being 0 on any
#   shard is a `rollback` bug and stops the section.
#
#   Order: battery + timings (`full`) -> Gemma regression (C10) -> whole GPU suite (short
#   battery). Nothing is written outside $PYI_JOB_OUT.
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

# S31-13's own summary. Three counts, because the three ways this window could come back half
# green are three different questions: `SAME` (was clause 1 measured everywhere?), `CACHE-ROWS`
# (are both shards' numbers on paper?) and `ALL OK` (did every gate hold, on every rank, for
# the lengths this process ran?). `bad` counts `FAIL` on the lines the gates print -- the one
# check that would have made S31-12's `job_rc=0` a red job -- and `grep -c` printing 0 on no
# match is exactly the value wanted here, so its exit status is dropped on purpose.
RES=$(grep -ac '^RES ' "$LOG"); SAME=$(grep -ac '^SAME ' "$LOG")
ROWS=$(grep -ac '^CACHE-ROWS ' "$LOG"); ALLOK=$(grep -ac '^ALL OK' "$LOG")
BAD=$(grep -aE '^(RES|TEXT|CACHE|SAME) ' "$LOG" | grep -ac FAIL)
echo "== RES $RES / SAME $SAME / CACHE-ROWS $ROWS of 7 lengths (ALL OK: $ALLOK, FAIL lines: $BAD)"
if [ "$BAD" != 0 ] || [ "$ALLOK" = 0 ]; then
    echo "== a gate failed (or no attempt reported ALL OK): the job is red"
    grep -a "reports C12 violations" "$LOG" | sort -u
    grep -aE '^(RES|TEXT|CACHE|CACHE-ROWS|SAME) .*FAIL' "$LOG" | head -n 20
    fail=1
fi
grep -aE "^\[gemma4\]|^RES |^CURVE |^TEXT |^SAME |^CACHE |^CACHE-ROWS |^CHAOS |^PRE |^TIME |^    SAME |^    step |^ALL OK|Timeout \(" \
    "$LOG" | head -n 200
grep -aE "Traceback|Error|error:" "$LOG" | tail -n 12
echo "== battery summary: $RES of 7 lengths reported ($(date +%T))"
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
