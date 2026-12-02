#!/usr/bin/env bash
# job: S31-12
# timeout: 70
# purpose: S31 step 4, second resume. The battery of S31-11 unchanged -- same worker, same
#   seven lengths, same 20 rounds, same seeded draws, same rerun budget helper, same 5 s
#   pre-flight, same `prewarm_verify_buffers` -- and it works: S31-11 reported **7 of 7**
#   lengths in 186 s, with zero `oneccl`/`UR_RESULT`/watchdog lines, `SAME ... bad=0` where it
#   ran, `TEXT ... identical` at every length, `clean=0.0e+00/0` (bit-identical) at every
#   length, c(2) 1.14 / c(4) 1.31 / c(8) 2.21, canary PASS, `pytest tests/gpu` 257/7. The
#   transport theory is closed: taking the `_buf` room after the load ended six windows of
#   deaths. What S31-11 did **not** answer is why this window is asked for, and both reasons
#   are bugs of mine in the harness, not in `verify`:
#
#   1. `battery` returned `cache_ok and tok_ok and same_state(...)`, so Python skipped
#      `same_state` -- the C12 **clause 1** verdict -- at exactly the three lengths where
#      another gate tripped: 500, 1020 and 1023, the last two of them the ones that cross
#      the 1024-slot ring. The section asked for `SAME`; it got it at 4 lengths.
#   2. Those three FAILed on `grown` vs a **5e-2 absolute** limit, on slots whose values sit
#      near 16: rel 8.8e-4..1.1e-2 and 1..23 fp16 steps, with `clean` bit-identical
#      everywhere and `TEXT` identical everywhere. That is two legitimate paths that part
#      and then keep walking, and `CHAOS` in the same run measures the amplification
#      directly: **one** fp16 ulp on one K element of layer 0 becomes |d| 1.1 on the logits
#      over 32 steps (replay 0.0, so it is not noise). An absolute limit on that group
#      measures the model, which is the mistake S31-4 already recorded for `drift` and which
#      S31-5 then failed to remove from this line.
#
#   So the gate on the group a `verify` wrote is now on the slot's own scale: `grown_rel`
#   <= 5e-2 and `grown_ulp` <= 64 (a row out of place is O(1) relative and > 100 steps --
#   seeded on the CPU, `test_the_grown_gate_is_on_the_slot_scale_not_absolute`; 23 ulp was
#   the worst legitimate reading of S31-11), `clean` stays at exactly 0, and `same_state`
#   runs unconditionally so every length prints `SAME`. Nothing else moves: no length, no
#   round, no seed, no timer, no other threshold; the absolute value is still printed on the
#   `CACHE` line, so a gross error is still visible to whoever reads the log.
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
# S31-12 asks for two things the log must therefore show by itself: one `SAME` line per
# length (no gate may hide the clause-1 verdict any more) and the `ALL OK` line, which only
# a run whose gates all hold prints.
echo "== RES $(grep -ac '^RES ' "$LOG") / SAME $(grep -ac '^SAME ' "$LOG") of 7 lengths" \
     "(ALL OK: $(grep -ac '^ALL OK' "$LOG"))"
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
