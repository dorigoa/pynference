#!/usr/bin/env bash
# job: S31-11
# timeout: 70
# purpose: S31 step 4, resumed. The battery is the one of S31-10 -- same worker, same gates
#   (`SAME`/`TEXT`/`CACHE`/`CHAOS`/`RES`/`CURVE`/`PRE`/`TIME`), same seven lengths, same rerun
#   budget helper, same 5 s pre-flight -- plus the one thing S31-10's report asked for, done
#   inside this harness because `parallel.py` is outside S31's perimeter (2.3): the widest
#   collective of the run is sent once, deliberately, before any measurement.
#
#   What S31-10 said (clause (c), exit 1): the battery started three times (`len 5 start` in
#   every process) and printed **no** `RES` line; the pre-flight was green and no warm-up ran
#   before the weights, so the run replicated S31-3, which finished the seven lengths in 60 s.
#   The stack of every death is the same two lines: `gemma4.py:510`,
#   `out = tp.all_gather(self.lm_head.gemm(h))` inside `_verify_body` -> `parallel.py:101`, and
#   in the two stalls both ranks sat at the sync of that result (`worker:357`). `decode`
#   gathers (1 row) pass in the same process, in the canary, in the 257 tests, and in the
#   `short` battery of this same file.
#
#   Why that line, and why not every round: `TP._buf` keeps one buffer per (purpose, dtype)
#   and **reallocates** when a message bigger than the 1<<20 elements it starts at arrives,
#   and `parallel.py:66` says in its own comment what that costs here (oneCCL registering a
#   new address ends in `UR_RESULT_ERROR_OUT_OF_RESOURCES`). Sizes, from the file's own header
#   (`n_vocab` 262144, `hidden` 5376, 2 ranks, fp32 logits): `decode` gathers `ag_out` =
#   1 * 262144 elements, `verify` gathers T * 262144 -- so **T >= 5** is the first message
#   that crosses the floor and moves the buffer, on a device already holding the weights and
#   the cache; the layers' `ar` rows (8 * 5376) never get near it. That covers what the
#   section kept calling a flake: S31-3 and the `short` battery are runs whose wide draws
#   never crossed the floor or never came, and `T` is drawn 2..8, so a `full` battery meets
#   it within its first rounds almost always -- which is exactly "dies before the first `RES`".
#
#   The fix belongs in `parallel.py` (fix the capacity, or expose a `prewarm`): until it
#   lands, `prewarm_verify_buffers` in the worker sends one real `verify` at T = spec_max,
#   **after** the load and after the healthy 5-token warm-up, so `_buf` grows on a line the
#   log names instead of inside the first measurement. Not **before** the load: a pre-load
#   collective of exactly this kind lost S31-7 (22/23 `DEVICE_LOST` on `barrier`) and S31-9
#   (rank1, before the weights). The prewarm's handler touches no device call, so failing
#   there costs a line and not a window -- the battery then fails where S31-10 failed, with
#   one named line in front of it. Nothing measured moves: no gate, threshold, seed, length
#   or timer of the battery changed (CPU: `test_the_prewarm_sizes_the_transport_buffers...`).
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
