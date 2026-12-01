#!/usr/bin/env bash
# The arithmetic of a battery job's rerun loop, kept out of the job script so a CPU test can
# drive it with a table (tests/cpu/test_gemma_verify_flow.py). Sourcing this file defines the
# three numbers and the two functions below and does nothing else.
#
# Why it exists: job S31-9 lost ~55 minutes of a GPU window to its own guard. An attempt had
# died in 23 s (a collective, before the weights loaded), and the guard still costed a rerun
# of the seven lengths as `load + one watchdog phase per length` (120 + 480*7 = 3480 s),
# compared that with the 3277 s left in the budget, and stopped the reruns -- three reruns
# and a whole window, unused. A cost estimate has to look at what the attempt that just died
# actually did.

BUDGET_LOAD=120      # a fresh process: imports + model load (measured 15..49 s, with slack)
BUDGET_PHASE=480     # one length: the worker's PHASE_WATCHDOG, plus a margin
BUDGET_RESERVE=900   # the Gemma canary (~2 min) + `pytest tests/gpu` (~5 min), 2.9 wants both

# rerun_seconds <lengths missing> <RES lines the last attempt added> <its seconds>
rerun_seconds() {
    local n=$1 new=$2 elapsed=$3
    if [ "$new" -eq 0 ] && [ "$elapsed" -lt $(( BUDGET_LOAD + BUDGET_PHASE )) ]; then
        # Nothing was measured and the process died long before one phase could run: it died
        # at a fixed point (a collective, a wedged device), so the next process will die at
        # the same place, about as fast. Budget three such attempts, then stop: a fourth
        # identical process buys no information and no `RES` line.
        echo $(( 3 * (elapsed + 60) ))
    else
        # The attempt worked (or ran long): each missing length can cost a whole phase.
        echo $(( BUDGET_LOAD + BUDGET_PHASE * n ))
    fi
}

# fits <seconds left in the battery budget> <cost>   -> 0 if the rerun fits after the reserve
fits() { [ "$1" -ge $(( BUDGET_RESERVE + $2 )) ]; }
