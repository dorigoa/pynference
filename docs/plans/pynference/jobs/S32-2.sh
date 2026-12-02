#!/usr/bin/env bash
# job: S32-2
# timeout: 45
# scopo: S32 passo 4, la ripetizione della batteria di S32-1 dopo le sue due correzioni. **Le
#   misure non cambiano**: stessi verdetti prima dei millisecondi, stesse cinque lunghezze,
#   stessi tre casi, stessi TIME (2, 3, 4, 8), stessa ripresa, stesso budget, stesso summary.
#   Cambia solo ciò che il primo tentativo ha trovato rosso (report S32, tabella "Job GPU"):
#
#   1. `gemma4.py` — le righe di `last_hidden` che un replay lascia sono del grafo che le ha
#      catturate, e vanno puntate di nuovo dopo ogni replay: `verify` ora tiene `_vgraph_hidden`
#      (una riga per larghezza, inchiodata alla cattura) e `_graph_hidden` per `decode`. S32-1
#      diede 15/15 RES rosse **solo** su `hidden` — righe del blocco bit-esatte, hidden lontano
#      6e+01..2e+02 — perché `last_hidden` restava il buffer dell'ultimo grafo catturato.
#   2. `_gemma_verify_graph_worker.py` — il caso riempito (T2 sul grafo da 3) è ora gateato
#      come S31 ha insegnato: C12 severo al passo subito dietro il blocco (dove cade una riga
#      di ring non restituita) e `token_gate` sui passi che seguono, perché lì la stessa math
#      è tassellata più larga e 32 passi amplificano l'arrotondamento (S31 lo misurò come
#      `drift` e smise di gatearlo per passo). S32-1 lo diede rosso su `C12 step…` con i token
#      mai divergenti.
#
#   Le due correzioni sono coperte su CPU da `tests/cpu/test_gemma_verify_graph.py` (stub con i
#   buffer dei grafi, e gli AST che leggono l'ordine delle puntate) e dai due gate separati in
#   `tests/cpu/test_gemma_graph_battery.py`; suite CPU verde a 838 passati.
#
#   `AGOUT` e la scelta di `_pick_verify_graph` vicino a `max_ctx` restano: la riga 1 tocca il
#   trasporto, che le due correzioni non toccano ma che nessun test CPU può toccare.
set -uo pipefail
OUT="$PYI_JOB_OUT"
LOG="$OUT/gemma-graph.log"
LEN_ALL="5 1020 1023 1024 1500"
LOAD=180                           # imports + 60 GB of weights, with slack
PER_LEN=150                        # one length: 3 cases x (2 prefills + 2 verify + 32 steps)
RESERVE=120                        # the summary of this job: there is nothing else to run
END=$(( $(date +%s) + 1800 ))
fail=0
echo "== start $(date +%T), battery budget $(( (END - $(date +%s)) / 60 )) min"

# 0. is the device alive at all? one process, one small tensor per device, no collectives:
#    the pre-load collectives of S31-7/S31-9 are exactly what must not be tested this way.
timeout 180 python -c "import torch
n = torch.xpu.device_count()
print('devices', n, [float(torch.zeros(1 << 20, device=f'xpu:{i}').sum()) for i in range(n)])" \
    > "$OUT/preflight.log" 2>&1
echo "== preflight exit $? ($(date +%T)): $(tail -n 1 "$OUT/preflight.log")"

run() {                              # run <outer-timeout-s> <lengths or "" for the worker's own set>
    local t0 before rc
    t0=$(date +%s)
    before=$(grep -ac '^RES ' "$LOG")
    echo "-- battery lengths='${2:-default(all 5)}' start $(date +%T)"
    GEMMA_VERIFY_LEVEL=full GEMMA_GRAPH_LENGTHS="${2:-}" timeout "$1" \
        torchrun --standalone --nproc_per_node=2 \
        tests/gpu/_gemma_verify_graph_worker.py >> "$LOG" 2>&1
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

# 1. the battery, full level: one process for the five lengths (one model load), then one
#    process per attempt carrying only the lengths still missing.
: > "$LOG"
run 1200 ""
for try in 1 2 3; do
    missing=$(missing_of)
    [ -n "$missing" ] || break
    n=$(echo "$missing" | wc -w)
    if [ "$RAN_NEW" -eq 0 ] && [ "$RAN_SECS" -lt $(( LOAD + PER_LEN )) ]; then
        cost=$(( 3 * (RAN_SECS + 60) ))     # it died at a fixed point: three such attempts
    else
        cost=$(( LOAD + PER_LEN * n ))
    fi
    left=$(( END - $(date +%s) ))
    echo "== no result for: $missing (rerun ${try}/3, cost ${cost}s, ${left}s left, $(date +%T))"
    grep -aE "oneccl|UR_RESULT|Timeout \(|Error" "$LOG" | tail -n 4
    if [ "$left" -lt $(( RESERVE + cost )) ]; then
        echo "== a rerun would cost ${cost}s, ${left}s left (${RESERVE}s reserved): stopping" \
             " the reruns ($(date +%T))"
        break
    fi
    t=$(( left - RESERVE )); [ "$t" -gt 1200 ] && t=1200
    run "$t" "$missing"
    sleep 10
done
for L in $(missing_of); do echo "== NO RESULT for len $L"; fail=1; done

# 2. this job's summary. The exit code follows the **verdict lines**, not just the missing
#    lengths (S31-13: a window that ran everything and failed a gate wrote job_rc=0), and
#    every rank prints a line of its own, so at least two of them must say OK (one pair per
#    attempt) -- a rank that died says so with `FAILED` instead, and that is a red job even if
#    rank 0 was all green.
CAP=$(grep -ac '^CAPTURE T=' "$LOG"); ST=$(grep -ac '^STATIC ' "$LOG")
RES=$(grep -ac '^RES ' "$LOG"); ALLOK=$(grep -ac '^ALL OK' "$LOG")
BAD=$(grep -aE '^(CAPTURE|STATIC|RES) ' "$LOG" | grep -acE 'WRONG|C12')
RANKOK=$(grep -ac 'capture, static, C12 all OK' "$LOG"); RANKBAD=$(grep -ac 'FAILED (' "$LOG")
echo "== CAPTURE $CAP (of 4: T2, T3, T4, T8) STATIC $ST RES $RES (of 15: 5 lengths x 3 cases)"
echo "== ALL OK: $ALLOK attempt(s), red lines: $BAD, ranks OK: $RANKOK, ranks FAILED: $RANKBAD"
if [ "$BAD" != 0 ] || [ "$RANKBAD" != 0 ] || [ "$RANKOK" -lt 2 ] || [ "$ALLOK" = 0 ]; then
    echo "== a gate failed (or a rank did not report): the job is red"
    grep -aE '^(CAPTURE|STATIC|RES) .*(WRONG|C12)|^AGOUT .*(WRONG|moved)|FAILED \(' "$LOG" | head -n 30
    fail=1
fi
# The `hidden` column, informationally: the gate is the worker's own (`DLIM` on the block's
# hidden rows, and the RES verdict), but S32-1 is the reason this line exists -- it was the
# distribution of that column that said "the reference is wrong", not "the graph is".
grep -ao 'hidden [0-9.e+-]*' "$LOG" | awk '{print $2}' | sort -g |
    awk '{v[NR]=$1} END {if (NR) printf "== hidden delle %d RES: min %s, mediana %s, max %s (DLIM 2e-02, non è un gate)\n", NR, v[1], v[int((NR+1)/2)], v[NR]}'
grep -aE '^\[gvg\]|^CAPTURE |^STATIC |^AGOUT |^RES |^TIME |^ALL OK|Timeout \(' "$LOG" | head -n 120
grep -aE "Traceback|Error|error:" "$LOG" | tail -n 12
echo "== battery summary: $(( $(echo "$LEN_ALL" | wc -w) - $(missing_of | wc -w) )) of 5 lengths" \
     "reported, $RES RES lines, $(grep -ac '^TIME ' "$LOG") TIME lines ($(date +%T))"

uptime
ls -l "$OUT"
echo "== end $(date +%T) job_rc=$fail"
exit $fail
