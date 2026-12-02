#!/usr/bin/env bash
# job: S32-4
# timeout: 70
# scopo: S32 passo 4, ripetizione di S32-3 con due correzioni e una domanda in più.
#
#   S32-3 disse tre cose: il server e il canaro e la batteria GPU sono verdi (258 passati,
#   canaro PASS con ppl identica), la suite D3 non è partita (avevo lasciato in `ref.txt` le
#   righe del caricatore e i CCL_WARN che `tests/gpu/test_server_live.py` rifiuta — qui torna
#   lo stripping di S8-2), e tre prompt su sei escono diversi fra le due strade:
#   code-write a 114 con margine 0,0136 (e 0,0055 a k=1: la stessa off path non è
#   bit-stabile fra processi), summarize a 20 con 0,0151, json-extract a 91 con **0,1024**.
#   I primi due stanno dentro C12 (gap < 0,02); il terzo no, alla lettera.
#
#   `spec_bench` ora risponde alla domanda con due lettingture in più, tutte fuori misura:
#   1. `trace`: le due righe che hanno deciso lo split (top1, margine, logit, seconda) e
#      |drift| sul token che l'altra strada aveva scelto, passo per passo prima dello split.
#      S31 misurò che 1 ulp su un elemento di K del layer 0 diventa |d| 1,1-2,9 in 32 passi:
#      una curva che cresce con i blocchi accettati è quello, un salto solo allo split è un
#      token scelto male. `replay ok` dice che la rilettura ha rifatto la stessa risposta.
#   2. `--control-decode fused,torch`: lo stesso prompt, le stesse 256 token, **senza
#      drafter**, cambiato solo il percorso di decode. Se il testo si muove anche lì C12 non
#      lo può chiedere a `verify`; se resta identico, il colpevole è il percorso speculativo.
#   3. la suite D3 sul server con la reference ripulita, che è ciò che manca a "server ok".
#   Canaro e `pytest tests/gpu` tornano perché il verdetto della scheda (testo identico,
#   server ok, canaro PASS) deve stare in un solo job.
set -uo pipefail
OUT="$PYI_JOB_OUT"
M=/nvme/gguf/gemma-4/gemma-4-31B-it-Q8_0.gguf
PROMPT="Ciao! Presentati in due frasi."
fail=0
echo "== start $(date +%T)"

# 1. C15 with the two readings of a split. Still the contract that can say "no".
for K in 3 1; do
    tag=$([ "$K" = 3 ] && echo "the card's default" || echo "diagnostic: every full draft is T=2, a graph")
    echo "-- spec_bench --spec-k $K ($tag) start $(date +%T)"
    torchrun --standalone --nproc_per_node=2 bench/spec_bench.py -m "$M" \
        --spec ngram --spec-k "$K" -o "$OUT/spec-k$K.json" > "$OUT/spec-k$K.log" 2>&1
    rc=$?
    echo "== spec_bench k=$K exit $rc ($(date +%T))"
    grep -aE '"name"|"identical"|speedup|goal|TEXT DIFFERS|rows at|control|TOO LONG|not available' \
        "$OUT/spec-k$K.log" | tail -n 30
    [ "$rc" = 0 ] || { echo "!! spec_bench k=$K: a prompt was skipped or the two texts differ"; fail=1; }
done
# the control answers in one line each, out of the noise above
grep -a "\[control\]" "$OUT"/spec-k*.log || echo "!! no control line: no prompt split?"

# 2. the server: a greedy answer from the path that never saw a drafter, then the same answer
#    out of a server that verifies n-gram proposals. The loader progress and the CCL warnings
#    land on stdout and `test_server_live.py` refuses them (its own guard), so they are
#    stripped here as of S8-2 -- that strip was missing in S32-3 and the suite never ran.
torchrun --nproc_per_node=2 -m pynference.cli generate -m "$M" --chat \
    -p "$PROMPT" -n 64 --temp 0 --ctx 4096 > "$OUT/ref_raw.txt" 2> "$OUT/ref.err"
echo "== ref exit $? ($(date +%T))"
[ -s "$OUT/ref_raw.txt" ] || { echo "!! ref_raw.txt vuoto"; tail -n 20 "$OUT/ref.err"; exit 1; }
grep -v -E 'CCL_WARN|loaded [0-9]+/[0-9]+ layers' "$OUT/ref_raw.txt" > "$OUT/ref.txt"
echo "== ref righe $(grep -c . "$OUT/ref.txt"), $(wc -c < "$OUT/ref.txt") byte"

torchrun --nproc_per_node=2 -m pynference.server -m "$M" \
    --host 127.0.0.1 --port 8090 --ctx 4096 --spec ngram --spec-k 3 \
    > "$OUT/server.log" 2>&1 &
SERVER_PID=$!
echo "== server launcher pid $SERVER_PID ($(date +%T))"

stop_server() {   # SIGTERM on rank 0 only (the oldest child of the launcher), as in S8-1
    local r
    r=$(pgrep -o -P "$SERVER_PID" -f "pynference.server" || true)
    [ -n "$r" ] && kill -TERM "$r"
    wait "$SERVER_PID" 2>/dev/null
}

HEALTH=""
for i in $(seq 1 72); do
    HEALTH=$(curl -sf http://127.0.0.1:8090/health || true)
    [ -n "$HEALTH" ] && break
    kill -0 "$SERVER_PID" 2>/dev/null || { echo "!! server morto"; tail -n 30 "$OUT/server.log"; exit 1; }
    sleep 5
done
if [ -z "$HEALTH" ]; then echo "!! /health non pronto"; stop_server; tail -n 30 "$OUT/server.log"; exit 1; fi
echo "== health: $HEALTH ($(date +%T))"
grep -a "speculation" "$OUT/server.log" || { echo "!! the server never said it is speculative"; fail=1; }

PYI_SERVER_URL=http://127.0.0.1:8090 PYI_REF_FILE="$OUT/ref.txt" \
PYI_REF_PROMPT="$PROMPT" python -m pytest -q -rf --tb=line tests/gpu/test_server_live.py \
    > "$OUT/server-live.log" 2>&1
rc=$?
echo "== server live exit $rc ($(date +%T))"
tail -n 12 "$OUT/server-live.log"
# 5 passed is the D3 suite; a skip would be green for pytest and says nothing about a
# speculative server, so it counts as red for this job.
grep -q "5 passed" "$OUT/server-live.log" || { echo "!! the live server suite did not run 5/5"; fail=1; }

echo "== arresto server ($(date +%T))"
stop_server
echo "== server launcher exit $? ($(date +%T))"
echo "== 'server stopped cleanly' righe: $(grep -c "server stopped cleanly" "$OUT/server.log")"
tail -n 8 "$OUT/server.log" | grep -v -E "CCL_WARN|^W[0-9]"

# 3. Gemma regression (C10): nothing but speculation was added to this path
scripts/regress.sh gemma4 > "$OUT/canary.log" 2>&1
rc=$?
echo "== canary gemma4 exit $rc ($(date +%T))"
grep -vE "CCL_WARN|^W1" "$OUT/canary.log" | tail -n 14
grep -q "PASS" "$OUT/canary.log" || { echo "!! canary not PASS"; fail=1; }

# 4. the whole GPU suite, short levels (the graph battery of S32-1 included)
export GEMMA_VERIFY_LEVEL=short
python -m pytest -q -rf --tb=line tests/gpu > "$OUT/pytest-gpu.log" 2>&1
rc=$?
echo "== tests/gpu exit $rc ($(date +%T))"
grep -E "^(FAILED|ERROR)" "$OUT/pytest-gpu.log" | head -n 40
tail -n 4 "$OUT/pytest-gpu.log"
[ "$rc" = 0 ] || fail=1

uptime
ls -l "$OUT"
echo "== end $(date +%T) job_rc=$fail"
exit $fail
