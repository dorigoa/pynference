#!/usr/bin/env bash
# job: S32-3
# timeout: 70
# scopo: S32 passo 4, la parte che tocca l'utente — la speculazione n-gram usata dalle strade
#   vere (bench, chat HTTP, server OpenAI) sulle due GPU.
#
#   1. `bench/spec_bench.py` (C15): i 6 prompt golden di S29, 256 token, greedy, **nello
#      stesso processo e sullo stesso modello** token-uno-e-uno e con il drafter. È qui che il
#      "Fatto quando" della scheda si legge: `identical: true` su tutti e 6 (C12/C14 sul testo
#      vero), i tok/s delle due strade, il speedup, le bozze proposte/confermate. `--spec-k 3`
#      è ciò che la scheda fissa come default; la seconda corsa a `--spec-k 1` è un diagnostico
#      per lo stesso benched: con k=1 una bozza piena dà T = 2, sempre su grafo, mentre con
#      k=3 una bozza piena dà T = 4, cioè eager. Le due medie dicono a S33 dove stanno i gradi
#      di libertà (nota "k" nel report S32).
#   2. il server: reference greedy da `cli generate --chat` **senza** speculazione, poi
#      `pynference.server --spec ngram --spec-k 3` sulla porta 8090 e la suite D3
#      `tests/gpu/test_server_live.py` contro quel server: `/v1/chat/completions` deve dare lo
#      stesso testo della reference (C14 su HTTP), lo streaming lo stesso testo della risposta
#      non in streaming, `usage` coerente, `stop` funzionare, e il rank 0 deve fermarsi pulito.
#      Il log del server deve nominare la speculazione (`[pynference] speculation: ngram`),
#      altrimenti il server testato sarebbe quello di sempre.
#   3. canaro Gemma (C10) e 4. `pytest tests/gpu` per intero (livello short: anche la batteria
#      del grafo, nella sua versione corta). Era il job chiesto come S32-2: mai partito, e il
#      nome S32-2 serve alla ripetizione della batteria (2.4: un nome non si riusa), che deve
#      venire prima — senza un verdetto C12 verde il bench non ha nulla da misurare.
set -uo pipefail
OUT="$PYI_JOB_OUT"
M=/nvme/gguf/gemma-4/gemma-4-31B-it-Q8_0.gguf
PROMPT="Ciao! Presentati in due frasi."
fail=0
echo "== start $(date +%T)"

# 1. C15: the section's own contract, first, because it is the one that can say "no".
for K in 3 1; do
    tag=$([ "$K" = 3 ] && echo "the card's default" || echo "diagnostic: every full draft is T=2, a graph")
    echo "-- spec_bench --spec-k $K ($tag) start $(date +%T)"
    torchrun --standalone --nproc_per_node=2 bench/spec_bench.py -m "$M" \
        --spec ngram --spec-k "$K" -o "$OUT/spec-k$K.json" > "$OUT/spec-k$K.log" 2>&1
    rc=$?
    echo "== spec_bench k=$K exit $rc ($(date +%T))"
    grep -aE '"name"|"identical"|speedup|goal|TEXT DIFFERS|TOO LONG|not available' \
        "$OUT/spec-k$K.log" | tail -n 20
    [ "$rc" = 0 ] || { echo "!! spec_bench k=$K: a prompt was skipped or the two texts differ"; fail=1; }
done

# 2. the server: a greedy answer from the path that never saw a drafter, then the same answer
#    out of a server that verifies n-gram proposals.
torchrun --nproc_per_node=2 -m pynference.cli generate -m "$M" --chat \
    -p "$PROMPT" -n 64 --temp 0 --ctx 4096 > "$OUT/ref.txt" 2> "$OUT/ref.err"
echo "== ref exit $? ($(date +%T))"
[ -s "$OUT/ref.txt" ] || { echo "!! ref.txt vuoto"; tail -n 20 "$OUT/ref.err"; exit 1; }
wc -c "$OUT/ref.txt"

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
