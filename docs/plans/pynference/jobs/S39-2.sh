#!/usr/bin/env bash
# job: S39-2
# timeout: 105
# scopo: S39 passo 2 (la tabella `spec_bench`, che S39-1 NON ha misurato) e passo 3 (il server
#   `--spec auto` chiesto come lo chiede un client OpenAI), più le due prove di 2.9.2 (canaro
#   Gemma C10 + `pytest tests/gpu`) nello stesso job, così l'ultimo job della sezione le ha già
#   verdi entrambe.
#
#   Cosa riprende (log `jobs/S39-1.log`, exit 124): `regress.sh gemma4` PASS, `regress.sh
#   qwen35-27b` PASS, gate C8 di gpt-oss e q4exp PASS. Sono verdi e scritti, e non si ripetono
#   qui: S39-2 riparte dal primo pezzo che manca. Il job è morto al **primo** braccio del bench:
#   `UR_RESULT_ERROR_DEVICE_LOST` su rank1 al prompt 3 di 6 (`summarize`, warmup di `off`, t+135 s
#   = la firma di trasporto di S29/S31 su un `forward` multi-token), e l'`arm` di S39-1 non aveva
#   `timeout` sul `torchrun`: il braccio impallato ha mangiato 101 dei 115 minuti, gli altri tre
#   bracci, la tabella e `tests/gpu` non sono mai partiti. La forma è quella di S29-3/S36-6:
#   ogni `torchrun` col suo `timeout -k`, un budget a orologio con riserva dichiarata (un braccio
#   saltato viene gridato, mai taciuto), `--watch 120` per lasciare righe da leggere se si
#   impalla di nuovo, e la firma di trasporto allargata a `UR_RESULT_ERROR` (in S36-6) così il
#   ritentativo scatta anche su DEVICE_LOST.
#
#   0) **canaro Gemma (C10) per primo**: è la sanità dei due dispositivi in questa finestra —
#      l'ultima si è aperta su un DEVICE_LOST — ed è una delle due prove di 2.9.2. Un rosso qui
#      non ferma il job (i numeri sotto sono comunque la misura che il passo 4 cita): alza
#      `job_rc`, e il canaro torna comunque in coda con la suite.
#   A) i **quattro bracci di `spec_bench` su gemma4**, gli stessi di S34-3 (ngram k3, MTP k3
#      fisso, MTP con adattamento k<=3, MTP con adattamento k<=7), 6 prompt golden, 256 token,
#      greedy, `off` e drafter nello stesso processo: è la tabella che il passo 4 mette in
#      README/models.md sulla versione finale del codice. Niente bracci speculativi su qwen35
#      (S36, decisione C) e niente sui MoE (nessun `spec_max`, S38). Un ritentativo per braccio
#      solo sulla firma di trasporto.
#   B) **il server con `--spec auto`** (gemma4): reference greedy da `cli generate --chat` senza
#      drafter, poi `pynference.server --spec auto`, poi (B1) la suite D3 `test_server_live.py`
#      (5 passati pretesi, come S32-4) e (B2) `bench/spec_server_probe.py`, il client nuovo del
#      passo 3: streaming e non, stop string, `max_tokens`, temperatura, due richieste di fila, e
#      la pretesa che il log nomini `speculation: mtp` — `auto` su gemma4 risolve a mtp perché il
#      file del capo c'è (`--spec-draft-model` default).
#   C) **`--spec auto` su qwen35**: deve dire "continuing without speculation" e servire lo stesso
#      (S36 C è la motivo, 3.4 vieta che lo decida un orologio). Sono due righe di HTTP in linea,
#      non il probe: il confronto con una reference costerebbe un secondo caricamento del 27B, e
#      qui si guarda la decisione di `auto`, non il testo. Saltato (gridato) se il budget non
#      basta: non è una pretesa della scheda.
#   D) `pytest tests/gpu` a `GEMMA_VERIFY_LEVEL=short` per ultima: `--spec auto`, il probe e i
#      bracci toccano codice condiviso, ed è la seconda prova di 2.9.2.
# Nessun llama.cpp: la gate C8 di S39-1 usa i `ref_probs.json` golden, e l'accettazione contro
# llama.cpp è già pagata in S33-1.
set -uo pipefail
OUT="$PYI_JOB_OUT"
mkdir -p "$OUT"
MG=/nvme/gguf/gemma-4/gemma-4-31B-it-Q8_0.gguf
MH=/nvme/gguf/gemma-4/mtp-gemma-4-31B-it-Q8_0.gguf
MQ=/nvme/Strata-data/models/unsloth-UD-IQ4_XS-v31/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf
PROMPT="Ciao! Presentati in due frasi."       # the D3 prompt of S8-1/S32-4: same reference
SIG='OUT_OF_RESOURCES\|caught std::exception\|UR_RESULT_ERROR\|Timeout ('
JOB_TIMEOUT=105
ARM_CAP=900            # one arm: 6 prompts x (warmup + off + on) + controls. S34-3: 4m27s-5m41s
RESERVE_A=2100         # B + C + D + slack, kept free before the arms start
RESERVE_B=1500         # C + D + slack, kept free when the server phase starts
START=$(date +%s)
fail=0
rc_g=- rc_tab=- rc_ref=- rc_d3=- rc_probe=- rc_q4=- rc_gpu=-   # one per phase, for the summary
CANARY_LOG=$OUT/canary.log
echo "== start $(date +%T) (deadline $(( JOB_TIMEOUT )) min)"
uptime

left() { echo $(( START + JOB_TIMEOUT * 60 - $(date +%s) )); }
clean() { grep -a -v -E "CCL_WARN|^W1|UserWarning|warn|stage.copy_" "$1"; }

# ---- 0) canary Gemma (C10): the window's health, and 2.9.2's first proof ---------------------
timeout 900 bash scripts/regress.sh gemma4 > "$OUT/canary.log" 2>&1
rc_g=$?
if [ $rc_g -ne 0 ]; then
  echo "== canary gemma4 exit $rc_g ($(date +%T)) try 1 — ritento (finestra?)"
  sleep 20
  CANARY_LOG=$OUT/canary2.log
  timeout 900 bash scripts/regress.sh gemma4 > "$CANARY_LOG" 2>&1
  rc_g=$?
fi
echo "== canary gemma4 exit $rc_g ($(date +%T)) (atteso 0 = canaro + C10)"
clean "$CANARY_LOG" | grep -aE "max \|dp\||ppl: baseline|PASS|FAIL" | tail -n 8
[ $rc_g -eq 0 ] || { echo "!! canaro rosso: i numeri sotto restano la misura, ma job_rc=1"; fail=1; }

# ---- A) the four arms of the table (step 2's measurement) -------------------------------------
arm () {                          # nome, argomenti del bench
  local name=$1 rc=1 try log
  shift
  for try in 1 2; do
    if [ "$(left)" -lt $(( ARM_CAP + RESERVE_A )) ]; then
      echo "!! $name: saltato, restano $(left)s sotto il cappello ($(date +%T))"
      rc=124
      break
    fi
    log="$OUT/bench-$name-$try.log"
    echo "-- spec_bench $name start $(date +%T) (timeout $ARM_CAP, restano $(left)s)"
    timeout -k 60 "$ARM_CAP" torchrun --standalone --nproc_per_node=2 bench/spec_bench.py \
        -m "$MG" --spec-draft-model "$MH" --max-tokens 256 --warmup 1 --watch 120 "$@" \
        -o "$OUT/$name.json" > "$log" 2>&1
    rc=$?
    echo "== spec_bench $name try $try exit $rc ($(date +%T))"
    cp "$log" "$OUT/bench-$name.log"
    grep -aE '^\[gemma|^\[spec_bench\]|^\{ Traceback|Error' "$log" | tail -n 40
    if [ "$rc" = 0 ]; then
      break
    fi
    tail -n 20 "$log"
    if ! grep -aq "$SIG" "$log"; then
      echo "!! non e' la firma di trasporto: ritentare non servirebbe"
      break
    fi
    echo "!! firma di trasporto (S29/S31/S36-6): niente misurato, ritento una volta ($(date +%T))"
    sleep 20
  done
  [ "$rc" = 0 ] || fail=1
}

arm ngram-k3          --spec ngram --spec-k 3
arm mtp-k3            --spec mtp   --spec-k 3
arm mtp-adaptive-k3   --spec mtp   --spec-k 3 --adaptive
arm mtp-adaptive-k7   --spec mtp   --spec-k 7 --adaptive

python - "$OUT" <<'PY'
"""The S39 table from the bench JSONs: one row per arm (mean, worst, identical).

Read-only over the four JSONs; the goals line is printed per arm but does NOT
gate here (C15: goals, not blocking — the same arms' gate was S34's card). What
this prints is what step 4's README/models.md table cites on the final code, so
a missing or unreadable JSON is the failure here."""
import json
import os
import sys

ARMS = ("ngram-k3", "mtp-k3", "mtp-adaptive-k3", "mtp-adaptive-k7")
out = sys.argv[1]
bad = 0
for name in ARMS:
    path = os.path.join(out, f"{name}.json")
    try:
        doc = json.load(open(path, encoding="utf-8"))
    except OSError as exc:
        print(f"[tab] {name}: {exc}")
        bad = 1
        continue
    recs = [r for r in doc["prompts"] if r.get("speedup")]
    if len(recs) < len(doc["prompts"]):
        bad = 1
    mean = sum(r["speedup"] for r in recs) / len(recs)
    worst = min(recs, key=lambda r: r["speedup"])
    same = sum(1 for r in recs if r["identical"])
    diff = [f"{r['name']}@{r['first_diff']}(gap {r['gap']})"
            for r in recs if r.get("speedup") and not r["identical"]]
    print(f"[tab] {name:16s} mean x{mean:.2f}  worst x{worst['speedup']:.2f} "
          f"({worst['name']})  identici {same}/{len(recs)}  off "
          f"{min(r['tok_s_off'] for r in recs):.1f}-{max(r['tok_s_off'] for r in recs):.1f} tok/s")
    if diff:
        print(f"[tab]   testi diversi da off (C12): " + ", ".join(diff))
raise SystemExit(bad)
PY
rc_tab=$?
echo "== spec_bench table exit $rc_tab ($(date +%T))"
[ $rc_tab -eq 0 ] || fail=1

# ---- B) the server with --spec auto, asked like an OpenAI client (step 3) ---------------------
server_up () {                    # launcher pid, log -> prints health on stdout, dies on stderr
  local pid=$1 log=$2 i h=""
  for i in $(seq 1 90); do
    h=$(curl -sf "http://127.0.0.1:${PORT}/health" || true)
    [ -n "$h" ] && { echo "$h"; return 0; }
    kill -0 "$pid" 2>/dev/null || { echo "!! server morto" >&2; tail -n 30 "$log" >&2; return 1; }
    sleep 5
  done
  echo "!! /health non pronto" >&2; tail -n 30 "$log" >&2; return 1
}
stop_server () {                  # SIGTERM on rank 0 only, as in S8-1/S32-4
  local pid=$1 r
  r=$(pgrep -o -P "$pid" -f "$2" || true)
  [ -n "$r" ] && kill -TERM "$r"
  wait "$pid" 2>/dev/null
}

PORT=8090
if [ "$(left)" -lt 1200 ]; then
  echo "!! fase B saltata per budget: restano $(left)s ($(date +%T)) — il passo 3 NON è provato"
  fail=1
else
timeout 900 torchrun --nproc_per_node=2 -m pynference.cli generate -m "$MG" --chat \
    -p "$PROMPT" -n 64 --temp 0 --ctx 4096 > "$OUT/ref_raw.txt" 2> "$OUT/ref.err"
rc_ref=$?
echo "== ref exit $rc_ref ($(date +%T))"
grep -v -E 'CCL_WARN|loaded [0-9]+/[0-9]+ layers' "$OUT/ref_raw.txt" > "$OUT/ref.txt" 2>/dev/null
echo "== ref righe $(grep -c . "$OUT/ref.txt"), $(wc -c < "$OUT/ref.txt") byte"
if [ "$(wc -c < "$OUT/ref.txt")" -lt 20 ]; then
  echo "!! ref.txt vuoto: la fase B è saltata ($(date +%T))"; fail=1
else
  torchrun --nproc_per_node=2 -m pynference.server -m "$MG" \
      --host 127.0.0.1 --port 8090 --ctx 4096 --spec auto \
      > "$OUT/server.log" 2>&1 &
  SPID=$!
  echo "== server launcher pid $SPID ($(date +%T))"
  H=$(server_up "$SPID" "$OUT/server.log") || { echo "!! server up fallito"; fail=1; H=""; }
  if [ -n "$H" ]; then
    echo "== health: $H ($(date +%T))"
    clean "$OUT/server.log" | grep -aE "speculation|auto" | head -n 5

    PYI_SERVER_URL=http://127.0.0.1:8090 PYI_REF_FILE="$OUT/ref.txt" \
    PYI_REF_PROMPT="$PROMPT" timeout 900 python -m pytest -q -rf --tb=line \
        tests/gpu/test_server_live.py > "$OUT/server-live.log" 2>&1
    rc_d3=$?
    echo "== server live exit $rc_d3 ($(date +%T)) (attesi 5 passati)"
    tail -n 8 "$OUT/server-live.log"
    grep -q "5 passed" "$OUT/server-live.log" || { echo "!! la suite D3 non ha girato 5/5"; fail=1; }

    timeout 900 python bench/spec_server_probe.py --url http://127.0.0.1:8090 \
        --ref-file "$OUT/ref.txt" --prompt "$PROMPT" --n 64 \
        --expect-spec mtp --server-log "$OUT/server.log" > "$OUT/probe.log" 2>&1
    rc_probe=$?
    echo "== probe exit $rc_probe ($(date +%T)) (atteso 0)"
    grep -aE '^\[probe\]' "$OUT/probe.log" | head -n 40
    [ $rc_probe -eq 0 ] || { echo "!! il probe del passo 3 è rosso"; fail=1; }

    echo "== arresto server ($(date +%T))"
    stop_server "$SPID" "pynference.server"
    echo "== 'server stopped cleanly' righe: $(grep -c 'server stopped cleanly' "$OUT/server.log")"
    clean "$OUT/server.log" | tail -n 8
  fi
fi
fi

# ---- C) --spec auto on qwen35: off, with a word about it, and still serving -------------------
if [ "$(left)" -lt 1200 ]; then
  echo "!! qwen35 --spec auto saltato: restano $(left)s ($(date +%T)) — non è una pretesa della scheda"
else
  PORT=8091
  torchrun --nproc_per_node=2 -m pynference.server -m "$MQ" \
      --host 127.0.0.1 --port 8091 --ctx 4096 --spec auto \
      > "$OUT/server_q4exp.log" 2>&1 &
  QPID=$!
  echo "== qwen35 server launcher pid $QPID ($(date +%T))"
  H=$(server_up "$QPID" "$OUT/server_q4exp.log") || { echo "!! qwen35 server up fallito"; fail=1; H=""; }
  if [ -n "$H" ]; then
    echo "== health: $H ($(date +%T))"
    python - "$PROMPT" <<'PY'
"""Two greedy requests, back to back, and what they say: `--spec auto` on qwen35
must not open a speculative cycle (S36 C) and must still answer the same twice."""
import json
import sys
import urllib.request

prompt = sys.argv[1]
body = {"messages": [{"role": "user", "content": prompt}],
        "temperature": 0, "max_tokens": 32}


def post(body):
    req = urllib.request.Request("http://127.0.0.1:8091/v1/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())


texts = []
for i in (1, 2):
    b = post(body)
    texts.append(b["choices"][0]["message"]["content"])
    print(f"[q4spec] request {i}: {b['usage']['completion_tokens']} tok "
          f"finish={b['choices'][0]['finish_reason']} "
          f"{texts[-1][:60]!r}")
print("[q4spec] two-in-a-row", "ok" if texts[0] == texts[1] and texts[0].strip() else "FAIL")
raise SystemExit(0 if texts[0] == texts[1] and texts[0].strip() else 1)
PY
    rc_q4=$?
    echo "== qwen35 due richieste exit $rc_q4 ($(date +%T))"
    clean "$OUT/server_q4exp.log" | grep -aE "speculation|auto" | head -n 5
    grep -aq "without speculation" "$OUT/server_q4exp.log" \
        || { echo "!! auto non ha detto che prosegue senza speculazione"; rc_q4=1; }
    grep -aq "speculation: " "$OUT/server_q4exp.log" \
        && { echo "!! auto ha acceso un drafter su qwen35 (S36 C)"; rc_q4=1; }
    [ $rc_q4 -eq 0 ] || fail=1
    echo "== arresto qwen35 server ($(date +%T))"
    stop_server "$QPID" "pynference.server"
    echo "== 'server stopped cleanly' righe: $(grep -c 'server stopped cleanly' "$OUT/server_q4exp.log")"
  else
    stop_server "$QPID" "pynference.server"
  fi
fi

# ---- D) the whole GPU suite, short levels: 2.9.2's second proof -------------------------------
if [ "$(left)" -lt 600 ]; then
  echo "!! tests/gpu saltata: restano $(left)s ($(date +%T)) — 2.9.2 non è soddisfatta"; fail=1
else
  GEMMA_VERIFY_LEVEL=short timeout 1800 python -m pytest -q -rf --tb=line tests/gpu \
      > "$OUT/pytest-gpu.log" 2>&1
  rc_gpu=$?
  echo "== tests/gpu exit $rc_gpu ($(date +%T)) (atteso 0)"
  grep -E "^(FAILED|ERROR)" "$OUT/pytest-gpu.log" | head -n 40
  tail -n 4 "$OUT/pytest-gpu.log"
  [ $rc_gpu -eq 0 ] || fail=1
fi

uptime
ls -l "$OUT"
echo "== summary: canary=$rc_g table=$rc_tab ref=$rc_ref d3=$rc_d3 probe=$rc_probe " \
     "q4=$rc_q4 gpu=$rc_gpu left=$(left)s job_rc=$fail ($(date +%T))"
echo "== end $(date +%T) job_rc=$fail"
exit "$fail"
