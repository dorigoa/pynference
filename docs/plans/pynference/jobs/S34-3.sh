#!/usr/bin/env bash
# job: S34-3
# timeout: 95
# scopo: S34 passo 4 (la tabella della scheda) + ciò che il job S34-2 non ha misurato (passo 2).
#
#   A) i quattro bracci di `bench/spec_bench.py` (C15) sugli stessi 6 prompt golden di S32/S33,
#      256 token, greedy, `off` e il drafter **nello stesso processo e sullo stesso modello**
#      (è `tok_s_off` che fa da braccio `off`: la scheda lo chiede come termine di paragone, e
#      il bench lo misura comunque per ogni prompt, quindi niente quinta strada da correre):
#        ngram-k3          il drafter di S32, allo stesso k di S33: la riga di riferimento;
#        mtp-k3            la testa MTP di S33 a k=3, **fissata**: direttamente confrontabile
#                          con gli speedup che S33 ha pubblicato (stesso k, stessa strada);
#        mtp-adaptive-k3   la regola del passo 3 con lo **stesso tetto** (k ≤ 3): isola il
#                          effetto della regola, a parità di tetto;
#        mtp-adaptive-k7   la regola col tetto che `verify` permette (spec_max-1 = 7): è ciò
#                          che il chat/server otterrebbe chiedendo il blocco più lungo, ed è
#                          lì che il k deve salire sul codice e scendere sulla chat.
#      La testa gira su `--head auto` (la sua scelta: i kernel fusi catturati del passo 2), che
#      è la strada del chat; l'intestazione di ogni braccio dice quale. Ogni record porta
#      `k_mean`/`k_mode`/`k_range`: **il k usato medio per prompt**, contato in cicli e col
#      sonno a k=0 — è la colonna che rende leggibile la tabella (la pretesa della scheda è che
#      la profondità segua il testo, non l'opzione). Alla fine lo script stampa la tabella e le
#      due barre: media ≥ 1,50 e nessun prompt sotto **0,97×** con il controller (i numeri del
#      bench: `MEAN_GOAL`/`WORST_GOAL`), e **esce rosso** se il controller sta sotto 0,97 su un
#      prompt: è il "Fatto quando" della scheda, non un augurio.
#   B) la batteria del passo 2 (`tests/gpu/_mtp_step_worker.py`, 2 rank, `MTP_STEP_LEVEL=full`),
#      che S34-2 non ha mai finito: i suoi gruppi `STEP` (fuso e graph **guidati per passo**, con
#      l'`h_next` relativo) e `DRAFT` (i cicli di `MTPDrafter` col graph del target e quello della
#      testa che si alternano, `desync=0`, bozze dei due rank uguali) non hanno mai girato, e il
#      `TIME` è morto su un `pos` vecchio. I tre difetti erano del `worker` (catena che incatenava
#      solo il token; `pos` non riavvolto dopo il `decode`; `broadcast` con root diversi) e sono
#      corretti + coperti da tre gate CPU nuovi (`test_mtp_step_worker_gates.py`).
#   C) la via della suite (`tests/gpu/test_mtp_step_fast.py` a `short`): lanciatore, skip, firma
#      di trasporto — che in S34-2 si è impiccata due volte scambiando l'impiccamento per
#      trasporto; ora il fail stampa la coda del worker.
#   D) canaro (C10, `scripts/regress.sh gemma4` → `PASS`) e `pytest tests/gpu` a livello short:
#      `spec.py`, il ciclo speculativo e `TP.broadcast` sono codice condiviso, e questo job ci ha
#      messo dentro un controller che sceglie ad ogni ciclo.
#   Prewarm: nella batteria è il warm-up (5 token di `forward` + `empty_cache` per gruppo,
#   `_prewarm_spec_gather` prima di ogni capture); nel bench è la `--warmup 1` che scarta un giro
#   prima di misurarlo (la capture costa un giro intero). Un braccio che riporta la firma di
#   trasporto (OUT_OF_RESOURCES / caught std::exception / Timeout () **ritenta una volta** sola.
#   Nessun llama.cpp: la confronto di accettazione contro llama.cpp è già stata pagata in S33-1;
#   qui si misurano bracci nostri sullo stesso modello, e la correttezza è C12 dentro il bench.
set -uo pipefail
OUT="$PYI_JOB_OUT"
M=/nvme/gguf/gemma-4/gemma-4-31B-it-Q8_0.gguf
HEAD=/nvme/gguf/gemma-4/mtp-gemma-4-31B-it-Q8_0.gguf
NTOK=256
fail=0
echo "== start $(date +%T)"

# A) the four arms of the table. One torchrun per arm: the controller is one object for the
#    whole run (so its counters are cumulative and every record reads its own delta), which is
#    also what the chat and the server build -- an arm per process, never one process per arm.
arm () {                          # nome, argomenti del bench
  local name=$1 rc=1 try log
  shift
  for try in 1 2; do
    log="$OUT/bench-$name-$try.log"
    echo "-- spec_bench $name start $(date +%T)"
    torchrun --standalone --nproc_per_node=2 bench/spec_bench.py -m "$M" \
        --spec-draft-model "$HEAD" --max-tokens "$NTOK" --warmup 1 "$@" \
        -o "$OUT/$name.json" > "$log" 2>&1
    rc=$?
    echo "== spec_bench $name try $try exit $rc ($(date +%T))"
    cp "$log" "$OUT/bench-$name.log"
    grep -aE '^\[gemma|^\[spec_bench\]|^\{ Traceback|Error' "$log" | tail -n 40
    if [ "$rc" = 0 ]; then
      break
    fi
    tail -n 20 "$log"
    if ! grep -aq 'OUT_OF_RESOURCES\|caught std::exception\|Timeout (' "$log"; then
      echo "!! non e' la firma di trasporto: ritentare non servirebbe"
      break
    fi
    echo "!! firma di trasporto (S31/S33-2): niente misurato, ritento una volta ($(date +%T))"
  done
  [ "$rc" = 0 ] || fail=1
}

arm ngram-k3          --spec ngram --spec-k 3
arm mtp-k3            --spec mtp   --spec-k 3
arm mtp-adaptive-k3   --spec mtp   --spec-k 3 --adaptive
arm mtp-adaptive-k7   --spec mtp   --spec-k 7 --adaptive

python - "$OUT" <<'PY'
"""The S34 table: one row per prompt, one column per arm, and the k the arm used there.

The two bars are the card's "Fatto quando": mean >= 1.50x and **no prompt below 0.97x with
the controller** -- the bench's own MEAN_GOAL/WORST_GOAL, repeated here because a table that
does not read its own verdict out loud gets read wrong. Only the controller arms gate: a
drafter that loses on a text is a measurement, a controller that loses on a text is the thing
S34 exists to forbid."""
import json
import os
import sys

ARMS = (("ngram-k3", "n-gram k=3"),
        ("mtp-k3", "MTP k=3"),
        ("mtp-adaptive-k3", "MTP adattamento k<=3"),
        ("mtp-adaptive-k7", "MTP adattamento k<=7"))
MEAN_GOAL, WORST_GOAL = 1.5, 0.97            # bench/spec_bench.py: MEAN_GOAL, WORST_GOAL
out = sys.argv[1]
docs, missing = {}, []
for name, _ in ARMS:
    path = os.path.join(out, f"{name}.json")
    if os.path.exists(path):
        docs[name] = json.load(open(path, encoding="utf-8"))
    else:
        missing.append(name)
if missing:
    print(f"[tab] bracci senza JSON: {missing} -> niente tabella")
    raise SystemExit(1)

d0 = docs["ngram-k3"]
print(f"[tab] {d0['model']} decode {d0['decode']} ctx {d0['ctx']} max_tokens "
      f"{d0['max_tokens']} greedy {d0['greedy']} -- k medio per prompt contato in cicli "
      "(il sonno conta k=0), fra parentesi il k piu` usato")
print(f"[tab] {'prompt':14s} {'off tok/s':>10s} " +
      "  ".join(f"{label:>22s}" for _, label in ARMS))
rows = {name: {r["name"]: r for r in doc["prompts"]} for name, doc in docs.items()}
for name in [r["name"] for r in docs["ngram-k3"]["prompts"]]:
    cells, offs = [], []
    for key, _ in ARMS:
        r = rows[key].get(name)
        if r is None:
            cells.append("manca")
            continue
        if r.get("too_long"):
            cells.append("too long")
            continue
        offs.append(r["tok_s_off"])
        k = (f" k{r['k_mean']}({r['k_mode']})" if r.get("k_mean") is not None else "")
        cells.append(f"x{r['speedup']:.2f} {r['tok_s_on']:.1f}{k}")
    off = min(offs) if offs else float("nan")       # off is one arm read four times: show the
    print(f"[tab] {name:14s} {off:10.2f} " +      # slowest read of the four, never the flatter
          "  ".join(f"{c:>22s}" for c in cells))

print()
bad = []
for name, label in ARMS:
    recs = [r for r in docs[name]["prompts"] if r.get("speedup")]
    mean = sum(r["speedup"] for r in recs) / len(recs)
    worst = min(recs, key=lambda r: r["speedup"])
    same = sum(1 for r in recs if r["identical"])
    line = (f"[tab] {label:22s} mean x{mean:.2f} (goal {MEAN_GOAL:.2f}:"
            f" {'ok' if mean >= MEAN_GOAL else 'sotto'})"
            f"  worst x{worst['speedup']:.2f} ({worst['name']})"
            f"  identici {same}/{len(recs)}")
    if any(r.get("k_mean") is not None for r in recs):
        line += ("  k per prompt " +
                 " ".join(f"{r['name']}:{r['k_mean']}" for r in recs
                          if r.get("k_mean") is not None))
    print(line)
    if name.startswith("mtp-adaptive"):
        gate = [r for r in recs if r["speedup"] < WORST_GOAL]
        print(f"[tab]   barra della scheda, nessun prompt sotto {WORST_GOAL:.2f}x: "
              + ("ok" if not gate else "NO -> " + ", ".join(
                  f"{r['name']} x{r['speedup']:.2f}" for r in gate)))
        bad += gate
    n = [r for r in recs if not r["identical"]]
    if n:
        print(f"[tab]   testi diversi da off (C12): " + ", ".join(
            f"{r['name']} a {r['first_diff']} (gap {r['gap']})" for r in n))

lens = {name: [r.get("n_gen") for r in docs[name]["prompts"]] for name, _ in ARMS}
if len(set(map(tuple, lens.values()))) != 1:
    print(f"[tab] !! i bracci non hanno generato la stessa lunghezza: {lens}")
raise SystemExit(1 if bad else 0)
PY
rc=$?
echo "== table exit $rc ($(date +%T))"
[ "$rc" = 0 ] || { echo "!! il controller sta sotto 0,97x su almeno un prompt"; fail=1; }

# B) the battery the S34-2 window never finished: STEP guided per step, DRAFT on the device,
#    TIME with the cache rewound
batt () {                          # livello
  local lvl=$1 rc=1 try log
  for try in 1 2; do
    log="$OUT/mtp-step-$lvl-$try.log"
    MTP_STEP_LEVEL="$lvl" GEMMA_GGUF="$M" GEMMA_MTP_GGUF="$HEAD" \
        torchrun --standalone --nproc_per_node=2 tests/gpu/_mtp_step_worker.py \
        > "$log" 2>&1
    rc=$?
    echo "== battery $lvl (level=$lvl) try $try exit $rc ($(date +%T))"
    cp "$log" "$OUT/mtp-step-$lvl.log"
    grep -aE '^\[mtp-step\]|^STEP |^TABLE |^CHAIN |^TIME |^DRAFT |^REPLAY' "$log" | tail -n 160
    if [ "$rc" = 0 ]; then
      break
    fi
    tail -n 30 "$log"
    if ! grep -aq 'OUT_OF_RESOURCES\|caught std::exception' "$log"; then
      echo "!! non e' la firma di trasporto: ritentare non servirebbe"
      break
    fi
    echo "!! firma di trasporto (S31/S33-2): niente misurato, ritento una volta ($(date +%T))"
  done
  [ "$rc" = 0 ] || fail=1
}

batt full

# C) the suite's own path (what `pytest tests/gpu` runs): the launcher, the skip, the transport
#    signature. In S34-2 this hung twice and the launcher read the hang as transport.
for try in 1 2; do
  MTP_STEP_LEVEL=short GEMMA_GGUF="$M" GEMMA_MTP_GGUF="$HEAD" \
      python -m pytest -q tests/gpu/test_mtp_step_fast.py \
      > "$OUT/test-mtp-step-$try.log" 2>&1
  rc=$?
  echo "== suite launcher (level=short) try $try exit $rc ($(date +%T))"
  cp "$OUT/test-mtp-step-$try.log" "$OUT/test-mtp-step.log"
  tail -n 15 "$OUT/test-mtp-step-$try.log"
  [ "$rc" = 0 ] && break
  if ! grep -aq 'OUT_OF_RESOURCES\|caught std::exception\|backend failed or hung' \
       "$OUT/test-mtp-step-$try.log"; then
    echo "!! non e' la firma di trasporto: ritentare non servirebbe"
    break
  fi
  echo "!! firma di trasporto: ritento una volta ($(date +%T))"
done
[ "$rc" = 0 ] || fail=1

# D) Gemma regression (C10) and the whole GPU suite: spec.py, the speculative loop and
#    TP.broadcast are shared code, so the card is only green if the rest did not move
scripts/regress.sh gemma4 > "$OUT/canary.log" 2>&1
rc=$?
echo "== canary gemma4 exit $rc ($(date +%T))"
grep -vE "CCL_WARN|^W1" "$OUT/canary.log" | tail -n 14
grep -q "PASS" "$OUT/canary.log" || { echo "!! canary not PASS"; fail=1; }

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
exit "$fail"
