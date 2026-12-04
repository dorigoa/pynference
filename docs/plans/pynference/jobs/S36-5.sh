#!/usr/bin/env bash
# job: S36-5
# timeout: 110
# scopo: S36 passo 4, **quinta** esecuzione. La decisione chiesta a fine S36-4 è arrivata ed è
#   la A: «la sequenza del bench, poi la tabella». La sequenza però non viene replicata dentro
#   il localizzatore -- una replica verde prova meno della cosa stessa, e il localizzatore di
#   S36-4 ha già risposto: **il ciclo gira** (`blocks 3, drafted 9, accepted 5, desync 0`, 78 s)
#   nello stesso job in cui i bracci del bench si fermavano alla **prima** `verify` del **primo**
#   ciclo, per la terza volta (S36-1, S36-3, S36-4). Ciò che resta da misurare è il bench,
#   quindi è il bench che viene strumentato: `--instrument` (commit 977d16b) stampa una riga
#   **prima** di ogni `forward`/`verify`/`rollback`/`draft`/`accept` e un `synchronize()` +
#   `done` **dopo**, con un contatore numerato per chiamata e il numero del rank su ogni riga.
#   L'operazione che non torna è l'unica riga senza `done`, e le due sequenze si leggono a
#   fianco. Costa un round trip host per chiamata: per questo il braccio strumentato è una
#   **diagnostica** -- marcata nell'header del run e nel JSON (`instrumented: true`), e infatti
#   `table.py` non lo legge -- testo e contatori sono quelli del bench, il tok/s no.
#   0) **gate CPU** invariato (verde su questo albero il 2026-12-04: **1044 passati / 53
#      saltati** in 62 s, dentro i due test nuovi di `--instrument`).
#   A0) localizzatore `short` di S36-4, ma per un motivo diverso e col **costo misurato** (81 s
#       in S36-4, non i 6 minuti stimati): se i due dispositivi sono malati oggi, il braccio
#       strumentato lo direbbe per la ragione sbagliata.
#   A) **braccio strumentato**: le bandiere identiche della riga della scheda (`--spec mtp`,
#       `--spec-k 3`, `--decode graph`, `--max-tokens 256`, `--warmup 1`, `--watch 120`) su
#       `prompts-diag.json` (i primi 2 golden) e **a 256 token, non a 32**: le due differenze
#       che il localizzatore non copre sono i 256 passi e il cammino `graph` (il livello
#       `short` non esegue `graph-decode` e si ferma a 8 token), quindi una diagnostica corta
#       non le coprirebbe nemmeno lei. Cappello 900 s.
#   B) `mtp-k3` **senza** strumentazione: è la riga della scheda, e qui fa anche da **gate** ai
#       cinque bracci che restano. In S36-4 tre bracci già morti hanno bruciato 45 minuti mentre
#       due bracci venivano dichiarati saltati per budget: se questa riga si ferma ancora, gli
#       altri cinque non vengono provati (dichiarati, `fail=1`) e la finestra va a D/E/F.
#   C) i cinque bracci restanti della tabella (ordine della scheda, `left()` a budget).
#   D) tabella con barra 0,97x + llama.cpp `--spec-type draft-mtp` + confronto 0,85x (invariati:
#      girano anche se i bracci saltano, la referencia serve alla prossima esecuzione);
#      E) `regress.sh qwen35-27b`; F) canaro `gemma4` + `pytest -q tests/gpu` con
#      `GEMMA_VERIFY_LEVEL=short`, `QWEN_VERIFY_LEVEL=short` e `QWEN_SPEC_LEVEL=short`.
#   Due tagli di budget, entrambi con i numeri dietro. `headmem` **non gira**: 16,0 MB/rank
#   confermati identici in S36-1, S36-3 e S36-4 sullo stesso file e lo stesso `--ctx 8192`, e
#   ripeterlo per la quarta volta toglie minuti alla domanda vera. `RESERVE` scende 45 -> **30**
#   minuti: D+E+F in S36-4 sono costati **16m42s** (tabella 0 s, llama.cpp 2m49s, compare 2 s,
#   regress 1m08s, canaro 1m54s, `tests/gpu` 10m49s), e i 45 di S36-4 coprivano un localizzatore
#   da 6 minuti che quel job ha misurato in 81 s.
#   Un braccio con la firma di trasporto (OUT_OF_RESOURCES / DEVICE_LOST / caught std::exception
#   / `Timeout (`) ritenta una volta sola; un rosso vero no.
#   Nulla fuori da `$PYI_JOB_OUT`.
set -uo pipefail
OUT="$PYI_JOB_OUT"
M=/nvme/gguf/qwen3.8/Qwen3.8-27B-Q8_0.gguf
LL=${PYI_LLAMA:-/opt/llama.cpp}
REF=docs/plans/pynference/tools/llama_ref.sh
PORT=8091
NMAX=3
NTOK=256
SIG='OUT_OF_RESOURCES\|caught std::exception\|UR_RESULT_ERROR\|Timeout ('
START=$(date +%s)
DEADLINE=$(( START + 108 * 60 ))      # the job's own `timeout` is 110: 2 min of slack
RESERVE=$(( 30 * 60 ))                # D + E + F must fit even if the arms eat everything.
                                      # S36-4 measured that block at 16m42s (tabella 0s,
                                      # llama.cpp 2m49s, compare 2s, regress 1m08s, canary
                                      # 1m54s, tests/gpu 10m49s), so 30 covers it with room
                                      # for one device retry inside the suite; S36-4's 45 was
                                      # for a 6-minute localizer that measured 81s.
ARM_CAP=1500                          # one arm's own ceiling: S36-1 gave 1200 and they were not
                                      # enough for a 4-row `verify` on this model (see header)
DIAG_TMO=900                          # the instrumented arm's ceiling: it is the answer this
                                      # window is asked for, so it is bounded and it runs first
fail=0
echo "== start $(date +%T) (deadline $(date -d "@$DEADLINE" +%T 2>/dev/null || echo +108m))"
python -c 'import torch; print("[env] torch", torch.__version__, "xpu devices",
           torch.xpu.device_count())' 2>&1 | tail -n 2

# 0) the CPU gate, GPUs hidden: the same command, host and environment `scripts/cpu.sh` runs
#    (1042 passed / 53 skipped here, minutes before this job was written), kept because the
#    rule of 2.4 is that a window is not a place to discover an import error -- and because
#    S36-2 is the proof that it catches the real thing in a minute. `-x`: the first failure is
#    the one to read, and the arms below would not be believed anyway.
echo "-- cpu gate start $(date +%T)"
ZE_AFFINITY_MASK=99 ONEAPI_DEVICE_SELECTOR=opencl:cpu \
    timeout 900 python -m pytest -q -x --tb=short tests/cpu > "$OUT/pytest-cpu.log" 2>&1
rc=$?
echo "== cpu gate exit $rc ($(date +%T))"
grep -aE '^(FAILED|ERROR)|passed|failed|short test summary' "$OUT/pytest-cpu.log" | tail -n 25
if [ "$rc" != 0 ]; then
  echo "!! suite CPU rossa: niente bracci GPU (un rosso qui rende falsa ogni misura)"
  tail -n 40 "$OUT/pytest-cpu.log"
  echo "== end $(date +%T) job_rc=1"
  exit 1
fi

# 1) both prompt sets as plain text (unchanged from S36-1: the two engines must be asked the
#    same characters), plus the two-prompt set the diag arms of S36-2/S36-3 ran on. That set is
#    A's input in this job -- the same two prompts the frozen counters came from, which is what
#    makes the instrumented log comparable to S36-3's -- but at 256 tokens instead of their 32,
#    because the number of decode steps is one of the two things still not covered.
mkdir -p "$OUT/prompts" "$OUT/prompts-nothink"
python - "$OUT" <<'PY' > "$OUT/prompts.log" 2>&1
"""Write the two prompt sets and the two-prompt diagnostic set."""
import json, os, sys
sys.path.insert(0, os.getcwd())
from pynference.tokenizer import chat_prompt

out = sys.argv[1]
NO_REASON = [
    {"name": "count30",
     "text": "Elenca i numeri da 1 a 30 separati da una virgola. Rispondi solo con l'elenco, "
             "senza spiegazioni."},
    {"name": "translate",
     "text": "Traduci in inglese, una sola riga, senza spiegazioni: Buongiorno, come stai? "
             "Mi chiamo Marco e abito a Padova."},
    {"name": "jsonline",
     "text": "Restituisci solo questo oggetto JSON, su una riga: nome Anna, eta 31, citta "
             "Milano."},
    {"name": "square-fn",
     "text": "Scrivi solo il codice, senza commenti: una funzione Python square(n) che "
             "restituisce n per n."},
    {"name": "capital",
     "text": "Qual e la capitale della Francia? Rispondi con una sola parola."},
]
with open(os.path.join(out, "prompts-nothink.json"), "w", encoding="utf-8") as f:
    json.dump(NO_REASON, f, ensure_ascii=False, indent=1)

golden = json.load(open("tests/golden/spec_prompts.json", encoding="utf-8"))
with open(os.path.join(out, "prompts-diag.json"), "w", encoding="utf-8") as f:
    json.dump(golden[:2], f, ensure_ascii=False, indent=1)
for dirname, items in (("prompts", golden), ("prompts-nothink", NO_REASON)):
    names = []
    for p in items:
        text = chat_prompt(p["messages"]) if "messages" in p else p["text"]
        with open(os.path.join(out, dirname, p["name"] + ".txt"), "w", encoding="utf-8") as f:
            f.write(text)
        names.append(p["name"])
    with open(os.path.join(out, dirname, "names.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(names) + "\n")
    print(f"{dirname}: " + " ".join(
        f"{n}:{os.path.getsize(os.path.join(out, dirname, n + '.txt'))}" for n in names))
    if dirname == "prompts":
        print("diag: " + " ".join(p["name"] for p in golden[:2]))
PY
rc=$?
echo "== prompts exit $rc ($(date +%T)): $(tr '\n' ' ' < "$OUT/prompts.log" | cut -c1-200)"
[ "$rc" = 0 ] || { tail -n 20 "$OUT/prompts.log"; exit 1; }

"$LL/llama-server" --version > "$OUT/llama-version.log" 2>&1
echo "== llama-server --version: $(tr '\n' ' ' < "$OUT/llama-version.log" | cut -c1-160)"

# the bench, once: same flags, same retry rule, but a per-arm timeout the job can afford and
# the phase/watch lines in the excerpt, which is what S36-1 did not have.
run_bench () {          # $1 = nome, $2 = timeout, poi gli argomenti del bench
  local name=$1 tmo=$2 rc=1 try log
  shift 2
  for try in 1 2; do
    log="$OUT/bench-$name-$try.log"
    echo "-- spec_bench $name start $(date +%T) (timeout $tmo)"
    timeout "$tmo" torchrun --standalone --nproc_per_node=2 bench/spec_bench.py -m "$M" \
        --spec-k "$NMAX" --max-tokens "$NTOK" --warmup 1 --watch 120 "$@" \
        -o "$OUT/$name.json" > "$log" 2>&1
    rc=$?
    echo "== spec_bench $name try $try exit $rc ($(date +%T), +$(( ($(date +%s) - START) / 60 ))m)"
    cp "$log" "$OUT/bench-$name.log"
    grep -aE '^\[spec_bench|^\[Qwen|TOO LONG|TEXT DIFFERS|desync|Traceback|Error' \
        "$log" | tail -n 40
    if [ "$rc" = 0 ]; then
      break
    fi
    tail -n 20 "$log"
    if ! grep -aq "$SIG" "$log"; then
      echo "!! non e' la firma di trasporto: ritentare non servirebbe"
      break
    fi
    echo "!! firma di trasporto (S31/S33-2): niente misurato, ritento una volta ($(date +%T))"
  done
  return "$rc"
}

left () {               # what the job can still give one arm
  local l=$(( DEADLINE - $(date +%s) - RESERVE ))
  [ "$l" -gt "$ARM_CAP" ] && l=$ARM_CAP
  echo "$l"
}

# A0) the localizer again, for a different reason and at its measured cost. In S36-4 it was the
#     experiment, and it answered -- the loop runs (`blocks 3, drafted 9, accepted 5, desync 0`)
#     -- which is exactly why this job instruments the bench instead of the worker. Here it is a
#     health check on *this* window's two devices, at the 81 seconds S36-4 actually spent on it
#     (not the 6 minutes that job's header guessed): an instrumented arm that stops inside
#     `verify` means something different if the collective canary is red too, and reading the
#     canary is cheaper than the arm it would invalidate. `QWEN_SPEC_LOG` keeps the worker's own
#     lines on disk, because pytest would otherwise hold them until an assert.
echo "-- localizer start $(date +%T)"
QWEN_SPEC_LEVEL=short QWEN_SPEC_LOG="$OUT/localizer.log" \
    timeout 1500 python -m pytest -q -rf tests/gpu/test_qwen35_spec.py \
        > "$OUT/localizer-pytest.log" 2>&1
rc_local=$?
echo "== localizer exit $rc_local ($(date +%T), +$(( ($(date +%s) - START) / 60 ))m)"
grep -aE '^\[|^PHASE |Timeout \(' "$OUT/localizer.log" 2>/dev/null | tail -n 60
grep -aE '^(FAILED|ERROR)|passed|failed|short test summary' "$OUT/localizer-pytest.log" | tail -n 12
if [ "$rc_local" != 0 ]; then
  echo "!! localizzatore rosso ($rc_local, $(date +%T)): i dispositivi di questa finestra sono"
  echo "   malati, e il braccio strumentato che segue si legge con questo in mano"
  tail -n 40 "$OUT/localizer.log" 2>/dev/null
fi

# A) the instrumented arm, FIRST and bounded: the card's row flags (`--spec mtp`, `--spec-k 3`,
#    the `graph` decode, `--max-tokens 256`, `--warmup 1`, `--watch 120`), the two prompts whose
#    frozen counters S36-3 photographed, and 256 tokens instead of those diag runs' 32 -- the
#    two things the localizer does not cover (256 decode steps, and the captured decode graph,
#    which `short` never runs) are precisely what a shorter diagnostic would skip. `--instrument`
#    costs a host round trip per call, so this run's `tok_s_on` is not a table row and `table.py`
#    does not read the file; the `[instr]` lines are the answer this window is asked for, and a
#    `timeout` here still leaves them complete up to the call that never returned.
cat > "$OUT/instr.py" <<'PY'
"""Say which operation an instrumented `spec_bench` log left open, per rank (`--instrument`).

Three executions of the loop arms stopped with the counters frozen and both ranks' stacks on
the sampler's device read, which is three frames past the call that left the device waiting.
An `[instr rN] <k> <op> ...` line says the bench entered `op`; the `done` line carrying the
same number says it came back. So the verdict is the last line of each rank that has no
closing mate -- and whether the two ranks are inside the same numbered call, or one of them
is sitting in a collective the other one never issued.
"""
import re
import sys

LINE = re.compile(r"^\[instr r(\d+)\] +(\d+) (\w+) (.*)$")

opened, counts, odd = {}, {}, []
for ln in open(sys.argv[1], "rb").read().decode("utf-8", "replace").splitlines():
    m = LINE.match(ln)
    if not m:
        continue
    rank, n, name, rest = m.groups()
    rest = rest.strip()
    if rest.endswith("..."):
        opened[rank] = (int(n), name)
        counts[(rank, name)] = counts.get((rank, name), 0) + 1
    elif rest == "done":
        if opened.get(rank) != (int(n), name):
            odd.append(ln)                        # closed by something other than its own line
        opened.pop(rank, None)
    else:
        odd.append(ln)

ranks = sorted({r for r in opened} | {r for r, _ in counts})
if not ranks:
    print("[instr] nessuna riga [instr] in questo log: il braccio non ha chiamato il modello",
          flush=True)
for rank in ranks:
    per = " ".join(f"{name}={counts[(r, name)]}"
                   for (r, name) in sorted(counts) if r == rank)
    if rank in opened:
        print(f"[instr] rank {rank}: FERMATO dentro {opened[rank][1]}"
              f" (chiamata n. {opened[rank][0]}); chiamate per nome {per}", flush=True)
    else:
        print(f"[instr] rank {rank}: tutte le chiamate chiuse; chiamate per nome {per}", flush=True)
for ln in odd[:5]:
    print("[instr] riga che non apre ne' chiude: " + ln, flush=True)
PY
run_bench "diag-mtp-k3-instr" "$DIAG_TMO" --spec mtp --prompts "$OUT/prompts-diag.json" \
    --instrument
[ $? = 0 ] || echo "!! braccio strumentato rosso ($(date +%T)): sotto, quale operazione resta aperta"
echo "-- instrumented verdict ($(date +%T))"
python "$OUT/instr.py" "$OUT/bench-diag-mtp-k3-instr.log"
grep -aE '^\[spec_bench|^\[Qwen|^\[instr|TOO LONG|TEXT DIFFERS|desync|Traceback|Error' \
    "$OUT/bench-diag-mtp-k3-instr.log" | tail -n 30

# B) the card's row, uninstrumented -- and the gate for the five arms behind it. In S36-4 three
#    arms that were already dead burned 45 minutes while two more were declared skipped for
#    budget; a stopped arm is now worth one attempt, not six. `left()` as in S36-3/S36-4 (what
#    is left of the deadline minus RESERVE, capped at ARM_CAP).
l=$(left)
if [ "$l" -lt 420 ]; then
  echo "!! budget: nemmeno mtp-k3 sta in ${l}s ($(date +%T))"
  fail=1
else
  run_bench "mtp-k3" "$l" --spec mtp
  if [ $? != 0 ]; then
    echo "!! mtp-k3 rosso ($(date +%T)): gli altri cinque bracci NON vengono provati,"
    echo "   sono dichiarati saltati, e la finestra va alla tabella e alle regressioni (D/E+F)"
    fail=1
  else
    # C) the rest of the table, the card's order, the same `left()` rule (an arm that cannot fit
    #    is declared skipped, never silent). `mtp-k3-fused` moved from first (S36-4) to last: the
    #    question it was first for -- is the decode graph implicated? -- is now answered by A,
    #    which runs the graph path at 256 steps, so the control only loses the tail of the
    #    budget, not the answer.
    for arm in "mtp-adaptive-k3|--spec mtp --adaptive" \
               "ngram-k3|--spec ngram" \
               "mtp-k3-nothink|--spec mtp --prompts $OUT/prompts-nothink.json" \
               "mtp-adaptive-k7|--spec mtp --spec-k 7 --adaptive" \
               "mtp-k3-fused|--spec mtp --decode fused"; do
      name=${arm%%|*}
      args=${arm#*|}
      l=$(left)
      if [ "$l" -lt 420 ]; then
        echo "!! budget: $name e i bracci che seguono saltano ($(date +%T), restano ${l}s)"
        fail=1
        break
      fi
      # shellcheck disable=SC2086
      run_bench "$name" "$l" $args
      [ $? = 0 ] || { echo "!! braccio $name rosso"; fail=1; }
    done
  fi
fi

# (the head's own KV is NOT measured here: `$OUT/headmem.py` of S36-1/S36-3/S36-4 printed the
# same `16.0 MB/rank` at `--ctx 8192` three times on this file, the card does not ask for the
# number, and the minutes go to the question the section is still missing an answer to.)

# D1) the table, the same reading as S36-1 (the arms that were skipped print as holes, and a
#     missing MTP arm is a failure of the card, not a blank cell). `diag-mtp-k3-instr` is not in
#     its list of arms on purpose: an instrumented run's `tok_s_on` measures the instrumentation
#     (a host round trip per operation), not the drafter.
cat > "$OUT/table.py" <<'PY'
"""The S36 table: the arms of the golden set, the non-reasoning arm, and the card's bars.

The gate is the card's "Fatto quando" -- no prompt below 0.97x with the MTP drafter -- and
the mean is read against 1.30, the number `bench/spec_bench.py`'s own comment names for
Qwen3.8-27B (its MEAN_GOAL constant, 1.50, is the Gemma goal). Only the MTP arms gate: a
drafter that loses on a text is a measurement, the block of this section losing on a text
is the thing S36 exists to forbid."""
import json, os, sys

GOLD = (("mtp-k3", "MTP k=3"),
        ("mtp-adaptive-k3", "MTP adattamento k<=3"),
        ("ngram-k3", "n-gram k=3"),
        ("mtp-adaptive-k7", "MTP adattamento k<=7"),
        ("mtp-k3-fused", "MTP k=3, decode fused"))
SHORT = (("mtp-k3-nothink", "MTP k=3, prompt senza ragionamento"),)
GATE, MEAN_GOAL = 0.97, 1.30
out = sys.argv[1]


def load(name):
    path = os.path.join(out, name + ".json")
    return None if not os.path.exists(path) else json.load(open(path, encoding="utf-8"))


def drafter_line(name):
    """The drafter's own counters, from the arm's log: `desync` is the one that tells a
    misaligned head cache from a wrong graph -- see the job header."""
    path = os.path.join(out, f"bench-{name}.log")
    if not os.path.exists(path):
        return "nessun log"
    line = ""
    for l in open(path, "rb").read().decode("utf-8", "replace").splitlines():
        if "drafter " in l and ("desync" in l or "steps" in l):
            line = l.strip()
    return line or "nessuna riga del drafter"


def table(title, arms, gate_on=True):
    print(f"\n[tab] === {title} ===")
    docs, missing = {}, []
    for name, _ in arms:
        d = load(name)
        (docs.__setitem__(name, d) if d else missing.append(name))
    if missing:
        print(f"[tab] bracci senza JSON: {missing} -> niente tabella per questi")
    have = [(n, lbl) for n, lbl in arms if n in docs]
    # an MTP arm that produced nothing is not "no table": S36 exists to measure that arm, and
    # a job that prints a hole and exits 0 is a hole in the card
    bad = [f"{name}: braccio MTP senza JSON (braccio non eseguito)" for name in missing
           if name.startswith("mtp")]
    if not have:
        return bad or ["nessun braccio misurato"]
    d0 = docs[have[0][0]]
    print(f"[tab] {d0['model']} decode {d0['decode']} ctx {d0['ctx']} max_tokens"
          f" {d0['max_tokens']} greedy {d0['greedy']} prompt_set {d0.get('prompt_set')}"
          f" -- k medio per prompt contato in cicli (il sonno conta k=0), fra parentesi il"
          f" k piu` usato")
    order = [r["name"] for r in d0["prompts"]]
    rows = {n: {r["name"]: r for r in docs[n]["prompts"]} for n, _ in have}
    print(f"[tab] {'prompt':14s} {'off tok/s':>10s} "
          + "  ".join(f"{lbl:>24s}" for _, lbl in have))
    for name in order:
        cells, offs = [], []
        for key, _ in have:
            r = rows[key].get(name)
            if r is None:
                cells.append("manca")
                continue
            if r.get("too_long"):
                cells.append("too long")
                continue
            offs.append(r["tok_s_off"])
            k = f" k{r['k_mean']}({r['k_mode']})" if r.get("k_mean") is not None else ""
            n = f" n{r['n_gen']}" if r.get("n_gen") is not None else ""
            cells.append(f"x{r['speedup']:.2f} {r['tok_s_on']:.1f}{k}{n}")
        off = min(offs) if offs else float("nan")   # off is one arm read many times: show
        print(f"[tab] {name:14s} {off:10.2f} "     # the slowest read, never the flattest
              + "  ".join(f"{c:>24s}" for c in cells))
    for name, label in have:
        recs = [r for r in docs[name]["prompts"] if r.get("speedup")]
        if not recs:
            bad.append(f"{name}: niente misurato")
            continue
        mean = sum(r["speedup"] for r in recs) / len(recs)
        worst = min(recs, key=lambda r: r["speedup"])
        same = sum(1 for r in recs if r["identical"])
        print(f"[tab] {label:24s} mean x{mean:.2f} (goal {MEAN_GOAL:.2f}:"
              f" {'ok' if mean >= MEAN_GOAL else 'sotto'})"
              f"  worst x{worst['speedup']:.2f} ({worst['name']})"
              f"  identici {same}/{len(recs)}")
        print(f"[tab]   {drafter_line(name)}")
        if any(r.get("k_mean") is not None for r in recs):
            print("[tab]   k per prompt " + " ".join(
                f"{r['name']}:{r['k_mean']}" for r in recs if r.get("k_mean") is not None))
        under = [r for r in recs if r["speedup"] < GATE]
        lost = ", ".join(f"{r['name']} x{r['speedup']:.2f}" for r in under)
        if name.startswith("mtp") and gate_on:
            print(f"[tab]   barra della scheda, nessun prompt sotto {GATE:.2f}x: "
                  + ("ok" if not under else "NO -> " + lost))
            bad += [f"{name}/{r['name']} x{r['speedup']:.2f}" for r in under]
        elif name.startswith("mtp"):
            print(f"[tab]   sotto {GATE:.2f}x: " + (lost or "nessuno")
                  + " -- la serie corta e` informativa: la si legge, non fa fallire il job")
        elif under:
            print(f"[tab]   ({label}: sotto {GATE:.2f}x su " + lost
                  + " -- n-gram non e` un braccio della barra)")
        n = [r for r in recs if not r["identical"]]
        if n:
            print("[tab]   testi diversi da off (C12): " + ", ".join(
                f"{r['name']} a {r['first_diff']} (gap {r['gap']})" for r in n))
    return bad


bad = (table("i 6 prompt golden", GOLD)
       + table("i prompt senza ragionamento", SHORT, gate_on=False))
raise SystemExit(1 if bad else 0)
PY
python "$OUT/table.py" "$OUT" > "$OUT/table.log" 2>&1
rc=$?
echo "== table exit $rc ($(date +%T))"
tail -n 60 "$OUT/table.log"
[ "$rc" = 0 ] || { echo "!! la tabella non e' verde (bruchi MTP sotto 0,97x o mancanti)"; fail=1; }

# D2) llama.cpp: the same characters, greedy, with and without the pilot (unchanged from
#    S36-1, and it runs even when our arms were skipped: the reference is what the card's
#    0.85 bar is measured against, and it is worth having for the next attempt).
cat > "$OUT/llamarun.py" <<'PY'
"""One llama-server, one prompt set, greedy: per-prompt draft counters and text."""
import hashlib, json, os, sys, urllib.request

base, tag, out, n_predict, pdir = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
with open(os.path.join(pdir, "names.txt"), encoding="utf-8") as f:
    names = [line.strip() for line in f if line.strip()]
KEYS = {"draft": "llamacpp:spec_decode_num_draft_tokens_total",
        "accepted": "llamacpp:spec_decode_num_accepted_tokens_total",
        "drafts": "llamacpp:spec_decode_num_drafts_total"}


def get(path, data=None):
    req = urllib.request.Request(
        base + path, data=data,
        headers={"Content-Type": "application/json"} if data else {})
    with urllib.request.urlopen(req, timeout=3600) as r:
        return r.read().decode()


def counters():
    """/metrics: the three global counters and the accepted-per-position ones."""
    vals, pos = {}, {}
    for line in get("/metrics").splitlines():
        if not line.startswith("llamacpp:spec_decode"):
            continue
        name, _, value = line.partition(" ")
        try:
            number = float(value)
        except ValueError:
            continue
        if '{position="' in name:
            pos[name.split('"')[1]] = number
        else:
            vals[name] = number
    return vals, pos


def delta(before, after, key):
    return None if key not in before or key not in after else after[key] - before[key]


recs, metrics_ok = [], True
for i, name in enumerate(names):
    with open(os.path.join(pdir, name + ".txt"), encoding="utf-8") as f:
        text = f.read()
    try:
        before, before_pos = counters()
    except Exception as exc:                      # /metrics off or unknown: keep measuring
        before, before_pos, metrics_ok = {}, {}, False
        print(f"[llama {tag}] /metrics failed: {exc}", flush=True)
    body = json.dumps({"prompt": text, "n_predict": n_predict, "temp": 0.0,
                       "cache_prompt": False, "stream": False}).encode()
    res = json.loads(get("/completion", body))
    after, after_pos = ({}, {}) if not metrics_ok else counters()
    timings = res.get("timings") or {}
    tok_s = next((v for k, v in timings.items()
                  if "predicted_per_second" in k and "scheduled" not in k), None)
    rec = {
        "name": name,
        "chars": len(res.get("content", "")),
        "content_sha1": hashlib.sha1(res.get("content", "").encode()).hexdigest()[:12],
        "predicted_n": timings.get("predicted_n"),
        "tok_s": tok_s,
        "timings_keys": sorted(timings),
        "draft_n": delta(before, after, KEYS["draft"]),
        "draft_n_accepted": delta(before, after, KEYS["accepted"]),
        "drafts": delta(before, after, KEYS["drafts"]),
        "accepted_per_pos": {p: after_pos.get(p, 0) - before_pos.get(p, 0)
                             for p in sorted(after_pos)},
    }
    rec["accept_rate"] = (round(rec["draft_n_accepted"] / rec["draft_n"], 4)
                          if rec["draft_n"] else None)
    recs.append(rec)
    with open(os.path.join(out, f"llama-{tag}-{name}.txt"), "w", encoding="utf-8") as f:
        f.write(res.get("content", ""))
    if i == 0:
        with open(os.path.join(out, f"llama-{tag}-first-response.json"), "w",
                  encoding="utf-8") as f:
            json.dump(res, f, indent=1)
    print(f"[llama {tag}] {name}: pred {rec['predicted_n']} tok/s {rec['tok_s']} "
          f"draft {rec['draft_n_accepted']}/{rec['draft_n']} "
          f"= {rec['accept_rate']} in {rec['drafts']} steps "
          f"per_pos {rec['accepted_per_pos']}", flush=True)

with open(os.path.join(out, f"llama-{tag}.json"), "w", encoding="utf-8") as f:
    json.dump({"tag": tag, "n_predict": n_predict, "metrics": metrics_ok,
               "prompts": recs}, f, indent=1)
print(f"[llama {tag}] wrote llama-{tag}.json", flush=True)
PY

run_llama () {            # $1 = tag, $2 = cartella prompt, il resto = argomenti di llama-server
    local tag=$1 pdir=$2 rc
    shift 2
    echo "-- llama-server $tag start $(date +%T)"
    if ! "$REF" server-start "$M" "$PORT" --metrics "$@" > "$OUT/llama-start-$tag.log" 2>&1; then
        echo "!! llama-server $tag non partito:"
        tail -n 25 "$OUT/llama-server-$PORT.log" 2>/dev/null
        "$REF" server-stop "$PORT" || true
        return 1
    fi
    echo "== up ($(date +%T)): $(tr '\n' ' ' < "$OUT/llama-start-$tag.log" | cut -c1-120)"
    python "$OUT/llamarun.py" "http://127.0.0.1:$PORT" "$tag" "$OUT" "$NTOK" "$OUT/$pdir" \
        > "$OUT/llama-$tag.log" 2>&1
    rc=$?
    echo "== llama $tag exit $rc ($(date +%T))"
    tail -n 10 "$OUT/llama-$tag.log"
    return $rc
}

run_llama off prompts
rc=$?
echo "== llama off exit $rc ($(date +%T))"
"$REF" server-stop "$PORT" || true
[ "$rc" = 0 ] || fail=1

run_llama on prompts --spec-type draft-mtp --spec-draft-n-max "$NMAX"
rc=$?
echo "== llama on exit $rc ($(date +%T))"
if [ "$rc" = 0 ]; then
    python "$OUT/llamarun.py" "http://127.0.0.1:$PORT" on-nothink "$OUT" "$NTOK" \
        "$OUT/prompts-nothink" > "$OUT/llama-on-nothink.log" 2>&1
    rc2=$?
    echo "== llama on-nothink exit $rc2 ($(date +%T))"
    tail -n 8 "$OUT/llama-on-nothink.log"
    [ "$rc2" = 0 ] || fail=1
else
    echo "!! niente confronto llama: la serie corta non viene chiesta"
    fail=1
fi
"$REF" server-stop "$PORT" || true
cp "$OUT/llama-server-$PORT.log" "$OUT/llama-server.log" 2>/dev/null
grep -aE 'draft acceptance|acc per pos' "$OUT/llama-server.log" 2>/dev/null | tail -n 14

# D3) the card's comparison (unchanged from S36-1): accepted/drafted our >= 0,85x llama.cpp's.
cat > "$OUT/compare.py" <<'PY'
"""The card's comparison: our acceptance against llama.cpp's, per prompt and in total."""
import json, os, sys

out, GATE = sys.argv[1], 0.85


def load(name):
    path = os.path.join(out, name)
    return None if not os.path.exists(path) else json.load(open(path, encoding="utf-8"))


def row(tag, ours_name, llama_name, gate):
    """One row of the card's comparison. `gate` is whether the 0.85 bar decides the job: the
    golden set decides, the short one is read (5 prompts, and llama.cpp's pilot was tuned on
    nothing of the kind). llama-off is the *same set* without draft: when the set has no off
    run -- the short one rides on the `on` server, so it has none -- the text column says so
    instead of skipping every prompt."""
    ours, on = load(ours_name), load(f"llama-{llama_name}.json")
    off = load("llama-off.json") if gate else None
    missing = [n for n, d in ((ours_name, ours), (f"llama-{llama_name}.json", on)) if d is None]
    if missing:
        print(f"[cmp {tag}] INCONCLUSIVE: mancano {', '.join(missing)}")
        return None
    oursr = {r["name"]: r for r in ours["prompts"]}
    onr = {r["name"]: r for r in on["prompts"]}
    offr = {r["name"]: r for r in off["prompts"]} if off else {}
    num = lambda v, s=".3f": "-" if v is None else format(v, s)          # noqa: E731
    print(f"[cmp {tag}] {'prompt':13} {'llama acc/draft':>16} {'rate':>7} |"
          f" {'ours acc/draft':>15} {'rate':>7} {'ours/llama':>10} |"
          f" {'tok/s off':>9} {'llama on':>8} {'ours on':>8} {'ident':>6} {'llama text':>10}")
    tot = {"l_draft": 0, "l_acc": 0, "o_draft": 0, "o_acc": 0}
    ratios, ll_same, our_same, n = [], 0, 0, 0
    for name in [r["name"] for r in ours["prompts"]]:
        o, l, plain = oursr.get(name), onr.get(name), offr.get(name)
        if o is None or l is None or not o.get("speedup"):
            print(f"[cmp {tag}] {name:13} skipped or missing on one side")
            continue
        n += 1
        rate_l, rate_o = l.get("accept_rate"), o.get("accept_rate")
        ratio = (rate_o / rate_l) if rate_l and rate_o is not None else None
        if ratio is not None:
            ratios.append((name, ratio))
        tot["l_draft"] += l.get("draft_n") or 0
        tot["l_acc"] += l.get("draft_n_accepted") or 0
        tot["o_draft"] += o.get("drafted") or 0
        tot["o_acc"] += o.get("accepted") or 0
        same_text = (l.get("content_sha1") == plain.get("content_sha1")) if plain else None
        text_cell = "-" if same_text is None else ("same" if same_text else "DIFFER")
        ll_same += bool(same_text)
        our_same += bool(o.get("identical"))
        print(f"[cmp {tag}] " + " ".join([
            f"{name:13}",
            f"{l.get('draft_n_accepted')}/{l.get('draft_n'):>10}".rjust(16),
            f"{num(rate_l):>7}", "|",
            f"{o.get('accepted')}/{o.get('drafted')}".rjust(15),
            f"{num(rate_o):>7}",
            f"{num(ratio, '.2f'):>10}", "|",
            f"{num(o.get('tok_s_off'), '.1f'):>9}",
            f"{num(l.get('tok_s'), '.1f'):>8}",
            f"{num(o.get('tok_s_on'), '.1f'):>8}",
            f"{str(o.get('identical')):>6}",
            f"{text_cell:>10}",
        ]))
    rate_l = tot["l_acc"] / tot["l_draft"] if tot["l_draft"] else None
    rate_o = tot["o_acc"] / tot["o_draft"] if tot["o_draft"] else None
    if rate_l is None or rate_o is None:
        print(f"[cmp {tag}] INCONCLUSIVE: nessun contatore da una parte"
              f" (llama draft {tot['l_draft']}, nostri {tot['o_draft']})")
        return None
    ratio = rate_o / rate_l
    print(f"[cmp {tag}] TOTAL llama accepted {tot['l_acc']}/{tot['l_draft']} = {rate_l:.4f}"
          f"   nostri {tot['o_acc']}/{tot['o_draft']} = {rate_o:.4f}   ratio {ratio:.3f}")
    print(f"[cmp {tag}] GOAL nostri >= {GATE}x llama.cpp ({GATE * rate_l:.4f}): "
          f"{'yes' if ratio >= GATE else 'no'}"
          + ("" if gate else " -- la serie corta si legge e basta"))
    for name, r in ratios:
        print(f"[cmp {tag}]   ratio per prompt {name}: {r:.3f} {'ok' if r >= GATE else 'UNDER'}")
    if off:
        print(f"[cmp {tag}] nostri identici {our_same}/{n} (C12, il verdetto del bench)"
              f" · llama stesso testo con/senza draft {ll_same}/{n}")
        print(f"[cmp {tag}] llama sanita: la corsa senza draft ha proposto"
              f" {sum((r.get('draft_n') or 0) for r in off['prompts'])} token (deve essere 0)")
    else:
        print(f"[cmp {tag}] nostri identici {our_same}/{n} (C12) -- niente corsa senza draft per"
              f" questa serie: la colonna testo non e` confrontabile")
    return ratio >= GATE


gold = row("golden", "mtp-k3.json", "on", True)
short = row("senza-ragionamento", "mtp-k3-nothink.json", "on-nothink", False)
if gold is None:
    raise SystemExit(2)          # the card's comparison was not measured at all
if gold is False:
    raise SystemExit(1)          # measured, and under 0,85x: the card says no
if short is False:
    print("[cmp] nota: la serie corta sta sotto 0,85x (informativa: 5 prompt)")
raise SystemExit(0)
PY
python "$OUT/compare.py" "$OUT" > "$OUT/compare.log" 2>&1
rc=$?
echo "== compare exit $rc ($(date +%T))"
tail -n 40 "$OUT/compare.log"
[ "$rc" = 0 ] || { echo "!! il confronto di accettazione non è verde (rc=$rc)"; fail=1; }

# E+F) the section's model regression, the Gemma canary, and the whole GPU suite: `spec.py`, the
#      speculative loop and `TP.broadcast` are shared code, and this job changed one of the two
#      files the drafter is built from.
scripts/regress.sh qwen35-27b > "$OUT/regress-qwen35-27b.log" 2>&1
rc=$?
echo "== regress qwen35-27b exit $rc ($(date +%T))"
grep -aE '^(PASS|FAIL)|max \|dp\||Final estimate|rel diff|problems|== ' \
    "$OUT/regress-qwen35-27b.log" | tail -n 20
grep -q "PASS" "$OUT/regress-qwen35-27b.log" || fail=1

scripts/regress.sh gemma4 > "$OUT/canary.log" 2>&1
rc=$?
echo "== canary gemma4 exit $rc ($(date +%T))"
grep -aE '^(PASS|FAIL)|max \|dp\||Final estimate|rel diff|problems' "$OUT/canary.log" | tail -n 15
grep -q "PASS" "$OUT/canary.log" || { echo "!! canary not PASS"; fail=1; }

export GEMMA_VERIFY_LEVEL=short
export QWEN_VERIFY_LEVEL=short
export QWEN_SPEC_LEVEL=short
# the localizer of A0 runs again inside the suite: the same verdict twice in one window is a
# feature (a device that wedges between A0 and the suite would otherwise be blamed on the arms),
# and its cost is the 78 seconds S36-4 measured inside the suite's 10m49s, not the 6 minutes
# that job's header guessed -- which is part of why RESERVE can be 30 minutes here.
QWEN_SPEC_LOG="$OUT/localizer-suite.log" \
    timeout 1800 python -m pytest -q -rf --tb=line tests/gpu > "$OUT/pytest-gpu.log" 2>&1
rc=$?
echo "== tests/gpu exit $rc ($(date +%T))"
grep -aE '^(FAILED|ERROR)|passed|failed|short test summary' "$OUT/pytest-gpu.log" | tail -n 25
[ "$rc" = 0 ] || fail=1

"$REF" server-stop "$PORT" || true
uptime
ls -l "$OUT"
echo "== end $(date +%T) (+$(( ($(date +%s) - START) / 60 ))m) job_rc=$fail"
exit "$fail"
