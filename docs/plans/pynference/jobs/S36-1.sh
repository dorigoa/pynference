#!/usr/bin/env bash
# job: S36-1
# timeout: 110
# scopo: S36 passo 4 — la tabella della scheda sul modello vero (Qwen3.8-27B Q8, mondo 2),
#   il confronto con llama.cpp `--spec-type draft-mtp`, e le regressioni della sezione.
#
#   A) i bracci di `bench/spec_bench.py` (C15) sui 6 prompt golden, 256 token, greedy, `off` e
#      il drafter **nello stesso processo e sullo stesso modello** (`tok_s_off` è già il
#      braccio `off` della scheda: il bench lo misura per ogni prompt, nessuna quinta strada):
#        mtp-k3            la testa `blk.64` a k=3 fissato: la riga della scheda;
#        mtp-adaptive-k3   la regola di S34 allo stesso tetto (isola l'effetto della regola);
#        ngram-k3          il drafter di S32 su questo modello: la riga di riferimento;
#        mtp-adaptive-k7   la regola col tetto che `verify` permette (spec_max-1 = 7);
#        mtp-k3-fused      **controllo**, lo stesso braccio a `--decode fused`. `qwen35.py` è
#                          la prima sezione in cui il suo `last_hidden` — il buffer che dopo la
#                          cattura appartiene al grafo (era il bug S32-1 di gemma4) — lo legge
#                          qualcuno fuori dal modello: l'hook del drafter e le righe di
#                          `accept`. `desync` != 0 solo sul graph = il grafo; != 0 in entrambi
#                          = il protocollo.
#      La riga `[spec_bench] drafter mtp: desync N, steps M` è il contatore di `MTPDrafter`
#      (S33): la prima cosa da leggere. **Nessun `--spec-draft-model`**: `blk.64` è nel file
#      del modello (3.8), e se il log porta l'avviso dell'opzione qualcuno l'ha passato per
#      abitudine (passo 3).
#   B) la memoria della KV propria della testa, a `--ctx 8192` (la riga che il report deve
#      confermare: `[2, n_kv_l/2, 8192, 256]` fp16 per rank, contro `[mem]` del target).
#   C) la **seconda serie di prompt**, corti e senza ragionamento (la trappola della scheda:
#      «il modello usa molto ragionamento: prova anche prompt senza»), con l'opzione `--prompts`
#      nuova del bench: braccio `mtp-k3-nothink`, `--decode graph`.
#   D) llama.cpp, la referencia della scheda: gli stessi caratteri (i 6 prompt renderizzati come
#      li rende il bench + la serie corta), greedy, `n_predict` 256, **con e senza**
#      `--spec-type draft-mtp`, **senza `-md`**: la testa è nel file del target. Contatori da
#      `/metrics`, letti prima e dopo ogni prompt così che il numero sia **per prompt**; la
#      serie corta corre sullo stesso server già acceso.
#   E) i verdetti: `accepted/drafted` nostro >= **0,85** volte quello di llama.cpp (per prompt
#      e in totale, sui 6 golden), e la tabella con la barra **nessun prompt sotto 0,97x** sui
#      bracci MTP (il «Fatto quando» della scheda) e la media di riferimento **1,30** (in
#      `spec_bench.py` MEAN_GOAL è 1,5 per Gemma e il commento dice 1,3 su Qwen3.8-27B).
#   F) `scripts/regress.sh qwen35-27b` (C10 sul modello della sezione), canaro
#      `scripts/regress.sh gemma4` (2.9: `spec.py`, il ciclo speculativo e `TP.broadcast` sono
#      condivisi), `pytest -q tests/gpu` **con** `GEMMA_VERIFY_LEVEL=short` **e**
#      `QWEN_VERIFY_LEVEL=short` (la lezione di S35-3: senza quell'export gira la batteria
#      `full` e il suo tail non è leggibile).
#   Un braccio che riporta la firma di trasporto (OUT_OF_RESOURCES / caught std::exception /
#   UR_RESULT_ERROR / `Timeout (`) **ritenta una volta** sola; un rosso vero non viene ritentato.
#   Nulla fuori da `$PYI_JOB_OUT`.
set -uo pipefail
OUT="$PYI_JOB_OUT"
M=/nvme/gguf/qwen3.8/Qwen3.8-27B-Q8_0.gguf
LL=${PYI_LLAMA:-/opt/llama.cpp}
REF=docs/plans/pynference/tools/llama_ref.sh
PORT=8091
NMAX=3
NTOK=256
CTX_MEM=8192
SIG='OUT_OF_RESOURCES\|caught std::exception\|UR_RESULT_ERROR\|Timeout ('
fail=0
echo "== start $(date +%T)"
python -c 'import torch; print("[env] torch", torch.__version__, "xpu devices",
           torch.xpu.device_count())' 2>&1 | tail -n 2

# 0) both prompt sets as plain text: the 6 golden ones rendered exactly as the bench renders
#    them (the two engines must be asked the same characters, not two chat templates), and the
#    short set the card's trap asks for -- tasks whose answer needs no reasoning, and each one
#    says so, so a thinking model has a way out.
mkdir -p "$OUT/prompts" "$OUT/prompts-nothink"
python - "$OUT" <<'PY' > "$OUT/prompts.log" 2>&1
"""Write the two prompt sets: the 6 golden ones, and the short non-reasoning one."""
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
PY
rc=$?
echo "== prompts exit $rc ($(date +%T)): $(tr '\n' ' ' < "$OUT/prompts.log" | cut -c1-200)"
[ "$rc" = 0 ] || { tail -n 20 "$OUT/prompts.log"; exit 1; }

# the flags this build really has, and the defaults the acceptance comparison depends on
"$LL/llama-server" --version > "$OUT/llama-version.log" 2>&1
echo "== llama-server --version: $(tr '\n' ' ' < "$OUT/llama-version.log" | cut -c1-160)"
"$LL/llama-server" --help > "$OUT/llama-help.log" 2>&1
echo "== llama-server --help ($(date +%T))"
grep -iE 'spec|draft|metrics' "$OUT/llama-help.log" | head -n 30

# A) the arms of the table. One torchrun per arm: the controller is one object for the whole
#    run (cumulative counters, every record reads its own delta) -- what the chat and the
#    server build. An arm per process, never one process per arm.
arm () {                          # nome, argomenti del bench
  local name=$1 rc=1 try log
  shift
  for try in 1 2; do
    log="$OUT/bench-$name-$try.log"
    echo "-- spec_bench $name start $(date +%T)"
    timeout 1200 torchrun --standalone --nproc_per_node=2 bench/spec_bench.py -m "$M" \
        --spec-k "$NMAX" --max-tokens "$NTOK" --warmup 1 "$@" \
        -o "$OUT/$name.json" > "$log" 2>&1
    rc=$?
    echo "== spec_bench $name try $try exit $rc ($(date +%T))"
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
  [ "$rc" = 0 ] || fail=1
  return 0
}

arm mtp-k3            --spec mtp
arm mtp-adaptive-k3   --spec mtp --adaptive
arm ngram-k3          --spec ngram
arm mtp-adaptive-k7   --spec mtp --spec-k 7 --adaptive
arm mtp-k3-fused      --spec mtp --decode fused

# B) the head's own KV on the real model, at the context the report's number claims: the
#    target's `[mem]` is the reference the 0,5% is measured against (nothing is generated:
#    one load, one shape, one `memory_report`).
cat > "$OUT/headmem.py" <<'PY'
"""The MTP block's cache next to the target's memory report, at one context length."""
import json, os, sys
sys.path.insert(0, os.getcwd())
import torch
from pynference.gguf import GGUFFile
from pynference.models import load_model
from pynference.models.qwen35_mtp import load_head
from pynference.parallel import TP

ctx = int(sys.argv[2])
tp = TP()
g = GGUFFile(sys.argv[1])
model = load_model(g, tp, max_ctx=ctx)
head = load_head(model)
free, total = torch.xpu.mem_get_info()
if tp.is_main:
    print(f"[mem] ctx {ctx} world {tp.world}: head kv {tuple(head.kv.shape)} {head.kv.dtype}"
          f" = {head.kv_bytes() / 2 ** 20:.1f} MB/rank"
          f" ({head.kv_bytes() / 2 ** 20 * tp.world:.1f} MB su {tp.world} rank)", flush=True)
    rep = model.memory_report()
    print("[mem] target " + json.dumps({k: round(v / 2 ** 20, 1) for k, v in rep.items()})
          + " MB/rank", flush=True)
    print(f"[mem] device free {free / 2 ** 30:.2f} GB of {total / 2 ** 30:.2f} GB"
          f" (head kv = {head.kv_bytes() / max(rep.get('cache', 1), 1):.4f} of the target's"
          f" cache)", flush=True)
tp.close()
PY
echo "-- headmem start $(date +%T)"
timeout 900 torchrun --standalone --nproc_per_node=2 "$OUT/headmem.py" "$M" "$CTX_MEM" \
    > "$OUT/headmem.log" 2>&1
rc=$?
echo "== headmem exit $rc ($(date +%T))"
grep -aE '^\[mem\]|Traceback|Error' "$OUT/headmem.log" | tail -n 12
[ "$rc" = 0 ] || { echo "!! headmem: la KV della testa non e' confermata"; fail=1; }

# C) the second set (the card's trap): the same arm, prompts that should not reason
arm mtp-k3-nothink    --spec mtp --prompts "$OUT/prompts-nothink.json"

# E1) the table: one row per prompt, one column per arm, and the k each arm used there.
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
[ "$rc" = 0 ] || { echo "!! almeno un braccio MTP sta sotto 0,97x su un prompt"; fail=1; }

# D) llama.cpp: the same characters, greedy, with and without the pilot. One server per
#    configuration; the short set rides on the one that is already up.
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
    # the short set on the same server: does the pilot's acceptance hold on text without
    # reasoning? (a second server load would buy nothing: same model, same flags)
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

# E2) the card's comparison: accepted/drafted ours >= 0,85x llama.cpp's, per prompt and total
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
        # a server asked to draft with no draft model must propose nothing: if it did, the
        # counters this row is built on are not measuring what we think they measure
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

# F) the section's model regression, the Gemma canary, and the whole GPU suite: `spec.py`,
#    the speculative loop and `TP.broadcast` are shared code, so the card is only green if
#    the rest of the engine did not move.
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
timeout 1800 python -m pytest -q -rf --tb=line tests/gpu > "$OUT/pytest-gpu.log" 2>&1
rc=$?
echo "== tests/gpu exit $rc ($(date +%T))"
grep -aE '^(FAILED|ERROR)|passed|failed|short test summary' "$OUT/pytest-gpu.log" | tail -n 25
[ "$rc" = 0 ] || fail=1

"$REF" server-stop "$PORT" || true
uptime
ls -l "$OUT"
echo "== end $(date +%T) job_rc=$fail"
exit "$fail"
