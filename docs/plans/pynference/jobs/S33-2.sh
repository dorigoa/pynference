#!/usr/bin/env bash
# job: S33-2
# timeout: 45
# scopo: S33 passo 5 — la diagnostica che la scheda indica quando l'accettazione è sotto
#   soglia: "confronta lo stato nascosto e i primi logit con i dump di llama.cpp **prima di
#   cambiare codice**". S33-1 ha detto: in totale 1,04x llama.cpp (obiettivo raggiunto),
#   prompt per prompt 1,06/1,01/1,44/**0,84**/0,95/1,26. Il caso sotto soglia è `chat-it`,
#   che è anche il prompt col minor speedup (x1,16). Questo job non cambia codice: misura.
#
#   1. Il dump del pilota. `common/speculative.cpp` stampa i **primi 3 candidati della testa**
#      a ogni passo di bozza (`SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d
#      (%8.3f) '%s'")`, righe 1938-1941): con `-v` (`--log-verbose`, help letto in S33-1) si
#      accende `LOG_DBG`. Si gira **solo `chat-it`**, 24 token, con `--spec-type draft-mtp
#      -md HEAD --spec-draft-n-max 3`: dopo il prefill i due motori sono nello **stato
#      identico** (stesso testo, resi con la `chat_prompt` del bench, stessi token), quindi il
#      primo passo di bozza è confrontabile carattere per carattere. Dal log si legge anche il
#      `prompt_n`, che deve essere il nostro `n_prompt` (78 in S33-1): se non lo è, il
#      confronto è da buttare e il job lo dice.
#   2. Dove perdiamo. L'istogramma di `kept` per blocco (wrapper su `SpecController.update`,
#      nessuna riga di produzione toccata) dà la nostra **accettazione per posizione**, che è
#      esattamente la cosa che `/metrics` di llama.cpp chiama `..._accepted_tokens_per_pos_total`
#      (S33-1: `chat-it` pos0 0,763 / pos1 0,570 / pos2 0,409; `chat-en` 0,775/0,663/0,416).
#     k = 1 isolà il **primo** token della testa: il suo `accept_rate` è il pos0 nostro, e
#      risponde alla domanda vera — la testa sbaglia il primo token (formula/hidden/posizione)
#      o solo la catena (h_next)?
#   3. Lo stato nascosto nostro, sulla stessa `chat-it`: per i primi 12 passi della testa
#      `pos`, norma dell'h che consegniamo e top-3 (id, probabilità) — le colonne accanto a
#      quelle del punto 1.
#   4. Le due semantiche di `(x, h, pos)` a confronto, misurate: `asis` (x = pending, h =
#      hidden dell'ultimo tenuto, pos = n_past: la nostra, e quella del pilota `is_mem_shared`
#      letta a 1879/1976-1986/2012-2032), `pos1` (stessa cosa con pos+1) e `prev` (x = l'ultimo
#      token **già nel contesto**, cioè il ramo non condiviso del pilota). Se una variante
#      vince nettamente abbiamo un off-by-one nostro; se `asis` non è battuta, la semantica è
#      giusta e il gap di `chat-it` è di flusso di token (llama.cpp cambia testo con e senza
#      draft su 6 prompt su 6, e sul suo `summarize` degenera: vedi report).
#   5. canaro (C10) + `tests/gpu`: se questo resta l'ultimo job della sezione, la 2.9 è coperta.
set -uo pipefail
OUT="$PYI_JOB_OUT"
M=/nvme/gguf/gemma-4/gemma-4-31B-it-Q8_0.gguf
HEAD=/nvme/gguf/gemma-4/mtp-gemma-4-31B-it-Q8_0.gguf
LL=${PYI_LLAMA:-/opt/llama.cpp}
REF=docs/plans/pynference/tools/llama_ref.sh
PORT=8091
fail=0
echo "== start $(date +%T)"

# 0. the one prompt the whole job is about, rendered exactly as bench/spec_bench.py renders it
mkdir -p "$OUT/prompts"
python - "$OUT/prompts" <<'PY' > "$OUT/prompts.log" 2>&1
import json, os, sys
sys.path.insert(0, os.getcwd())
from pynference.tokenizer import chat_prompt

out = sys.argv[1]
for p in json.load(open("tests/golden/spec_prompts.json", encoding="utf-8")):
    if p["name"] != "chat-it":
        continue
    text = chat_prompt(p["messages"]) if "messages" in p else p["text"]
    with open(os.path.join(out, p["name"] + ".txt"), "w", encoding="utf-8") as f:
        f.write(text)
    print(f"{p['name']}:{os.path.getsize(os.path.join(out, p['name'] + '.txt'))}")
PY
rc=$?
echo "== prompts exit $rc ($(date +%T)): $(tr '\n' ' ' < "$OUT/prompts.log" 2>/dev/null)"
[ "$rc" = 0 ] || fail=1

# 1. the pilot's own words: its head's top-3 candidates, one prompt, verbose log
if ! "$REF" server-start "$M" "$PORT" --metrics --spec-type draft-mtp -md "$HEAD" \
        --spec-draft-n-max 3 -v > "$OUT/llama-start-dbg.log" 2>&1; then
    echo "!! llama-server dbg non partito:"
    tail -n 25 "$OUT/llama-server-$PORT.log" 2>/dev/null
    "$REF" server-stop "$PORT" || true
    fail=1
else
    echo "== up ($(date +%T)): $(tr '\n' ' ' < "$OUT/llama-start-dbg.log" | cut -c1-120)"
    python - "http://127.0.0.1:$PORT" "$OUT" <<'PY' > "$OUT/llama-dbg.log" 2>&1
import json, os, sys, urllib.request

base, out = sys.argv[1], sys.argv[2]
with open(os.path.join(out, "prompts", "chat-it.txt"), encoding="utf-8") as f:
    text = f.read()
body = json.dumps({"prompt": text, "n_predict": 24, "temp": 0.0,
                   "cache_prompt": False, "stream": False}).encode()
req = urllib.request.Request(base + "/completion", data=body,
                             headers={"Content-Type": "application/json"})
with urllib.request.urlopen(req, timeout=1800) as r:
    res = json.loads(r.read().decode())
timings = res.get("timings") or {}
print("[llama dbg] prompt_n", timings.get("prompt_n"),
      "predicted_n", timings.get("predicted_n"), flush=True)
print("[llama dbg] text[:120]", repr(res.get("content", ""))[:120], flush=True)
with open(os.path.join(out, "llama-dbg-response.json"), "w", encoding="utf-8") as f:
    json.dump(res, f, indent=1)
PY
    rc=$?
    "$REF" server-stop "$PORT" || true
    cp "$OUT/llama-server-$PORT.log" "$OUT/llama-server-dbg.log" 2>/dev/null
    echo "== llama dbg exit $rc ($(date +%T))"
    tail -n 4 "$OUT/llama-dbg.log"
    grep -ac 'draft candidate' "$OUT/llama-server-dbg.log" > "$OUT/llama-dbg-count.txt" 2>/dev/null
    echo "== 'draft candidate' lines: $(tr -d '\n' < "$OUT/llama-dbg-count.txt")"
    grep -a 'draft candidate' "$OUT/llama-server-dbg.log" | head -n 36
    [ "$rc" = 0 ] || fail=1
fi

# 2-4. our side: per-position acceptance (k=3), first-token acceptance (k=1), the head's
#      own dump on chat-it, and the two (x, h, pos) readings measured against each other
cat > "$OUT/mtpdiag.py" <<'PY'
"""Where our MTP acceptance loses to llama.cpp's, per position and per cycle (job S33-2).

Nothing here changes production code: the per-position numbers come from wrapping
`SpecController.update` (the engine calls it once per block with `kept`), the head's dump
from wrapping `head.step`, and the two alternative readings of `(x, h, pos)` from a
replacement `draft` installed on the drafter instance. Both ranks run every loop (3.4);
only rank 0 prints.
"""
import json, os, sys

import torch

sys.path.insert(0, os.getcwd())
from pynference.engine import Session            # noqa: E402
from pynference.gguf import GGUFFile             # noqa: E402
from pynference.models import load_model         # noqa: E402
from pynference.parallel import TP               # noqa: E402
from pynference.spec import SpecController, make_spec  # noqa: E402
from pynference.tokenizer import chat_prompt, load_tokenizer  # noqa: E402

model_path, head_path, out = sys.argv[1], sys.argv[2], sys.argv[3]
GREEDY = {"temp": 0.0, "top_k": 40, "top_p": 0.95, "min_p": 0.0, "seed": 1234}
NTOK = 256
# llama.cpp's accepted_per_pos / drafts, from job S33-1 (`--spec-draft-n-max 3`, greedy,
# counters of /metrics read before and after each prompt). Their streams are not ours, so
# these are a shape to compare with, not an oracle.
LLAMA = {"code-write": [0.932, 0.824, 0.676], "code-edit": [1.0, 0.829, 0.814],
         "summarize": [0.776, 0.603, 0.483], "chat-it": [0.763, 0.570, 0.409],
         "chat-en": [0.775, 0.663, 0.416], "json-extract": [0.690, 0.552, 0.483]}

tp = TP()
say = (lambda *a, **k: None) if not tp.is_main else print
g = GGUFFile(model_path)
tok = load_tokenizer(g)
model = load_model(g, tp, max_ctx=1024)
model.fast_decode, model.use_graph = True, True
drafter, controller = make_spec("mtp", 3, model, lambda m: say(f"[diag] {m}"), head_path)
if drafter is None:
    say("[diag] no MTP drafter: nothing to measure")
    tp.close()
    sys.exit(2)
sess = Session(model, tok, drafter, controller)
stop_ids = sorted(tok.eog_ids)
PROMPTS = json.load(open("tests/golden/spec_prompts.json", encoding="utf-8"))
ids_of = {p["name"]: tok.encode(chat_prompt(p["messages"]) if "messages" in p else p["text"])
          for p in PROMPTS}


def run(name, k, mode="asis", dump=None):
    """One greedy MTP generation: (rate, per-position acceptance, tokens, kept histogram)."""
    controller = SpecController(k)
    sess.drafter, sess.controller = drafter, controller
    blocks = []
    original = controller.update

    def update(drafted, accepted):
        blocks.append((drafted, accepted))
        return original(drafted, accepted)

    controller.update = update
    if mode != "asis":
        drafter.draft = lambda toks, kk: variant(toks, kk, mode)
    if dump is not None:
        drafter.head = Dump(drafter.head, dump, 12)
    drafter.steps, drafter.desync = 0, 0
    sess.reset()
    gen = sess.generate(ids_of[name], NTOK, dict(GREEDY), stop_ids)
    if mode != "asis":
        del drafter.draft
    if dump is not None:
        drafter.head = drafter.head.head
    drafted = sum(d for d, _ in blocks)
    accepted = sum(a for _, a in blocks)
    n = len(blocks)
    pos_rate = [round(sum(1 for _, a in blocks if a > i) / n, 3) for i in range(k)] if n else []
    hist = {}
    for _, a in blocks:
        hist[a] = hist.get(a, 0) + 1
    return {"name": name, "k": k, "mode": mode, "n_gen": len(gen), "blocks": n,
            "drafted": drafted, "accepted": accepted,
            "rate": round(accepted / drafted, 4) if drafted else None,
            "acc_per_pos": pos_rate, "kept_hist": dict(sorted(hist.items())),
            "per_step": round(accepted / n, 3) if n else None,
            "steps": drafter.steps, "desync": drafter.desync}


def variant(tokens, k, mode):
    """`draft` with a different reading of `(x, h, pos)`; everything else is the production one."""
    if drafter.h is None or not tokens:
        return []
    pos = int(model.n_past)
    x = int(tokens[-1])
    if mode == "pos1":
        pos += 1
    elif mode == "prev" and len(tokens) > 1:
        x = int(tokens[-2])
    h, tok_id, ids = drafter.h, x, []
    for _ in range(k):
        logit, h = drafter.head.step(tok_id, h, pos)
        drafter.steps += 1
        tok_id = int(logit.argmax())
        ids.append(tok_id)
    t = torch.tensor(ids, dtype=torch.int32, device=tp.device)
    return [int(i) for i in tp.broadcast(t, src=0).tolist()]


class Dump:
    """`head.step` with the head's own top-3 written down (the card's "primi logit")."""

    def __init__(self, head, rec, limit):
        self.head, self.rec, self.limit = head, rec, limit

    def step(self, token, h, pos):
        logit, h_next = self.head.step(token, h, pos)
        if len(self.rec) < self.limit:
            p = torch.softmax(logit.float(), dim=-1)
            top = torch.topk(p, 3)
            self.rec.append({"token_in": int(token), "pos": int(pos),
                             "h_norm": round(float(h.float().norm()), 3),
                             "top": [[int(i), round(float(v), 5)] for v, i
                                     in zip(top.values.tolist(), top.indices.tolist())]})
        return logit, h_next

    def __getattr__(self, name):
        return getattr(self.head, name)


say(f"[diag] ctx 1024, max_tokens {NTOK}, head {os.path.basename(head_path)}", flush=True)
say("[diag] n_prompt " + " ".join(f"{n}:{len(i)}" for n, i in ids_of.items()), flush=True)

records = []
for name in ids_of:
    for k in (3, 1):
        rec = run(name, k)
        records.append(rec)
        ref = LLAMA.get(name)
        say(f"[diag] {name:12s} k={k} rate {rec['rate']} blocks {rec['blocks']}"
            f" acc/step {rec['per_step']} per_pos {rec['acc_per_pos']}"
            f" hist {rec['kept_hist']} steps {rec['steps']} desync {rec['desync']}"
            + (f"  || llama per_pos {ref}" if k == 3 and ref else ""), flush=True)

# the card's dump: the same prompt llama.cpp was asked, first 12 head steps
dump = []
rec = run("chat-it", 3, dump=dump)
records.append({**rec, "dump": dump})
say("[diag] chat-it head dump (our side):", flush=True)
for i, d in enumerate(dump):
    say(f"[diag]  step {i}: x {d['token_in']} pos {d['pos']} |h| {d['h_norm']} top3 {d['top']}",
        flush=True)

# the two alternative readings of (x, h, pos), measured
for name in ("chat-it", "chat-en", "code-write"):
    for mode in ("asis", "pos1", "prev"):
        rec = run(name, 3, mode=mode)
        records.append(rec)
        say(f"[diag] {name:12s} {mode:4s} rate {rec['rate']} blocks {rec['blocks']}"
            f" acc/step {rec['per_step']} per_pos {rec['acc_per_pos']}", flush=True)

k3 = [r for r in records if r["k"] == 3 and r["mode"] == "asis" and r["rate"] is not None
      and "dump" not in r]
k1 = {r["name"]: r for r in records if r["k"] == 1 and r["mode"] == "asis"}
if tp.is_main:
    with open(os.path.join(out, "mtpdiag.json"), "w", encoding="utf-8") as f:
        json.dump({"model": os.path.basename(model_path), "max_tokens": NTOK,
                   "llama_per_pos_s33_1": LLAMA, "runs": records}, f, indent=1)
    drafted = sum(r["drafted"] for r in k3)
    accepted = sum(r["accepted"] for r in k3)
    say(f"[diag] k=3 total ours {accepted}/{drafted} = {accepted / drafted:.4f}"
        " (S33-1 llama.cpp total 850/1236 = 0.6877)", flush=True)
    say("[diag] FIRST-TOKEN test (k=1 ours vs llama pos0) -- if ours is at llama's level the"
        " head's first logit is fine and the gap lives in the chain:", flush=True)
    for name, ref in LLAMA.items():
        ours = k1.get(name, {}).get("rate")
        say(f"[diag]   {name:12s} ours {ours} vs llama pos0 {ref[0]}"
            + ("  -> ours UNDER" if ours is not None and ours < 0.9 * ref[0] else ""), flush=True)
    say("[diag] wrote mtpdiag.json", flush=True)
tp.close()
PY
torchrun --standalone --nproc_per_node=2 "$OUT/mtpdiag.py" "$M" "$HEAD" "$OUT" \
    > "$OUT/mtpdiag.log" 2>&1
rc=$?
echo "== mtpdiag exit $rc ($(date +%T))"
grep -aE '^\[diag\]' "$OUT/mtpdiag.log" | tail -n 80
if [ "$rc" != 0 ]; then
    tail -n 30 "$OUT/mtpdiag.log"
    fail=1
fi

# 5. Gemma regression (C10) and the GPU suite, so the section's last job covers 2.9
scripts/regress.sh gemma4 > "$OUT/canary.log" 2>&1
rc=$?
echo "== canary gemma4 exit $rc ($(date +%T))"
tail -n 6 "$OUT/canary.log"
[ "$rc" = 0 ] || fail=1
python -m pytest -q -rf --tb=line tests/gpu > "$OUT/pytest-gpu.log" 2>&1
rc=$?
echo "== tests/gpu exit $rc ($(date +%T))"
tail -n 8 "$OUT/pytest-gpu.log"
[ "$rc" = 0 ] || fail=1

"$REF" server-stop "$PORT" || true
uptime
echo "== end $(date +%T) job_rc=$fail"
exit "$fail"
