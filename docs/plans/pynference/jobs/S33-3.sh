#!/usr/bin/env bash
# job: S33-3
# timeout: 70
# scopo: S33 passo 5 — la diagnostica di `chat-it` di S33-2, che per metà non è arrivata.
#   S33-2 ha portato a casa i logit del pilota (117 righe `draft candidate` su `chat-it`,
#   `prompt_n 78` = il nostro `n_prompt`: il confronto sta in piedi) e ha perso i nostri:
#   `mtpdiag.py` è morto al **primo** `verify` con `UR_RESULT_ERROR_OUT_OF_RESOURCES` nel
#   gather della testa (`parallel.py:101` <- `gemma4.py:545` <- `engine.py:171`), la firma di
#   S31-2/S31-4/S31-10. Due cause, entrambe nostre e entrambe riparabili qui:
#     (i) lo script chiedeva il messaggio largo di trasporto (T righe x `n_vocab` in `ag_out`)
#         **dentro** la prima `generate`, con pesi e cache già addosso, senza il prewarm che
#         l'harness di S31 ha scritto per questo (`_gemma_verify_worker.py:547`, docstring:
#         «a pre-load warm-up of the same buffers lost two windows»);
#     (ii) il nostro lato girava **dopo** lo slot llama.cpp, a dispositivo appena rilasciato.
#   Quindi qui: (a) il nostro lato è il **primo** pezzo del job (nessuno ha toccato le GPU
#   prima), (b) fa il prewarm dell'harness — 5 token di `forward`, `empty_cache`, poi un
#   `verify` a T = `spec_max`, con una riga che lo nomina — (c) se il log dice comunque
#   OUT_OF_RESOURCES il pezzo **ritenta una volta**, che è ciò che il test della stessa
#   batteria prescrive («rerun the battery (nothing was measured)»), (d) il dump della testa
#   stampa anche il **testo** dei tre candidati e del token in ingresso, così sta accanto alle
#   colonne `' una'` del dump di llama.cpp. **llama.cpp non rigira**: il suo dump è intero in
#   `jobs/S33-2.out/llama-server-dbg.log` (1,5 MB), e i suoi numeri di `/metrics` sono in
#   S33-1. Nessuna modifica di codice di produzione in questo job.
#   Le altre due cose che S33-2 doveva dire e non ha detto: la batteria `verify` **full**
#   non-graph fatta girare **diretta** dal job (S33-2 l'ha lasciata entrare da `tests/gpu`
#   senza `GEMMA_VERIFY_LEVEL=short`, e il test stampa solo `out[-6000:]`: la riga `RES`/`CACHE`
#   della lunghezza colpevole non è tornata, e dal Mac non si legge quale gate ha detto FAIL),
#   e infine canaro + `tests/gpu` **con** l'export, così se questo resta l'ultimo job della
#   sezione la 2.9 è coperta.
set -uo pipefail
OUT="$PYI_JOB_OUT"
M=/nvme/gguf/gemma-4/gemma-4-31B-it-Q8_0.gguf
HEAD=/nvme/gguf/gemma-4/mtp-gemma-4-31B-it-Q8_0.gguf
fail=0
echo "== start $(date +%T)"

# 1. our side, FIRST: per-position acceptance (k=3), first-token acceptance (k=1), the head's
#    own dump on chat-it, and the two (x, h, pos) readings measured against each other
cat > "$OUT/mtpdiag.py" <<'PY'
"""Where our MTP acceptance loses to llama.cpp's, per position and per cycle (job S33-3).

Nothing here changes production code: the per-position numbers come from wrapping
`SpecController.update` (the engine calls it once per block with `kept`), the head's dump
from wrapping `head.step`, and the two alternative readings of `(x, h, pos)` from a
replacement `draft` installed on the drafter instance. Both ranks run every loop (3.4);
only rank 0 prints.

S33-2 ran this and died in the first `verify` with `UR_RESULT_ERROR_OUT_OF_RESOURCES`, in the
head gather of `_verify_body` — the same line S31-2, S31-4 and S31-10 died on, for the reason
`_gemma_verify_worker.py:547` spells out: `parallel.TP._buf` keeps one buffer per (purpose,
dtype) and reallocates when a wider message arrives, and oneCCL registering a new address on a
device that already holds 31B of weights ends there. `decode` gathers one row of the head and
stays under the 1<<20 floor the buffers start at; `verify` gathers T * n_vocab fp32 elements,
so the first real cycle of the first prompt is where it breaks. The harness fixed it by sending
the widest message once, after the load, in a line the log names; this does the same.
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

# the widest collective of the run, once, on the way in (module docstring): a 5-token step
# first, then one `verify` at T = spec_max. State left dirty costs nothing, every `run` below
# starts with `sess.reset()`.
model.reset()
model.forward(ids_of["chat-it"][:5])
torch.xpu.synchronize(tp.device)
torch.xpu.empty_cache()
say(f"[diag] warm-up ok, prewarm verify T={model.spec_max}", flush=True)
try:
    model.verify(ids_of["summarize"][:model.spec_max])
    say("[diag] prewarm ok", flush=True)
except Exception as exc:                       # noqa: BLE001: non-fatal, like the harness
    say(f"[diag] prewarm FAILED {type(exc).__name__}: {exc}", flush=True)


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
    """`head.step` with the head's own top-3 written down (the card's "primi logit").

    With the token *text*: llama.cpp's verbose draft lines print `id (prob) 'text'`, and the
    comparison of the two heads on the same prompt is by text as much as by id."""

    def __init__(self, head, rec, limit):
        self.head, self.rec, self.limit = head, rec, limit

    def step(self, token, h, pos):
        logit, h_next = self.head.step(token, h, pos)
        if len(self.rec) < self.limit:
            p = torch.softmax(logit.float(), dim=-1)
            top = torch.topk(p, 3)
            self.rec.append({"token_in": int(token),
                             "token_in_txt": tok.decode([int(token)], special=True),
                             "pos": int(pos),
                             "h_norm": round(float(h.float().norm()), 3),
                             "top": [[int(i), round(float(v), 5), tok.decode([int(i)],
                                                                             special=True)]
                                     for v, i in zip(top.values.tolist(),
                                                     top.indices.tolist())]})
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

# the card's dump: the same prompt llama.cpp was asked (job S33-2, 117 `draft candidate` lines),
# first 12 head steps
dump = []
rec = run("chat-it", 3, dump=dump)
records.append({**rec, "dump": dump})
say("[diag] chat-it head dump (our side, compare with llama.cpp's `draft candidate` lines):",
    flush=True)
for i, d in enumerate(dump):
    say(f"[diag]  step {i}: x {d['token_in']} {d['token_in_txt']!r} pos {d['pos']}"
        f" |h| {d['h_norm']} top3 {d['top']}", flush=True)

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
rc=1
for try in 1 2; do
    torchrun --standalone --nproc_per_node=2 "$OUT/mtpdiag.py" "$M" "$HEAD" "$OUT" \
        > "$OUT/mtpdiag-$try.log" 2>&1
    rc=$?
    echo "== mtpdiag try $try exit $rc ($(date +%T))"
    cp "$OUT/mtpdiag-$try.log" "$OUT/mtpdiag.log"
    grep -aE '^\[diag\]' "$OUT/mtpdiag-$try.log" | tail -n 90
    if [ "$rc" = 0 ]; then
        break
    fi
    tail -n 20 "$OUT/mtpdiag-$try.log"
    if ! grep -aq 'OUT_OF_RESOURCES\|caught std::exception' "$OUT/mtpdiag-$try.log"; then
        echo "!! non e' la firma di trasporto: ritentare non servirebbe"
        break
    fi
    echo "!! firma di trasporto (S31/S33-2): niente misurato, ritento una volta ($(date +%T))"
done
[ "$rc" = 0 ] || fail=1

# 2. the non-graph `verify` battery at FULL level, run by the job itself and kept whole: in
#    S33-2 the same battery came in through `tests/gpu` (no `GEMMA_VERIFY_LEVEL=short` in that
#    job), said C12 violations at one of the seven lengths, and the test printed only
#    `out[-6000:]` -- the `RES`/`CACHE` lines of the culprit were cut off, so the Mac could not
#    read which gate failed. Here every line is in $OUT.
GEMMA_VERIFY_LEVEL=full timeout 2400 torchrun --standalone --nproc_per_node=2 \
    tests/gpu/_gemma_verify_worker.py > "$OUT/gemma-verify-full.log" 2>&1
rc=$?
echo "== verify battery full exit $rc ($(date +%T))"
grep -anE 'RES len=|TEXT len=|CACHE len=|SAME T=|ALL OK|C12 violations|prewarm|warm-up' \
    "$OUT/gemma-verify-full.log" | head -n 40
echo "-- righe FAIL:"
grep -an 'FAIL' "$OUT/gemma-verify-full.log" | head -n 20
tail -n 12 "$OUT/gemma-verify-full.log"
[ "$rc" = 0 ] || fail=1

# 3. Gemma regression (C10) and the GPU suite at its suite level, so the section's last job
#    covers 2.9 (the export is what S33-2 forgot: test_gemma_verify.py:4-8 asks for it)
scripts/regress.sh gemma4 > "$OUT/canary.log" 2>&1
rc=$?
echo "== canary gemma4 exit $rc ($(date +%T))"
tail -n 6 "$OUT/canary.log"
[ "$rc" = 0 ] || fail=1
export GEMMA_VERIFY_LEVEL=short
python -m pytest -q -rf --tb=line tests/gpu > "$OUT/pytest-gpu.log" 2>&1
rc=$?
echo "== tests/gpu exit $rc ($(date +%T))"
tail -n 8 "$OUT/pytest-gpu.log"
[ "$rc" = 0 ] || fail=1

uptime
echo "== end $(date +%T) job_rc=$fail"
exit "$fail"
