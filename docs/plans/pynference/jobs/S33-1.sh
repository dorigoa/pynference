#!/usr/bin/env bash
# job: S33-1
# timeout: 80
# scopo: S33 passo 5 — il drafter MTP di Gemma misurato, contro sé stesso e contro llama.cpp.
#
#   1. `bench/spec_bench.py --spec mtp --spec-k 3 --spec-draft-model HEAD` (C15): i 6 prompt
#      golden, 256 token, greedy, `off` e `mtp` nello stesso processo e sullo stesso modello.
#      È il contratto che può dire "no": `identical` sul testo (C12/C14) e i numeri nostri
#      (drafted/accepted, steps, speedup). In più ora stampa i contatori della testa (`steps`,
#      `desync`): se l'accettazione è sotto quella di llama.cpp la prima domanda è se la testa
#      avesse ancora addosso l'hidden del target, e questa è l'unica riga che lo dice.
#   2. llama.cpp, la referencia della scheda. Stesso modello, stessi 6 prompt (renderizzati con
#      la stessa `chat_prompt` che usa il bench, scritti in `$OUT/prompts/`), greedy, 256 token,
#      **con e senza** `--spec-type draft-mtp -md HEAD --spec-draft-n-max 3`.
#      I numeri di llama.cpp, in questa build, non sono chiavi di `/completion`: `draft_n` e
#      `draft_n_accepted` della scheda qui si chiamano i contatori di `/metrics`
#      (`llamacpp:spec_decode_num_draft_tokens_total`, `..._accepted_tokens_total`,
#      `..._drafts_total`, più `..._accepted_tokens_per_pos_total{position="i"}`), letti prima e
#      dopo ogni prompt così che il numero sia **per prompt**. Copia di sicurezza: la riga
#      `draft acceptance = ...` che il server scrive nel suo log per ogni slot liberato. Prima
#      di tutto si stampa `--help`: lì stanno i nomi veri dei flag e il `p_min` di default
#      (`S33-map.md`), cioè ciò che rende confrontabili le due accettazione.
#   3. il confronto che la scheda pretende: `accepted/drafted` nostro >= 0,85 volte quello di
#      llama.cpp, prompt per prompt e in totale, con accanto i testi (nostri off/mtp, e llama
#      con/senza draft) e i tok/s di tutte e quattro le strade.
#   4. canaro (C10) e `pytest tests/gpu` a livello short: `parallel.py`, `spec.py` e il ciclo
#      speculativo sono codice condiviso, quindi "Fatto quando" è verde solo se il resto del
#      motore non si è mosso.
set -uo pipefail
OUT="$PYI_JOB_OUT"
M=/nvme/gguf/gemma-4/gemma-4-31B-it-Q8_0.gguf
HEAD=/nvme/gguf/gemma-4/mtp-gemma-4-31B-it-Q8_0.gguf
LL=${PYI_LLAMA:-/opt/llama.cpp}
REF=docs/plans/pynference/tools/llama_ref.sh
PORT=8091
NMAX=3
NTOK=256
fail=0
echo "== start $(date +%T)"

# 0. the six golden prompts as plain text, rendered exactly as bench/spec_bench.py renders them
#    (so the two engines are asked the same characters, not two chat templates)
mkdir -p "$OUT/prompts"
python - "$OUT/prompts" <<'PY' > "$OUT/prompts.log" 2>&1
import json, os, sys
sys.path.insert(0, os.getcwd())
from pynference.tokenizer import chat_prompt

out = sys.argv[1]
names = []
for p in json.load(open("tests/golden/spec_prompts.json", encoding="utf-8")):
    text = chat_prompt(p["messages"]) if "messages" in p else p["text"]
    with open(os.path.join(out, p["name"] + ".txt"), "w", encoding="utf-8") as f:
        f.write(text)
    names.append(p["name"])
with open(os.path.join(out, "names.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(names) + "\n")
print(" ".join(f"{n}:{os.path.getsize(os.path.join(out, n + '.txt'))}" for n in names))
PY
rc=$?
echo "== prompts exit $rc ($(date +%T)): $(tr '\n' ' ' < "$OUT/prompts.log" 2>/dev/null)"
[ "$rc" = 0 ] || { tail -n 20 "$OUT/prompts.log"; exit 1; }

# the flags this build really has, and the defaults the comparison depends on (p_min)
"$LL/llama-server" --version > "$OUT/llama-version.log" 2>&1
echo "== llama-server --version exit $rc: $(tr '\n' ' ' < "$OUT/llama-version.log" | cut -c1-160)"
"$LL/llama-server" --help > "$OUT/llama-help.log" 2>&1
echo "== llama-server --help exit $rc ($(date +%T))"
grep -iE 'spec|draft|metrics' "$OUT/llama-help.log" | head -n 30

# 1. our own numbers: the contract that can say "no", first
echo "-- spec_bench mtp k=$NMAX start $(date +%T)"
torchrun --standalone --nproc_per_node=2 bench/spec_bench.py -m "$M" --spec mtp \
    --spec-k "$NMAX" --spec-draft-model "$HEAD" --max-tokens "$NTOK" \
    -o "$OUT/spec-mtp-k3.json" > "$OUT/spec-mtp-k3.log" 2>&1
rc=$?
echo "== spec_bench mtp exit $rc ($(date +%T))"
grep -aE 'drafter mtp|mean x|goals|identical|TEXT DIFFERS|rows at|control|TOO LONG|not available|Traceback|Error' \
    "$OUT/spec-mtp-k3.log" | tail -n 40
[ "$rc" = 0 ] || { echo "!! spec_bench mtp: a prompt was skipped, or a text split C12 does not forgive"; fail=1; }

# 2. llama.cpp, the reference of the card: one server per configuration, the same 6 prompts
cat > "$OUT/llamarun.py" <<'PY'
"""One llama-server, the 6 golden prompts, greedy: per-prompt draft counters and text."""
import hashlib, json, os, sys, urllib.request

base, tag, out, n_predict = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
with open(os.path.join(out, "prompts", "names.txt"), encoding="utf-8") as f:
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


recs = []
for i, name in enumerate(names):
    with open(os.path.join(out, "prompts", name + ".txt"), encoding="utf-8") as f:
        text = f.read()
    try:
        before, before_pos = counters()
        metrics_ok = True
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

run_llama() {           # $1 = tag, the rest = extra llama-server arguments
    local tag=$1 rc
    shift
    echo "-- llama-server $tag start $(date +%T)"
    if ! "$REF" server-start "$M" "$PORT" --metrics "$@" > "$OUT/llama-start-$tag.log" 2>&1; then
        echo "!! llama-server $tag non partito:"
        tail -n 25 "$OUT/llama-server-$PORT.log" 2>/dev/null
        "$REF" server-stop "$PORT" || true
        return 1
    fi
    echo "== up ($(date +%T)): $(tr '\n' ' ' < "$OUT/llama-start-$tag.log" | cut -c1-120)"
    python "$OUT/llamarun.py" "http://127.0.0.1:$PORT" "$tag" "$OUT" "$NTOK" \
        > "$OUT/llama-$tag.log" 2>&1
    rc=$?
    "$REF" server-stop "$PORT" || true
    cp "$OUT/llama-server-$PORT.log" "$OUT/llama-server-$tag.log" 2>/dev/null
    echo "== llama $tag exit $rc ($(date +%T))"
    tail -n 10 "$OUT/llama-$tag.log"
    grep -aE 'draft acceptance|acc per pos' "$OUT/llama-server-$tag.log" | tail -n 14
    return $rc
}

run_llama off
rc=$?
echo "== llama off exit $rc ($(date +%T))"
[ "$rc" = 0 ] || fail=1
run_llama on --spec-type draft-mtp -md "$HEAD" --spec-draft-n-max "$NMAX"
rc=$?
echo "== llama on exit $rc ($(date +%T))"
[ "$rc" = 0 ] || fail=1

# 3. the verdict the card asks for: accepted/drafted ours >= 0,85x llama.cpp's, + the texts
cat > "$OUT/compare.py" <<'PY'
"""The card's comparison: our acceptance against llama.cpp's, per prompt and in total."""
import json, os, sys

out, GATE = sys.argv[1], 0.85


def load(name):
    path = os.path.join(out, name)
    return None if not os.path.exists(path) else json.load(open(path, encoding="utf-8"))


off, on, ours = load("llama-off.json"), load("llama-on.json"), load("spec-mtp-k3.json")
missing = [n for n, d in (("llama-off.json", off), ("llama-on.json", on),
                          ("spec-mtp-k3.json", ours)) if d is None]
if missing:
    print(f"INCONCLUSIVE: missing {', '.join(missing)}")
    raise SystemExit(2)

oursr = {r["name"]: r for r in ours["prompts"]}
onr = {r["name"]: r for r in on["prompts"]}
offr = {r["name"]: r for r in off["prompts"]}
names = [r["name"] for r in ours["prompts"]]

def num(value, spec=".3f"):
    return "-" if value is None else format(value, spec)


def frac(numerator, denominator):
    return f"{numerator}/{denominator}"


print(f"{'prompt':13} {'llama acc/draft':>16} {'rate':>7} | {'ours acc/draft':>15} "
      f"{'rate':>7} {'ours/llama':>10} | {'tok/s off':>9} {'llama on':>8} {'ours on':>8} "
      f"{'ident':>6} {'llama text':>10}")
tot = {"l_draft": 0, "l_acc": 0, "o_draft": 0, "o_acc": 0}
gate_rows, ll_same, our_same = [], 0, 0
for name in names:
    o, l, plain = oursr.get(name), onr.get(name), offr.get(name)
    if o is None or l is None or plain is None:
        print(f"{name:13} skipped or missing on one side")
        continue
    rate_l, rate_o = l.get("accept_rate"), o.get("accept_rate")
    ratio = (rate_o / rate_l) if rate_l and rate_o is not None else None
    if ratio is not None:
        gate_rows.append((name, ratio))
    tot["l_draft"] += l.get("draft_n") or 0
    tot["l_acc"] += l.get("draft_n_accepted") or 0
    tot["o_draft"] += o.get("drafted") or 0
    tot["o_acc"] += o.get("accepted") or 0
    same_text = l.get("content_sha1") == plain.get("content_sha1")
    ll_same += same_text
    our_same += bool(o.get("identical"))
    print(" ".join([
        f"{name:13}",
        f"{frac(l.get('draft_n_accepted'), l.get('draft_n')):>16}",
        f"{num(rate_l):>7}", "|",
        f"{frac(o.get('accepted'), o.get('drafted')):>15}",
        f"{num(rate_o):>7}",
        f"{num(ratio, '.2f'):>10}", "|",
        f"{num(o.get('tok_s_off'), '.1f'):>9}",
        f"{num(l.get('tok_s'), '.1f'):>8}",
        f"{num(o.get('tok_s_on'), '.1f'):>8}",
        f"{str(o.get('identical')):>6}",
        f"{('same' if same_text else 'DIFFER'):>10}",
    ]))

rate_l = tot["l_acc"] / tot["l_draft"] if tot["l_draft"] else None
rate_o = tot["o_acc"] / tot["o_draft"] if tot["o_draft"] else None
if rate_l is None or rate_o is None:
    print("INCONCLUSIVE: no draft counters on one side "
          f"(llama draft {tot['l_draft']}, ours {tot['o_draft']}) -- /metrics or the drafter")
    raise SystemExit(2)
ratio = rate_o / rate_l
print(f"TOTAL llama accepted {tot['l_acc']}/{tot['l_draft']} = {rate_l:.4f}   "
      f"ours {tot['o_acc']}/{tot['o_draft']} = {rate_o:.4f}   ratio {ratio:.3f}")
print(f"GOAL ours >= {GATE}x llama.cpp ({GATE * rate_l:.4f}): "
      f"{'yes' if ratio >= GATE else 'no'}")
for name, r in gate_rows:
    print(f"  per-prompt ratio {name}: {r:.3f} {'ok' if r >= GATE else 'UNDER'}")
print(f"ours identical {our_same}/{len(names)} (C12, the bench's own verdict) · "
      f"llama same text with/without draft {ll_same}/{len(names)}")
print(f"llama sanity: the no-draft run drafted {sum((r.get('draft_n') or 0) for r in off['prompts'])}"
      " (must be 0)")
raise SystemExit(0 if ratio >= GATE else 1)
PY

python "$OUT/compare.py" "$OUT" > "$OUT/compare.log" 2>&1
rc=$?
echo "== compare exit $rc ($(date +%T))"
tail -n 20 "$OUT/compare.log"
[ "$rc" = 0 ] || { echo "!! il confronto di accettazione non è verde (rc=$rc)"; fail=1; }

# 4. Gemma regression (C10) and the whole GPU suite: the speculation loop, spec.py and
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

"$REF" server-stop "$PORT" || true
uptime
ls -l "$OUT"
echo "== end $(date +%T) job_rc=$fail"
exit $fail
