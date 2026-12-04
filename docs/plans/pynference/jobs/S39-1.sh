#!/usr/bin/env bash
# job: S39-1
# timeout: 115
# scopo: S39 passo 2 — la validazione della versione finale, un solo job (2.4):
#   1) canaro + C10: `regress.sh gemma4` (atteso PASS; se rosso CANARY-RED, salta
#      tutto ed esce 0 con la summary — modello S28-2);
#   2) `regress.sh qwen35-27b` (atteso PASS, golden S21);
#   3) gate C8 dei due MoE: `compare_probs.py ours --ref` (2 rank) + `diff
#      --strict` contro i `ref_probs.json` golden di S17/S26 (il riferimento
#      llama.cpp è già pagato lì; la gate è il criterio, S28-2). Le fotografie
#      `regress.sh` dei MoE (attesa FAIL documentata) non si ripetono: S28 le ha
#      già scritte e il piano non le chiede in questa scheda;
#   4) `spec_bench` completo SU UN SOLO MODELLO: gemma4, l'unico che lo speculativo
#      ce l'ha e lo usa. I bracci sono gli stessi quattro di S34-3 (ngram k3, MTP
#      k3 fisso, MTP adattamento k<=3 = la strada del chat, k<=7 = il tetto che
#      `verify` permette), 6 prompt golden, 256 token, greedy, off e drafter nello
#      stesso processo: è la tabella che il passo 4 metterà in README/models.md
#      sulla versione finale del codice. NIENTE braccio speculativo su qwen35
#      (S36, decisione C: il ciclo perde il dispositivo — nessun job di S39 ne
#      lancia) e niente sui MoE (nessun `spec_max`, S38: degraderebbero a off).
#   5) suite `tests/gpu` per ultima (`GEMMA_VERIFY_LEVEL=short`, nota S36):
#      `--spec auto` tocca gli entry point, quindi la suite è il gate di 2.9.
# Nessun llama.cpp: la gate C8 usa i JSON golden già prodotti in S17/S26.
set -uo pipefail
OUT="$PYI_JOB_OUT"
mkdir -p "$OUT"
MG=/nvme/gguf/gemma-4/gemma-4-31B-it-Q8_0.gguf
MH=/nvme/gguf/gemma-4/mtp-gemma-4-31B-it-Q8_0.gguf
MO=/nvme/gguf/gpt-oss-120b/gpt-oss-120b-MXFP4.gguf
GO=tests/golden/gpt-oss-120b
MQ=/nvme/Strata-data/models/unsloth-UD-IQ4_XS-v31/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf
GQ=tests/golden/qwen4exp
fail=0
echo "== start $(date +%T)"
uptime

clean() { grep -a -v -E "CCL_WARN|^W1|UserWarning|warn|stage.copy_" "$1"; }

# wrapper S17 (verbatim da scripts/regress.sh): bench/ con la factory tokenizer GGUF
cat > "$OUT/run_bench.py" <<'RBEOF'
"""Run a bench/ script with load_tokenizer as its tokenizer factory (S17)."""
import os
import sys

sys.path.insert(0, os.getcwd())
from pynference.tokenizer import load_tokenizer  # noqa: E402

module, argv = sys.argv[1], sys.argv[2:]
mod = __import__(module, fromlist=["main"])
mod.Tokenizer = load_tokenizer
sys.argv = [module] + argv
mod.main()
RBEOF

# ---- 1) canaro + C10: regress.sh gemma4 --------------------------------------
timeout 900 bash scripts/regress.sh gemma4 > "$OUT/regress_gemma4.log" 2>&1
rc_g=$?
echo "== regress gemma4 exit $rc_g ($(date +%T)) (atteso 0 = canaro + C10)"
clean "$OUT/regress_gemma4.log" | grep -aE "max \|dp\||ppl: baseline|PASS|FAIL" | tail -n 8
if [ $rc_g -ne 0 ]; then
  echo "== CANARY-RED: gemma regress rossa — resto saltato $(date +%T)"
  echo "== summary: gemma=$rc_g qwen35=- gptoss=- q4exp=- bench=- gpu=- job_rc=1"
  echo "== end $(date +%T)"
  exit 0
fi

# ---- 2) regress.sh qwen35-27b --------------------------------------------------
timeout 900 bash scripts/regress.sh qwen35-27b > "$OUT/regress_qwen35.log" 2>&1
rc_q=$?
echo "== regress qwen35-27b exit $rc_q ($(date +%T)) (atteso 0)"
clean "$OUT/regress_qwen35.log" | grep -aE "max \|dp\||ppl: baseline|PASS|FAIL" | tail -n 8
[ $rc_q -eq 0 ] || fail=1

# ---- 3) gate C8 dei due MoE ----------------------------------------------------
rc_gptoss=- rc_q4exp=-
gate () {                        # tag, modello, dir golden
  local tag=$1 m=$2 g=$3
  timeout 1500 torchrun --nproc_per_node=2 "$OUT/run_bench.py" \
      bench.compare_probs ours --ref "$g/ref_probs.json" -m "$m" \
      --decode fused -o "$OUT/ours_$tag.json" > "$OUT/ours_$tag.log" 2>&1
  local rc_o=$?
  python bench/compare_probs.py diff --strict "$g/ref_probs.json" \
      "$OUT/ours_$tag.json" > "$OUT/diff_$tag.log" 2>&1
  local rc_d=$?
  eval "rc_$tag=$rc_o/$rc_d"
  echo "== gate $tag ours/diff exit $rc_o/$rc_d ($(date +%T)) (attesi 0/0)"
  clean "$OUT/diff_$tag.log" | tail -n 8
  [ $rc_o -eq 0 ] && [ $rc_d -eq 0 ] || fail=1
}
gate gptoss "$MO" "$GO"
gate q4exp  "$MQ" "$GQ"

# ---- 4) spec_bench completo su gemma4 (gli stessi 4 bracci di S34-3) ----------
arm () {                          # nome, argomenti del bench
  local name=$1 rc=1 try log
  shift
  for try in 1 2; do
    log="$OUT/bench-$name-$try.log"
    echo "-- spec_bench $name start $(date +%T)"
    torchrun --standalone --nproc_per_node=2 bench/spec_bench.py -m "$MG" \
        --spec-draft-model "$MH" --max-tokens 256 --warmup 1 "$@" \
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
"""The S39 table from the bench JSONs: one row per arm (mean, worst, identical).

Read-only over the four JSONs; the goals line is printed per arm but does NOT
gate here (C15: goals, not blocking — and the same arms' gate was S34's card,
not this one). What this prints is what step 4's README/models.md table cites
on the final code, so a missing or unreadable JSON is the failure here."""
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
rc=$?
echo "== spec_bench table exit $rc ($(date +%T))"
[ $rc -eq 0 ] || fail=1

# ---- 5) suite tests/gpu per ultima (2.9.2) -------------------------------------
GEMMA_VERIFY_LEVEL=short python -m pytest -q -rf --tb=line tests/gpu > "$OUT/pytest-gpu.log" 2>&1
rc_gpu=$?
echo "== tests/gpu exit $rc_gpu ($(date +%T)) (atteso 0)"
grep -E "^(FAILED|ERROR)" "$OUT/pytest-gpu.log" | head -n 40
tail -n 4 "$OUT/pytest-gpu.log"
[ $rc_gpu -eq 0 ] || fail=1

uptime
ls -l "$OUT"
echo "== summary: gemma=$rc_g qwen35=$rc_q gptoss=$rc_gptoss q4exp=$rc_q4exp gpu=$rc_gpu job_rc=$fail"
echo "== end $(date +%T) job_rc=$fail"
exit "$fail"
