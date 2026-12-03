#!/usr/bin/env bash
# job: S35-3
# timeout: 100
# scopo: S35 passo 4 — la prova d'insieme di `verify` + `rollback` sul modello vero
#   (Qwen3.8-27B Q8, tensor-parallel world 2), più le regressioni della sezione.
#
#   A) la batteria `tests/gpu/_qwen35_rollback_worker.py` a `QWEN_VERIFY_LEVEL=full`:
#      le **quattro lunghezze della scheda (5, 100, 1000, 3000 token)**, 8 round di
#      `verify` + `rollback` per lunghezza con `T` che cicla 2/4/8 e `k` casuale in `1…T`
#      (i «rollback a punti casuali» della scheda), le porte BLOCK / STEP(C12) / POISON,
#      gli scarti di stati e storie della convoluzione contro la catena di `decode`.
#      Per ogni lunghezza, in più, i **32 passi seguenti** del contratto: dallo stato che
#      i round lasciano si fanno due bracci — A) `verify` del blocco + `rollback(pos0+k)`
#      e poi 32 passi greedy del modello; B) lo stesso `Snap` ripristinato e gli `k` token
#      tenuti passati uno alla volta, e poi gli stessi 32 passi — e si confrontano i
#      logits. È la lettura di «confronto con un modello nuovo»: lo stesso modello rimesso
#      a bit in un identico (vedi «Deviazioni» del report: una seconda `load_model` costa
#      altri 15,25 GB/rank su una GPU che ne ha 15,43 liberi). Due bracci per lunghezza:
#      `k = 1` (il `rollback` più largo, `T-1` righe nascoste) e `k = T` (blocco accettato
#      del tutto, il percorso d'impegno). Porta C12 clausola 2: le due sequenze greedy non
#      si separano, e dove si separano il braccio pulito era su un quasi-pareggio; `drift`
#      è stampato e non porta. Per ultimo `TIME`: `decode`, `verify(T)`, `verify(T)` +
#      `rollback(T)` per `T = 2,4,8` → sono **i tempi del passo 3** che il job S35-2 non
#      ha misurato (il difetto del `restore`, corretto in 4733596).
#      Una `RES` e due `TEXT` per lunghezza. Se un tentativo muore sulla **firma di
#      trasporto** (S31: `OUT_OF_RESOURCES` / `caught std::exception` / `Timeout (`) si
#      ritenta **una sola volta** e **solo** sulle lunghezze rimaste senza `RES`
#      (`QWEN_VERIFY_LENGTHS`), così un rosso vero non viene nascosto da un ritento e il
#      tentativo perso costa il minimo. Il verdetto è l'**unione** dei due log.
#   B) `scripts/regress.sh qwen35-27b` (C10 sul modello che la sezione tocca).
#   C) canaro `scripts/regress.sh gemma4` (C10, 2.9: la sezione tocca `deltanet.py`).
#   D) `pytest -q -rf --tb=line tests/gpu` con `QWEN_VERIFY_LEVEL=short` (2.9: l'ultimo
#      job della sezione esegue `tests/gpu`; il worker fa il suo giro corto).
#
#   Nulla fuori da `$PYI_JOB_OUT`.
set -uo pipefail
OUT="$PYI_JOB_OUT"
fail=0
echo "== start $(date +%T)"
python -c 'import torch; print("[env] torch", torch.__version__, "xpu devices",
           torch.xpu.device_count())' 2>&1 | tail -n 2

LENS="5 100 1000 3000"
SIG='OUT_OF_RESOURCES\|caught std::exception\|UR_RESULT_ERROR\|Timeout ('

battery () {   # $1 = logfile, $2 = lunghezze da fare ("" = tutte e quattro)
  local log=$1 lens=$2 rc
  echo "-- battery start $(date +%T) lengths='${lens:-$LENS}'"
  if [ -n "$lens" ]; then export QWEN_VERIFY_LENGTHS="$lens"; else unset QWEN_VERIFY_LENGTHS; fi
  QWEN_VERIFY_LEVEL=full timeout 1800 torchrun --standalone --nproc_per_node=2 \
      tests/gpu/_qwen35_rollback_worker.py > "$log" 2>&1
  rc=$?
  echo "== battery exit $rc ($(date +%T)) -> $(basename "$log")"
  grep -aE '^\[qwen35\]|^\[mem\]|^RES |^TEXT |^TIME |^ALL OK|Traceback|Error|error:' \
      "$log" | head -n 120
  tail -n 8 "$log"
  return $rc
}

# A) the four lengths of the card, 8 rounds each, the 32 free steps of both arms, timings
log1="$OUT/qwen35-rollback.log"
battery "$log1" ""
rc=$?
missing=""
for L in $LENS; do grep -aq "^RES len=$L " "$log1" || missing="$missing $L"; done
echo "-- missing lengths: '${missing# }' ($(date +%T))"
if [ -n "$missing" ] && grep -aq "$SIG" "$log1"; then
  echo "!! backend CCL/level_zero o watchdog (S31): niente misurato su${missing}, ritento"
  battery "$OUT/qwen35-rollback-resume.log" "$missing"
else
  [ -n "$missing" ] && echo "!! lunghezze senza RES ma non e' la firma di trasporto: niente ritento"
fi

python - "$OUT" $LENS <<'PYEOF'
"""Union verdict of the battery attempts: for every length of the card the log must show
its `RES ... OK`, the two `TEXT ... OK` arms (k = 1 and k = T, the two edges of the
rollback), and one `TIME` line for the whole run (the card asks for the cost of
verify+rollback, the thing S35-2 never measured). A length that only a resumed attempt
measured counts: that is what the per-length resume is for."""
import glob, re, sys

out_dir, lengths = sys.argv[1], [int(x) for x in sys.argv[2:]]
lines = []
for path in sorted(glob.glob(out_dir + "/qwen35-rollback*.log")):
    lines += open(path, "rb").read().decode("utf-8", "replace").splitlines()

bad = []
for L in lengths:
    res = [l for l in lines if l.startswith(f"RES len={L} ")]
    txt = [l for l in lines if l.startswith(f"TEXT len={L} ")]
    good = [l for l in res if l.endswith(" OK")]
    tok = [l for l in txt if l.endswith(" OK")]
    ks = sorted({int(re.search(r" k=(\d+)", l).group(1)) for l in tok})
    print(f"[verdict] len={L} res_ok={len(good)}/{len(res)} text_ok={len(tok)}/{len(txt)} "
          f"k={ks or '-'}")
    if not good:
        bad.append(f"len={L}: no green RES line ({res or 'none at all'})")
    if len(tok) < 2:
        bad.append(f"len={L}: fewer than two green TEXT arms (k={ks or 'none'})")
    for l in res + txt:
        if l.endswith(" FAIL"):
            bad.append(f"len={L}: red line {l!r}")
time_lines = [l for l in lines if l.startswith("TIME ")]
print(f"[verdict] TIME lines={len(time_lines)}: {(time_lines[-1] if time_lines else 'none')[:200]}")
if not time_lines:
    bad.append("no TIME line: the cost of verify/rollback is still unmeasured")
if not [l for l in lines if l == "ALL OK"]:
    bad.append("no ALL OK in any attempt")
print("[verdict] " + ("BATTERY OK" if not bad else "BATTERY FAIL: " + "; ".join(bad)))
sys.exit(1 if bad else 0)
PYEOF
rc=$?
echo "== battery verdict exit $rc ($(date +%T))"
[ "$rc" = 0 ] || fail=1

# B) the section's model regression (C10)
scripts/regress.sh qwen35-27b > "$OUT/regress-qwen35-27b.log" 2>&1
rc=$?
echo "== regress qwen35-27b exit $rc ($(date +%T))"
grep -aE '^(PASS|FAIL)|max \|dp\||Final estimate|rel diff|problems|== ' \
    "$OUT/regress-qwen35-27b.log" | tail -n 20
grep -q "PASS" "$OUT/regress-qwen35-27b.log" || fail=1

# C) the Gemma canary (C10, 2.9): deltanet.py is shared code
scripts/regress.sh gemma4 > "$OUT/canary.log" 2>&1
rc=$?
echo "== canary gemma4 exit $rc ($(date +%T))"
grep -aE '^(PASS|FAIL)|max \|dp\||Final estimate|rel diff|problems' "$OUT/canary.log" | tail -n 15
grep -q "PASS" "$OUT/canary.log" || fail=1

# D) the GPU suite (the worker runs its short battery; gemma/gptoss/deltanet come along)
export QWEN_VERIFY_LEVEL=short
python -m pytest -q -rf --tb=line tests/gpu > "$OUT/pytest-gpu.log" 2>&1
rc=$?
echo "== tests/gpu exit $rc ($(date +%T))"
grep -aE '^(FAILED|ERROR)|passed|failed|short test summary' "$OUT/pytest-gpu.log" | tail -n 25
[ "$rc" = 0 ] || fail=1

uptime
ls -l "$OUT"
echo "== end $(date +%T) job_rc=$fail"
exit "$fail"
