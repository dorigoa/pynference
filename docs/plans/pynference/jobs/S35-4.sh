#!/usr/bin/env bash
# job: S35-4
# timeout: 75
# scopo: S35 passo 4, la chiusura che a S35-3 manca — il **canaro Gemma**.
#
#   S35-3 ha portato a casa tutto il suo lato qwen35 (le quattro lunghezze della scheda
#   5/100/1000/3000 con `RES … OK`, due `TEXT … OK` per lunghezza con `k = 1` e `k = T`,
#   `TIME` con i tempi di `verify`/`rollback` che S35-2 non aveva misurato, `ALL OK`,
#   `regress.sh qwen35-27b` PASS, canaro `regress.sh gemma4` PASS), e ha perso **solo**
#   `pytest tests/gpu` su `test_gemma_verify_rollback` (1 failed / 266 passed / 7 skipped):
#   il worker gemma ha scritto `C12 violations`, ma lo script del job — come quello di
#   S35-2 e di S33-2 — non esportava `GEMMA_VERIFY_LEVEL=short` (che `test_gemma_verify.py:4-8`
#   chiede), quindi dalla suite è entrata la batteria **full** (5, 500, 1000, 1020, 1023,
#   1024, 1500; 20 round) e il test stampa solo `out[-6000:]`: le righe `RES`/`CACHE`/`SAME`
#   della lunghezza colpevole sono tagliate e dal Mac non si legge **quale** gate ha detto
#   FAIL. Le quattro lunghezze visibili (1020, 1023, 1024, 1500) sono verdi su tutto.
#
#   Perché è il canaro e non il lavoro di S35: tra S35-2 e S35-3 il codice gemma non è
#   cambiato **una riga** (i due commit in mezzo toccano `tests/gpu/_qwen35_rollback_worker.py`
#   e i test qwen35), le estrazioni del worker sono **seminate** (`random.Random(SEED + len)`:
#   a 1023/1024/1500 `verified`/`kept`/`ctx` tornano identici a S33-3, mentre i `drift` no),
#   la batteria full **passava** dentro la suite di S35-2 due ore prima, e S33-2 aveva avuto
#   lo stesso identico rosso ilegibile — S33-3 la rifaceva diretta, verde su tutte e 7 le
#   lunghezze, zero righe `FAIL`: «non riproducibile, era la scossa».
#
#   Questo job rifà la stessa cosa, in una finestra sola:
#   A) la batteria gemma `full` girata **diretta** dal job con log **intero** in
#      `$OUT/gemma-verify-full.log` (2.4 punto 1: tutto ciò che il passo deve eseguire su
#      GPU, qui), e in stdout le righe `RES`/`TEXT`/`CACHE`/`SAME` + ogni `FAIL` col numero
#      di riga: deve dire **quale** lunghezza e **quale** gate, se dice ancora FAIL.
#      Ritenta **una sola volta**, con lo stesso errore di trasporto di S31/S33 (`OUT_OF_
#      RESOURCES` / `caught std::exception` / `Timeout (`) e **solo** sulle lunghezze rimaste
#      senza `RES` (`GEMMA_VERIFY_LENGTHS`), così un rosso vero non viene coperto da un
#      ritento. Verdetto = unione dei log: `RES … OK` + `SAME … OK` per ogni lunghezza, `ALL
#      OK`, nessuna riga `FAIL`.
#   B) `pytest -q tests/gpu` **con** `export GEMMA_VERIFY_LEVEL=short` (2.9 punto 2: l'ultimo
#      job della sezione esegue la suite verde; è l'export che S35-2 e S35-3 hanno scordato).
#   Niente qwen35: la sua batteria, la sua regressione e il canaro C10 sono verdi in S35-3 e
#   il loro log è già committato. Nessun codice di produzione in questo job.
#
#   Nulla fuori da `$PYI_JOB_OUT`.
set -uo pipefail
OUT="$PYI_JOB_OUT"
fail=0
echo "== start $(date +%T)"
python -c 'import torch; print("[env] torch", torch.__version__, "xpu devices",
           torch.xpu.device_count())' 2>&1 | tail -n 2

LENS="5 500 1000 1020 1023 1024 1500"
SIG='OUT_OF_RESOURCES\|caught std::exception\|UR_RESULT_ERROR\|Timeout ('

gbattery () {   # $1 = logfile, $2 = lunghezze da fare ("" = tutte e sette)
  local log=$1 lens=$2 rc
  echo "-- gemma battery start $(date +%T) lengths='${lens:-$LENS}'"
  if [ -n "$lens" ]; then export GEMMA_VERIFY_LENGTHS="$lens"; else unset GEMMA_VERIFY_LENGTHS; fi
  GEMMA_VERIFY_LEVEL=full timeout 2400 torchrun --standalone --nproc_per_node=2 \
      tests/gpu/_gemma_verify_worker.py > "$log" 2>&1
  rc=$?
  echo "== gemma battery exit $rc ($(date +%T)) -> $(basename "$log")"
  grep -anE '^\[gemma4\]|^RES len=|^TEXT len=|^CACHE len=|^SAME T=|^TIME |^ALL OK|C12 violations|Traceback' \
      "$log" | head -n 80
  echo "-- righe FAIL:"
  grep -an 'FAIL' "$log" | head -n 20
  tail -n 8 "$log"
  return $rc
}

# A) the Gemma canary battery, whole log this time (S33-3's shape: the culprit lines must
#    come back, or the red is unreadable a third time)
log1="$OUT/gemma-verify-full.log"
gbattery "$log1" ""
missing=""
for L in $LENS; do grep -aq "^RES len=$L " "$log1" || missing="$missing $L"; done
echo "-- missing lengths: '${missing# }' ($(date +%T))"
if [ -n "$missing" ] && grep -aq "$SIG" "$log1"; then
  echo "!! firma di trasporto (S31/S33-2): niente misurato su${missing}, ritento una volta"
  gbattery "$OUT/gemma-verify-resume.log" "$missing"
else
  [ -n "$missing" ] && echo "!! lunghezze senza RES ma non e' la firma di trasporto: niente ritento"
fi

python - "$OUT" $LENS <<'PYEOF'
"""Union verdict of the Gemma attempts: for every length of the S31 battery the log must
show its `RES ... OK` and its `SAME ... OK`, plus one `ALL OK` and no red line anywhere.
`SAME` (verify vs decode on one and the same state, C12 clause 1) is asked for by name
because it is the gate that does not appear in `RES`: a length can print a green `RES` and
still be counted red by the worker if `same_state` raised. A length only a resumed attempt
measured counts (that is what GEMMA_VERIFY_LENGTHS is for)."""
import glob, sys

out_dir, lengths = sys.argv[1], [int(x) for x in sys.argv[2:]]
lines = []
for path in sorted(glob.glob(out_dir + "/gemma-verify-*.log")):
    lines += open(path, "rb").read().decode("utf-8", "replace").splitlines()

bad = []
for L in lengths:
    res = [l for l in lines if l.startswith(f"RES len={L} ") or l.startswith(f"RES len={L}\t")]
    # `SAME` prints no length (it runs once per length, in order): count the lines, not keys
    good = [l for l in res if l.endswith(" OK")]
    print(f"[verdict] len={L} res_ok={len(good)}/{len(res)}")
    if not good:
        bad.append(f"len={L}: no green RES line ({res or 'none at all'})")
    for l in res:
        if l.endswith("FAIL"):
            bad.append(f"len={L}: red line {l!r}")
same = [l for l in lines if l.startswith("SAME T=")]        # the indented per-row lines are
n_same_ok = len([l for l in same if l.endswith(" OK")])      # spaced, so they stay out
print(f"[verdict] SAME lines={len(same)} ok={n_same_ok} (one per length)")
for l in same:
    if l.endswith("FAIL"):
        bad.append(f"red SAME line {l!r}")
if n_same_ok < len(lengths):
    bad.append(f"fewer than {len(lengths)} green SAME lines ({n_same_ok})")
for l in lines:
    if l.startswith(("TEXT len=", "CACHE len=")) and l.endswith("FAIL"):
        bad.append(f"red line {l!r}")
if not [l for l in lines if l == "ALL OK"]:
    bad.append("no ALL OK in any attempt")
print("[verdict] " + ("GEMMA OK" if not bad else "GEMMA FAIL: " + "; ".join(bad)))
sys.exit(1 if bad else 0)
PYEOF
rc=$?
echo "== gemma verdict exit $rc ($(date +%T))"
[ "$rc" = 0 ] || fail=1

# B) the GPU suite at its suite level: the export is what S35-2/S35-3 forgot
export GEMMA_VERIFY_LEVEL=short
python -m pytest -q -rf --tb=line tests/gpu > "$OUT/pytest-gpu.log" 2>&1
rc=$?
echo "== tests/gpu exit $rc ($(date +%T))"
grep -aE '^(FAILED|ERROR)|passed|failed|short test summary' "$OUT/pytest-gpu.log" | tail -n 25
[ "$rc" = 0 ] || fail=1

uptime
ls -l "$OUT"
echo "== end $(date +%T) job_rc=$fail"
exit "$fail"
