#!/usr/bin/env bash
# job: S29-5
# timeout: 45
# scopo: chiudere 2.9.2, l'unico passo rimasto di S29: l'ultimo job della
#        sezione deve eseguire `python -m pytest -q tests/gpu` e la regressione
#        di Gemma (C10) e trovarle entrambe verdi. Nient'altro: i dati di banda,
#        sweep, c(T) e generazioni sono gia' raccolti (S29-3) e `tests/gpu` era
#        verde in S29-4 (239 passati / 7 saltati) dopo il fix 2a449eb.
#        Il canaro gemma4 era rosso da tre esecuzioni con numeri stabili (ppl
#        10098,7717, golden 10064,7540) e la causa indicata in "Problemi aperti"
#        e' il file GGUF ricopiato su PC il 2026-11-26: la ripresa di S29 parte
#        dal presupposto che fuori dal repo il problema sia stato sistemato.
#        Ordine come in S28/S29-4: canaro a macchina fredda (try2 solo se try1
#        e' rosso), poi pytest, poi canaro di nuovo per avere la coppia.
set -uo pipefail
OUT="$PYI_JOB_OUT"
echo "== start $(date +%T)"

# 1. canaro gemma4 (C10)
scripts/regress.sh gemma4 > "$OUT/canary1.log" 2>&1; RC=$?
echo "== canary gemma4 try1 exit $RC ($(date +%T))"
grep -vE "CCL_WARN|^W1" "$OUT/canary1.log" | tail -n 14
if [ $RC -ne 0 ]; then
  scripts/regress.sh gemma4 > "$OUT/canary2.log" 2>&1; RC2=$?
  echo "== canary gemma4 try2 exit $RC2 ($(date +%T))"
  grep -vE "CCL_WARN|^W1" "$OUT/canary2.log" | tail -n 14
fi

# 2. tests/gpu: kernel _q8_gemm incluso, forme di Gemma fino a M = 8
python -m pytest -q -rf --tb=line tests/gpu > "$OUT/pytest-gpu.log" 2>&1; RC=$?
echo "== tests/gpu exit $RC ($(date +%T))"
grep -E "^(FAILED|ERROR)" "$OUT/pytest-gpu.log" | head -n 40
tail -n 4 "$OUT/pytest-gpu.log"

# 3. canaro a GPU gia' usata da pytest: la coppia serve a escludere che il
#    rosso dipenda dallo stato della macchina dentro la stessa finestra
scripts/regress.sh gemma4 > "$OUT/canary-after-pytest.log" 2>&1
echo "== canary gemma4 after pytest exit $? ($(date +%T))"
grep -vE "CCL_WARN|^W1" "$OUT/canary-after-pytest.log" | tail -n 14

uptime
ls -l "$OUT"
echo "== end $(date +%T)"
