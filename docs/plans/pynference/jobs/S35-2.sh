#!/usr/bin/env bash
# job: S35-2
# timeout: 60
# scopo: S35 passo 3 — `Qwen35.rollback` sul modello vero (Qwen3.8-27B Q8, tensor-parallel
#   world 2). Una sola carica del modello esegue tutta la batteria
#   (`tests/gpu/_qwen35_rollback_worker.py` sotto torchrun), livello `full`:
#
#   A) per ogni lunghezza di contesto (100 e 1000 token) 8 round di `verify` + `rollback`,
#      con `T` che cicla 2/4/8 e il punto di accettazione `k` casuale in `1…T`. Ogni round
#      parte dallo **stesso** stato ripreso da uno `Snap` (stati ricorrenti, storie della
#      convoluzione, righe KV del blocco, `n_past`) e fa tre letture:
#        1. `verify` → `rollback(pos0+k)` → le righe KV nascoste (quelle tra `pos0+k+1` e
#           `pos0+T-1`, piene di 300) → `decode(nxt)`: se qualcuno leggesse oltre `n_past`
#           il logit esplode → cancella la riga della porta POISON;
#        2. la stessa cosa senza veleno → `decode(nxt)`: è il passo che il blocco rifiutato
#           deve sostituire;
#        3. `k` `decode` one-to-one → `decode(nxt)`: la strada vera di `decode`.
#      Porte: **BLOCK** = la riga `k-1` di `verify` contro il `decode` che giudica (è
#      `attn_verify`/`deltanet.verify`, non `rollback`), **STEP** = (2) contro (3) — C12,
#      |Δlogit| ≤ 2e-2 sui 10 logit più alti e stesso token greedy, altrimenti parità
#      vera con stacco top1−top2 < 5e-2; **POISON**; più lo scarto relativo di stati e
#      storie della convoluzione contro la catena di `decode` (lima 5e-3) e le bandiere.
#      Ogni porta è aggregata sul mondo (`all_gather` + max): stati e teste sono shardati,
#      un rank da solo non vede il difetto.
#   B) `[mem]`: byte liberi sulle due GPU, `memory_report` del modello (con la chiave
#      `spec`) e i byte dei buffer speculativi per rank → chiude la nota del passo 2 sui
#      604 MB/rank di stati sul modello vero, non su una stima.
#   C) `TIME` per ultimo (i tempi non devono rubare finestre alla batteria): `decode`,
#      `verify(T)` e `verify(T)+rollback(T)` per `T = 2,4,8`, con `c(T)` e il costo del
#      `rollback`.
#   I fallimenti sono stampati col numero del rank (un rank non-main non ha `say`).
#
#   Nessun llama.cpp e nessun `regress.sh` qui: il codice nuovo è solo
#   `pynference/models/qwen35.py`, il canaro C10 e la regressione qwen35-27b stanno nel job
#   del passo 4, dove si misurano i prompt lunghi. La suite `tests/gpu` in fondo però gira
#   con `QWEN_VERIFY_LEVEL=short` (1 lunghezza, 3 round): il file resta coperto dalla suite
#   senza una seconda batteria, e insieme passano anche i file Gemma/gptoss già verdi.
#
#   Ordine: batteria + tempi → suite GPU. Ritenta la batteria **solo** sulla firma di
#   trasporto (S31: `OUT_OF_RESOURCES` / `caught std::exception` = finestra persa, niente
#   misurato; un rosso vero non va nascosto da un ritento). Nulla fuori da `$PYI_JOB_OUT`.
set -uo pipefail
OUT="$PYI_JOB_OUT"
fail=0
echo "== start $(date +%T)"
python -c 'import torch; print("[env] torch", torch.__version__, "xpu devices",
           torch.xpu.device_count())' 2>&1 | tail -n 2

# A+B+C) the rollback battery on the real model (one load, full level, timings last)
log="$OUT/qwen35-rollback.log"
for try in 1 2; do
  echo "-- battery try $try start $(date +%T)"
  QWEN_VERIFY_LEVEL=full timeout 1500 torchrun --standalone --nproc_per_node=2 \
      tests/gpu/_qwen35_rollback_worker.py > "$log" 2>&1
  rc=$?
  echo "== rollback battery try $try exit $rc ($(date +%T))"
  grep -aE '^\[qwen35\]|^\[mem\]|^RES |^TIME |^ALL OK|Traceback|Error|error:' \
      "$log" | head -n 90
  tail -n 8 "$log"
  [ "$rc" = 0 ] && break
  if ! grep -aq 'OUT_OF_RESOURCES\|caught std::exception\|UR_RESULT_ERROR\|Timeout (' "$log"; then
    echo "!! non e' la firma di trasporto/trasferimento: ritentare non servirebbe"
    break
  fi
  echo "!! backend CCL/level_zero o watchdog (S31): niente misurato, ritento una volta"
done
[ "$rc" = 0 ] || fail=1
cp "$log" "$OUT/qwen35-rollback-$try.log"

# the GPU suite (this worker runs its short battery; gemma/gptoss/deltanet come along)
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
