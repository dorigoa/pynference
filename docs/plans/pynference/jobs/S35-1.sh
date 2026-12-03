#!/usr/bin/env bash
# job: S35-1
# timeout: 40
# scopo: S35 passo 1 — `deltanet.verify` su GPU.
#
#   A) `tests/gpu/test_deltanet_verify.py`: la richiesta della scheda, `T = 1…8` sulle forme
#      vere per rank (24 teste di valore, S = 128, C = 5120), più le forme piccole, K = 2 e le
#      forme piene (48 teste). Ogni caso verifica tre cose: gli stati intermedi scritti nel
#      buffer `[T, H_v, S, S]` coincidono con il riferimento torch f64 guidato **un token alla
#      volta**
#      (la barra S20: errore relativo sullo stato ≤ 1e-4, coseno dell'uscita ≥ 0,9999), lo
#      `conv_state` e lo `state` vivi escono **bit-identici** (`verify` non deve toccarli,
#      trappola della scheda: `prefill` aggiorna in posto), e lo stato della riga t è quello che
#      una catena di `decode` lascia dopo t+1 token — cioè esattamente ciò che `rollback`
#      (passo 3) copierà nel buffer vivo.
#   B) il caso più sensibile della scheda, preso da solo: `verify` partono da uno stato prodotto
#      da una catena di `decode` e il **primo** passo deve eguagliare il passo `decode` che
#      sostituisce (stato e uscita). È nel file stesso (`test_verify_first_step_after_decode`),
#      qui gli si lascia una riga di log propria perché è la riga che si legge per prima.
#   C) la batteria esistente di `tests/gpu/test_deltanet.py` (riferimenti + pesi reali del layer
#      0): `prefill`/`decode` non sono stati toccati, ma il file sì, e `verify` condivide con
#      `prefill` il kernel della convoluzione.
#   D) sonda di memoria per il passo 2: il buffer statico dei T stati per rank vale
#      T·24·128·128·4 byte per layer ricorrente; su 48 layer ricorrenti di 64 con T = 8 sono
#      ~0,6 GB per rank (la nota della scheda). Se la GPU non li regge insieme ai pesi, il passo
#      2 scende a `spec_max = 4`. Nessuna corsa di modello qui: i pesi non servono, e la
#      finestra serve solo per le misure di questo passo.
#   Nessun llama.cpp, nessuna regressione Gemma: `deltanet.py` è codice di Qwen3.5/3.8 e il
#   canaro (C10) sta nel job del passo 4, dove il codice tocca il modello.
set -uo pipefail
OUT="$PYI_JOB_OUT"
fail=0
echo "== start $(date +%T)"
python -c 'import torch; print("[env] torch", torch.__version__, "xpu devices",
           torch.xpu.device_count())' 2>&1 | tail -n 2

# A+B) the new kernel, with one retry on the transport signature only (S31 lesson: a lost
#      window prints OUT_OF_RESOURCES / caught std::exception and measures nothing, a real
#      failure must not be hidden by a retry)
t () {                             # nome, argomenti del pytest
  local name=$1 rc=1 try log
  shift
  for try in 1 2; do
    log="$OUT/$name-$try.log"
    echo "-- pytest $name start $(date +%T)"
    python -m pytest -q -rf --tb=short "$@" > "$log" 2>&1
    rc=$?
    echo "== pytest $name try $try exit $rc ($(date +%T))"
    cp "$log" "$OUT/$name.log"
    grep -aE '^(FAILED|ERROR)|passed|failed|short test summary' "$log" | tail -n 25
    [ "$rc" = 0 ] && break
    tail -n 30 "$log"
    if ! grep -aq 'OUT_OF_RESOURCES\|caught std::exception\|UR_RESULT_ERROR' "$log"; then
      echo "!! non e' la firma di trasporto: ritentare non servirebbe"
      break
    fi
    echo "!! firma di trasporto (S31): niente misurato, ritento una volta ($(date +%T))"
  done
  [ "$rc" = 0 ] || fail=1
}

t verify tests/gpu/test_deltanet_verify.py
python -m pytest -q -rA --tb=no tests/gpu/test_deltanet_verify.py \
    -k "first_step_after_decode" > "$OUT/first-step.log" 2>&1
rc=$?
echo "== first step after rollback-style decode exit $rc ($(date +%T))"
grep -aE 'PASSED|FAILED|passed|failed' "$OUT/first-step.log" | tail -n 5
[ "$rc" = 0 ] || fail=1

# C) the neighbours of the file that changed (conv kernel shared with prefill, real layer-0 weights)
t deltanet tests/gpu/test_deltanet.py

# D) the static-state-buffer memory probe for step 2 (no model loaded: sizes and headroom only)
python - "$OUT" <<'PY'
"""What step 2's static [T, H_v, S, S] buffers cost, and whether the card can hold them."""
import sys
import torch

H_v, S, N_REC, C = 24, 128, 48, 5120          # per-rank DeltaNet shapes, 48 recurrent layers
free = getattr(torch.xpu, "mem_get_info", None)
for T in (2, 4, 8):
    per_layer = T * H_v * S * S * 4
    print(f"[mem] T={T}: stati {per_layer / 1e6:.1f} MB/layer, "
          f"{per_layer * N_REC / 1e6:.0f} MB/rank su {N_REC} layer ricorrenti; "
          f"ingressi conv tenuti {T * C * 4 * N_REC / 1e6:.1f} MB/rank")
if free is None:
    print("[mem] torch.xpu.mem_get_info assente: solo le stime sopra")
    raise SystemExit(0)
for dev in range(torch.xpu.device_count()):
    f0, tot = free(dev)
    print(f"[mem] dev {dev}: libero {f0 / 1e9:.2f} GB su {tot / 1e9:.2f} GB")
    for T in (4, 8):
        try:
            buf = torch.empty(N_REC, T, H_v, S, S, dtype=torch.float32, device=f"xpu:{dev}")
            f1, _ = free(dev)
            print(f"[mem] dev {dev} T={T}: alloc {buf.numel() * 4 / 1e9:.2f} GB ok, "
                  f"libero {f0 / 1e9:.2f} -> {f1 / 1e9:.2f} GB")
            del buf
            torch.xpu.empty_cache()
        except RuntimeError as e:
            print(f"[mem] dev {dev} T={T}: alloc fallita -> {type(e).__name__}: "
                  f"{str(e).splitlines()[0][:160]}")
            print("[mem] con T=8 non c'e' posto: il passo 2 scende a spec_max = 4 (nota scheda)")
PY
rc=$?
echo "== mem probe exit $rc ($(date +%T))"
[ "$rc" = 0 ] || fail=1

uptime
ls -l "$OUT"
echo "== end $(date +%T) job_rc=$fail"
exit "$fail"
