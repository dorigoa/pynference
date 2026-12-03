#!/usr/bin/env bash
# job: S34-2
# timeout: 70
# scopo: S34 passo 2 — la batteria del `step` della testa MTP fuso/catturato, e il suo prezzo
#   misurato di fronte al passo 1. Il passo 2 ha scritto due strade nuove in `Gemma4MTP`
#   (`_step_body`: i kernel fusi del target letti da buffer statici; `_capture_fast`: lo
#   stesso corpo come un solo XPUGraph, lo schema di `Gemma4._capture`) e **nessuna di loro
#   è mai stata eseguita**: CPU non può (Triton/XPU), e i test CPU girano sul `fast = False`.
#   Quindi questo job deve prima dire che il numero è giusto, e poi quanto vale.
#
#   A) la batteria (`tests/gpu/_mtp_step_worker.py`, 2 rank, `MTP_STEP_LEVEL=full`: profondità
#      128 e 512, catene di 6, 8 cicli draft+verify, e i tempi), che giudica se stessa:
#        STEP  — la catena di riferimento in torch (la sola provata fin qui), poi la stessa
#                catena **guida per passo** sui kernel fusi eager e sul graph catturato,
#                confrontate riga per riga con C12 (`d`, `gap`, `same`) **e** sull'`h_next`
#                relativo: un passo che propone il token giusto ma dà l'hidden sbagliato
#                rompe la catena al secondo passo e nessun logit lo mostra;
#        REPLAY/TABLE — due profondità con un solo graph: la tabella `key_pos`/`n_ring` che il
#                replay si ricostruisce da sola deve coincidere con `kv_key_pos` meno lo slot
#                dell'ultima riga (il piano 3.4 regola 3: dentro un graph niente legge
#                l'host; una tabella ferma al capture legge un ring spostato di uno e resta
#                plausibile, quindi serve un confronto contro `kv_key_pos`);
#        CHAIN — catene libere (ogni passo mangia il proprio `argmax`): la prima differenza
#                dal torch è ammessa solo su un `gap` da pareggio C12;
#        TIME  — `decode`, `step` e `draft k=4` per le tre strade, con il gate che il passo
#                catturato non costi più del torch (il passo 1 l'ha misurato launch-bound:
#                5,82 ms = 0,173 di un decode, identico a 128 e 512 → se il graph non
#                risparmia niente, il passo 2 non è servito a niente e deve dirlo);
#        DRAFT — i cicli di `MTPDrafter` con il **target sui suoi graph** e la testa sul
#                proprio: `kept`/`pending`/`rollback` come li fa l'engine, le proposte dei due
#                rank confrontate (`DRAFT-RANKS`), `desync=0`.
#   B) la via della suite (`tests/gpu/test_mtp_step_fast.py` a `short`): che il lanciatore
#      torchrun + lo skip + la firma di trasporto funzionino, senza spenderci la finestra.
#   C) tre round di `bench/spec_bench.py --profile` **nella stessa unità del passo 1**
#      (`--decode graph --profile-prefill 128 --profile-prompt chat-it`, il round `graph-128`
#      da cui il passo 3 prende le costanti), uno per `--head torch|fused|graph`: danno
#      `head step`, `draft k` e le **`cost[T]`** di ogni strada. È la riga che il controller
#      userà: `cost[T]` contiene `draft(k=T-1)`, quindi una proposta più leggera abbassa
#      ogni T, e il `head step` di `torch` qui è il 5,82 ms (0,173) del job S34-1.
#   Prewarm obbligatorio: nella batteria è il warm-up (5 token di `forward` + `empty_cache`
#   prima di ogni gruppo, e `_prewarm_spec_gather` del target prima di ogni capture); nel
#   bench è dentro `profile_model`, con la riga che lo nomina. Un round che riporta la firma
#   di trasporto (OUT_OF_RESOURCES / caught std::exception) **ritenta una volta** sola.
#   Nessun llama.cpp: qui si misura la differenza tra strade nostre, e la correttezza è
#   contro il nostro stesso torch, come nel job S33-1.
set -uo pipefail
OUT="$PYI_JOB_OUT"
M=/nvme/gguf/gemma-4/gemma-4-31B-it-Q8_0.gguf
HEAD=/nvme/gguf/gemma-4/mtp-gemma-4-31B-it-Q8_0.gguf
fail=0
echo "== start $(date +%T)"

# A) la batteria, col livello che le sta bene: il log completo e' quello che il report legge
batt () {                          # livello
  local lvl=$1 rc=1 try log
  for try in 1 2; do
    log="$OUT/mtp-step-$lvl-$try.log"
    MTP_STEP_LEVEL="$lvl" GEMMA_GGUF="$M" GEMMA_MTP_GGUF="$HEAD" \
        torchrun --standalone --nproc_per_node=2 tests/gpu/_mtp_step_worker.py \
        > "$log" 2>&1
    rc=$?
    echo "== battery $lvl (level=$lvl) try $try exit $rc ($(date +%T))"
    cp "$log" "$OUT/mtp-step-$lvl.log"
    grep -aE '^\[mtp-step\]|^STEP |^TABLE |^CHAIN |^TIME |^DRAFT |^REPLAY' "$log" | tail -n 160
    if [ "$rc" = 0 ]; then
      break
    fi
    tail -n 30 "$log"
    if ! grep -aq 'OUT_OF_RESOURCES\|caught std::exception' "$log"; then
      echo "!! non e' la firma di trasporto: ritentare non servirebbe"
      break
    fi
    echo "!! firma di trasporto (S31/S33-2): niente misurato, ritento una volta ($(date +%T))"
  done
  [ "$rc" = 0 ] || fail=1
}

batt full

# B) la via della suite: il lanciatore, non la misura (`short`: una profondita', catene di 3,
#    3 cicli, niente tempi). E' quello che il job del passo 4 lancia con `pytest tests/gpu`.
for try in 1 2; do
  MTP_STEP_LEVEL=short GEMMA_GGUF="$M" GEMMA_MTP_GGUF="$HEAD" \
      python -m pytest -q tests/gpu/test_mtp_step_fast.py \
      > "$OUT/test-mtp-step-$try.log" 2>&1
  rc=$?
  echo "== suite launcher (level=short) try $try exit $rc ($(date +%T))"
  cp "$OUT/test-mtp-step-$try.log" "$OUT/test-mtp-step.log"
  tail -n 15 "$OUT/test-mtp-step-$try.log"
  [ "$rc" = 0 ] && break
  if ! grep -aq 'OUT_OF_RESOURCES\|caught std::exception\|backend failed or hung' \
       "$OUT/test-mtp-step-$try.log"; then
    echo "!! non e' la firma di trasporto: ritentare non servirebbe"
    break
  fi
  echo "!! firma di trasporto: ritento una volta ($(date +%T))"
done
[ "$rc" = 0 ] || fail=1

profile () {                      # nome, --head
  local name=$1 head=$2 rc=1 try
  for try in 1 2; do
    torchrun --standalone --nproc_per_node=2 bench/spec_bench.py -m "$M" \
        --spec mtp --spec-draft-model "$HEAD" --spec-k 3 --decode graph \
        --head "$head" --profile --profile-prefill 128 --profile-prompt chat-it \
        --profile-iters 20 --warmup 2 -o "$OUT/spec_profile_$name.json" \
        > "$OUT/profile-$name-$try.log" 2>&1
    rc=$?
    echo "== profile $name (head=$head) try $try exit $rc ($(date +%T))"
    cp "$OUT/profile-$name-$try.log" "$OUT/profile-$name.log"
    grep -aE '^\[profile\]' "$OUT/profile-$name-$try.log" | tail -n 40
    if [ "$rc" = 0 ]; then
      break
    fi
    tail -n 20 "$OUT/profile-$name-$try.log"
    if ! grep -aq 'OUT_OF_RESOURCES\|caught std::exception' "$OUT/profile-$name-$try.log"; then
      echo "!! non e' la firma di trasporto: ritentare non servirebbe"
      break
    fi
    echo "!! firma di trasporto (S31/S33-2): niente misurato, ritento una volta ($(date +%T))"
  done
  [ "$rc" = 0 ] || fail=1
}

# C) le tre strade della testa, nello stesso round del passo 1: `head step`, `draft`, cost[T]
profile head-torch torch
profile head-fused fused
profile head-graph graph

python - "$OUT" <<'PY'
"""The three head paths of the same round, in the unit the S34-1 report published."""
import json
import os
import sys

ROUNDS = ("head-torch", "head-fused", "head-graph")
S34_1 = {"decode": 33.54, "step": 5.82, "cost": [1.35, 1.70, 2.14, 2.63, 3.05, 3.47, 3.92]}
out = sys.argv[1]
print(f"[head] S34-1 graph-128 (la testa era torch): decode {S34_1['decode']:.2f} ms"
      f"  head step {S34_1['step']:.2f} ms ({S34_1['step'] / S34_1['decode']:.3f} di un decode)"
      f"  cost[T] " + " ".join(f"{v:.2f}" for v in S34_1["cost"]))
for name in ROUNDS:
    path = os.path.join(out, f"spec_profile_{name}.json")
    if not os.path.exists(path):
        print(f"[head] {name:11s} nessun JSON")
        continue
    d = json.load(open(path, encoding="utf-8"))
    dec, step = d.get("decode_step") or 0.0, d.get("step") or 0.0
    ms = lambda v: f"{1000.0 * (v or 0.0):7.2f}"                         # noqa: E731
    print(f"[head] {name:11s} head {d.get('head')} graph_error {d.get('head_graph_error')}"
          f"   decode {ms(dec)}  head step {ms(step)}"
          + (f" ({step / dec:.3f} di un decode, vs"
             f" {S34_1['step'] / S34_1['decode']:.3f} su torch)" if dec > 0 else ""))
    draft = sorted(d.get("draft", {}).items(), key=lambda kv: int(kv[0]))
    print("          draft k " + " ".join(f"k{k}:{ms(v)}" for k, v in draft))
    cost = d.get("cost", {})
    print("          cost[T] " + " ".join(f"T{t}={cost[t]:.2f}" for t in sorted(cost, key=int))
          + "   (S34-1 torch " + " ".join(f"{v:.2f}" for v in S34_1["cost"]) + ")")
PY

uptime
echo "== end $(date +%T) job_rc=$fail"
exit "$fail"
