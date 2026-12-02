#!/usr/bin/env bash
# job: S34-1
# timeout: 40
# scopo: S34 passo 1 — il profilo di un ciclo speculativo, pezzo per pezzo, su Gemma + testa
#   MTP. Il controller del passo 3 deve scegliere `k` con `(1 + E[accettati | k]) / costo(T)`,
#   e la 3.4 vieta che legga l'orologio: i `costo(T)` devono essere **costanti scritte nel
#   codice**, quindi qualcuno deve misurarle qui e scriverle nel report. `bench/spec_bench.py
#   --profile` lo fa (aggiunto in questo passo): niente `Session`, nessuna generazione, solo
#   `decode`, `sampling` su CPU, `broadcast`, `verify`+`rollback` per ogni T da 2 a `spec_max`,
#   `draft` per ogni k, il passo della testa e il `draft` n-gram di riferimento, ognuno con la
#   stessa metodologia della batteria S33 (mediana di 20 round dopo round scartati,
#   `torch.xpu.synchronize` prima e dopo ogni chiamata, prefill prima di ogni gruppo così ogni
#   round vede la stessa profondità di cache).
#   Quattro round, e ognuno dice una cosa diversa:
#     graph-512   `--decode graph`, cache a 512: la profondità della batteria S33, perché le
#                 sue c(T) (c(2)=1,14 c(4)=1,31 c(8)=2,23) siano confrontabili;
#     graph-128   `--decode graph`, cache a 128: **questa** è la profondità dei prompt del
#                 bench (chat-it = 78 id, code-write ~110), perciò è da qui che il passo 3
#                 prende le sue costanti;
#     graph-summarize  cache a 512 sul prompt che è già lungo così (summarize, ~500 id): se
#                 le due colonne c(T) e il costo della proposta non si muovono, il prezzo del
#                 ciclo dipende da T e non dal prompt, che è l'assunzione del controller;
#     fused-512   `--decode fused` (la stessa coppia `fast_decode/use_graph` che l'harness
#                 imposta a `_gemma_verify_worker.py:606`, `True, False`): è il confronto
#                 **diretto** con le c(T) già pubblicate, e dice se il mio cronometro è sano.
#   Attese, e cosa farebbero sospettare:
#     - `decode_step` in `graph` deve stare vicino al `decode` di S33 (1 token ~14 ms a 2 rank);
#     - `graph_width` deve dire `eager` per T >= 4 (`gemma4.py` ha `verify_graph_ts = (2, 3)`):
#       `verify` sopra T=3 gira eager, perciò il salto c(4)/c(2) non è un graph che si rompe;
#     - `sample` è una riga da 262144 float che attraversa PCIe (`.float().cpu()` in
#       `sampling.py`): se esce molto sopra il `decode`, è un bersaglio del passo 2/3, non un
#       errore;
#     - `step` è il costo di **un** passo della testa MTP: moltiplicato per k è la proposta, ed
#       è ciò che il passo 2 deve fondere.
#   Il prewarm (è obbligatorio, 2.4/S31: 5 token di `forward`, `empty_cache`, poi un `verify` a
#   T = `spec_max`) sta dentro `profile_model`, con la riga che lo nomina; se fallisce il round
#   stampa `PREWARM FAILED` e esce 1 senza misurare niente. Se il log dice la firma di trasporto
#   (OUT_OF_RESOURCES / caught std::exception) il round **ritenta una volta** e basta.
#   Nessuna modifica di codice di produzione, nessun llama.cpp (qui non serve un termine di
#   confronto esterno: si misurano pezzi nostri), nessuna generazione: niente testo da validare.
set -uo pipefail
OUT="$PYI_JOB_OUT"
M=/nvme/gguf/gemma-4/gemma-4-31B-it-Q8_0.gguf
HEAD=/nvme/gguf/gemma-4/mtp-gemma-4-31B-it-Q8_0.gguf
fail=0
echo "== start $(date +%T)"

profile () {                      # nome, --decode, --profile-prefill, --profile-prompt
  local name=$1 dec=$2 pre=$3 prompt=$4 rc=1 try
  for try in 1 2; do
    torchrun --standalone --nproc_per_node=2 bench/spec_bench.py -m "$M" \
        --spec mtp --spec-draft-model "$HEAD" --spec-k 3 --decode "$dec" \
        --profile --profile-prefill "$pre" --profile-prompt "$prompt" \
        --profile-iters 20 --warmup 2 -o "$OUT/spec_profile_$name.json" \
        > "$OUT/profile-$name-$try.log" 2>&1
    rc=$?
    echo "== profile $name (decode=$dec prefill=$pre prompt=$prompt) try $try exit $rc ($(date +%T))"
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

profile graph-512       graph 512 chat-it
profile graph-128       graph 128 chat-it
profile graph-summarize graph 512 summarize
profile fused-512       fused 512 chat-it

# le quattro tabelle accanto: e' la riga da incollare nel report, e il confronto con le c(T)
# della batteria S33 (1,14 / 1,31 / 2,23 su fused a 512) che dice se il cronometro e' sano
python - "$OUT" <<'PY'
"""The four profile rounds side by side, in milliseconds and in decode steps."""
import json
import os
import sys

ROUNDS = ("graph-512", "graph-128", "graph-summarize", "fused-512")
S33 = {"2": 1.14, "4": 1.31, "8": 2.23}          # published c(T) of the S33 battery
out = sys.argv[1]
for name in ROUNDS:
    path = os.path.join(out, f"spec_profile_{name}.json")
    if not os.path.exists(path):
        print(f"[cost] {name:15s} nessun JSON")
        continue
    d = json.load(open(path, encoding="utf-8"))
    dec = d.get("decode_step") or 0.0
    ms = lambda v: f"{1000.0 * (v or 0.0):7.2f}"                         # noqa: E731
    print(f"[cost] {name:15s} prompt {d.get('prompt')} n_prompt {d.get('n_prompt')}"
          f" prefill {d.get('prefill')}")
    print(f"          decode {ms(dec)}  sample {ms(d.get('sample'))}"
          f"  broadcast {ms(d.get('broadcast'))}  ngram {ms(d.get('ngram'))}"
          f"  head step {ms(d.get('step'))}  draft k=3 {ms(d.get('draft', {}).get('3'))}")
    ver = d.get("verify", {})
    print("          verify " + " ".join(f"T{t}:{ms(ver[t]['verify'])}"
                                         for t in sorted(ver, key=int))
          + "  graph " + " ".join(f"T{t}:{ver[t]['graph_width']}" for t in sorted(ver, key=int)))
    cost = d.get("cost", {})
    print("          cost[T] " + " ".join(f"T{t}={cost[t]:.2f}" for t in sorted(cost, key=int)))
    c = {t: (ver[t]["verify"] / dec) for t in ver if dec > 0}
    print("          c(T)    " + " ".join(f"T{t}={c[t]:.2f}" for t in sorted(c, key=int))
          + "   (S33 battery " + " ".join(f"T{t}={v:.2f}" for t, v in S33.items()) + ")")
PY

uptime
echo "== end $(date +%T) job_rc=$fail"
exit "$fail"
