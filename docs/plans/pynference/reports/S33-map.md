# S33 — Mappa del drafter MTP `gemma4-assistant`

Fonti lette (commit `2d8a32502`, via `fetch_ref.sh`):
`src/models/gemma4-assistant.cpp` (grafo completo, 197 righe), `common/speculative.cpp`
righe 1526–2035 (`common_speculative_impl_draft_mtp`, modalità `is_mem_shared` = gemma4),
`src/models/gemma4.cpp` (target: `t_h_nextn`, `build_ffn`), `src/llama-graph.cpp`
(`build_ffn` 1979+, `build_attn_inp_kv_iswa` 3975+). Forme da
`python -m pynference.gguf` sui due GGUF (log: `scratch/logs/s33-mtp-gguf.log`,
`scratch/logs/s33-tensors.log`).

## Metadati del file MTP (`/nvme/gguf/gemma-4/mtp-gemma-4-31B-it-Q8_0.gguf`)

| chiave | valore |
| --- | --- |
| arch | `gemma4-assistant`, 4 tensor-blocchi (`block_count=4`, `nextn_predict_layers=4`) |
| `embedding_length` / `embedding_length_out` | 1024 / 5376 (hidden del target) |
| `feed_forward_length` | 8192 (tutti i 4 layer) |
| `attention.head_count` | 32 (tutti i layer) |
| `attention.head_count_kv` | `[16 16 16 4]` — identico al target: layer 0–2 SWA 16×256, layer 3 pieno 4×512 |
| `key_length(_swa)` / `rope.dimension_count(_swa)` | 512/256, 512/256 (rope = tutto `head_dim`) |
| `rope.freq_base(_swa)` | 1e6 / 1e4 |
| `sliding_window` / `sliding_window_pattern` | 1024 / `[T T T F]` |
| `attention.shared_kv_layers` | 4 → drafter senza K/V proprie |
| `attention.layer_norm_rms_epsilon` | 1e-6 (= target) |
| `final_logit_softcapping` | assente → nessun soft-cap (il target ha 30) |
| quantizzazione | pesi lineari Q8_0, norme/scala/`rope_freqs` F32; 0,46 GiB |

Target: 60 layer, pattern 5 SWA + 1 pieno ogni 6 → **layer 58 = SWA (16 teste KV×256),
layer 59 = pieno (4×512)**: sono le due cache che il drafter legge. `head_count=32` anche
nel target, quindi la mappa teste Q → teste KV del drafter è identica a quella del target
(G = 2 sui layer SWA, G = 8 sul pieno, contigua: testa Q `h` → KV `h//G`).

## Operazioni di `step(token, h [1,5376] f32, pos p) -> (logit [262144] f32, h_next [1,5376] f32)`

Righe di `gemma4-assistant.cpp` fra parentesi. `eps` = 1e-6 su tutte le RMSNorm.

1. `x = tok_embd_target[token] × √5376` → [1, 5376] (116–118: `ggml_get_rows(model_other->tok_embd)`
   + `ggml_scale √n_embd_backbone`). Nel nostro codice: `target.embed_tokens([t])`
   che include già la moltiplicazione (gemma4.py:331). `h` NON è scalato.
2. `xh = concat(x, h)` → [1, 10752] (120–121, prima `x`).
3. `cur = nextn.pre_projection.weight @ xh` → [1, 1024] (123; tensor (10752,1024) K=10752).
   `inpL = cur` (residuo).
4. Per `il = 0..3` (SWA, SWA, SWA, pieno), `hd` = 256/256/256/512, cache target
   `t58 = target.cache[58]` se SWA, `t59 = target.cache[59]` se pieno (dal GGUF
   `shared_kv` + 3.7; in llama.cpp: cache iswa del target, il drafter **non scrive**):
   1. `hn = rms_norm(inpL, blk.{il}.attn_norm)` (137–138)
   2. `q = blk.{il}.attn_q.weight @ hn` → teste Q di **questo rank** (righe
      `tp.split(32·hd)`), [1, 16, hd] (140)
   3. RMSNorm per testa con `blk.{il}.attn_q_norm` (F32, [hd]) (141–143)
   4. `rope_neox(q, tab[p])` — SWA: base 1e4, n_rot 256, senza fattori; pieno: base 1e6
      con i fattori di `rope_freqs.weight` (256 F32, condiviso), n_rot 512 (145)
   5. attenzione (148–149, `f_attention_scale = 1.0`, K/V dalla cache del target,
      già normate e ropate, dtype fp16): G locale = teste Q/kv; maschera — SWA: lo
      slot j dell'anello contiene l'ultima posizione ≤ `n_past-1` ≡ j (mod 1024),
      visibile se `0 ≤ p - kp < 1024` e `kp ≥ 0`; pieno: tutte le posizioni
      `0..n_past-1` (tutte ≤ p−1). Nessuna riga nuova: `p` (= `n_past`) non è in
      cache (`pending` non è ancora dato al target).
   6. `a = all_reduce(blk.{il}.attn_output.weight @ a)` (148: `wo`; colonne
      `tp.split(32·hd)`)
   7. `attn_out = inpL + rms_norm(a, blk.{il}.post_attention_norm)` (156–160)
   8. `h2 = rms_norm(attn_out, blk.{il}.ffn_norm)` (162–163)
   9. FFN replicato: `f = down( gelu_tanh(gate·h2) · (up·h2) )` — `build_ffn(GELU, PAR)`
      applica l'attivazione al **gate** (`geglu_split(cur=gate, tmp=up)`,
      llama-graph.cpp 2024–2105), come `_layer` del target (165–171)
   10. `inpL = (attn_out + rms_norm(f, blk.{il}.post_ffw_norm)) × blk.{il}.layer_output_scale`
       (173–181)
5. `z = rms_norm(inpL, output_norm.weight)` → [1, 1024] (185–186, `result_norm`)
6. `logit = all_gather(token_embd.weight[righe rank] @ z)` → [262144] f32, **senza
   soft-cap** (188–190; testa legata = `token_embd.weight` **del drafter**, righe
   `(v0, v1)` come `lm_head` del target)
7. `h_next = nextn.post_projection.weight @ z` → [1, 5376] (192–194, sullo **stesso**
   `z` normalizzato)

Tensori per layer: `attn_q` (1024, 32·hd), `attn_output` (32·hd, 1024), `ffn_gate/up`
(1024, 8192), `ffn_down` (8192, 1024), norme F32 [1024] tranne `attn_q_norm` [hd],
`layer_output_scale` [1]. Nessun `attn_k/attn_v/attn_k_norm`.

## Semantica del pilota (`speculative.cpp`, modalità `is_mem_shared`)

- **h del target**: `res->t_h_nextn = cur` dopo la `output_norm` (gemma4.cpp:436–445)
  = il nostro `last_hidden` (C11). Dopo un verify con tutte le righe `output`, il
  pilota salva **tutte** le righe `verify_h`: riga i = hidden dopo il token i della
  verifica (riga 0 = il token campionato/pending) (1556–1559, 1810–1841).
- **accept(n_accepted)**: `pending_h = verify_h[row min(n_accepted, n_rows−1)]` — l'hidden
  dell'ultimo token tenuto (2012–2032). Il nostro `accept` fa lo stesso con
  `model.last_hidden` (clonando la riga).
- **draft** (1846–2010, ramo `is_mem_shared` 1976–1986): primo step `x = id_last`
  (l'ultimo token accettato/pending), `h = pending_h`, **posizione `dp.pos0` =
  posizione di pending = `n_past`**; ogni step successivo riusa **la stessa `pos0`**
  (commento a 1977–1978, collegamento al documento transformers). Campionamento greedy:
  `cur_p->data[0]` (1938); la catena top-k 10 serve solo al draft probabilistico.
- **p_min**: se `p(top1) < p_min` il drafter si ferma prima di k (1941–1946). Default
  non visto nel ref parziale — da leggere nel log/`--help` del job (passo 5); per noi
  k fisso a 3, nessuna soglia.
- Con `is_mem_shared` non c'è catch-up del drafter (1731): la sua KV è quella del target.

## TP e determinismo (3.4)

- Divide **solo le teste**: righe di `attn_q` e colonne di `attn_output` =
  `tp.split(32·hd)` (le stesse del target, quindi le teste Q di ogni rank sono quelle
  che leggono le sue KV), poi `all_reduce` su `attn_output`; tutto il resto replicato
  (pre/post projection, FFN, lm head diviso per vocabolo `(v0,v1)` + `all_gather`
  come `Gemma4.logits`).
- Il logit gathered è lo stesso tensore su entrambi i rank → greedy identico; i token
  proposti passano comunque da `TP.broadcast(t, src=0)` (nuovo, buffer persistente).
- La cache del target letta è fp16 e per rank (8×256 righe su 16 per i layer SWA,
  2×512 su 4 per il pieno), già normata/ropata dal target.
