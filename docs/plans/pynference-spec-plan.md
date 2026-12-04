# Piano 2: speculative decoding in pynference (S29–S39)

- Versione: 1 (2026-11-30)
- Piano precedente: `docs/plans/pynference-plan.md` (S1–S28, completato). Qui
  la sua decisione D4 (niente speculativo, MTP ignorato) è **superata**
- Commit di base: `2fba464` su `engine`
- Branch di lavoro: **`engine`**. Il remote `origin` esiste, ma l'agente non
  fa push né pull
- Esecutore: Claude Code CLI sul Mac, `--settings ~/.claude/strata.json`
  (262.144 token di contesto, compattazione automatica a 120.000)
- Report: `docs/plans/pynference/reports/SN.md` · Job GPU:
  `docs/plans/pynference/jobs/` · Strumenti: `docs/plans/pynference/tools/`

## In breve

Oggi pynference genera un token per passo, e ogni passo rilegge tutti i pesi
dalla VRAM. Lo **speculative decoding** propone k token con una fonte
economica (il *drafter*) e li verifica tutti insieme in un solo passo del
modello grande: se la verifica di T = k+1 token costa poco più di un token,
ogni token accettato è quasi gratis. Il testo prodotto non cambia.

Servono tre pezzi, e il piano li costruisce in quest'ordine:

1. **Verifica economica.** Il percorso attuale con più token (`forward`, prefill)
   dequantizza ogni matrice: va bene per 512 token, non per 4. Serve una GEMM
   Triton con M = 2…8 righe che legge i pesi int8 una volta sola.
2. **Ritorno indietro (rollback).** I token rifiutati vanno tolti dal contesto.
   Per una KV cache normale basta `n_past`; la finestra ad anello di Gemma e
   gli stati ricorrenti DeltaNet invece si sovrascrivono e vanno salvati.
3. **Drafter.** Prima gli n-gram (nessun modello), poi le teste MTP, che sono
   **già sul disco del PC**: nessun download.

| Modello | Oggi | Drafter | Guadagno atteso (stima, non obiettivo) |
| --- | --- | --- | --- |
| Gemma-4-31B | 29,0 token/s | `gemma4-assistant` (0,48 GiB) | 1,5–2× |
| Qwen3.8-27B | 33,1 token/s | layer MTP `blk.64`, già nel GGUF Q8_0 | 1,3–1,8× |
| Flash-Next | 9,3 token/s | n-gram; MTP in un file a parte | incerto: dominano le copie degli esperti. Si decide in S37 |
| GPT-OSS-120B | 5,8 token/s | solo n-gram (nessuna testa MTP) | incerto: si decide in S37 |

## Indice

- Parte 1 — Per te: come usare il piano
- Parte 2 — Regole per l'agente
- Parte 3 — Riferimento tecnico
- Parte 4 — Le sezioni S29–S39
- Appendici A–B

## Glossario minimo

| Termine | Significato |
| --- | --- |
| Target | Il modello grande, quello che decide il testo |
| Drafter | Chi propone i token (n-gram o MTP) |
| k, T | k = token proposti; T = k + 1 = token verificati insieme (l'ultimo token campionato, non ancora nel contesto, più i k proposti) |
| Pending | L'ultimo token campionato, già emesso ma non ancora dato al modello |
| Accettazione | Quanti dei k token proposti coincidono con quelli del target |
| Rollback | Riportare il contesto del modello a prima dei token rifiutati |
| MTP | Multi-token prediction: piccola testa addestrata a proporre i token successivi |
| c(T) | Costo di verifica: tempo di `verify` con T token diviso il tempo di un `decode` |
| Job GPU, finestra GPU, golden, TP, canaro | Come nel piano precedente |

---

# Parte 1 — Per te: come usare il piano

## 1.1 Le sezioni

| Sezione | Cosa fa | Job GPU | Tuo controllo |
| --- | --- | --- | --- |
| S29 | Fatti, costi di base, prototipo della GEMM a M righe | 2 | |
| S30 | Motore: ciclo speculativo, drafter n-gram, test su CPU | 1 | |
| S31 | Gemma: `verify` e `rollback` (kernel, finestra ad anello) | 2–3 | |
| S32 | Gemma: grafo, opzione `--spec ngram` in CLI e server | 2 | ⛔ |
| S33 | Gemma: drafter MTP (`gemma4-assistant`) | 2–3 | |
| S34 | Gemma: velocità, k adattivo | 2 | ⛔ |
| S35 | Qwen3.8-27B: `verify` e `rollback` (stati DeltaNet) | 2–3 | |
| S36 | Qwen3.8-27B: drafter MTP (`blk.64`) | 2–3 | ⛔ |
| S37 | MoE: misure e decisione per Flash-Next e GPT-OSS | 2 | |
| S38 | MoE: `verify`, `rollback` e n-gram dove conviene (condizionale) | 2–4 | |
| S39 | Validazione finale, benchmark, documentazione | 2 | ⛔ |

## 1.2 Preparazione (una volta sola)

1. Sul branch `engine`, con `git status` pulito.
2. Sul PC: venv funzionante (`~/pynference/.venv`, Python 3.13, torch
   2.15.0+xpu), `gcc` installato, `/opt/llama.cpp`, le due B70 a x8.
3. Strata: come nel piano precedente (1.2, punto 3).
4. Sulle GPU del PC solo Strata e il desktop: chiudi Steam e i giochi.
5. File dei modelli, già presenti (3.1): nessun download.

## 1.3 Eseguire le sezioni

Dalla radice del repository:

```bash
docs/plans/pynference/tools/run-sections.sh S29       # da S29 fino al prossimo ⛔
docs/plans/pynference/tools/run-sections.sh --status  # stato di tutte le sezioni
docs/plans/pynference/tools/run-sections.sh --check   # PC, Strata, tunnel
```

Lo script sceglie da solo il piano: S1–S28 il primo, S29–S39 questo.

## 1.4 Riprendere una sezione interrotta

Rilancia lo script dalla stessa sezione: riprende dal primo passo non spuntato.

## 1.5 Le finestre GPU

Come nel piano precedente (1.5): `gpu-window.sh run NOME` ferma Strata, esegue
il job, riporta i risultati, riavvia Strata.

## 1.6 Se una sezione si blocca

- **Manca qualcosa** sul PC o Strata non riparte: sistemalo e rilancia.
- **Il piano è sbagliato**: fallo correggere, commit su `engine`, rilancia.
- **`!` ripetuti o tool call rotte nell'output del runner**: è Strata, non la
  sezione. Fermalo e riavvialo, poi rilancia.
- **Risultati GPU che cambiano da un run all'altro**: controlla prima
  l'hardware (`cat /sys/bus/pci/devices/0000:00:03.{1,2}/current_link_width`
  deve dare `8` e `8`).

## 1.7 I tuoi controlli (⛔)

| Dopo | Controlla |
| --- | --- |
| S32 | La chat con Gemma e `--spec ngram` dà lo stesso testo che senza (`--temp 0`); il canaro di Gemma è verde |
| S34 | Tabella velocità di Gemma con e senza MTP; su nessun prompt è più lento di oltre il 3% |
| S36 | Lo stesso per Qwen3.8-27B; prova la chat con e senza ragionamento |
| S39 | Tabella finale, prova del server con un client OpenAI; poi decidi tu il merge e il push |

## 1.8 Decisioni già prese

| # | Decisione |
| --- | --- |
| E1 | Verifica per **campionamento**: a ogni posizione si campiona dal target con lo stesso `Sampler`; il token proposto è accettato se coincide. È esatto con qualunque temperatura e usa gli stessi numeri casuali della generazione normale. Niente rejection sampling |
| E2 | Drafter: n-gram e MTP. Niente modelli draft separati, EAGLE, DFlash, alberi di proposte |
| E3 | Nessun download. Le teste MTP sono quelle di 3.1 |
| E4 | Default: speculativo **spento** (`--spec off`) fino a S39. Con `off` il codice fa esattamente quello che fa oggi |
| E5 | T al massimo 8 (k ≤ 7), una richiesta alla volta |
| E6 | I percorsi `forward` e `decode` di oggi non cambiano numericamente: Gemma resta il canaro (C10) |
| E7 | GPT-OSS: solo n-gram, e solo se S37 dice che conviene. I suoi problemi noti (blocchi con prompt lunghi) non si correggono qui |
| E8 | Flash-Next: file di Strata in sola lettura. La sua testa MTP si valuta in S37, non si implementa in questo piano |
| E9 | Nessun push o merge: li decidi tu |

---

# Parte 2 — Regole per l'agente

Questa parte vale per **tutte** le sezioni. Leggila per intero all'inizio di
ogni sessione.

## 2.1 Contesto

- Sei Claude CLI sul Mac, nella radice del repository pynference
  (`/Volumes/Home/Alvise/pynference`). Il codice gira sul PC Ubuntu, in
  `~/pynference` con il venv. Il modello che ti guida ha 262.144 token di
  contesto e la compattazione scatta a 120.000: ogni sezione ci sta se segui
  le regole di 2.3 sul contesto.
- Sul PC lavori in due modi soltanto:
  1. `scripts/cpu.sh 'COMANDO'`: sincronizza il repository ed esegue COMANDO
     sul PC, nel venv, con le GPU nascoste (`torch.xpu.device_count()` vale
     0). Per test su CPU, riferimenti numpy e lettura dei GGUF. `scratch/`
     non viene copiato sul PC: uno script di servizio lo passi su stdin,
     `scripts/cpu.sh 'python - ARGOMENTI' < scratch/script.py` (niente
     kernel Triton così: quelli stanno in file del repository).
  2. Job GPU (2.4): l'unico modo di usare le GPU.
- **Le GPU le usa il modello che ti guida.** Usarle fuori da un job può far
  cadere Strata, e con lui la tua sessione. Vietati: `ssh`, `scp`, `rsync`,
  `scripts/remote.sh`, `gpu-window.sh`, `run-sections.sh`, `llama_ref.sh` fuori
  dai job, avviare o fermare Strata o llama.cpp.
- Codice, commenti, nomi, messaggi di commit: in inglese, nello stile del
  repository. Report: in italiano.
- Se un report precedente corregge esplicitamente il piano, vale il report.
- **Marker della chat.** Il modello che ti guida usa i token speciali di
  ChatML (IM_START, IM_END, ENDOFTEXT, THINK, TOOL_CALL, …): se li scrivi
  letteralmente, il server interrompe il turno. Nei file scrivi il primo
  carattere di **ogni** token speciale, di qualunque modello (Gemma, GPT-OSS,
  Qwen), come escape: `"\x3c|im_end|>"` in Python, `\u003c` in JSON. Nel
  ragionamento chiamali per nome. Leggere file che li contengono va bene.

## 2.2 Inizio sezione (sempre, in quest'ordine)

1. Controlla l'ambiente; se un controllo fallisce, fermati (2.6):

   ```bash
   uname -s                                   # Darwin
   ls pynference/gguf.py scripts/cpu.sh       # devono esistere
   scripts/cpu.sh 'python -c "import torch; print(torch.__version__, torch.xpu.device_count())"'
   ```

   L'ultimo deve stampare la versione di torch e `0` (GPU nascoste).
2. `git status --porcelain` deve essere vuoto. Se non lo è: fermati ed elenca
   i file (non scartare modifiche di altri).
3. `git rev-parse --abbrev-ref HEAD` deve stampare `engine`.
4. Il report della sezione precedente,
   `docs/plans/pynference/reports/S<N-1>.md`, deve esistere e dire
   `Stato: Completata`. Se no, fermati.
5. Se `docs/plans/pynference/reports/SN.md` esiste già, è una ripresa: vai a
   2.8.
6. Crea il report con il modello di 2.7 (`Stato: In corso`, commit di
   partenza da `git rev-parse --short HEAD`, i passi della scheda non
   spuntati). Commit `Start the SN report`.
7. Leggi ciò che la scheda elenca in "Leggi", e nient'altro di grande. Il
   piano è lungo: trova gli intervalli con
   `grep -n '^# Parte\|^## \|^### S' docs/plans/pynference-spec-plan.md` e leggi
   solo la Parte 2, la tua scheda e le voci della Parte 3 che la scheda nomina
   (3.4 sempre). I contratti C1–C10 sono nel piano precedente
   (`docs/plans/pynference-plan.md`, 3.6): aprili solo se la scheda li cita.

## 2.3 Regole durante il lavoro

**Perimetro**

- Modifica solo i file della lista "Puoi modificare" della scheda. Sempre
  permessi: il tuo report, i tuoi job `docs/plans/pynference/jobs/SN-*.sh` con
  i loro risultati, i file sotto `scratch/`. Se serve toccare altro, fermati
  (2.6).
- **Gemma non cambia.** Dopo ogni modifica a codice condiviso (`gguf.py`,
  `tokenizer.py`, `quant/`, `kernels.py`, `parallel.py`, `models/gemma4.py`,
  `engine.py`, `sampling.py`, `generate.py`) l'ultimo job GPU della sezione
  esegue anche la regressione di Gemma (C10), che deve passare.
- **Con lo speculativo spento non cambia niente** (3.4): `forward`, `decode` e
  `QLinear.__call__` non si toccano, si aggiungono funzioni nuove.
- API: si aggiunge, non si rinomina e non si rimuove, salvo dove la scheda lo
  dice (allora aggiorna tutti i chiamanti).
- Prima corretto, poi veloce: le ottimizzazioni stanno nelle sezioni di
  velocità.
- **Non inventare API.** Prima di usare una funzione esistente trovane la
  firma: `grep -n "def nome\|class Nome" -r pynference bench`. La mappa del
  codice è in 3.3.

**Contesto (il tuo budget)**

- Non leggere per intero file sopra 300 righe: `grep -n`, poi
  `sed -n '<a>,<b>p'`. Per i sorgenti di llama.cpp vale sempre.
- Taglia l'output dei comandi (`| tail -n 60`) o mandalo in un log sotto
  `scratch/logs/` e leggine solo le righe utili.
- Scrivi nel report, sezione "Note", ogni scoperta che servirà più avanti
  (nomi, forme, decisioni). Se il contesto viene compattato, rileggi il report
  prima di continuare.

**Comandi lunghi**

- Per il tool Bash usa un timeout di 600000 ms.
- Comandi che possono superare 9 minuti (download, test lunghi su CPU):
  `docs/plans/pynference/tools/bg.sh start NOME scripts/cpu.sh '...'`, poi
  ripeti `docs/plans/pynference/tools/bg.sh wait NOME` finché stampa
  `finished`.

**Test**

- `pytest`. Test su CPU in `tests/cpu/` (sempre eseguibili con
  `scripts/cpu.sh 'python -m pytest -q tests/cpu 2>&1 | tail -n 30'`); test su
  GPU in `tests/gpu/` (solo dentro i job).
- Ogni kernel nuovo: prima il riferimento su CPU (numpy o torch su CPU, o
  `gguf-py` per le quantizzazioni), poi il test GPU contro di esso, con forme
  piccole **e** con le forme reali del modello.
- I test che usano file di modelli li saltano (`pytest.skip`) se il file
  manca.

**Git**

- Un commit per passo, messaggio in inglese all'imperativo, per esempio
  `Add the IQ4_NL dequant kernel`.
- Nessun push (il remote esiste, ma non è compito tuo), nessun altro branch,
  niente `--amend`.
- Non committare pesi, `scratch/`, `results/`, `jobs/*.out/`, né file sopra
  i 5 MB.

**Sicurezza**

- Nessun download, salvo i sorgenti di llama.cpp con `fetch_ref.sh` (3.5):
  si leggono, non si eseguono. Nessun `pip install`.
- Sul PC scrivi solo in `~/pynference` e in `/tmp/pynference-*`. Tutto
  `/nvme` è in sola lettura.
- Mai `sudo`, `kill`, `pkill`, modifiche di sistema, processi non tuoi.
- Il server di pynference ascolta su `127.0.0.1` nei test; porta 8090 (8000
  è di Strata, 8091 di llama.cpp nei job).

## 2.4 Job GPU

1. Raggruppa in **un** job tutto ciò che il passo deve eseguire su GPU: ogni
   finestra costa il riavvio di Strata (alcuni minuti).
2. Il job è `docs/plans/pynference/jobs/SN-K.sh`, con K = 1, 2, … in ordine
   dentro la sezione; un nome non si riusa mai. Parti dal modello di
   Appendice B. La riga `# timeout: M` dà i minuti (massimo 120).
3. Il job gira sul PC, in `~/pynference`, nel venv, con Strata fermo e le GPU
   libere. `$PYI_JOB_OUT` (= `results/jobs/SN-K/`) è una cartella vuota per
   i file da riportare sul Mac (finiscono in `jobs/SN-K.out/`). Stampa righe
   brevi e un riepilogo finale: il log oltre ~3000 righe viene tagliato.
4. llama.cpp nei job solo tramite `docs/plans/pynference/tools/llama_ref.sh`
   (esempio in fondo all'Appendice B).
5. Poi: nel report `- Stato: In attesa GPU (job SN-K)` e una riga nella
   tabella "Job GPU"; commit `Request GPU job SN-K`; chiudi il turno con una
   riga. Non aspettare: il job lo esegue lo script.
6. Alla ripresa (2.8) leggi `jobs/SN-K.exit` e il log con `grep`/`tail`;
   rimetti `Stato: In corso`; annota l'esito nella tabella; committa il log
   con il passo.
7. Un job non deve: terminare processi che non ha avviato, toccare Strata,
   scrivere fuori da `~/pynference` e `/tmp`, superare il suo timeout.
8. Lo stesso errore in 3 job di fila per lo stesso passo: fermati (2.6).

## 2.5 Tentativi e debug

- Se lo stesso test fallisce ancora dopo 3 tentativi di correzione: fermati.
- Kernel GPU diverso dal riferimento: riduci le forme (una riga, un blocco,
  una testa), confronta elemento per elemento e annota il primo indice che
  diverge prima di cambiare codice.
- Modello diverso dai golden: trova il primo layer che diverge. Strumenti:
  il riferimento su CPU della scheda (pochi layer, pesi dequantizzati con
  `gguf-py`) e i tensori intermedi di llama.cpp (`llama_ref.sh dump`, nomi
  come `attn_norm-0`, `ffn_out-0`: sono i nomi `cb(...)` del sorgente del
  modello).

## 2.6 Quando fermarsi (`Stato: Bloccata`)

Scrivi il motivo nel report (e i dettagli in "Problemi aperti"), fai commit e
fermati quando:

- un controllo di 2.2 fallisce;
- serve un file non elencato, un download non previsto o una decisione che il
  piano non prende;
- un fatto o un contratto del piano risulta sbagliato e correggerlo
  cambierebbe altre sezioni (correzioni locali: annotale in "Deviazioni" e
  prosegui);
- scatta la regola dei 3 tentativi (2.4, 2.5);
- la regressione di Gemma fallisce e non capisci perché.

## 2.7 Modello del report

```markdown
# SN — <titolo della scheda>

- Stato: In corso | In attesa GPU (job SN-K) | Completata | Bloccata (<motivo>)
- Commit di partenza: <hash> · Commit finale: <hash>

## Passi
- [x] 1. <titolo> — commit <hash>
- [ ] 2. <titolo>

## Job GPU
| Job | Scopo | Exit | Esito |
| --- | --- | --- | --- |

## Test
<comandi esatti, esito, numeri; per i kernel l'errore massimo e la banda>

## Deviazioni dal piano
<cosa, perché, impatto sulle sezioni successive; "Nessuna" se non ce ne sono>

## Valori misurati o fissati

## Note per le sezioni successive

## Problemi aperti
```

## 2.8 Ripresa di una sezione

1. Esegui i passi 1 e 3 di 2.2.
2. Leggi il report della sezione e `git log --oneline -15`.
3. Se il report dice `In attesa GPU (job NOME)`:
   - se `docs/plans/pynference/jobs/NOME.exit` esiste, il job è stato
     eseguito: leggi exit code e log, rimetti `Stato: In corso` e prosegui
     il passo;
   - se non esiste, il job non è ancora stato eseguito: chiudi il turno con
     una riga ("In attesa GPU: job NOME").
4. Se `git status` mostra modifiche non committate: i risultati dei job
   (`jobs/NOME.log`, `jobs/NOME.exit`) sono attesi, tienili. Altre modifiche:
   non scartarle da solo, elencale e fermati (2.6), salvo l'eccezione del
   prompt automatico.
5. Se il report dice `Bloccata`, il problema è stato risolto: rimetti
   `Stato: In corso` e riprendi dal passo bloccato.
6. Riparti dal primo passo non spuntato. Non rifare i passi spuntati.

## 2.9 Fine sezione

1. Tutti i passi spuntati. Test su CPU verdi:
   `scripts/cpu.sh 'python -m pytest -q tests/cpu 2>&1 | tail -n 20'`.
2. Se la sezione ha toccato codice GPU o condiviso: l'ultimo job della
   sezione ha eseguito `python -m pytest -q tests/gpu` e la regressione di
   Gemma (C10), entrambi verdi.
3. Report: `Stato: Completata`, commit finale, test, deviazioni, valori,
   note.
4. Commit `Complete the SN report`; `git status --porcelain` vuoto.
5. Scrivi un riepilogo di 3–5 righe e "Prossima sezione: S<N+1>". Non
   iniziarla.

---

# Parte 3 — Riferimento tecnico

Le sezioni leggono solo le voci che la scheda nomina. I contratti C1–C10
restano quelli del piano precedente (`docs/plans/pynference-plan.md`, 3.6):
qui sotto ci sono i riassunti che servono.

## 3.1 Macchine, file e misure

| Cosa | Valore |
| --- | --- |
| PC | Ryzen 9 5950X, RAM 121 GiB, 2× Arc Pro B70 (31,89 GiB, PCIe 4.0 x8 ciascuna). Nessuna NVIDIA; se torna, i job girano comunque con `CUDA_VISIBLE_DEVICES=-1` |
| llama.cpp | `/opt/llama.cpp`, build 12359, commit `b1b770d90` (dopo la reinstallazione; prima era `2d8a32502`). I sorgenti di `fetch_ref.sh` restano a `2d8a32502`: le differenze sono minime, ma se un nome non torna vale il binario |
| Gemma | `/nvme/gguf/gemma-4/gemma-4-31B-it-Q8_0.gguf`; MTP `/nvme/gguf/gemma-4/mtp-gemma-4-31B-it-Q8_0.gguf` (0,48 GiB) |
| Qwen3.8-27B | `/nvme/gguf/qwen3.8/Qwen3.8-27B-Q8_0.gguf` (contiene già `blk.64` in Q8_0: usa questo, non `mtp-Qwen3.8-27B-Q4_0.gguf`) |
| Flash-Next | `/nvme/Strata-data/models/unsloth-UD-IQ4_XS-v31/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf` (sola lettura, **non** contiene la MTP); MTP a parte `/nvme/gguf/qwen3.8/mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf` (2,59 GiB) |
| GPT-OSS | `/nvme/gguf/gpt-oss-120b/gpt-oss-120b-MXFP4.gguf` (nessuna MTP) |

Misure di partenza (S28, `--decode graph`, `--ctx 8192`):

| Modello | decode @~512 | @~8192 | prefill 2000 |
| --- | --- | --- | --- |
| Gemma | 29,0 token/s (34,4 ms) | 27,6 | 887 token/s |
| Qwen3.8-27B | 33,1 (30,2 ms) | 31,9 | 404 |
| Flash-Next | 9,3 (107 ms) | 5,7 | 68 |
| GPT-OSS | 5,8 (171 ms) | n/d (blocco noto) | 364 |

GEMV Q8_0: 554–592 GB/s (il limite è la lettura dei pesi, ~15 GB per rank per
Gemma). All-reduce xccl ~36 µs. Lancio di un kernel: 5,3 µs normale, 0,74 µs
da grafo.

## 3.2 Esecuzione sul PC

Come nel piano precedente (3.2): `scripts/cpu.sh` per la CPU, job GPU per il
resto. Trappole da ricordare:

- i kernel `@triton.jit` stanno in file `.py` del repository; su CPU si provano
  con `TRITON_INTERPRET=1`, impostata prima del primo import di Triton, come in
  `tests/cpu/test_gptoss_attn.py` e `test_quant_decode_interp.py`;
- XPUGraph: prima della cattura ogni kernel va eseguito almeno una volta; gli
  input variabili stanno in tensori statici copiati prima del replay; le uscite
  sono statiche e il replay successivo le sovrascrive (clona ciò che ti serve);
- il warm-up della cattura esegue passi veri: gli stati modificati sul posto
  vanno salvati e ripristinati (`_capture` di `qwen35.py` e `qwen4exp.py`);
- tutte le collettive passano dai buffer persistenti di `TP`.

## 3.3 Mappa del codice (commit 2fba464)

| File (righe) | Cosa serve qui |
| --- | --- |
| `pynference/engine.py` (133) | `Session.prefill`, `Session.generate` (ciclo un token per volta; invarianti di `tokens`, `last_stop`, `last_truncated` nel docstring), `Engine.run/follow/_execute` |
| `pynference/sampling.py` (49) | `sample(logits, temp, top_k, top_p, min_p, generator)`, `Sampler` (un'estrazione per chiamata, nessuna se greedy) |
| `pynference/parallel.py` (124) | `TP.all_reduce`, `all_gather`, `broadcast_obj` (gloo, lento: ~ms), `_buf` (buffer persistenti) |
| `pynference/quant/q8_0.py` (143) | `QLinear(qs int8 [N,K], d fp16 [N,K/32])`; `__call__`: M = 1 GEMV `_q8_gemv` (autotune), M > 1 dequant bf16 + `F.linear` |
| `pynference/kernels.py` (534) | già a più righe: `rms_norm`, `add_norm`, `res_norm`, `norm_rope` (T posizioni, `slot` [T]), `gelu_mul`, `silu_mul_gu`, `sigmoid_gate`. **Solo una query**: `attn_decode` |
| `pynference/models/gemma4.py` (404) | `forward`, `_attention` (concatena anello + nuove chiavi con maschera per posizione), `_decode_body`, `decode`, `_capture`; finestra 1024 ad anello (`slot = pos % 1024`) |
| `pynference/models/qwen35.py` (590) | `_decode_body`, `_capture` (salva e ripristina gli stati DeltaNet), cache: KV per 16 layer, `(conv [3, C], state [Hv, 128, 128])` per 48 |
| `pynference/deltanet.py` (476) | `decode` (stato sul posto), `prefill` (T token, sequenziale in t), `gates`, `norm_gated_decode` |
| `pynference/models/qwen4exp.py` (1644) | `forward`, decode a segmenti (G0/A/B/GF), `QSA` con stato statico (`n`, `pool`, `idx_keys`, `idx_pos`, `kv_k`, `kv_v`), PLE (`ple_state`, `_ple_hist`), `_capture` (salvataggio delle righe QSA: modello da copiare) |
| `pynference/models/gptoss.py` (925) | decode a segmenti, finestra 128 ad anello, `moe.decode_*` |
| `pynference/moe.py` (854) | `MoE.decode`, `MoE.prefill` (un esperto alla volta), `ExpertStore.stats()` |
| `pynference/cli.py`, `server.py` | opzioni; entrambi usano `engine.run({"op": "generate", ...})` |
| `tests/cpu/fake_model.py` | modello finto con token greedy prevedibile: estendilo con `verify`/`rollback` |
| `bench/decode_profile.py`, `bench/compare_probs.py`, `scripts/regress.sh` | misure, golden, canaro |

## 3.4 Regole che valgono ovunque (leggile sempre)

- **Determinismo tra i rank.** I due processi devono prendere le stesse
  decisioni, altrimenti uno aspetta per sempre su una collettiva. Quindi:
  1. niente decisioni basate sul tempo (orologio) o su `torch.xpu` per un solo
     rank: il controllore di k usa solo contatori di token e costanti;
  2. i token proposti da un drafter sulla GPU si prendono **solo** da un
     tensore uguale sui rank: o logit passati da `all_gather`, o un
     `TP.broadcast` dal rank 0. L'autotune di Triton sceglie configurazioni
     diverse nei due processi, e due calcoli "replicati" possono differire
     nell'ultimo bit: bastano per un argmax diverso e un blocco;
  3. il numero di chiamate a `verify`, `decode`, `forward` e le loro lunghezze
     devono coincidere sui rank.
- **Parità con oggi.** Con `--spec off` nessun numero cambia. `forward`,
  `decode`, `QLinear.__call__` non si toccano: si aggiungono funzioni nuove.
- **Confronto tra percorsi.** `verify` usa fp32 come `decode`, ma la somma in
  virgola mobile ha un altro ordine: i logit possono differire di ~1e-3.
  Criterio C12 sotto, mai l'uguaglianza bit per bit.

## 3.5 Riferimenti

`docs/plans/pynference/tools/fetch_ref.sh PATH` scarica un file del repository
llama.cpp al commit `2d8a32502` in `scratch/ref/llama.cpp/`. Servono:

| Cosa | Dove |
| --- | --- |
| Drafter di Gemma (grafo completo) | `src/models/gemma4-assistant.cpp` |
| MTP di Qwen3.8 | `src/models/qwen35.cpp`, `graph_mtp` (da riga 509) |
| MTP di Flash-Next | `src/models/qwen4exp.cpp`, `graph_mtp` (da riga 577) |
| Pilota MTP: accoppiamento hidden/token, posizioni, aggiornamento dopo la verifica | `common/speculative.cpp`, righe 1526–2035 (`common_speculative_impl_draft_mtp`) |

Opzioni del server di llama.cpp per i confronti: `--spec-type draft-mtp -md
FILE_MTP --spec-draft-n-max K`; la risposta di `/completion` ha in `timings` i
contatori `draft_n` e `draft_n_accepted` (controlla i nomi nel JSON prima di
usarli).

## 3.6 Contratti nuovi

**C11 — Verifica e rollback (modelli).** Attributi e metodi aggiunti alle
classi di `pynference/models/`:

```python
spec_max: int = 0             # 0 = non supportato; altrimenti T massimo (<= 8)
last_hidden: torch.Tensor     # [T, D] float32, dopo la norma finale: ogni token dell'ultimo
                              # verify; solo l'ultimo token ([1, D]) dopo forward o decode.
                              # Buffer statico: clona se ti serve
hidden_hook                   # None, oppure f(tokens, hidden [T, D], pos0): chiamata per
                              # ogni token aggiunto da forward (per pezzo) e da decode.
                              # NON da verify: lì decide drafter.accept dopo il rollback

def verify(self, tokens: list[int]) -> torch.Tensor
    # 2 <= len(tokens) <= spec_max. Aggiunge i token al contesto come forward, ma con i
    # kernel a poche righe; restituisce logit float32 [T, n_vocab] uguali su tutti i
    # rank (riga i = distribuzione dopo tokens[i]). Con use_graph è un buffer statico.
def rollback(self, n: int) -> None
    # Riporta il contesto a n token. Ammesso solo subito dopo verify (prima di ogni altro
    # forward/decode/verify) e per n_prima + 1 <= n <= n_past. n == n_past: non fa nulla.
    # Fuori da questi casi: ValueError.
```

Dopo `verify` + `rollback(n)` il modello deve essere indistinguibile da uno
che ha ricevuto solo i primi n token (stessi logit entro C12 per i 32 passi
successivi).

**C12 — Tolleranza tra percorsi.** Per ogni passo: |Δlogit| ≤ 2e-2 sui 10
logit più alti e stesso token greedy, oppure differenza tra primo e secondo
logit < 5e-2 (quasi pareggio). Per il testo intero: la sequenza greedy con lo
speculativo è identica a quella senza; una divergenza è ammessa solo
(a) a un quasi pareggio (gap di probabilità < 0,02 nel percorso senza
speculativo), oppure (b) se anche il controllo senza drafter (lo stesso
prompt rigenerato con un altro percorso di decode, `spec_bench
--control-decode`) si divide allo stesso passo o prima: lì il testo non è
riproducibile nemmeno senza speculativo. Ogni divergenza ammessa va annotata
nel report con il passo, il gap e, per (b), il passo del controllo. La (b) è
stata aggiunta dopo il job S32-4 (`json-extract` su Gemma); `spec_bench` esce
1 solo per una divergenza che non è né (a) né (b).

**C13 — Drafter.** In `pynference/spec.py`:

```python
class Drafter:
    def begin(self, tokens: list[int]) -> None       # contesto nuovo (dopo prefill)
    def draft(self, tokens: list[int], k: int) -> list[int]
        # tokens = contesto del modello + [pending]; al massimo k proposte, anche []
    def accept(self, tokens: list[int]) -> None      # contesto reale dopo il rollback
```

- `NGramDrafter(max_n=4, min_n=2)`: cerca l'ultima occorrenza precedente degli
  ultimi n token (n da max a min) e propone i token che la seguivano. Indice
  incrementale (`dict` da tupla a posizione), ricostruito se `tokens` non
  estende quelli già visti.
- I drafter MTP (S33, S36) leggono `last_hidden` e `hidden_hook` del modello e
  tengono la loro KV; `accept` li riallinea.
- `SpecController(k_max)`: sceglie k con sole statistiche sui token (3.4).

**C14 — Ciclo speculativo** (`Session.generate` con un drafter). Con drafter
`None` il codice di oggi resta tale e quale. Schema di riferimento:

```python
logits = self.prefill(ids); drafter.begin(self.tokens)
if max_tokens <= 0: self.last_truncated = True; return []     # come oggi: nessuna estrazione
pending = sampler(logits)
while True:
    if pending in stop_ids: self.last_stop = pending; break
    emit(pending)                               # generated.append + on_token
    if stop_string_hit(): cut; break            # come oggi: pending non è nel contesto
    if len(generated) == max_tokens:            # come oggi: tutto ciò che torna è nel contesto
        self.model.forward([pending]); self.tokens.append(pending)
        self.last_truncated = True; break
    room = min(max_tokens - len(generated), model.max_ctx - model.n_past - 1, model.spec_max - 1)
    k = min(controller.k(), room)
    draft = drafter.draft(self.tokens + [pending], k) if k > 0 else []
    if not draft:
        logits = model.forward([pending]); self.tokens.append(pending)
        drafter.accept(self.tokens); pending = sampler(logits); continue
    base = model.n_past
    rows = model.verify([pending] + draft)
    self.tokens.append(pending); done = None; kept = 0
    for i, d in enumerate(draft):
        nxt = sampler(rows[i])
        if nxt != d or nxt in stop_ids: break   # nxt diventa pending
        emit(nxt); 
        if stop_string_hit(): done = "stop"; break    # nxt NON resta nel contesto
        kept += 1; self.tokens.append(nxt)
        if len(generated) == max_tokens: done = "len"; break
    else:
        nxt = sampler(rows[len(draft)])
    model.rollback(base + 1 + kept)
    drafter.accept(self.tokens); controller.update(len(draft), kept)
    if done == "stop": cut; break
    if done == "len": self.last_truncated = True; break
    pending = nxt
```

Proprietà da provare nei test: stesso testo, stesso `last_stop`, stesso
`last_truncated`, stesso `tokens` e **stesso numero di estrazioni casuali** del
ciclo di oggi, con qualunque temperatura, per ogni seme provato.

**C8, C10 (dal piano precedente).** C10: `scripts/regress.sh gemma4` deve dare
`PASS`. C8: greedy e probabilità contro llama.cpp
(`bench/compare_probs.py diff --strict`). Per i MoE il criterio è C8, non la
regressione rigida.

**C15 — Misura dello speculativo.** `bench/spec_bench.py` (S32): per ogni
prompt di `tests/golden/spec_prompts.json` (S29: 6 prompt, 256 token, greedy)
genera senza e con lo speculativo **nella stessa esecuzione** e stampa una riga
JSON per prompt: `tok_s_off`, `tok_s_on`, `speedup`, `drafted`, `accepted`,
`steps`, `identical`, `first_diff`, `gap`. Obiettivi (non bloccanti): media
≥ 1,5× per Gemma e ≥ 1,3× per Qwen3.8-27B con MTP; su nessun prompt peggio di
0,97×.

## 3.7 Gemma: finestra ad anello e drafter

**Anello.** I layer a finestra hanno 1024 slot, `slot = pos % 1024`. Scrivere T
token nuovi da `pos0` sovrascrive le posizioni `pos0-1024 … pos0-1024+T-1`, ma
il token i di `verify` deve ancora vedere le posizioni `> pos0+i-1024`. Quindi:

1. l'attenzione di `verify` legge l'anello **prima** della scrittura, con una
   maschera sulla posizione di ogni slot, e le righe nuove da un buffer a parte;
2. prima di scrivere si salvano le T righe di slot (K e V) di ogni layer;
3. `rollback(n)` rimette le righe salvate per le posizioni ≥ n, e `n_past = n`.

I layer pieni non hanno questo problema: le righe oltre `n_past` non si
leggono mai.

**Drafter `gemma4-assistant`** (dal sorgente di riferimento e dal GGUF):

| Parametro | Valore |
| --- | --- |
| layer / hidden / FFN | 4 / 1024 / 8192 (GELU tanh, gate·up) |
| teste | 32 query; layer 0–2 a finestra (dim 256), layer 3 pieno (dim 512) |
| K e V | **non ne ha**: usa la KV del target. Layer a finestra → layer **58** del target (n_layer−2), layer pieno → layer **59** |
| ingresso | `concat(x, h)` (prima x) di dimensione 10752 → `nextn.pre_projection` → 1024. `x` = embedding del token nel **target** × √5376; `h` = hidden del target dopo la norma finale (prima della testa) |
| per layer | `attn_norm` → Q → RMSNorm per testa (`attn_q_norm`) → RoPE (swa base 1e4; pieno base 1e6 con `rope_freqs`) → attenzione scala 1,0 sulla KV del target → `attn_output` → `post_attention_norm` → residuo → `ffn_norm` → FFN → `post_ffw_norm` → residuo → × `layer_output_scale` |
| uscita | `output_norm` → logit con `token_embd` **del drafter** (262144 × 1024, legato), senza soft-cap; `h` successivo = `nextn.post_projection` (1024 → 5376) dello stesso vettore normalizzato |
| posizioni | **tutte** le proposte usano la stessa posizione: quella di `pending` (`n_past`). La KV visibile è quella del target fino a `n_past - 1` |
| prima proposta | x = `pending`, h = `last_hidden` dell'ultimo token dato al target |
| proposte seguenti | x = token proposto, h = uscita di `post_projection` |

Split: la KV del target su ogni rank contiene solo le teste KV di quel rank
(8 su 16; 2 su 4). Il drafter quindi divide **solo le teste** (righe di
`attn_q` e colonne di `attn_output` del rank, poi `all_reduce`); tutto il
resto è replicato su entrambi i rank. Memoria: ~0,5 GiB per GPU.

## 3.8 Qwen3.8-27B: stati e testa MTP

**Stati.** 48 layer DeltaNet con stato `[24, 128, 128]` fp32 per rank
(1,57 MB) e 3 righe di storia della convoluzione. Uno stato non si può
"togliere" un token: `verify` salva lo stato **dopo ogni token** (T × 48 × 1,57 MB
= ~0,6 GB per T = 8 per rank) e `rollback` copia quello giusto nel buffer
vivo. La storia della convoluzione si ricostruisce da `concat(vecchia storia,
ingressi nuovi)`. I 16 layer di attention: solo `n_past`.

**MTP `blk.64`** (tensori in Q8_0/F32 nel GGUF principale; embedding, norma e
testa sono quelli del modello):

1. `e = enorm(embedding(token))`, `h' = hnorm(h)`, dove `h` è l'hidden del
   target **dopo** `output_norm`;
2. `concat(e, h')` (prima e) → `nextn.eh_proj` (10240 → 5120) → residuo;
3. un layer di attention piena identico a quelli del modello (gate
   interlacciato, norme su Q e K, RoPE su 64 dimensioni, scala 1/16, GQA
   24/4), con **la sua KV**;
4. FFN SwiGLU, residui come nel modello;
5. `shared_head_norm` → questo vettore è sia l'ingresso della testa
   (`output.weight` del modello) sia l'`h` della proposta successiva.

Accoppiamento: alla posizione p la testa riceve il **token p** e l'hidden del
target del token **p−1** (posizione 0: hidden zero). La KV della MTP va quindi
riempita per **tutto** il prompt (`hidden_hook`) e, dopo ogni `verify`,
aggiornata con gli hidden veri dei token tenuti (non con quelli delle
proposte). La prima proposta usa il token `pending` alla posizione `n_past` e
`last_hidden` dell'ultimo token tenuto.

## 3.9 MoE: che cosa cambia

- **GPT-OSS**: la KV torna indietro con `n_past` per i layer pieni e con il
  salvataggio delle righe per la finestra ad anello (128), come Gemma.
  `MoE.prefill` calcola un esperto per volta: per T piccolo è probabile che
  costi molto più di T `decode`.
- **Flash-Next**: stati DeltaNet (come 3.8), QSA (stato statico: salvare le
  righe toccate di `idx_keys`, `idx_pos`, `kv_k`, `kv_v`, `pool` e `n`, come
  fa `_capture`), PLE (`ple_state` da salvare; `_ple_hist` da accorciare), HC
  senza stato. Un token ha 48 layer ognuno con una sincronizzazione per
  scegliere gli esperti.
- Il tempo è dominato dagli esperti copiati dalla RAM: T token insieme copiano
  più esperti di un token, quindi il guadagno dipende da quanto i token di un
  passo condividono gli esperti. Per questo S37 misura prima di decidere.

---

# Parte 4 — Le sezioni

Ogni scheda elenca **Leggi** (nient'altro di grande), **Puoi modificare**,
**Passi**, **Trappole** e **Fatto quando**. Oltre ai file della scheda sono
sempre permessi il report, i job della sezione e `scratch/`.

### S29 — Fatti, costi di base, prototipo della GEMM a M righe

**Obiettivo.** Sapere, con i numeri, quanto costa verificare T token e quanto
accettano gli n-gram, prima di scrivere il resto.

**Requisiti.** Job GPU: 2.

**Leggi.** 3.1, 3.3, 3.4, 3.6 (C12, C15); `quant/q8_0.py` (righe 35–95);
`bench/decode_profile.py`.

**Puoi modificare.** `pynference/quant/q8_0.py` (solo aggiunte),
`bench/spec_cost.py` e `bench/spec_sim.py` (nuovi),
`tests/golden/spec_prompts.json`, `tests/golden/spec_facts.json`,
`tests/cpu/test_facts_spec.py`, `tests/cpu/test_spec_sim.py`,
`tests/gpu/test_q8_gemm.py`.

**Passi.**

1. Fatti: `tests/cpu/test_facts_spec.py` legge i GGUF di 3.1 e fissa in
   `spec_facts.json` forme e tipi dei tensori MTP di Gemma, Qwen3.8-27B
   (`blk.64.*`) e Flash-Next; confronta con 3.7 e 3.8. Salta se il file manca.
2. Prompt: `spec_prompts.json`, 6 voci nel formato di `prompts.json`: scrivere
   codice; modificare una funzione di ~40 righe riportandola per intero;
   riassumere un testo di ~300 parole; chat in italiano; chat in inglese;
   estrarre dati in JSON da una tabella. Niente token speciali nei testi.
3. `QLinear.gemm(x)`: x `[M, K]` fp32, 1 ≤ M ≤ 8 → `[M, N]` fp32, kernel
   Triton `_q8_gemm` che legge ogni peso **una volta** e accumula M somme
   (M costante di compilazione). `__call__` non cambia. Test GPU contro il
   prodotto fp32 con i pesi dequantizzati, forme piccole e di Gemma (8192×5376,
   5376×10752, 21504×5376, 131072×5376), errore relativo ≤ 1e-5.
4. Job S29-1: banda di `gemm` per M = 1, 2, 4, 8 contro `_q8_gemv` (stesse
   forme); `bench/spec_cost.py` per i quattro modelli, contesto 512: tempo di
   `decode` e di `forward(T token, all_logits=True)` con T = 2, 4, 8.
5. Job S29-2: per ogni modello, 256 token greedy per i 6 prompt
   (`bench/spec_cost.py --generate`); salva gli id in `$PYI_JOB_OUT` e stampa
   per ogni prompt se i logit sono tutti finiti e la quota del token più
   frequente. Poi, sul Mac, `python3 bench/spec_sim.py` simula gli
   n-gram (k = 1…7, max_n = 3, 4, 5) e stampa, per modello e prompt, la media
   dei token accettati per passo.
6. Report, "Valori": tabella c(T) di oggi, c(T) stimato dalla `gemm`,
   accettazione n-gram, e per ogni modello il guadagno stimato
   `(1 + accettati) / c(T)`. Scegli i T da usare in S32 (al massimo due).

**Trappole.** In `bench/spec_cost.py` richiama `model.reset()` e il prompt
prima di ogni misura: gli stati DeltaNet e l'anello di Gemma non tornano
indietro. Un testo fatto di un solo token ripetuto (in S28 GPT-OSS ha prodotto 24
volte "!", il token 0: può essere il segno di logit non finiti) dà
un'accettazione n-gram perfetta e falsa: quel prompt non conta, e va scritto in
"Problemi aperti". Scarta la prima misura (compilazione). Sui MoE riporta anche
`store.stats()`.

**Fatto quando.** Test verdi, tabella nel report, T scelti.

### S30 — Motore: ciclo speculativo, drafter n-gram, test su CPU

**Obiettivo.** Il ciclo C14 e il drafter n-gram, provati senza GPU.

**Requisiti.** Job GPU: 1 (solo canaro).

**Leggi.** 3.4, 3.6 (C11–C14); `engine.py`, `sampling.py`;
`tests/cpu/fake_model.py`, `tests/cpu/test_engine.py`.

**Puoi modificare.** `pynference/spec.py` (nuovo), `pynference/engine.py`,
`tests/cpu/fake_model.py`, `tests/cpu/test_spec.py` (nuovo),
`tests/cpu/test_engine.py`.

**Passi.**

1. `NGramDrafter` e `SpecController` (versione semplice: k costante; l'interfaccia
   è quella di C13).
2. `FakeModel`: `spec_max = 8`, `verify`, `rollback` con i controlli di C11
   (ValueError fuori uso) e `last_hidden`; resta com'è il resto.
3. `Session.generate` con drafter (C14): metodo separato, scelto solo se il
   drafter non è `None` e `model.spec_max >= 2`. `Engine(model, tok, tp=None,
   drafter=None, controller=None)`; i comandi `generate` restano identici.
4. Test: stesso testo, `tokens`, `last_stop`, `last_truncated` e numero di
   estrazioni del ciclo di oggi, con `max_tokens` 0, 1, 2, 7, 64; greedy e con
   temperatura (3 semi); stop id e stop string nel mezzo di un blocco accettato;
   contesto quasi pieno; drafter che propone sempre il giusto, sempre lo
   sbagliato, a caso; lunghezze di proposta 1–7; seconda conversazione che
   riusa il prefisso; due processi gloo (`_gloo_worker.py`).
5. Job S30-1: `pytest tests/gpu`, `regress.sh gemma4`.

**Trappole.** `max_tokens = 0`: oggi non estrae nulla. Le statistiche del
controller non usano l'orologio (3.4). `verify` non si chiama con T < 2.

**Fatto quando.** Test CPU verdi; canaro `PASS`.

### S31 — Gemma: `verify` e `rollback`

**Una sessione per passo.**

**Obiettivo.** Gemma verifica T ≤ 8 token a costo vicino a un `decode`, e
torna indietro senza errori anche attraversando la finestra da 1024.

**Requisiti.** Job GPU: 2–3.

**Leggi.** 3.3, 3.4, 3.6 (C11, C12), 3.7 (anello); `kernels.py` (da
`_attn_decode_k` a `attn_decode`); `gemma4.py` (`_attention`, `_decode_body`).

**Puoi modificare.** `pynference/kernels.py` e `pynference/models/gemma4.py`
(solo aggiunte), `tests/cpu/**`, `tests/gpu/**`.

**Passi.**

1. Kernel `attn_verify(q [T, Hq, D], k_cache, v_cache, k_new, v_new, key_pos,
   pos0, window, ...)`: T query; per ognuna le chiavi della cache visibili
   secondo `key_pos` (posizione di ogni slot, −1 = vuoto) più le righe nuove
   `i' ≤ i`; scala 1,0; finestra 0 = piena. La cache non si scrive. Test GPU
   contro torch: forme piccole e di Gemma (16/8 teste da 256 con 1024 slot;
   16/2 da 512 con 8192), anello pieno e parziale.
2. `Gemma4._verify_body` (eager, kernel fusi): `embed_tokens`, per layer
   `gemm` per QKV, gate/up, down, out; `norm_rope` a T posizioni; `attn_verify`;
   salvataggio delle T righe di slot e poi scrittura; testa con `gemm` e
   `all_gather`. `last_hidden`. Metodo `verify`, `spec_max = 8`.
3. `rollback` (3.7) e `hidden_hook` (anche in `decode` per il singolo token).
4. Job: test `tests/gpu/test_gemma_verify.py` con i pesi veri: prompt di
   lunghezza 5, 500, 1000, 1020, 1023, 1024, 1500; per ognuno 20 giri di
   `verify` (T = 2…8 a caso) e `rollback` a punto casuale; alla fine i logit dei
   32 passi successivi contro un modello che ha ricevuto solo i token tenuti
   (C12). Poi tempo di `verify` per T = 2, 4, 8, canaro e `pytest tests/gpu`.

**Trappole.** Il salvataggio e il ripristino usano slot `pos % 1024`
(attenzione al giro). I layer con `has_v` falso usano K come V. La riga 0 di
`verify` deve vedere le chiavi vecchie che le righe nuove stanno per
sovrascrivere. Le righe dei token rifiutati non vanno lette mai più.

**Fatto quando.** C12 rispettato in tutti i casi; c(4) ≤ 1,6 (obiettivo);
canaro `PASS`.

### S32 — Gemma: grafo, opzione `--spec ngram` in CLI e server ⛔

**Obiettivo.** Speculativo con n-gram utilizzabile dalla chat e dal server.

**Requisiti.** Job GPU: 2.

**Leggi.** 3.2, 3.6 (C14, C15); `gemma4.py` (`decode`, `_capture`); le opzioni
di `cli.py` e `server.py`.

**Puoi modificare.** `pynference/models/gemma4.py`, `pynference/cli.py`,
`pynference/server.py`, `pynference/engine.py`, `pynference/spec.py`,
`bench/spec_bench.py` (nuovo), `tests/**`, `README.md`.

**Passi.**

1. Un XPUGraph per ciascun T scelto in S29 (al massimo due), con il ring save e
   le scritture dentro il grafo. Cattura pigra al primo uso e warm-up su stream
   laterale come `_capture`; salva e ripristina le righe toccate dal warm-up.
   Una proposta più corta del T del grafo si completa con un token qualsiasi e
   si conta come rifiutata (il rollback la toglie). `verify` sceglie il grafo
   più piccolo che basta.
2. Opzioni in `cli.py chat` e `server.py`: `--spec off|ngram` (default `off`),
   `--spec-k N` (default 3). Costruiscono drafter e controller su **tutti** i
   rank. Con `off` il codice esegue il percorso di oggi. Un modello con
   `spec_max == 0` avvisa e prosegue senza.
3. `bench/spec_bench.py` (C15): `--spec ngram`, `--spec-k`, 6 prompt, JSON e
   riga riassuntiva.
4. Job S32-1: cattura, equivalenza grafo/eager di `verify` (C12), tempo per T.
   Job S32-2: `spec_bench` su Gemma, canaro, `pytest tests/gpu`, prova del
   server (`/v1/chat/completions` con e senza streaming, `--spec ngram`).

**Trappole.** `_graph_out` si sovrascrive al replay successivo. La prima
cattura allunga il primo passo: escludila dalle misure. Aggiungi i comandi al
`README.md`.

**Fatto quando.** Testo identico con e senza (C12) sui 6 prompt; server ok;
canaro `PASS`. Poi il runner si ferma: tocca all'utente.

### S33 — Gemma: drafter MTP (`gemma4-assistant`)

**Una sessione per passo.**

**Obiettivo.** Il drafter di Gemma funziona come in llama.cpp.

**Requisiti.** Job GPU: 2–3.

**Leggi.** 3.4, 3.7, 3.5; `scripts/cpu.sh 'python -m pynference.gguf
/nvme/gguf/gemma-4/mtp-gemma-4-31B-it-Q8_0.gguf'` (le forme); i sorgenti di 3.5
che servono al passo.

**Puoi modificare.** `pynference/models/gemma4_mtp.py` (nuovo),
`pynference/spec.py`, `pynference/parallel.py` (solo `TP.broadcast(t, src=0)`,
buffer persistente), `pynference/models/gemma4.py` (solo accessi pubblici alla
KV e agli embedding), `pynference/cli.py`, `pynference/server.py`,
`bench/spec_bench.py`, `tests/**`.

**Passi.**

1. Scarica e leggi i sorgenti di riferimento (righe indicate in 3.5); scrivi in
   `reports/S33-map.md` l'elenco delle operazioni con i nomi dei tensori.
2. `Gemma4MTP(g_mtp, target, tp)`: caricamento (teste di questo rank, resto
   replicato) e `step(token, h, pos) -> (logit [n_vocab], h_next)`, con K e V
   letti dalla cache del target (layer 58 e 59). Test CPU con pesi sintetici
   (torch) contro una reimplementazione lineare scritta dal riferimento.
3. `MTPDrafter` (C13): `begin` prende `last_hidden`, `draft` fa k passi con la
   stessa posizione, `accept` aggiorna l'hidden della riga tenuta. I token
   proposti passano da `TP.broadcast` (3.4).
4. CLI e server: `--spec mtp` con `--spec-draft-model FILE` (default per Gemma:
   il file di 3.1 se esiste, altrimenti errore chiaro).
5. Job: (a) llama-server con e senza `--spec-type draft-mtp -md FILE
   --spec-draft-n-max 3` sui 6 prompt, greedy: registra `draft_n` e
   `draft_n_accepted`; (b) i nostri numeri con k = 3. L'accettazione nostra deve
   essere ≥ 0,85 volte quella di llama.cpp e il testo identico (C12). Canaro.

**Trappole.** `x` è moltiplicato per √5376, `h` no. Tutte le proposte usano la
stessa posizione. La KV vista è quella fino a `n_past − 1`: il token `pending`
non c'è ancora. La KV del target è fp16 e per rank.

**Fatto quando.** Passo 5 verde. Se l'accettazione è sotto la soglia, confronta
lo stato nascosto e i primi logit con i dump di llama.cpp prima di cambiare codice.

### S34 — Gemma: velocità, k adattivo ⛔

**Obiettivo.** Mai più lenti di oggi, e il più veloci possibile dove conviene.

**Requisiti.** Job GPU: 2.

**Leggi.** 3.4, 3.6 (C14, C15); il report di S31–S33 ("Valori").

**Puoi modificare.** `pynference/spec.py`, `pynference/models/gemma4_mtp.py`,
`pynference/models/gemma4.py`, `bench/spec_bench.py`, `tests/**`.

**Passi.**

1. Profilo: quanto dura una proposta, quanto una verifica per ciascun T, quanto
   il resto del ciclo (sampling su CPU, broadcast).
2. Drafter con kernel fusi e, se serve, XPUGraph per `step` (stesso schema di
   `_capture`).
3. `SpecController`: una media mobile dei token accettati per proposta; sceglie
   tra i k disponibili quello con il miglior `(1 + E[accettati | k]) / costo(T)`,
   con i costi **costanti** scritti nel codice dal passo 1; si spegne (k = 0)
   dopo 8 verifiche di fila con guadagno stimato < 1,05 e riprova ogni 32 token.
   Solo contatori: nessun orologio (3.4).
4. Job: `spec_bench` con n-gram, MTP, MTP adattivo, off; tabella; canaro.

**Trappole.** Un controller che dipende dal tempo blocca i due rank.

**Fatto quando.** Tabella nel report; nessun prompt sotto 0,97× con il
controller; canaro `PASS`. Poi il runner si ferma.

### S35 — Qwen3.8-27B: `verify` e `rollback` (stati DeltaNet)

**Una sessione per passo.**

**Obiettivo.** Come S31, con gli stati ricorrenti.

**Requisiti.** Job GPU: 2–3.

**Leggi.** 3.4, 3.6 (C11, C12), 3.8 (stati); `deltanet.py` (`_delta_prefill_k`,
`_conv_prefill_k`, `prefill`); `qwen35.py` (`_decode_body`, `_capture`).

**Puoi modificare.** `pynference/deltanet.py` e `pynference/models/qwen35.py`
(solo aggiunte), `tests/**`.

**Passi.**

1. `deltanet.verify(x [T, C], conv_state, w, g, beta, state, ...)`: come
   `prefill`, ma scrive lo stato dopo **ogni** token in un buffer
   `[T, H_v, S, S]` e restituisce gli stati senza toccare quello vivo. Test CPU
   (riferimento numpy) e GPU con `T = 1…8` e forme vere (24 teste, 128).
2. `Qwen35.verify`: 64 layer, `gemm` per le proiezioni, `attn_verify` (S31),
   `deltanet.verify`, buffer dei T stati **statico** (dimensiona con
   `memory_report`: ~0,6 GB per rank con T = 8; se la memoria non basta, riduci
   `spec_max` a 4 e annotalo), `last_hidden`.
3. `rollback`: copia lo stato del token tenuto nel buffer vivo, ricostruisce la
   storia della convoluzione, `n_past`.
4. Job: come S31 passo 4 (prompt di 5, 100, 1000, 3000 token; rollback a punti
   casuali; confronto con un modello nuovo sui 32 passi seguenti), tempi,
   `regress.sh qwen35-27b`, canaro.

**Trappole.** `rollback` deve ripristinare **anche** la storia della
convoluzione. `deltanet.prefill` aggiorna sul posto: non usarla in `verify`.
Il primo passo dopo un rollback è il test più sensibile: confrontalo da solo.

**Fatto quando.** C12 in tutti i casi; regressioni e canaro verdi.

### S36 — Qwen3.8-27B: drafter MTP (`blk.64`) ⛔

**Una sessione per passo.**

**Obiettivo.** Come S33–S34, con la testa già dentro il modello.

**Requisiti.** Job GPU: 2–3.

**Leggi.** 3.4, 3.5, 3.8 (MTP); `qwen35.py` (caricamento, `_layer_attn`,
`_ffn`).

**Puoi modificare.** `pynference/models/qwen35_mtp.py` (nuovo),
`pynference/models/qwen35.py`, `pynference/spec.py`, `bench/spec_bench.py`,
`tests/**`.

**Passi.**

1. Carica `blk.64` (oggi ignorato) con le stesse divisioni TP degli altri
   layer; KV propria; `step(token, h, pos)`; test CPU contro una
   reimplementazione torch del grafo di 3.8 con pesi sintetici.
2. Riempimento della KV dal prompt con `hidden_hook` (hidden del token
   precedente; il primo è zero) e riallineamento in `accept` con gli hidden
   dei token tenuti.
3. `MTPDrafter` per Qwen in `spec.py` (proposte in serie, posizione crescente,
   h = uscita di `shared_head_norm`), `--spec mtp` senza file esterno.
4. Job: confronto con llama-server (`--spec-type draft-mtp`, stessi 6 prompt,
   stessa soglia 0,85) e `spec_bench` con n-gram, MTP, adattivo, off; canaro e
   `regress.sh qwen35-27b`.

**Trappole.** L'ingresso è `concat(enorm(embedding), hnorm(h))`, in
quest'ordine. La testa usa `output.weight` del modello (non è legata
all'embedding). Il modello usa molto ragionamento: prova anche prompt senza.

**Fatto quando.** Testo identico (C12); tabella nel report; nessun prompt sotto
0,97×. Poi il runner si ferma.

### S37 — MoE: misure e decisione per Flash-Next e GPT-OSS

**Obiettivo.** Decidere con i numeri se vale la pena, prima di scrivere codice.

**Requisiti.** Job GPU: 2.

**Leggi.** 3.6 (C12, C15), 3.9; i "Valori" di S29.

**Puoi modificare.** `bench/spec_cost.py`, `bench/spec_sim.py`, `tests/**`.

**Passi.**

1. Dai dati di S29 (c(T) con il percorso di oggi, accettazione n-gram per
   prompt): tabella del guadagno stimato per k = 1…4, per i due MoE.
2. Job S37-1: conta, sui 6 prompt, quanti esperti distinti servono a T = 1, 2,
   4, 8 token **consecutivi** rispetto a T × 1 (un hook in `resolve` o le
   statistiche di `store`), e quanti sono già residenti: è la misura che
   decide.
3. Job S37-2 (solo se il passo 2 lo giustifica): tempo di `forward(T)` con
   T = 2, 4 e il nodo più costoso, dal profilo.
4. Decisione, scritta nel report: per ciascun MoE **Sì** se il guadagno stimato
   con n-gram è ≥ 1,15 su almeno 3 dei 6 prompt, altrimenti **No** con il
   motivo. Per la MTP di Flash-Next scrivi soltanto una stima (costo della
   testa, memoria, beneficio) per una decisione futura.

**Trappole.** Non toccare `moe.py` o `gptoss.py`. Se in S29 GPT-OSS ha dato testi
degeneri su 3 o più prompt, la decisione per GPT-OSS è **No** (prima va corretto
il modello, fuori da questo piano). GPT-OSS ha blocchi noti con
prompt lunghi (E7): usa prompt ≤ 2000 token e un `timeout` per comando.

**Fatto quando.** Decisione motivata nel report.

### S38 — MoE: `verify`, `rollback` e n-gram dove conviene (condizionale)

**Una sessione per passo.**

**Obiettivo.** Solo per i modelli con decisione **Sì** in S37. Per gli altri:
scrivi nel report "non eseguito: decisione negativa", spunta i passi come non
applicabili e chiudi la sezione.

**Requisiti.** Job GPU: 2–4.

**Leggi.** 3.4, 3.6, 3.9; le parti nominate di `gptoss.py`, `qwen4exp.py`,
`moe.py`.

**Puoi modificare.** `pynference/models/gptoss.py`,
`pynference/models/qwen4exp.py`, `pynference/moe.py` (solo aggiunte),
`pynference/spec.py`, `tests/**`.

**Passi.**

1. `MoE.verify(x [T, k])`: unione degli esperti dei T token, una sola
   `resolve` per gruppo di slot, GEMV indicizzate con le righe raggruppate per
   esperto. Stesso risultato di T `decode` (C12).
2. `verify` e `rollback` del modello (3.9). Per Flash-Next salva e ripristina le
   righe QSA come `_capture`.
3. Job: come S31 passo 4 (prompt 5, 200, 2000), gate C8
   (`compare_probs.py diff --strict`) e `spec_bench` con n-gram; il resto del
   criterio è C8 per i MoE.

**Trappole.** La scelta dello slot deve essere la stessa sui due rank (esperti
di rank diversi). Niente regressione rigida sui MoE: il criterio è C8.

**Fatto quando.** C8 `PASS` e nessun prompt sotto 0,97×, oppure sezione chiusa
come non applicabile.

### S39 — Validazione finale, benchmark, documentazione ⛔

**Obiettivo.** Tutto insieme, misurato e scritto.

**Requisiti.** Job GPU: 2.

**Leggi.** 3.6 (C8, C10, C15); i report S32, S34, S36, S38 ("Valori").

**Puoi modificare.** `README.md`, `docs/models.md`, `pynference/cli.py`,
`pynference/server.py`, `bench/**`, `tests/**`.

**Passi.**

1. `--spec auto` (default `off`): MTP per i modelli che l'hanno, altrimenti
   n-gram se il modello lo supporta, altrimenti off. Documenta le opzioni.
2. Job: `regress.sh gemma4` e `qwen35-27b` (PASS), gate C8 dei MoE,
   `pytest tests/gpu`; `spec_bench` completo per i modelli con speculativo.
3. Job: prova del server con un client OpenAI (con e senza streaming, stop
   string, `max_tokens`, temperatura, due richieste di fila) con `--spec auto`.
4. `docs/models.md` e `README.md`: tabella con e senza speculativo, opzioni,
   limiti; report con la tabella finale e l'elenco delle prove per il ⛔.

**Trappole.** `--spec auto` sceglie dal modello e dai file, mai da una misura di
tempo (3.4). Se un drafter manca, il programma avvisa e prosegue senza.
S36 è chiusa senza tabella (decisione C, 2026-12-04): su Qwen3.8-27B ogni ciclo
speculativo perde il dispositivo, quindi `--spec auto` dà `off` per qwen35 e nessun
job di S39 lancia bracci speculativi su qwen35 (report S36, «Note per le sezioni
successive»).

**Fatto quando.** Tutto verde e documentato.

---

## Appendice A — Comandi utili

```bash
scripts/cpu.sh 'python -m pytest -q tests/cpu 2>&1 | tail -n 20'
scripts/cpu.sh 'python -m pynference.gguf /nvme/gguf/gemma-4/mtp-gemma-4-31B-it-Q8_0.gguf'
docs/plans/pynference/tools/fetch_ref.sh src/models/gemma4-assistant.cpp common/speculative.cpp
python3 bench/spec_sim.py jobs_out.json             # sul Mac: senza torch
```

Nei job, su due GPU:

```bash
torchrun --nproc_per_node=2 bench/spec_bench.py -m MODELLO --spec mtp --spec-k 3 -o $PYI_JOB_OUT/spec.json
torchrun --nproc_per_node=2 bench/spec_cost.py -m MODELLO --t 2 4 8
```

## Appendice B — Modello di job GPU

```bash
#!/usr/bin/env bash
# job: S31-1
# timeout: 60
# scopo: verify e rollback di Gemma; canaro
set -uo pipefail
echo "== start $(date +%T)"
python -m pytest -q tests/gpu/test_gemma_verify.py 2>&1 | tail -n 30
echo "== verify exit ${PIPESTATUS[0]}"
scripts/regress.sh gemma4 2>&1 | grep -v -E "CCL_WARN|^W1" | tail -n 12
echo "== regress exit ${PIPESTATUS[0]}"
echo "== end $(date +%T)"
```

Nei job con llama.cpp: `docs/plans/pynference/tools/llama_ref.sh` (sempre
`server-stop` alla fine, anche dopo un errore).
