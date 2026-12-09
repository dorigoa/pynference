# Piano 3: pynference su Apple Silicon (S40–S48)

- Versione: 1 (2026-12-08)
- Piani precedenti: `docs/plans/pynference-plan.md` (S1–S28) e
  `docs/plans/pynference-spec-plan.md` (S29–S39), completati. Il vincolo
  «pynference gira solo sul PC Linux con due B70» è **superato** per il Mac;
  sul PC non cambia nulla
- Commit di base: `4ac8679` su `engine`
- Branch di lavoro: **`engine`**. Il remote `origin` esiste, ma l'agente non
  fa push né pull
- Esecutore: Claude Code CLI sul Mac, `--settings
  ~/.claude/ubuntuhost-local-qwen4.json`, modello locale servito da Strata sul
  PC (Qwen4, **786.432 token** di contesto, compattazione a 524.288)
- Report: `docs/plans/pynference/reports/SN.md` · Job GPU del PC:
  `docs/plans/pynference/jobs/` · Strumenti: `docs/plans/pynference/tools/`

## In breve

Oggi pynference gira solo su GPU Intel: dispositivo `xpu`, collettive `xccl`,
32 kernel Triton per XPU. Su un Mac nulla di questo esiste: PyTorch offre il
backend **MPS** (Metal), un solo dispositivo con memoria unificata, e nessun
Triton. Questo piano aggiunge un **secondo backend**, MPS, così che
`python -m pynference.cli chat -m FILE` funzioni sul Mac Studio e sul MacBook
Air come `torchrun ... chat` funziona sul PC.

Tre idee guidano il piano:

1. **Sul PC non cambia niente.** Ogni funzione pubblica dei kernel resta con
   la sua firma e sceglie l'implementazione dal dispositivo del tensore: XPU
   → Triton di oggi, MPS → Metal. Gemma resta il canaro sul PC (C10).
2. **Prima corretto, poi veloce.** Il percorso `forward` (quello del prefill,
   e del decode con `--decode torch`) è quasi tutto torch: sul Mac basta
   aggiungere dequantizzazione e GEMV quantizzate in Metal per avere un modello
   che parla. I kernel fusi del decode veloce arrivano dopo.
3. **Modelli che stanno nella memoria del Mac.** Il Mac Studio ha 36 GiB di
   memoria unificata (la GPU ne può usare 23,4): i file Q8_0 di oggi (27–30
   GiB) non entrano. Il **primo modello è Gemma-4-12B** (7,4 GB, stessa
   architettura `gemma4` del 31B: 48 layer, larghezza 3840): entra anche nel
   MacBook Air e rende rapidi test e misure. Poi le versioni **Q4_0** del 31B e
   di Qwen3.8-27B. Servono GEMV per tipi densi nuovi (oggi i modelli densi
   accettano solo Q8_0).

| Ordine | Modello sul Mac | File | Dimensione | Tipi dei pesi |
| --- | --- | --- | --- | --- |
| 1 | Gemma-4-12B-it | `/Volumes/Home/gguf/gemma-4-12b-it-UD-Q4_K_XL.gguf` | 7,4 GB | Q4_K 242, Q5_K 31, Q6_K 56, F32 338 |
| 1 | Drafter del 12B | `/Volumes/Home/gguf/mtp-gemma-4-12b-it-Q8_0.gguf` | 0,47 GB | Q8_0 23, F32 26 |
| 2 | Gemma-4-31B-it | `/Volumes/Home/Alvise/gguf/gemma-4-31B-it-qat-UD-Q4_K_XL.gguf` (nonostante il nome, solo Q4_0) | 17,3 GB | Q4_0 411, F32 422 |
| 2 | Drafter del 31B | `/Volumes/Home/Alvise/gguf/mtp-gemma-4-31B-it-Q4_0.gguf` | 0,3 GB | Q4_0 23, F32 26 |
| 2 | Qwen3.8-27B | `/Volumes/Home/Alvise/gguf/Qwen3.8-27B-Q4_0.gguf` (contiene la MTP `blk.64`) | 16,1 GB | Q4_0 352, Q4_1 8, Q5_K 48, Q6_K 1, Q8_0 1, F32 456 |

Tipi densi da scrivere in Metal: **Q4_K, Q5_K, Q6_K, Q8_0** (ordine 1), poi
**Q4_0, Q4_1** (ordine 2).

GPT-OSS-120B (59 GiB) e Flash-Next (87 GiB) non entrano in 36 GiB: fuori dal
piano (decisione M7).

## Indice

- Parte 1 — Per te: come usare il piano
- Parte 2 — Regole per l'agente
- Parte 3 — Riferimento tecnico
- Parte 4 — Le sezioni S40–S48
- Appendici A–B

## Glossario minimo

| Termine | Significato |
| --- | --- |
| MPS | Metal Performance Shaders: il backend di PyTorch per le GPU Apple (`device="mps"`) |
| Metal, shader, kernel Metal | Il linguaggio delle GPU Apple; un kernel è una funzione `kernel void ...` compilata a runtime con `torch.mps.compile_shader` |
| Memoria unificata | CPU e GPU del Mac condividono la stessa RAM: niente copie "host → device" costose, ma un solo budget |
| Backend | XPU (PC) o MPS (Mac): l'insieme di dispositivo, kernel e sincronizzazioni |
| Percorso torch | `forward` con operazioni torch più le matrici quantizzate: è il prefill, e il decode con `--decode torch` |
| Decode veloce | Il percorso `fused` del decode: un kernel per gruppo di operazioni (oggi Triton, sul Mac Metal) |
| Golden, canaro, C8, C10, C12 | Come nei piani precedenti (3.6 qui sotto li riassume) |

---

# Parte 1 — Per te: come usare il piano

## 1.1 Le sezioni

| Sezione | Cosa fa | Job GPU (PC) | Tuo controllo |
| --- | --- | --- | --- |
| S40 | Fatti sul Mac (MPS, Metal, memoria, banda); golden dei tre modelli | 1 | |
| S41 | Backend: pynference si importa e carica sul Mac; il PC resta identico | 1 | |
| S42 | Metal: libreria, dequantizzazione e GEMV dei tipi densi; pesi densi non Q8_0 | 1 | |
| S43 | Gemma-4-12B sul Mac (percorso torch), C8, chat da CLI | 0 | ⛔ |
| S44 | Gemma-4-31B Q4_0 e Qwen3.8-27B Q4_0 sul Mac: DeltaNet su MPS, C8 | 1 | |
| S45 | Decode veloce: kernel Metal fusi per Gemma e Qwen | 1 | |
| S46 | Velocità: profilo, prefill, memoria a contesto lungo | 0–1 | ⛔ |
| S47 | Speculativo sul Mac: `verify`/`rollback` su MPS, n-gram e MTP | 0–1 | |
| S48 | Server, documentazione, validazione finale | 1 | ⛔ |

I job GPU sono **solo quelli del PC** (golden e canaro). Sul Mac l'agente usa
la GPU direttamente con `scripts/mac.sh`: il modello che lo guida gira sul PC,
quindi la GPU del Mac è libera.

## 1.2 Preparazione (una volta sola)

1. Sul branch `engine`, con `git status` pulito.
2. **Ambiente del Mac** (scarica torch e i pacchetti: lo lanci tu, o lo fai
   lanciare a me):

   ```bash
   scripts/setup_env_mac.sh
   ```

   Deve stampare `mps available: True` e la memoria consigliata.
3. **Modelli sul Mac.** Il 12B e il suo drafter sono già in
   `/Volumes/Home/gguf/` (copiati anche sul PC in `/nvme/gguf/gemma-4/`, per i
   golden). I tre file dell'ordine 2 vanno dal PC in
   `/Volumes/Home/Alvise/gguf/` (~34 GB, rete locale):

   ```bash
   mkdir -p ~/gguf && /usr/bin/rsync -a --partial ubuntu:/nvme/gguf/gemma-4/gemma-4-31B-it-qat-UD-Q4_K_XL.gguf ubuntu:/nvme/gguf/gemma-4/mtp-gemma-4-31B-it-Q4_0.gguf ubuntu:/nvme/gguf/qwen3.8/Qwen3.8-27B-Q4_0.gguf ~/gguf/
   ```

   Usa `/usr/bin/rsync`: quello di Homebrew non ha il permesso di macOS per
   scrivere in `/Volumes/Home` («Operation not permitted»). S40 confronta lo
   sha256 delle copie con gli originali.
   **Permesso di macOS**: `/Volumes/Home` è un disco esterno. Il terminale da
   cui lanci il runner deve poter leggere `/Volumes/Home/gguf` (Impostazioni
   di Sistema → Privacy e sicurezza → File e cartelle → Volumi rimovibili, o
   Accesso completo al disco). Prova: `ls /Volumes/Home/gguf` nello stesso
   terminale.
4. Sul PC: come per il piano 2 (venv, `/opt/llama.cpp`, le due B70 a x8).
   Strata come sempre.
5. Sul Mac durante le sezioni: nessun altro programma che occupi molta
   memoria (il 12B più i test ne usa ~10; un modello da 17 GB ~22).
6. Facoltativo: llama.cpp per Metal sul Mac (`brew install llama.cpp`). Se c'è,
   S46 lo usa come riferimento di velocità; se non c'è, il riferimento è la
   banda di memoria misurata in S40.

## 1.3 Eseguire le sezioni

```bash
docs/plans/pynference/tools/run-sections.sh S40       # da S40 fino al prossimo ⛔
docs/plans/pynference/tools/run-sections.sh --status  # stato di tutte le sezioni
docs/plans/pynference/tools/run-sections.sh --check   # PC, Strata, tunnel
```

Lo script sceglie il piano dal numero: S1–S28 il primo, S29–S39 il secondo,
da S40 questo.

## 1.4 Riprendere una sezione interrotta

Rilancia lo script dalla stessa sezione: riprende dal primo passo non spuntato.

## 1.5 Le finestre GPU

Solo per i job del PC, come nei piani precedenti: `gpu-window.sh run NOME`
ferma Strata, esegue il job, riporta i risultati, riavvia Strata. Il lavoro su
MPS non passa da una finestra.

## 1.6 Se una sezione si blocca

- **Manca qualcosa** (torch sul Mac, i modelli, il permesso su `/Volumes/Home`,
  il PC): sistemalo e rilancia.
- **Il piano è sbagliato**: fallo correggere, commit su `engine`, rilancia.
- **`!` ripetuti o tool call rotte nell'output del runner**: è Strata. Fermalo
  e riavvialo, poi rilancia.
- **Il Mac rallenta o va in swap**: chiudi i programmi grandi (1.2 punto 5).

## 1.7 I tuoi controlli (⛔)

| Dopo | Controlla |
| --- | --- |
| S43 | Sul Mac Studio: `scripts/mac.sh 'python -m pynference.cli chat -m /Volumes/Home/gguf/gemma-4-12b-it-UD-Q4_K_XL.gguf'` risponde in modo sensato; il report mostra C8 verde |
| S46 | Tabella velocità di Gemma e Qwen sul Mac (decode, prefill, memoria) contro l'obiettivo C20; sul PC il canaro è verde |
| S48 | Chat e server sul **MacBook Air M5** (se la memoria basta, vedi 3.1), prova del server con un client OpenAI sul Mac Studio; poi decidi tu merge e push |

## 1.8 Decisioni già prese

| # | Decisione |
| --- | --- |
| M1 | Kernel Mac in **Metal** compilato a runtime con `torch.mps.compile_shader`: nessuna estensione C++ da compilare, nessun MLX, nessun Triton (non ha un backend Metal) |
| M2 | Sul Mac un solo processo e un solo dispositivo: `TP.world = 1`, niente `torchrun`. Le collettive restano no-op come oggi senza `torchrun` |
| M3 | Sul PC **nessun numero cambia**: stessi kernel, stessi percorsi; il canaro di Gemma (C10) passa dopo ogni modifica a codice condiviso |
| M4 | Modelli del Mac (tabella «In breve»): **prima Gemma-4-12B** (Q4_K/Q5_K/Q6_K), poi Gemma-4-31B e Qwen3.8-27B in Q4_0. I tipi densi nuovi (Q4_K, Q5_K, Q6_K, Q8_0 nativo, Q4_0, Q4_1) esistono **solo su MPS**: sul PC i modelli densi restano Q8_0 |
| M5 | Niente grafi sul Mac (non esiste un `XPUGraph` per MPS): `--decode graph` su MPS diventa `fused` con un avviso |
| M6 | Nessun fallback silenzioso sulla CPU: `PYTORCH_ENABLE_MPS_FALLBACK=0` sempre (`scripts/mac.sh` lo imposta) |
| M7 | GPT-OSS e Flash-Next non sono un obiettivo sul Mac: con 36 GiB non entrano. Se li carichi, il programma deve dire chiaramente che non c'è memoria, non bloccarsi |
| M8 | Windows: fuori dal piano |
| M9 | Unici download: torch e pacchetti con `scripts/setup_env_mac.sh` (1.2), i sorgenti di llama.cpp con `fetch_ref.sh`. Nient'altro |
| M10 | Nessun push o merge: li decidi tu |

---

# Parte 2 — Regole per l'agente

Questa parte vale per **tutte** le sezioni. Leggila per intero all'inizio di
ogni sessione.

## 2.1 Contesto

- Sei Claude CLI sul Mac, nella radice del repository pynference
  (`/Volumes/Home/Alvise/pynference`). Il modello che ti guida gira sul PC e
  ha 786.432 token di contesto, con la compattazione a 524.288: ogni sezione
  ci sta se segui le regole di 2.3 sul contesto.
- Lavori in tre modi:
  1. **`scripts/mac.sh 'COMANDO'`**: esegue COMANDO **sul Mac**, nella radice
     del repository, nel venv del Mac (torch con MPS), con
     `PYTORCH_ENABLE_MPS_FALLBACK=0`. È qui che girano i test `tests/mps/`, i
     modelli sul Mac e le misure. La GPU del Mac è tua: puoi usarla quando
     vuoi, **un processo pesante alla volta** (un modello occupa ~17 GB).
  2. **`scripts/cpu.sh 'COMANDO'`**: sincronizza il repository ed esegue
     COMANDO sul PC con le GPU nascoste. Per la suite CPU di riferimento, per
     i GGUF che stanno solo sul PC, per gli sha256 degli originali.
  3. **Job GPU del PC** (2.4): l'unico modo di usare le GPU del PC (canaro,
     golden con llama.cpp, `tests/gpu`).
- **Le GPU del PC le usa il modello che ti guida.** Vietati: `ssh`, `scp`,
  `rsync`, `scripts/remote.sh`, `gpu-window.sh`, `run-sections.sh`,
  `llama_ref.sh` fuori dai job, avviare o fermare Strata o llama.cpp.
- `python3` da solo è il Python di sistema del Mac, **senza torch**: per tutto
  ciò che importa torch o pynference usa `scripts/mac.sh`.
- Codice, commenti, nomi, messaggi di commit: in inglese, nello stile del
  repository. Report: in italiano.
- Se un report precedente corregge esplicitamente il piano, vale il report.
- **Marker della chat.** Il modello che ti guida usa token speciali (IM_START,
  IM_END, ENDOFTEXT, THINK, TOOL_CALL, …): se li scrivi letteralmente, il
  server interrompe il turno. Nei file scrivi il primo carattere di **ogni**
  token speciale, di qualunque modello (Gemma, Qwen), come escape:
  `"\x3c|im_end|>"` in Python, `<` in JSON. Nel ragionamento chiamali per
  nome. Leggere file che li contengono va bene.

## 2.2 Inizio sezione (sempre, in quest'ordine)

1. Controlla l'ambiente; se un controllo fallisce, fermati (2.6):

   ```bash
   uname -sm                                  # Darwin arm64
   ls pynference/gguf.py scripts/cpu.sh scripts/mac.sh
   scripts/mac.sh 'python -c "import torch; print(torch.__version__, torch.backends.mps.is_available())"'
   scripts/cpu.sh 'python -c "import torch; print(torch.__version__, torch.xpu.device_count())"'
   ls -la /Volumes/Home/gguf/ /Volumes/Home/Alvise/gguf/
   ```

   Il terzo deve stampare una versione e `True`; il quarto una versione e `0`;
   l'ultimo deve elencare i file di «In breve» (i due dell'ordine 1 in
   `/Volumes/Home/gguf/`; quelli dell'ordine 2 servono da S44: prima possono
   mancare). «Operation not permitted» su `/Volumes/Home/gguf`: manca il
   permesso di macOS (1.2 punto 3), fermati.
2. `git status --porcelain` deve essere vuoto. Se non lo è: fermati ed elenca
   i file (non scartare modifiche di altri).
3. `git rev-parse --abbrev-ref HEAD` deve stampare `engine`.
4. Il report della sezione precedente,
   `docs/plans/pynference/reports/S<N-1>.md`, deve esistere e dire
   `Stato: Completata`. Se no, fermati. (Per S40 è S39.)
5. Se `docs/plans/pynference/reports/SN.md` esiste già, è una ripresa: vai a
   2.8.
6. Crea il report con il modello di 2.7 (`Stato: In corso`, commit di
   partenza da `git rev-parse --short HEAD`, i passi della scheda non
   spuntati). Commit `Start the SN report`.
7. Leggi ciò che la scheda elenca in "Leggi", e nient'altro di grande. Il
   piano è lungo: trova gli intervalli con
   `grep -n '^# Parte\|^## \|^### S' docs/plans/pynference-mac-plan.md` e
   leggi solo la Parte 2, la tua scheda e le voci della Parte 3 che la scheda
   nomina (3.4 sempre). I contratti C1–C10 sono nel primo piano, C11–C15 nel
   secondo: aprili solo se la scheda li cita.
8. Leggi le «Note per le sezioni successive» dei report delle sezioni di
   questo piano già completate.

## 2.3 Regole durante il lavoro

**Perimetro**

- Modifica solo i file della lista "Puoi modificare" della scheda. Sempre
  permessi: il tuo report, i tuoi job `docs/plans/pynference/jobs/SN-*.sh` con
  i loro risultati, i file sotto `scratch/`. Se serve toccare altro, fermati
  (2.6).
- **Il PC non cambia** (M3, 3.4). Dopo ogni modifica a codice che gira anche
  sul PC (tutto `pynference/` tranne `pynference/mps/`, e `bench/`,
  `scripts/regress.sh`) l'ultimo job GPU della sezione esegue `tests/gpu` e la
  regressione di Gemma (C10): devono passare.
- API: si aggiunge, non si rinomina e non si rimuove, salvo dove la scheda lo
  dice (allora aggiorna tutti i chiamanti).
- Prima corretto, poi veloce: le ottimizzazioni stanno in S45 e S46.
- **Non inventare API**, né di pynference né di PyTorch. Prima di usare una
  funzione esistente trovane la firma:
  `grep -n "def nome\|class Nome" -r pynference bench`. Per PyTorch su MPS
  vale quello che S40 ha scritto nel suo report («Valori»): se una funzione
  non c'è, provala con `scripts/mac.sh 'python -c "help(...)"'` prima di
  usarla.

**Contesto (il tuo budget)**

- Non leggere per intero file sopra 300 righe: `grep -n`, poi
  `sed -n '<a>,<b>p'`.
- Taglia l'output dei comandi (`| tail -n 60`) o mandalo in un log sotto
  `scratch/logs/` e leggine solo le righe utili.
- Scrivi nel report, sezione "Note", ogni scoperta che servirà più avanti
  (nomi, forme, decisioni). Se il contesto viene compattato, rileggi il report
  prima di continuare.

**Comandi lunghi**

- Per il tool Bash usa un timeout di 600000 ms.
- Comandi che possono superare 9 minuti (un modello intero, una suite lunga):
  `docs/plans/pynference/tools/bg.sh start NOME scripts/mac.sh '...'`, poi
  ripeti `docs/plans/pynference/tools/bg.sh wait NOME` finché stampa
  `finished`.

**Test**

- `pytest`. Tre cartelle:
  - `tests/cpu/`: su CPU, sul PC (`scripts/cpu.sh 'python -m pytest -q
    tests/cpu 2>&1 | tail -n 30'`) **e** sul Mac (`scripts/mac.sh 'python -m
    pytest -q tests/cpu 2>&1 | tail -n 30'`, da S41 in poi);
  - `tests/mps/` (nuova, S41): sul Mac; ogni file inizia con
    `pytest.mark.skipif(not torch.backends.mps.is_available(), ...)`, così sul
    PC viene saltato;
  - `tests/gpu/`: solo nei job del PC.
- Ogni kernel Metal nuovo: prima il riferimento su CPU (torch su CPU in fp32,
  o `gguf-py` per le quantizzazioni), poi il test su MPS contro di esso, con
  forme piccole **e** con le forme reali dei modelli. Annota l'errore
  massimo nel report.
- I test che usano file di modelli li saltano (`pytest.skip`) se il file
  manca.

**Git**

- Un commit per passo, messaggio in inglese all'imperativo, per esempio
  `Add the Q4_0 Metal GEMV`.
- Nessun push, nessun altro branch, niente `--amend`.
- Non committare pesi, `scratch/`, `results/`, `jobs/*.out/`, né file sopra
  i 5 MB.

**Sicurezza**

- Nessun download (M9), nessun `pip install`: il venv del Mac è dell'utente.
  Se manca un pacchetto, fermati (2.6).
- Sul Mac scrivi solo nel repository e in `/tmp/pynference-*`;
  `/Volumes/Home/gguf/` e `/Volumes/Home/Alvise/gguf/` sono in sola lettura. Sul PC solo in
  `~/pynference` e `/tmp/pynference-*`; `/nvme` è in sola lettura.
- Mai `sudo` (né `sysctl -w`, né `iogpu.wired_limit_mb`), `kill`, `pkill`,
  modifiche di sistema, processi non tuoi.
- Il server di pynference ascolta su `127.0.0.1`, porta 8090.

## 2.4 Job GPU (solo PC)

1. Raggruppa in **un** job tutto ciò che il passo deve eseguire sulle GPU del
   PC: ogni finestra costa il riavvio di Strata (alcuni minuti).
2. Il job è `docs/plans/pynference/jobs/SN-K.sh`, con K = 1, 2, … in ordine
   dentro la sezione; un nome non si riusa mai. Parti dal modello di
   Appendice B. La riga `# timeout: M` dà i minuti (massimo 120).
3. Il job gira sul PC, in `~/pynference`, nel venv, con Strata fermo e le GPU
   libere. `$PYI_JOB_OUT` (= `results/jobs/SN-K/`) è una cartella vuota per
   i file da riportare sul Mac (finiscono in `jobs/SN-K.out/`). Stampa righe
   brevi e un riepilogo finale: il log oltre ~3000 righe viene tagliato.
4. llama.cpp nei job solo tramite `docs/plans/pynference/tools/llama_ref.sh`.
5. Poi: nel report `- Stato: In attesa GPU (job SN-K)` e una riga nella
   tabella "Job GPU"; commit `Request GPU job SN-K`; chiudi il turno con una
   riga. Non aspettare: il job lo esegue lo script.
6. Alla ripresa (2.8) leggi `jobs/SN-K.exit` e il log con `grep`/`tail`;
   rimetti `Stato: In corso`; annota l'esito nella tabella; committa il log
   con il passo.
7. Un job non deve: terminare processi che non ha avviato, toccare Strata,
   scrivere fuori da `~/pynference` e `/tmp`, superare il suo timeout.
8. Lo stesso errore in 3 job di fila per lo stesso passo: fermati (2.6).
9. Il lavoro su MPS **non** è un job: lo esegui tu con `scripts/mac.sh`, nella
   stessa sessione.

## 2.5 Tentativi e debug

- Se lo stesso test fallisce ancora dopo 3 tentativi di correzione: fermati.
- Kernel Metal diverso dal riferimento: riduci le forme (una riga, un blocco,
  una testa), confronta elemento per elemento e annota il primo indice che
  diverge prima di cambiare codice.
- Modello diverso dai golden: trova il primo layer che diverge confrontando
  con il percorso **CPU** dello stesso codice (pochi layer, pesi dequantizzati
  con `gguf-py`) e, se serve, con i tensori intermedi di llama.cpp
  (`llama_ref.sh dump` in un job del PC, sullo stesso file del Mac).
- Un errore di MPS («not implemented for MPS», «MPS backend out of memory»,
  un crash di Metal): annota il messaggio esatto e l'operazione, poi cerca
  un'operazione torch equivalente supportata o un kernel Metal. Mai
  `PYTORCH_ENABLE_MPS_FALLBACK=1`.

## 2.6 Quando fermarsi (`Stato: Bloccata`)

Scrivi il motivo nel report (e i dettagli in "Problemi aperti"), fai commit e
fermati quando:

- un controllo di 2.2 fallisce;
- serve un file non elencato, un download o un pacchetto non previsto, o una
  decisione che il piano non prende;
- un fatto o un contratto del piano risulta sbagliato e correggerlo
  cambierebbe altre sezioni (correzioni locali: annotale in "Deviazioni" e
  prosegui);
- scatta la regola dei 3 tentativi (2.4, 2.5);
- la regressione di Gemma sul PC fallisce e non capisci perché.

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

1. Tutti i passi spuntati. Test su CPU verdi sul PC
   (`scripts/cpu.sh 'python -m pytest -q tests/cpu 2>&1 | tail -n 20'`) e, da
   S41, sul Mac (stessa riga con `scripts/mac.sh`); `tests/mps` verdi sul Mac.
2. Se la sezione ha toccato codice che gira anche sul PC (2.3): l'ultimo job
   della sezione ha eseguito `python -m pytest -q tests/gpu` e la regressione
   di Gemma (C10), entrambi verdi.
3. Report: `Stato: Completata`, commit finale, test, deviazioni, valori,
   note.
4. Commit `Complete the SN report`; `git status --porcelain` vuoto.
5. Scrivi un riepilogo di 3–5 righe e "Prossima sezione: S<N+1>". Non
   iniziarla.

---

# Parte 3 — Riferimento tecnico

Le sezioni leggono solo le voci che la scheda nomina.

## 3.1 Macchine, file e misure

| Cosa | Valore |
| --- | --- |
| Mac Studio (dove girano agente e test) | `Mac16,9`, Apple **M4 Max**: 14 core CPU, 32 core GPU, **36 GiB** di memoria unificata, Metal 4; macOS 27.2.1; Xcode con il compilatore `metal`. Banda nominale ~410 GB/s (da misurare in S40) |
| MacBook Air M5 | Non guidato dall'agente: è il controllo finale dell'utente (S48). Memoria da annotare nel report di S48. Con meno di ~24 GiB i modelli di 16–17 GB non entrano: va detto, non aggirato |
| Python del Mac | `/Volumes/Home/Alvise/miniforge3/bin/python3.13` (3.13.12); venv in `.venv` del repository (`scripts/setup_env_mac.sh`): torch **2.15.0** (2026-12-08), `torch.mps.compile_shader` presente, l'esempio di 3.2 gira |
| Modelli sul Mac | Ordine 1 in `/Volumes/Home/gguf/`, ordine 2 in `/Volumes/Home/Alvise/gguf/` (tabella «In breve»). Gli stessi file sul PC: `/nvme/gguf/gemma-4/gemma-4-12b-it-UD-Q4_K_XL.gguf`, `/nvme/gguf/gemma-4/mtp-gemma-4-12b-it-Q8_0.gguf`, `/nvme/gguf/gemma-4/gemma-4-31B-it-qat-UD-Q4_K_XL.gguf`, `/nvme/gguf/gemma-4/mtp-gemma-4-31B-it-Q4_0.gguf`, `/nvme/gguf/qwen3.8/Qwen3.8-27B-Q4_0.gguf` |
| Golden Mac (da S40) | `tests/golden/gemma4-12b/`, `tests/golden/gemma4-q4/`, `tests/golden/qwen35-q4/` (riferimento llama.cpp sul PC, **stesso file** del Mac); testo della perplexity in `tests/golden/text/GPL-3` |
| PC | Come nel piano 2 (3.1): 2× Arc Pro B70, `/opt/llama.cpp`, canaro `scripts/regress.sh gemma4` |

Misure di riferimento sul PC (S28/S39, Q8_0, due GPU): Gemma 29,0 token/s in
decode, Qwen3.8-27B 33,1. Non sono confrontabili con il Mac (un'altra
quantizzazione, una GPU sola): servono solo come ordine di grandezza.

**Memoria.** macOS lascia alla GPU una parte della memoria unificata
(`torch.mps.recommended_max_memory()`: **23,4 GiB** su questo Mac, letto il
2026-12-08); il resto serve al
sistema e all'agente. Modello (~16–17 GB) + KV a `--ctx 8192` + buffer devono
stare **sotto** quel valore. Non si cambia il limite di sistema (2.3,
Sicurezza): se non basta, si riduce `--ctx` e lo si scrive.

## 3.2 Esecuzione sul Mac

- `scripts/mac.sh 'COMANDO'` (2.1). Il venv è `.venv` del repository sul Mac;
  quello del PC è un altro `.venv` sul PC (`scripts/remote.sh` non lo copia).
- MPS è **asincrono**: per misurare un tempo, `torch.mps.synchronize()` prima
  e dopo. Memoria: `torch.mps.current_allocated_memory()`,
  `torch.mps.driver_allocated_memory()`, `torch.mps.empty_cache()`.
- `torch.mps.compile_shader(source)` compila un sorgente Metal e restituisce
  una libreria i cui kernel sono attributi: `lib.nome(tensore, scalare, ...)`.
  Gli argomenti si legano per **posizione** ai parametri `device`/`constant`
  del kernel. Esempio della documentazione di PyTorch:

  ```python
  lib = torch.mps.compile_shader(
      "kernel void full(device float* out, constant float& val,"
      " uint idx [[thread_position_in_grid]]) { out[idx] = val; }")
  x = torch.zeros(16, device="mps")
  lib.full(x, 3.14)
  ```

  La documentazione non dice come si fissano il numero di thread e la
  dimensione del threadgroup: **S40 lo verifica** (`help()` sull'oggetto
  kernel, firma della chiamata) e lo scrive nei «Valori»; le sezioni dopo
  usano quello. Non si assume nulla prima.
- Metal non ha `double`. `bfloat` esiste da Metal 3.1; S40 verifica che
  funzioni in un kernel e con `torch.bfloat16` su MPS.
- Le GPU Apple hanno thread SIMD da 32 (`simd_sum`, `simd_max`,
  `[[thread_index_in_simdgroup]]`), memoria `threadgroup` condivisa e
  `threadgroup_barrier(mem_flags::mem_threadgroup)`: è il modello dei kernel
  di riduzione (norme, GEMV, attenzione).
- Un sorgente Metal si compila **una volta per processo** e si tiene in cache
  (`pynference/mps/metal.py`, C17).

## 3.3 Mappa del codice: ciò che oggi lega pynference a XPU

| Dove | Cosa | Che cosa serve sul Mac |
| --- | --- | --- |
| `pynference/parallel.py` (139) | `TP`: `torch.device("xpu", local)`, `torch.xpu.set_device`, `xccl` se `world > 1`; `_ctrl_group` gloo | dispositivo dal backend (C16); `world = 1` su MPS |
| `torch.xpu.*` in 14 file (~180 usi: `synchronize`, `empty_cache`, `Stream`, `XPUGraph`, `graph`, statistiche di memoria) | `models/*.py`, `kernels.py`, `deltanet.py`, `quant/*.py`, `moe.py`, `generate.py`, `cli.py`, `server.py` | chiamate del backend (C16); grafi solo su XPU |
| `.pin_memory()` | buffer host dei modelli (`_host`, `_vhost`, …) | identità su MPS (memoria unificata) |
| `import triton` in testa | `kernels.py`, `deltanet.py`, `quant/kernels.py`, `quant/q8_0.py`, `models/gemma4.py`, `models/gemma4_mtp.py` | importabili senza Triton (C16, `_triton.py`) |
| Kernel Triton (32) | `kernels.py`: `rmsnorm`, `add_norm`, `res_norm`, `norm_rope`, `bias_rope`, `swiglu_oai`, `gelu_mul`, `silu_mul_gu`, `sigmoid_gate`, `attn_decode` + `attn_combine`, `attn_verify`, `qsa_attn_decode`; `deltanet.py`: `conv_decode`, `delta_decode`, `delta_gates`, `norm_gated`, `norm_sigmoid`, `conv_prefill`, `delta_prefill`, `delta_verify`; `quant/q8_0.py`: `q8_gemv`, `q8_dequant`, `q8_gemm`; `quant/kernels.py`: decode dei tipi, `dequant`, `gemv`, `gemv_indexed`, `gemv_half` | equivalenti Metal per ciò che usano Gemma e Qwen (S42, S44, S45, S47) |
| `models/gemma4.py:188` `_check_q8` | i modelli densi rifiutano ciò che non è Q8_0 | pesi densi nativi su MPS (C18) |
| `quant/q8_0.py` `QLinear` | Q8_0 riordinato (`qs` int8, `d` fp16) per la GEMV Triton | invariato sul PC; sul Mac non si usa |
| `quant/weight.py` `NativeQWeight` | byte GGUF nativi + Triton | sul Mac la classe gemella di C18 |
| `quant/ref.py` `ref_dequant` | numpy via `gguf-py`: riferimento di ogni tipo | invariato: è il riferimento dei test Metal |
| Percorso torch | `gemma4.py` `forward` → `_layer` (`rms_norm`, `rope_neox`, `_attention` con `torch.matmul`); `qwen35.py` `_layer_attn`, `_layer_recurrent` (`deltanet.prefill`, Triton) | gira su MPS appena le matrici quantizzate e DeltaNet hanno un'implementazione MPS |
| Decode veloce | `_decode_body` di Gemma e Qwen: `K.*` fusi, `attn_decode`, `deltanet.decode` | kernel Metal fusi (S45) |
| `deltanet.py` riferimenti torch | `conv_ops_ref`, `delta_ops_ref`, `norm_gated_ops_ref`, usati da `tests/cpu/test_deltanet.py` | primo percorso di Qwen su MPS (S44), poi Metal |
| `bench/decode_profile.py`, `bench/compare_probs.py`, `bench/ppl.py`, `bench/llama_golden.py`, `scripts/regress.sh` | misure, golden, canaro | varianti Mac: `scripts/regress_mac.sh` (S43) |

## 3.4 Regole che valgono ovunque (leggile sempre)

- **Il PC resta identico (M3).** Su XPU girano gli stessi kernel con gli
  stessi argomenti di oggi. La scelta del backend si fa **al momento della
  chiamata**, dal dispositivo del tensore (`x.device.type == "mps"`), mai con
  un flag letto all'import. Su XPU il ramo nuovo non viene mai eseguito.
- **Importare pynference non richiede Triton.** Su Mac Triton non esiste: ogni
  `import triton` passa da `pynference/_triton.py` (C16).
- **Niente fallback sulla CPU (M6).** Ogni operazione su un tensore MPS è un
  kernel Metal nostro o un'operazione torch supportata da MPS.
- **Precisione.** Accumuli in fp32 (come su XPU); softmax e norme in fp32
  anche se gli ingressi sono bf16 o fp16: su M5 è stato segnalato un softmax
  bf16 di MPS che produce NaN. Pesi densi: byte GGUF nativi, dequantizzati
  dentro il kernel.
- **Riferimenti.** Un kernel Metal si confronta con torch **su CPU** in fp32
  (o `gguf-py`); un modello sul Mac con il golden di llama.cpp sullo stesso
  file (C19). Mai «uguale perché simile al PC»: il PC usa Q8_0.
- **Un dispositivo.** Sul Mac `TP.world == 1`: il codice dei modelli con
  `world == 1` è quello che gira; le collettive sono no-op.

## 3.5 Riferimenti

- `torch.mps.compile_shader`:
  <https://docs.pytorch.org/docs/2.13/generated/torch.mps.compile_shader.html>
  (solo l'esempio di 3.2; il resto lo verifica S40).
- Metal Shading Language Specification (Apple): tipi, `simd_*`, attributi
  `[[thread_position_in_grid]]`, `[[threadgroup_position_in_grid]]`,
  `[[thread_index_in_simdgroup]]`. Non si scarica: le funzioni usate le
  verifichi compilando un kernel di prova.
- Formati dei blocchi GGUF: `gguf-py` (`gguf.quants`, già nel venv) e
  `ggml/src/ggml-common.h` di llama.cpp
  (`docs/plans/pynference/tools/fetch_ref.sh ggml/src/ggml-common.h`).
  I kernel Metal di llama.cpp (`ggml/src/ggml-metal/ggml-metal.metal`) si
  possono leggere con `fetch_ref.sh` come esempio di disposizione dei thread
  per le GEMV Q4_K/Q5_K/Q6_K/Q4_0/Q4_1: si leggono, non si copiano a blocchi.

| Tipo | Blocco | Byte | Disposizione (gguf-py è il riferimento) |
| --- | --- | --- | --- |
| Q4_0 | 32 | 18 | `d` fp16, 16 byte di nibble; valore = (q − 8)·d; i primi 16 elementi sono i nibble bassi, gli altri 16 gli alti |
| Q4_1 | 32 | 20 | `d`, `m` fp16, 16 byte; valore = q·d + m |
| Q8_0 | 32 | 34 | `d` fp16, 32 int8 |
| Q4_K | 256 | 144 | super-blocco: `d`, `dmin` fp16, 12 byte di scale/min a 6 bit per 8 sotto-blocchi da 32, 128 byte di nibble; valore = d·sc·q − dmin·m |
| Q5_K | 256 | 176 | come Q4_K più 32 byte con il quinto bit di ogni valore |
| Q6_K | 256 | 210 | nibble bassi, 2 bit alti, scale int8, `d` fp16 |

## 3.6 Contratti

I contratti C1–C10 (primo piano) e C11–C15 (secondo) restano validi. In
particolare **C8** (tolleranze contro llama.cpp, stesso GGUF): tokenizer
identico; perplexity (8 blocchi da 512 di GPL-3) entro l'1%; greedy fino alla
prima divergenza, ammessa solo a un quasi pareggio (< 0,15) nel riferimento,
almeno 3 prompt su 4 identici per 24 passi; KL parziale media sulle top-10
≤ 1e-2 per prompt (`bench/compare_probs.py diff --strict`). **C10**: canaro di
Gemma sul PC. **C12**: tolleranza tra due percorsi dello stesso modello
(|Δlogit| ≤ 2e-2 sulle top-10 e stesso greedy, oppure quasi pareggio < 5e-2).

**C16 — Backend.** Nuovo modulo `pynference/backend.py`:

```python
def device_type() -> str
    # "xpu" se torch.xpu è disponibile, altrimenti "mps" se MPS è disponibile.
    # PYI_DEVICE=xpu|mps lo forza; RuntimeError chiaro se nessuno dei due c'è.
def device(local_rank: int = 0) -> torch.device       # xpu:<rank> oppure mps
def synchronize(dev) -> None
def empty_cache(dev) -> None
def memory(dev) -> dict     # {"allocated": int, "reserved": int, "limit": int | None}
def has_graphs(dev) -> bool                            # True solo su xpu
def pin(t: torch.Tensor) -> torch.Tensor               # pin_memory su xpu, t su mps
```

Più `pynference/_triton.py`: `from ._triton import triton, tl` sostituisce
`import triton` / `import triton.language as tl`. Se Triton c'è, sono i moduli
veri (nessuna differenza sul PC, `TRITON_INTERPRET` compreso). Se non c'è,
sono oggetti sostituti: `@triton.jit` e `@triton.autotune(...)` restituiscono
la funzione, `triton.Config(...)` e gli attributi di `tl` (per esempio
`tl.constexpr`) esistono, e lanciare un kernel (`k[grid](...)`) solleva
`RuntimeError("Triton kernels need an XPU device")`.

`TP` usa `backend.device(local)`; `xccl` e `torch.xpu.set_device` solo su XPU.
Su MPS con `WORLD_SIZE > 1`: errore chiaro («one process per Mac»).

**C17 — Kernel Metal.** Nuovo pacchetto `pynference/mps/`:

- `shaders/*.metal`: i sorgenti, un file per famiglia (`norm.metal`,
  `quant.metal`, `attn.metal`, `deltanet.metal`, …);
- `metal.py`: `library(name)` compila `shaders/<name>.metal` con
  `torch.mps.compile_shader` una sola volta per processo e la tiene in cache;
  un errore di compilazione cita il file e la riga;
- moduli Python gemelli (`mps/kernels.py`, `mps/quant.py`, `mps/deltanet.py`)
  con **le stesse firme** delle funzioni pubbliche di `pynference/kernels.py`,
  `quant/kernels.py`, `deltanet.py` che sostituiscono.

Le funzioni pubbliche esistenti cambiano solo in testa:

```python
def rms_norm(x, w, eps, out=None):
    if x.device.type == "mps":
        from .mps import kernels as M
        return M.rms_norm(x, w, eps, out=out)
    ...                                   # corpo di oggi, invariato
```

**C18 — Pesi densi nativi su MPS.** In `pynference/mps/quant.py`:

```python
class MLinear:                 # y = x @ W^T, W [N, K] in byte GGUF nativi sul dispositivo
    qtype: str; N: int; K: int
    raw: torch.Tensor          # uint8 [N, row_bytes(qtype, K)], device mps
    def __call__(self, x)      # [M, K] float32 -> [M, N] float32
        # M == 1: GEMV Metal; 2 <= M <= 8: GEMV a M righe (S47); M > 8: dequant in
        # bf16 (Metal) + torch matmul su MPS, accumulo fp32
    def gemm(self, x)          # come __call__ per 2 <= M <= 8 (C11: la usa verify)
    def dequant(self, out=None) -> torch.Tensor     # [N, K] bf16
    def rows_dequant(self, idx) -> torch.Tensor     # [len(idx), K] float32 (embedding)
def make_dense(qtype, raw_numpy, n, k, device) -> "MLinear | QLinear"
    # mps: MLinear per Q4_K, Q5_K, Q6_K, Q8_0, Q4_0, Q4_1, F16, BF16, F32
    # xpu: QLinear.from_q8_0 come oggi (solo Q8_0; altri tipi: NotImplementedError di oggi)
```

I caricatori dei modelli (`_qlinear`, `_stack_rows`, l'embedding) chiamano
`make_dense` **solo** quando il dispositivo è MPS; su XPU il codice di oggi.
Le divisioni TP non servono su MPS (`world == 1`).

**C19 — Correttezza sul Mac.** Per ogni modello del Mac: C8 contro il golden
di llama.cpp sullo **stesso file** (S40), eseguito da
`scripts/regress_mac.sh gemma4-12b|gemma4-q4|qwen35-q4` (S43, S44), con le
soglie relative al rumore di llama.cpp descritte qui sotto. Il decode veloce
(S45) e lo speculativo (S47) si confrontano con il percorso torch dello stesso
modello sul Mac con C12, e passano anche C19.

*C8 sul Mac, relativo al rumore di llama.cpp* (decisione del proprietario,
2026-12-09, dopo il blocco di S43). Sui file quantizzati del Mac le soglie
fisse di C8 stanno sotto il rumore di llama.cpp stesso. Per Gemma-4-12B
UD-Q4_K_XL, llama.cpp **Metal** sul Mac (Homebrew, build 12977, commit
1579b0254) contro il golden llama.cpp **SYCL** del PC (stesso file, stessi
prompt e testo) dà: perplexity +3,87%, prompt identici 1/4, KL code 3,95e-02
e raw 2,93e-01, chat-en che diverge al passo 4 (gap 0,159). Sul Mac, quindi,
C8 si misura **contro lo scarto di llama.cpp fra due backend**:

- Riferimento in più per ogni modello del Mac, nella sua cartella dei golden:
  `metal_probs.json` (`compare_probs.py fetch` da `llama-server` Metal con
  `-ngl 999 -c 4096 --host 127.0.0.1` e una porta libera diversa da 8000),
  `metal_ppl.txt` (`llama-perplexity -f tests/golden/text/GPL-3 -c 512 -b 512
  --chunks 8 -ngl 999`) e `metal_version.txt` (`llama-server --version`).
  Li genera `regress_mac.sh` sul Mac **solo se mancano**; da lì in poi sono
  golden fissi, che si rigenerano solo a mano e di proposito. Nessun job sul PC.
- Tokenizer identico (come C8).
- Per ogni prompt: KL parziale media ≤ max(1e-2, 1,5 × KL di Metal).
- Divergenza greedy ammessa se il gap del riferimento è < 0,15 (quasi
  pareggio, come C8) **oppure** se anche Metal diverge allo stesso passo o
  prima.
- Prompt identici per 24 passi: almeno min(3, quelli di Metal) su 4.
- Perplexity: |Δ| rispetto al golden ≤ max(1%, 1,5 × |Δ| di Metal), e
  almeno **5% se la perplexity del golden è ≥ 100** (decisione del
  proprietario, 2026-12-09, dopo il blocco di S44). Sui modelli che danno
  centinaia sul testo GPL-3 (i Gemma) la perplexity è caotica: due backend di
  llama.cpp stessi si scostano di qualche percento (Metal +3,87% sul 12B), e
  un solo campione di Metal non basta a stimare il rumore (sul 31B Q4 Metal è
  venuto a +0,22%, noi a +2,59%). Il 5% è circa 1,5 × il 3,87% del 12B. Sotto
  100 (Qwen, ~1,03) resta l'1%: lì la perplexity è stabile.
- Le soglie di C8 restano il minimo: dove llama.cpp Metal le rispetta,
  valgono così come sono. Un nostro bug ci rende peggiori di llama.cpp, e
  quindi viene ancora preso.
- Implementazione: `bench/compare_probs.py diff --strict --noise METAL_PROBS`
  (opzione nuova; senza `--noise` resta il C8 di sempre) e il controllo della
  perplexity in `scripts/regress_mac.sh`. Per ogni numero lo script stampa il
  limite applicato. Sul PC C8 non cambia.

*C12 sul Mac, fra percorsi di decode* (decisione del proprietario,
2026-12-09, dopo il blocco di S45). Nei confronti fra due percorsi di decode
dello stesso modello sul Mac (`fused` contro `torch` in S45, ogni
ottimizzazione di S46) la clausola per passo di C12 diventa: |Δlogit| ≤
**5e-2** sulle top-10 e stesso token greedy, oppure quasi pareggio (< 5e-2),
come in C12. La clausola per il testo intero non cambia, e nemmeno C12 per lo
speculativo (S47). Ogni passo con |Δlogit| oltre 2e-2 va annotato nel
report (modello, prompt, passo, valore, gap). Motivo: la cache KV è fp16 e i
due percorsi la scrivono con kernel diversi; una differenza di 1 ulp in un
valore della cache arriva a ~3e-2 sui logit. In S45 4 passi su 384 sono
andati oltre 2e-2 (massimo 3,19e-2, greedy identico in 12 run su 12), con i
kernel entro 7,5e-6 dai riferimenti fp64; sul PC il canaro `raw` ha mostrato
fra un run e l'altro |dp| da 1,4e-2 a 4,0e-2 (S27, S28). 5e-2 è circa 1,5 ×
il massimo misurato. Sul PC C12 non cambia.

Numeri di S43 con questo criterio (bf16, 2026-12-09):

| Misura | Valore | Limite / condizione |
| --- | --- | --- |
| chat-it, KL | 9,4e-07 | 1e-2 |
| chat-en, KL | 2,9e-03 (22/22) | 1e-2 |
| code, KL | 2,4e-02 | 5,9e-02; diverge al passo 4, quasi pareggio |
| raw, KL | 0,290 | 0,44; diverge al passo 10 come Metal |
| prompt identici | 2/4 | minimo 1 |
| perplexity | +2,98% | 5,8% |

Tutti i limiti sono rispettati.

**C20 — Velocità sul Mac (obiettivi).** Misurati sul Mac Studio con
`bench/decode_profile.py` (contesto ~60 token, `--ctx 8192`) e un prompt di
~2000 token:

- decode ≥ **0,6 ×** il limite di banda, dove limite = banda misurata in S40 /
  byte dei pesi letti per token (per il 12B ~7 GB: con ~350 GB/s il limite è
  ~50 token/s e l'obiettivo ~30; per Gemma-31B Q4_0 ~17 GB: limite ~20,
  obiettivo ~12);
- prefill: annotato, nessuna soglia;
- se llama.cpp per Metal è installato (1.2 punto 6): il rapporto con la sua
  velocità sullo stesso file, annotato.

---

# Parte 4 — Le sezioni

### S40 — Fatti sul Mac: MPS, Metal, memoria, banda; golden dei modelli

**Obiettivo.** Sapere con i numeri che cosa offre PyTorch su questo Mac prima
di scrivere codice, e avere il riferimento dei tre modelli del Mac.

**Requisiti.** Job GPU: 1 (golden sul PC).

**Leggi.** 3.1, 3.2, 3.5; `bench/compare_probs.py` (`fetch`, `diff`),
`bench/llama_golden.py`, `bench/ppl.py` (solo le opzioni: `grep -n
add_argument`); `scripts/regress.sh` (come sono fatti i golden di `gemma4`);
`ls tests/golden/gemma4`.

**Puoi modificare.** `bench/mps_facts.py` (nuovo), `tests/golden/gemma4-12b/**`,
`tests/golden/gemma4-q4/**`, `tests/golden/qwen35-q4/**`, `tests/golden/text/**`
(nuovi).

**Passi.**

1. **Ambiente.** Con `scripts/mac.sh`: versione di torch,
   `torch.backends.mps.is_available()`, `torch.mps.recommended_max_memory()`,
   `help(torch.mps.compile_shader)` e, su un kernel compilato (l'esempio di
   3.2), `help()` dell'oggetto kernel e la sua firma: **come si passano numero
   di thread e dimensione del threadgroup** (nomi esatti degli argomenti),
   come si passano interi e float scalari, se accetta tensori non contigui.
   Tutto nei «Valori», con le righe di `help` citate.
2. **`bench/mps_facts.py`** (sul Mac, un comando, output breve):
   - banda: copia device→device di 1 GiB (`fp16`), media di 10, GB/s; e una
     lettura pura (somma di un tensore da 1 GiB in un kernel Metal), GB/s;
   - costo di lancio: un kernel Metal vuoto, (a) con `synchronize` dopo ogni
     lancio, (b) 1000 lanci e un solo `synchronize`: µs per lancio;
   - `bfloat`: un kernel che legge `bfloat` e scrive `float`; `torch.matmul` in
     bf16 su MPS; esito di entrambi;
   - operazioni torch su MPS che i modelli usano: `index_copy_`, `scatter_`,
     `topk`, `argmax`, `multinomial` con `torch.Generator(device="mps")`,
     `masked_fill_`, `torch.matmul` fp32 [1, 3840]×[3840, 3840]: per
     ciascuna «ok» o il messaggio d'errore;
   - caricamento: tempo per portare su MPS tutti i tensori del file Gemma 12B
     (lettura con `pynference.gguf`, `torch.from_numpy(...).to("mps")`), e
     `driver_allocated_memory` alla fine. Poi libera tutto.
3. **File.** sha256 dei file di «In breve» sul Mac (`shasum -a 256`, in
   `bg.sh` se lungo) e delle copie sul PC (`scripts/cpu.sh 'sha256sum
   /nvme/gguf/...'`): devono coincidere; scrivili nei «Valori». Tipi e numero di tensori per file
   (`python -m pynference.gguf FILE` sul Mac): devono tornare con «In breve».
4. **Job S40-1 (PC): golden.** Per ciascuno dei tre modelli (12B, 31B Q4_0,
   Qwen Q4_0), sul file del PC, lo stesso insieme di file di `tests/golden/gemma4` (`ref_probs.json`
   con `compare_probs.py fetch`,
   `ref_ppl.txt` con `llama_ref.sh ppl`, `tokens.json`/`template.json` dove il
   formato lo prevede); i prompt sono quelli di `compare_probs.py` (`PROMPTS`),
   e per Qwen il tokenizer si sceglie come fa `regress.sh` (`load_tokenizer`). Copia `/usr/share/common-licenses/GPL-3` in
   `$PYI_JOB_OUT` (serve sul Mac per la perplexity). Niente pynference nel job:
   solo llama.cpp. Committa i golden in `tests/golden/gemma4-12b/`,
   `tests/golden/gemma4-q4/`, `tests/golden/qwen35-q4/` e il testo in
   `tests/golden/text/GPL-3`.

**Trappole.** `recommended_max_memory` non è la memoria del Mac. Un kernel
Metal che legge 1 GiB in un thread solo misura la latenza, non la banda: un
thread per elemento (o per 4 elementi) e una riduzione. Il caricamento di 17 GB
può raddoppiare la memoria per un attimo (pagine del file + copia): misuralo,
non supporlo.

**Fatto quando.** Valori nel report (firma dei kernel compilati, banda, lancio,
bf16, operazioni, caricamento, memoria consigliata); sha256 coincidenti;
golden dei tre modelli committati.

### S41 — Backend: pynference sul Mac senza toccare il PC

**Una sessione per passo.**

**Obiettivo.** `import pynference.models.gemma4` e la lettura dei GGUF
funzionano sul Mac; i modelli si costruiscono su MPS fino al primo kernel che
manca; sul PC nessun numero cambia.

**Requisiti.** Job GPU: 1.

**Leggi.** 3.3, 3.4, 3.6 (C16); `pynference/parallel.py` per intero;
`grep -n "torch.xpu\|pin_memory\|import triton" -r pynference bench`.

**Puoi modificare.** `pynference/backend.py`, `pynference/_triton.py` (nuovi),
`pynference/parallel.py`, e in tutti i file di `pynference/` e `bench/`
**solo** le righe che chiamano `torch.xpu.*`, `.pin_memory()` o importano
Triton (sostituzione meccanica con C16); `pynference/cli.py`,
`pynference/server.py`, `pynference/generate.py` (dispositivo e `--decode`
su MPS, M5); `tests/cpu/**`, `tests/mps/**` (nuova).

**Passi.**

1. `backend.py` e `_triton.py` (C16), con test in `tests/cpu/` che
   simulano «xpu c'è», «solo mps», «niente» (monkeypatch) e i sostituti di
   Triton (decoratori, `tl.constexpr`, errore al lancio). Questi test girano
   sul PC con Triton vero e sul Mac senza.
2. `TP` dal backend (C16): `world == 1` su MPS; errore chiaro per
   `WORLD_SIZE > 1` su MPS. Test.
3. Sostituzione meccanica in tutto `pynference/` e `bench/`: `torch.xpu.X` →
   `backend.X` dove C16 lo copre; grafi e `torch.xpu.Stream` restano dove sono,
   ma dietro `backend.has_graphs(dev)` (`use_graph` falso su MPS, con avviso;
   M5). `.pin_memory()` → `backend.pin(...)`. `import triton` →
   `from ._triton import triton, tl` (percorso relativo giusto per file).
   **Nessun'altra riga cambia.** Mostra nel report `git diff --stat` e le
   righe di `grep` prima/dopo.
4. Sul Mac: `scripts/mac.sh 'python -m pytest -q tests/cpu'`. I test che
   richiedono Triton (`TRITON_INTERPRET`) o `xccl` si saltano con
   `pytest.importorskip("triton")` o una condizione equivalente, **nient'altro**;
   elenca nel report i test saltati e perché. Sul PC la suite deve dare lo
   stesso numero di test di prima (1057 passati / 53 saltati, o i numeri del
   report di S39 se diversi) più i nuovi.
5. `tests/mps/test_backend.py`: su MPS, `TP()` ha `device.type == "mps"`;
   costruire un `Gemma4` sul file del 12B arriva al **primo errore atteso**
   (`NotImplementedError` di `_check_q8` o un kernel senza versione MPS): il
   test verifica che l'errore sia quello e lo annota (C18 lo toglie in S42).
6. Job S41-1: `tests/gpu` + `scripts/regress.sh gemma4` + `scripts/regress.sh
   qwen35-27b`. Devono passare.

**Trappole.** `torch.xpu` esiste come modulo anche sul Mac (vuoto): la
disponibilità si chiede con `torch.xpu.is_available()`, che può mancare in
versioni vecchie: `getattr` prudente. Gli import relativi di `_triton` in
`quant/` sono `from .._triton import ...`. `TRITON_INTERPRET` deve essere
impostata prima del primo import di Triton: `_triton.py` non deve importarlo
prima del necessario (import nel corpo del modulo va bene, purché i test che
impostano la variabile lo facciano prima di importare pynference, come oggi).

**Fatto quando.** Suite CPU verde sul PC (stessi numeri) e sul Mac (salti
elencati); `tests/mps` verde; job S41-1 verde.

### S42 — Metal: libreria, dequantizzazione e GEMV dei tipi densi

**Una sessione per passo.**

**Obiettivo.** Le matrici quantizzate dei modelli del Mac funzionano su MPS:
dequant e GEMV in Metal per Q4_K, Q5_K, Q6_K, Q8_0 (12B e il suo drafter) e
Q4_0, Q4_1 (31B e Qwen); i modelli densi caricano su MPS.

**Requisiti.** Job GPU: 1.

**Leggi.** 3.2, 3.4, 3.5 (tabella dei blocchi), 3.6 (C17, C18); i «Valori» di
S40 (firma dei kernel, banda); `pynference/quant/weight.py` (classe
`NativeQWeight`), `pynference/quant/ref.py`; in `models/gemma4.py` e
`models/qwen35.py` le funzioni di caricamento dei pesi
(`grep -n "_qlinear\|_stack_rows\|_check_q8\|embed" ...`).

**Puoi modificare.** `pynference/mps/**` (nuovo), `pynference/models/gemma4.py`,
`pynference/models/qwen35.py`, `pynference/models/gemma4_mtp.py`,
`pynference/models/qwen35_mtp.py` (solo i caricatori, ramo MPS),
`tests/mps/**`.

**Passi.**

1. `mps/metal.py` (C17) con un kernel di prova; test: compilazione una volta
   sola (cache), errore leggibile su un sorgente sbagliato.
2. `shaders/quant.metal` + `mps/quant.py`: **dequant** dei sei tipi in
   bf16, nell'ordine Q4_K, Q6_K, Q5_K, Q8_0, Q4_0, Q4_1. Test contro
   `ref_dequant` (gguf-py) su righe reali lette dai file (12B per i K, 31B o
   Qwen per Q4_0/Q4_1; se i file dell'ordine 2 non ci sono ancora, blocchi
   sintetici e la riga nel report)
   (alcune righe per tipo) e su blocchi sintetici: errore massimo ≤ 1
   ulp di bf16 sul valore dequantizzato.
3. **GEMV M = 1** per gli stessi tipi: `y[n] = Σ_k W[n,k]·x[k]`, accumulo fp32,
   una riga (o poche) per threadgroup, riduzione con `simd_sum`. Test contro
   `ref_dequant(W) @ x` in fp32 su CPU: errore relativo ≤ 1e-3; forme reali
   dei modelli (tutte le coppie N×K che compaiono, elencate nel report).
   Misura la banda di ciascuna (byte dei pesi / tempo) e confrontala con
   quella di S40.
4. `MLinear` e `make_dense` (C18), ramo MPS nei caricatori dei modelli; anche
   l'embedding (`rows_dequant`). Test: un `Gemma4` e un `Qwen35` su MPS si
   costruiscono dai file del Mac; memoria dopo il caricamento ≤
   `recommended_max_memory` (annota i due valori). Il primo errore atteso ora è
   più avanti (un kernel di `kernels.py`/`deltanet.py` senza versione MPS):
   annotalo.
5. Job S42-1 (i caricatori sono condivisi): `tests/gpu` + C10 + `regress.sh
   qwen35-27b`.

**Trappole.** In Q4_0 i nibble bassi sono gli elementi 0–15 del blocco e gli
alti 16–31 (non alternati). Le scale di Q5_K/Q6_K sono impacchettate a 6 bit
(Q5_K) o int8 (Q6_K): copia la logica da gguf-py, non a memoria. I byte di una
riga GGUF non sono allineati a 4: leggi `uchar` o allinea per blocco.
Embedding di Gemma: scalato come nel percorso di oggi (`embed_tokens`), non
cambiare la formula.

**Fatto quando.** Test verdi con errori annotati; il 12B (e, se i file ci
sono, il 31B e Qwen) si carica su MPS sotto la memoria consigliata; job S42-1
verde.

### S43 — Gemma-4-12B sul Mac: percorso torch, C8, chat ⛔

**Una sessione per passo.**

**Obiettivo.** Gemma-4-12B genera testo corretto sul Mac con il percorso torch
(`--decode torch`) e passa C8 contro il suo golden, con le soglie del Mac di
C19 (relative al rumore di llama.cpp Metal).

**Requisiti.** Job GPU: 0.

**Leggi.** 3.4, 3.6 (C8, C19); `models/gemma4.py` `forward`, `_layer`,
`_attention`, `logits`; `scripts/regress.sh` per intero; `bench/compare_probs.py`
(`ours`, `diff`), `bench/ppl.py`.

**Puoi modificare.** `pynference/models/gemma4.py` (ramo MPS),
`pynference/mps/**`, `pynference/cli.py`, `pynference/generate.py`,
`bench/compare_probs.py`, `bench/ppl.py` (solo dispositivo e opzioni nuove),
`scripts/regress_mac.sh` (nuovo), `tests/mps/**`,
`tests/cpu/test_compare_probs_noise.py` (nuovo), `tests/golden/*/metal_*`
(generati da `regress_mac.sh`, C19).

**Passi.**

1. `forward` di Gemma su MPS con il percorso torch: ogni operazione che fallisce
   su MPS (messaggio esatto nel report) si sostituisce con una equivalente
   supportata, **solo nel ramo MPS**. `rms_norm`/`rope_neox` del modulo sono
   torch: devono già andare. Test: 8 token di un prompt, logit finiti.
2. Confronto per layer con la CPU: un `Gemma4` con 2 layer, stessi pesi, su CPU
   (pesi dequantizzati) e su MPS; differenza per layer nel report.
3. `scripts/regress_mac.sh gemma4-12b` (e già pronti, per S44, i nomi
   `gemma4-q4` e `qwen35-q4`): come `regress.sh` ma sul Mac, un processo,
   `--decode torch`, file e golden di 3.1, perplexity sul testo di
   `tests/golden/text/`.
   Stampa PASS/FAIL per C8 e salva `ours_baseline.json`/`ours_ppl.txt` del Mac
   nella cartella dei golden. Eseguilo (in `bg.sh`).
   **Dopo la decisione del 2026-12-09 (C19):** `regress_mac.sh` genera, se
   mancano, `metal_probs.json`/`metal_ppl.txt`/`metal_version.txt` con
   llama.cpp Metal (Homebrew, `/opt/homebrew/bin`), e applica le soglie del
   Mac di C19. Le soglie le applica `compare_probs.py diff --strict --noise`
   (opzione nuova, test in `tests/cpu/` con file JSON piccoli e fatti a mano);
   la perplexity la controlla lo script. Il `llama-server` di Metal lo avvia e
   lo ferma lo script stesso, su una porta sua. I numeri di Metal e dei limiti
   vanno nel report. Se la memoria non basta perché un altro modello occupa il
   Mac, fermati e dillo: non chiudere processi che non hai avviato tu.
4. CLI sul Mac: `scripts/mac.sh 'python -m pynference.cli chat -m FILE'`
   senza `torchrun`; `--decode graph` su MPS diventa `torch` (finché S45 non
   aggiunge `fused`) con un avviso di una riga. Prova non interattiva: due
   turni da stdin, risposta sensata, tempo per token annotato.

**Trappole.** llama.cpp quantizza le attivazioni (Q8_1, Q8_K) nelle sue GEMV
quantizzate: piccole differenze dei logit sono attese. Il 12B ha 48 layer,
larghezza 3840, 16 teste e KV 8 (1 nei layer globali, uno ogni sei): tutto
viene dal GGUF, nessuna costante del 31B nel codice. Le soglie sono quelle di
C19 (max delle soglie di C8 e di 1,5 × lo scarto di Metal; per la perplexity
anche il 5% quando il golden è ≥ 100): non allargarle
oltre, e non rigenerare `metal_*` per far passare un run. Se manca di poco,
fermati con i numeri (2.6). Il
percorso torch fa una GEMV per matrice e molti piccoli lanci: è lento, è
previsto; la velocità è S45–S46.

**Fatto quando.** C8 PASS sul Mac per Gemma-4-12B con le soglie di C19;
riferimento Metal (`metal_*`) committato nei golden; chat da CLI funzionante.
Poi il runner si ferma.

### S44 — Gemma-4-31B e Qwen3.8-27B Q4_0 sul Mac: DeltaNet su MPS, C8

**Una sessione per passo.**

**Obiettivo.** Gemma-4-31B Q4_0 e Qwen generano testo corretto sul Mac con il
percorso torch e passano C8 (soglie del Mac di C19). Il 31B usa lo stesso codice del 12B: per lui basta
`regress_mac.sh gemma4-q4`.

**Requisiti.** Job GPU: 1.

**Leggi.** 3.4, 3.6 (C8, C17, C19); `pynference/deltanet.py` (funzioni
pubbliche e riferimenti `conv_ops_ref`, `delta_ops_ref`, `norm_gated_ops_ref`:
`grep -n "^def " pynference/deltanet.py`);
`models/qwen35.py` `_layer_attn`, `_layer_recurrent`, `forward`;
`tests/cpu/test_deltanet.py` (come sono usati i riferimenti).

**Puoi modificare.** `pynference/deltanet.py` (dispatch in testa, C17),
`pynference/models/qwen35.py` (ramo MPS), `pynference/mps/**`,
`scripts/regress_mac.sh`, `tests/mps/**`, `tests/cpu/**`,
`tests/golden/*/metal_*` (generati da `regress_mac.sh`, C19),
`pynference/tokenizer.py` (solo `add_bos` della classe `Tokenizer`, passo 0).

**Passi.**

0. Gemma-4-31B Q4_0: `scripts/regress_mac.sh gemma4-q4` (C8), memoria dopo il
   caricamento rispetto ai 23,4 GiB; se non entra a `--ctx 8192`, il contesto
   più grande che entra, nel report.
   **BOS di Gemma 4 (decisione dell'owner, 2026-12-09).** llama.cpp forza
   `add_bos = true` per ogni vocabolario `gemma4`, qualunque sia
   `tokenizer.ggml.add_bos_token` nel GGUF (`llama-vocab.cpp`, "workaround for
   Gemma 4", PR #21500); i golden (`tokens.json`, `ref_ppl.txt`,
   `metal_ppl.txt`) lo seguono. Il GGUF di gemma4-q4
   (`gemma-4-31B-it-qat-UD-Q4_K_XL`) è l'unico Gemma con il flag a False:
   - in `pynference/tokenizer.py`, classe `Tokenizer` (accetta solo
     `gemma4`), `self.add_bos = True` sempre, con un commento che rimanda a
     llama.cpp; nessun altro cambiamento (la classe BPE resta com'è);
   - test CPU in `tests/cpu/`: `tok.encode` uguale a
     `tests/golden/gemma4-q4/tokens.json` (BOS compreso), skip se il GGUF non
     c'è; `tests/cpu` tutto verde;
   - `bench/ppl.py` non si tocca: legge già `tok.add_bos`;
   - poi `regress_mac.sh gemma4-q4` deve uscire 0.
   **Soglia della perplexity (decisione dell'owner, 2026-12-09, dopo il
   secondo blocco).** Con il BOS gemma4-q4 dà 587,45 contro 572,63 (+2,59%),
   oltre l'1%. C19 ora dice: almeno 5% se la perplexity del golden è ≥ 100.
   In `scripts/regress_mac.sh`, controllo della perplexity:
   `limit = max(1e-2, 1.5 * noise, 5e-2 if ref_ppl >= 100 else 0.0)`, con un
   commento che rimanda a C19; la riga stampata dice anche quale termine ha
   deciso il limite. Nient'altro cambia (C8, `compare_probs.py`, golden).
   Poi `regress_mac.sh gemma4-q4` deve uscire 0; `regress_mac.sh gemma4-12b`
   deve restare PASS (il suo limite era già 5,8%).
1. DeltaNet su MPS, **prima corretto**: `deltanet.prefill`/`decode`/`gates`/
   `norm_gated` su un tensore MPS chiamano le versioni MPS; la prima versione
   può essere il riferimento torch (`*_ops_ref`) eseguito su MPS. Test su MPS
   contro i riferimenti su CPU, forme reali di Qwen.
2. Poi **Metal** per `conv_prefill` e `delta_prefill` (sequenziale in t, uno
   stato per testa in un threadgroup, come il Triton di oggi): stessi test.
   Tempo di un prefill di 512 token prima e dopo, nel report.
3. `forward` di Qwen su MPS; confronto per layer con la CPU (2 layer, uno
   ricorrente e uno di attenzione).
4. `scripts/regress_mac.sh qwen35-q4`: C8 contro `tests/golden/qwen35-q4/`.
5. Job S44-1 (`deltanet.py` e `tokenizer.py` sono condivisi): `tests/gpu` + C10 +
   `regress.sh qwen35-27b`.

**Trappole.** Lo stato DeltaNet è `[Hv, 128, 128]` fp32 per layer e si
aggiorna sul posto: nessuna copia implicita (MPS può creare copie per tensori
non contigui: `contiguous()` esplicito e scrittura nel tensore della cache).
Qwen è un modello che ragiona: i prompt di C8 sono quelli del golden.
Passo 0: non rigenerare i golden né il riferimento Metal per far passare la
perplexity, e non aggiungere il BOS altrove (`ppl.py`, `regress_mac.sh`,
testo con `<bos>`). Il 5% della perplexity vale solo con golden ≥ 100: non
estenderlo ad altri modelli né alle soglie di C8. Se gemma4-q4 resta oltre
il 5%, fermati con i numeri per chunk nel report.

**Fatto quando.** C8 PASS sul Mac (soglie di C19, riferimento Metal di ciascun modello generato
e committato da `regress_mac.sh`) per Gemma-4-31B Q4_0 e Qwen Q4_0; job S44-1
verde.

### S45 — Decode veloce sul Mac: kernel Metal fusi

**Una sessione per passo.**

**Obiettivo.** Il decode di Gemma e Qwen su MPS usa kernel Metal fusi come su
XPU (`fast_decode`), con risultati uguali al percorso torch (C12).

**Requisiti.** Job GPU: 1.

**Leggi.** 3.2, 3.4, 3.6 (C12, C17); `pynference/kernels.py` (le funzioni
pubbliche elencate in 3.3); `_decode_body` di `gemma4.py` e `qwen35.py`; i
«Valori» di S40 (costo di lancio).

**Puoi modificare.** `pynference/kernels.py`, `pynference/deltanet.py`
(dispatch in testa), `pynference/mps/**`, `pynference/models/gemma4.py`,
`pynference/models/qwen35.py` (ramo MPS), `bench/decode_profile.py`
(dispositivo), `tests/mps/**`, `scripts/regress_mac.sh` (solo il secondo
argomento del passo 3).

**Passi.**

1. Metal per la famiglia delle norme: `rms_norm`, `add_norm`, `res_norm`,
   `norm_rope` (con `slot`), `gelu_mul`, `silu_mul_gu`, `sigmoid_gate`. Test
   contro torch su CPU, forme reali.
2. `attn_decode` (split del contesto + combinazione, softmax in fp32) e, per
   Qwen, `deltanet.decode`, `conv_decode`, `gates`, `norm_gated_decode`,
   `norm_sigmoid_decode`. Test.
3. `_decode_body` su MPS con `fast_decode` vero (`--decode fused`): C12 contro
   `--decode torch` su 32 passi dei prompt golden, per i tre modelli (prima il 12B);
   poi `regress_mac.sh` con `fused` (C8).
   **Decisioni dell'owner del 2026-12-09, dopo il blocco:**
   - C12 qui è quello del Mac fra percorsi di decode (3.6, C19): |Δlogit|
     ≤ 5e-2 per passo con lo stesso greedy; i passi oltre 2e-2 nel report.
   - `scripts/regress_mac.sh MODELLO [torch|fused]`: secondo argomento
     facoltativo, `torch` se manca (S43/S44 e il baseline invariati), passato
     a `compare_probs.py ours --decode`. Con `fused` lo script **non** copia
     `ours_baseline.json`/`ours_ppl.txt` nei golden (restano quelli torch) e
     stampa la modalità in testa. Commento in testa aggiornato. Nient'altro
     cambia (soglie, golden, `metal_*`).
   - Poi `regress_mac.sh gemma4-12b fused`, `gemma4-q4 fused` e
     `qwen35-q4 fused` devono uscire 0; la replica in `scratch/` non serve
     più. `regress_mac.sh gemma4-12b` (torch) deve restare PASS.
4. Misura con `bench/decode_profile.py` sul Mac (un processo): ms/token
   `torch` e `fused`, per i tre modelli.
5. Job S45-1: `tests/gpu` + C10.

**Trappole.** Sul Mac il costo di ogni lancio pesa (S40): meno kernel per token
conta più che su XPU, ma prima la correttezza. `norm_rope` scrive nella cache
alla posizione `slot` (anello di Gemma): stessi indici del Triton.
Il 5e-2 vale solo per il confronto fra percorsi di decode sul Mac: non
estenderlo a C8, a C19 o allo speculativo. Un passo oltre 5e-2, o un greedy
diverso senza quasi pareggio, è un difetto da cercare.

**Fatto quando.** C12 (del Mac, C19) e C8 verdi con `fused`; tempi annotati;
job verde.

### S46 — Velocità sul Mac ⛔

**Una sessione per passo.**

**Obiettivo.** Raggiungere C20 in decode, misurare il prefill e la memoria a
contesto lungo.

**Requisiti.** Job GPU: 0–1 (1 se tocchi codice condiviso).

**Leggi.** 3.1 (memoria), 3.6 (C20); i «Valori» di S40, S42 (banda delle
GEMV), S45 (tempi).

**Puoi modificare.** `pynference/mps/**`, `pynference/models/gemma4.py`,
`pynference/models/qwen35.py` (ramo MPS), `bench/decode_profile.py`,
`bench/mps_profile.py` (nuovo), `tests/mps/**`.

**Passi.**

1. Profilo del decode (`bench/mps_profile.py`): tempo per famiglia di kernel
   per token (con `synchronize` intorno a ciascuna, in una corsa di misura a
   parte), byte letti, banda effettiva per GEMV. Tabella nel report.
2. Ottimizzazioni nell'ordine dei guadagni del profilo: GEMV (righe per
   threadgroup, letture vettoriali, più uscite per thread), fusioni che tolgono
   lanci, buffer statici per evitare allocazioni per token. Dopo ognuna: C12
   (del Mac fra percorsi di decode, C19: 5e-2 per passo) contro il percorso
   torch e la misura.
3. Prefill: tempo su ~2000 token; se è dominato dalla dequant + matmul,
   prova la dequant in fp16 invece di bf16 (solo se C8 resta verde).
4. Contesto lungo: decode a contesto ~8192, memoria massima; se supera
   `recommended_max_memory`, riduci il default di `--ctx` sul Mac e scrivilo.
5. Tabella finale, per i tre modelli: decode @~60 e @~8192, prefill 2000, memoria, rapporto con
   C20 (e con llama.cpp per Metal se installato, 1.2 punto 6).

**Trappole.** Non misurare con il percorso strumentato: la corsa di misura è
quella senza `synchronize` interni. Un'ottimizzazione che cambia i numeri oltre
C12 non è un'ottimizzazione.

**Fatto quando.** C20 raggiunto, oppure la distanza spiegata con il profilo;
tabella nel report. Poi il runner si ferma.

### S47 — Speculativo sul Mac

**Una sessione per passo.**

**Obiettivo.** `--spec ngram` e `--spec mtp` funzionano sul Mac per Gemma
(12B e 31B) e Qwen, con il testo identico a quello senza speculativo (C12, testo intero).

**Requisiti.** Job GPU: 0–1 (1 se tocchi codice condiviso).

**Leggi.** 3.4, 3.6 (C11–C14 nel piano 2, sezione 3.6); i report S31, S33, S35,
S36 («Note per le sezioni successive»); `verify`/`rollback` di `gemma4.py` e
`qwen35.py`; `kernels.attn_verify`, `deltanet.verify`.

**Puoi modificare.** `pynference/mps/**`, `pynference/kernels.py`,
`pynference/deltanet.py` (dispatch), `pynference/models/gemma4.py`,
`pynference/models/qwen35.py`, `pynference/models/gemma4_mtp.py`,
`pynference/models/qwen35_mtp.py` (ramo MPS), `bench/spec_bench.py`
(dispositivo), `tests/mps/**`.

**Passi.**

1. GEMV a M righe (2 ≤ M ≤ 8) per i tipi densi (`MLinear.gemm`, C18): legge i
   pesi una volta per tutte le righe. Test e c(T) = tempo(T)/tempo(1).
2. `attn_verify` e `deltanet.verify`/`conv_rebuild` in Metal; `verify` e
   `rollback` di Gemma e Qwen su MPS. Test C11 (dopo `verify` +
   `rollback(n)` il modello è indistinguibile da uno con n token).
3. Drafter: n-gram (nessun kernel nuovo); MTP del 12B dal file
   `mtp-gemma-4-12b-it-Q8_0.gguf` (Q8_0, 4 blocchi, larghezza 1024: per
   primo), MTP del 31B da `mtp-gemma-4-31B-it-Q4_0.gguf`, MTP di Qwen da
   `blk.64` del file Q4_0.
4. `spec_bench` sul Mac (un processo) per i tre modelli, con e senza
   speculativo: testo identico (C12) e velocità. Se Qwen sul Mac funziona,
   annotalo: sul PC lo speculativo di Qwen è un difetto noto (report S36), e
   un processo solo senza collettive è un dato utile per quel difetto.

**Trappole.** `--spec auto` sul Mac sceglie come sul PC tranne che per Qwen,
dove resta `off` finché il difetto di S36 vale sul PC: su MPS lo si attiva
solo se il passo 4 è verde, e lo si scrive.

**Fatto quando.** Testo identico su tutti i prompt di `spec_bench` (C12), tempi
nel report, nessun prompt più lento di 0,97× (sennò `--spec auto` resta `off`
per quel modello sul Mac).

### S48 — Server, documentazione, validazione finale ⛔

**Obiettivo.** Tutto insieme sul Mac, misurato e scritto; il PC verificato
un'ultima volta.

**Requisiti.** Job GPU: 1.

**Leggi.** 3.1, 3.6 (C19, C20); i report S40–S47 («Valori»); `README.md`
(sezione «Running locally»), `docs/models.md`.

**Puoi modificare.** `README.md`, `docs/models.md`, `pynference/cli.py`,
`pynference/server.py`, `bench/**`, `tests/**`, `scripts/regress_mac.sh`.

**Passi.**

1. Server sul Mac: `scripts/mac.sh 'python -m pynference.server -m FILE --port
   8090'` in `bg.sh`; prova con `curl` (con e senza streaming, `stop`,
   `max_tokens`, due richieste di fila), poi spegnilo con il suo endpoint o
   chiudendo il processo che hai avviato tu.
2. `regress_mac.sh gemma4-12b`, `gemma4-q4` e `qwen35-q4` (C19), `tests/mps`,
   `tests/cpu` sul Mac.
3. Job S48-1: `tests/gpu` + C10 + `regress.sh qwen35-27b` sul PC.
4. Documentazione: in `README.md` la sezione «Not on the Mac» diventa
   «On a Mac (Apple Silicon)»: requisiti (macOS, memoria, `setup_env_mac.sh`),
   comandi senza `torchrun`, `--decode` su MPS, limiti (M7, niente grafi),
   variabili (`PYI_DEVICE`, `PYTORCH_ENABLE_MPS_FALLBACK`). In `docs/models.md`
   la tabella dei modelli sul Mac con velocità e memoria di S46/S47.
5. Report con la tabella finale e l'elenco delle prove per il ⛔, compresa
   la riga «MacBook Air M5: da provare dall'utente» con i comandi esatti
   (con il 12B: entra nella memoria dell'Air; il 31B e Qwen solo se l'Air ha
   almeno 32 GB).

**Trappole.** Il MacBook Air non è raggiungibile dall'agente: non scrivere
numeri del MacBook Air che non hai misurato.

**Fatto quando.** Tutto verde e documentato. Poi il runner si ferma.

---

## Appendice A — Comandi utili

```bash
scripts/mac.sh 'python -m pytest -q tests/mps 2>&1 | tail -n 20'
scripts/mac.sh 'python -m pytest -q tests/cpu 2>&1 | tail -n 20'
scripts/mac.sh 'python -m pynference.gguf /Volumes/Home/gguf/gemma-4-12b-it-UD-Q4_K_XL.gguf | head'
scripts/mac.sh 'python -m pynference.cli chat -m /Volumes/Home/gguf/gemma-4-12b-it-UD-Q4_K_XL.gguf --decode torch'
scripts/mac.sh 'python -m pynference.cli chat -m /Volumes/Home/Alvise/gguf/gemma-4-31B-it-qat-UD-Q4_K_XL.gguf --decode torch'
scripts/cpu.sh 'python -m pytest -q tests/cpu 2>&1 | tail -n 20'
docs/plans/pynference/tools/bg.sh start S43-regress scripts/mac.sh 'scripts/regress_mac.sh gemma4-12b'
docs/plans/pynference/tools/fetch_ref.sh ggml/src/ggml-common.h
```

## Appendice B — Modello di job GPU (PC)

```bash
#!/usr/bin/env bash
# job: S41-1
# timeout: 60
# scopo: il PC resta identico dopo il backend: tests/gpu, canaro di Gemma, Qwen
set -uo pipefail
echo "== start $(date +%T)"
GEMMA_VERIFY_LEVEL=short python -m pytest -q tests/gpu 2>&1 | tail -n 30
echo "== tests/gpu exit ${PIPESTATUS[0]}"
scripts/regress.sh gemma4 2>&1 | grep -v -E "CCL_WARN|^W1" | tail -n 12
echo "== regress gemma4 exit ${PIPESTATUS[0]}"
scripts/regress.sh qwen35-27b 2>&1 | grep -v -E "CCL_WARN|^W1" | tail -n 12
echo "== regress qwen35-27b exit ${PIPESTATUS[0]}"
echo "== end $(date +%T)"
```

Nei job con llama.cpp: `docs/plans/pynference/tools/llama_ref.sh` (sempre
`server-stop` alla fine, anche dopo un errore).
