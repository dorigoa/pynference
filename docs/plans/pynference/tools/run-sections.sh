#!/bin/bash
# Esegue di fila le sezioni dei piani docs/plans/pynference-plan.md (S1–S28),
# docs/plans/pynference-spec-plan.md (S29–S39, speculative decoding) e
# docs/plans/pynference-mac-plan.md (S40–S48, Apple Silicon) con Claude
# CLI e il modello locale servito da Strata (profilo
# ~/.claude/ubuntuhost-local-qwen4.json: Qwen4, compattazione a 524.288 token).
# Ogni sezione, e ogni ripresa, gira in un processo `claude -p` nuovo: il
# contesto riparte sempre da zero.
#
# Uso, dalla radice del repository (~/pynference), sul branch engine:
#   docs/plans/pynference/tools/run-sections.sh S6        # da S6 fino al prossimo ⛔
#   docs/plans/pynference/tools/run-sections.sh S9 S12    # da S9 a S12
#   docs/plans/pynference/tools/run-sections.sh --status  # stato di tutte le sezioni
#   docs/plans/pynference/tools/run-sections.sh --check   # PC, Strata, tunnel e una
#                                                         # risposta di prova di Claude CLI
#   docs/plans/pynference/tools/run-sections.sh --llm mac S41   # modello servito dal Mac
#   docs/plans/pynference/tools/run-sections.sh --llm strata S42  # Strata sul PC
#
# Server del modello (--llm, come primo argomento, o PYI_LLM_HOST):
#   pc  (default) llama-server o Strata sul PC, via tunnel; le finestre GPU lo
#       fermano e lo riavviano.
#   mac llama-server su questo Mac (PYI_MAC_URL, http://192.168.1.101:8000),
#       senza tunnel. Il runner non lo avvia né lo ferma: deve essere già su.
#       La compattazione di Claude CLI scende all'85% del contesto del server
#       (n_ctx da /props; PYI_MAC_COMPACT per fissarla). Le finestre GPU fermano
#       il modello del PC, se gira, e non lo riavviano.
#   Attenzione: il modello sul Mac occupa memoria unificata; i test MPS delle
#   sezioni da S42 in poi ne hanno bisogno.
#   strata  Strata sul PC (PYI_LLM=strata per gpu-window.sh), via tunnel.
#       Se Strata gira già (o sta caricando), il runner la usa così com'è:
#       tools/strata_info.py ne legge sul PC indirizzo, contesto e la riga
#       `strata launch` che la riavvia uguale dopo le finestre GPU (dalle scelte
#       salvate del lancio). Se non gira, avvia l'ultimo `strata launch` fatto
#       sul PC (le sue scelte salvate); se non ce n'è nessuno, PYI_STRATA_LAUNCH, default
#       "strata launch --model UD-Q4_K_XL --family qwen4-35b-a3b --data-dir
#       /nvme/Strata-data --context 256k --vision off --tune skip --access local
#       --port 8080 --no-tui", su PYI_STRATA_URL (http://127.0.0.1:8080, visto
#       dal PC). PYI_STRATA_LAUNCH e PYI_STRATA_URL, se impostate, prevalgono.
#       Un indirizzo 127.0.0.1 (--access local) risponde solo sul PC: il tunnel
#       lo porta sul Mac. Il profilo è una copia di PYI_SETTINGS con
#       quell'indirizzo e la compattazione all'85% del contesto
#       (PYI_STRATA_COMPACT per fissarla; 222822 se il contesto non si legge).
#
# Tunnel: Claude CLI raggiunge Strata attraverso un tunnel ssh su 127.0.0.1
# (PYI_TUNNEL_PORT, 18000), con una copia del profilo che punta lì
# (scratch/logs/runner/settings-tunnel.json, cancellata alla fine). Serve perché
# su macOS il permesso "Rete locale" a volte smette di valere per i programmi
# che non sono di sistema: Claude CLI riceve "No route to host"
# (FailedToOpenSocket) verso il PC, mentre ssh e curl funzionano ancora.
# PYI_TUNNEL=0 lo disattiva (Claude CLI usa il profilo così com'è).
#
# Finestre GPU: quando il report di una sezione dice "Stato: In attesa GPU (job
# NOME)", lo script esegue tools/gpu-window.sh run NOME (ferma Strata, esegue il
# job sul PC, riporta log e risultati, riavvia Strata) e poi riprende la sezione.
# Al massimo MAX_GPU_WINDOWS finestre per sezione.
#
# Loop del modello: se le ultime LOOP_REPEAT chiamate agli strumenti sono
# identiche (o lo stesso giro di 2-3), lo script chiude quella sessione e
# riparte con una nuova (conta come tentativo senza progressi, se non ce ne
# sono stati).
#
# Se una sezione si interrompe a metà, la riprende finché fa progressi (nuovi
# commit o file modificati). Se Claude CLI finisce con un errore (per esempio
# del server del modello), aspetta ERROR_PAUSE secondi e controlla che Strata
# risponda (se è giù lo riavvia) prima di riprovare.
# Se il turno si chiude con un messaggio di solo ragionamento (risultato vuoto),
# lo script continua la stessa sessione con --resume, al massimo MAX_NUDGES
# volte di fila senza progressi, poi una ripresa nuova. Nelle schede con una
# sessione per passo, dopo un nuovo commit si riparte sempre da una sessione nuova.
# Si ferma quando:
#   - una sezione diventa "Bloccata" (un blocco già scritto prima del tentativo,
#     che l'agente non ha nemmeno toccato, non conta);
#   - MAX_STALLS riprese di fila non producono progressi, oppure la sezione
#     supera MAX_ATTEMPTS tentativi (le continuazioni e le finestre GPU non contano);
#   - una finestra GPU non riesce (Strata non si ferma o non riparte, GPU usate
#     da altri processi);
#   - finisce una sezione con il tuo controllo ⛔ (S6, S17, S21, S26, S28, S32, S34,
#     S36, S39, S43, S46, S48; vedi 1.7);
#   - un controllo iniziale fallisce (branch, working tree, server, altra sessione).
# Le sezioni già "Completata" vengono saltate.
#
# Variabili: PYI_SETTINGS (default ~/.claude/ubuntuhost-local-qwen4.json), PYI_TUNNEL (1),
# PYI_TUNNEL_PORT (18000), PYI_HOST (ubuntu), MAX_STALLS (3),
# MAX_ATTEMPTS (40), MAX_NUDGES (5), LOOP_REPEAT (8), MAX_GPU_WINDOWS (15), ERROR_PAUSE (60),
# PYI_ADD_DIRS ("/Volumes/Home/gguf /Volumes/Home/Alvise/gguf": cartelle fuori dal
# repository che Claude CLI può leggere, --add-dir; vuota per nessuna);
# PYI_RUNNER_NOTIFY=0 per niente notifiche di macOS; per Strata e il PC vedi
# tools/gpu-window.sh (PYI_STRATA_START, PYI_HOST, ...).
# Log completi: scratch/logs/runner/ (un file .jsonl per tentativo).
#
# I comandi che l'agente può usare sono in ALLOW. Se un tentativo stampa
# "permessi negati" per un comando che serve, aggiungilo lì e rilancia.

set -u

BRANCH=engine
# Il piano di una sezione: S1–S28 il primo, S29–S39 lo speculative decoding,
# da S40 Apple Silicon.
plan_of() {
  if [ "$1" -le 28 ]; then echo docs/plans/pynference-plan.md
  elif [ "$1" -le 39 ]; then echo docs/plans/pynference-spec-plan.md
  else echo docs/plans/pynference-mac-plan.md; fi
}
REPORTS=docs/plans/pynference/reports
TOOLS=docs/plans/pynference/tools
JOBS=docs/plans/pynference/jobs
LOGDIR=scratch/logs/runner
SETTINGS=${PYI_SETTINGS:-$HOME/.claude/ubuntuhost-local-qwen4.json}
export PYI_SETTINGS=$SETTINGS
MAX_STALLS=${MAX_STALLS:-3}
MAX_ATTEMPTS=${MAX_ATTEMPTS:-40}
MAX_NUDGES=${MAX_NUDGES:-5}
LOOP_REPEAT=${LOOP_REPEAT:-8}
MAX_GPU_WINDOWS=${MAX_GPU_WINDOWS:-15}
ERROR_PAUSE=${ERROR_PAUSE:-60}
NOTIFY=${PYI_RUNNER_NOTIFY:-1}
HOST=${PYI_HOST:-ubuntu}
TUNNEL=${PYI_TUNNEL:-1}
TUNNEL_PORT=${PYI_TUNNEL_PORT:-18000}
TUNNEL_SETTINGS=$LOGDIR/settings-tunnel.json
TUNNEL_TARGET=""   # host:porta di Strata, visto dal PC
TUNNEL_URL=""      # indirizzo di Strata per Claude CLI, attraverso il tunnel
TUNNEL_PID=""
CLAUDE_SETTINGS=$SETTINGS   # il profilo che riceve Claude CLI
LLM_HOST=${PYI_LLM_HOST:-pc}   # pc | mac | strata (anche --llm)
MAC_URL=${PYI_MAC_URL:-http://192.168.1.101:8000}
MAC_URL=${MAC_URL%/}
MAC_COMPACT=${PYI_MAC_COMPACT:-}
MAC_SETTINGS=$LOGDIR/settings-mac.json
STRATA_LAUNCH=${PYI_STRATA_LAUNCH:-strata launch --model UD-Q4_K_XL --family qwen4-35b-a3b --data-dir /nvme/Strata-data --context 256k --vision off --tune skip --access local --port 8080 --no-tui}
STRATA_URL=${PYI_STRATA_URL:-http://127.0.0.1:8080}
STRATA_URL=${STRATA_URL%/}
STRATA_COMPACT=${PYI_STRATA_COMPACT:-222822}
STRATA_SETTINGS=$LOGDIR/settings-strata.json
# Cartelle fuori dal repository che Claude CLI può leggere (--add-dir): senza,
# un comando su un percorso fuori dal repository chiede conferma e, senza
# nessuno che risponda, viene negato (S44: `ls /Volumes/Home/gguf`).
read -r -a ADD_DIRS <<< "${PYI_ADD_DIRS-/Volumes/Home/gguf /Volumes/Home/Alvise/gguf}"
CHECKPOINTS=" 6 17 21 26 28 32 34 36 39 43 46 48 "
LAST_SECTION=48

ALLOW=(
  "Read" "Edit" "Write"
  "Bash(cd *)" "Bash(pwd)" "Bash(ls*)" "Bash(cat *)" "Bash(head *)" "Bash(tail *)"
  "Bash(grep *)" "Bash(egrep *)" "Bash(sed *)" "Bash(awk *)" "Bash(wc *)"
  "Bash(sort*)" "Bash(uniq*)" "Bash(cut *)" "Bash(tr *)" "Bash(find *)" "Bash(diff *)"
  "Bash(cmp *)" "Bash(du *)" "Bash(df *)" "Bash(stat *)" "Bash(file *)" "Bash(xxd *)"
  "Bash(od *)" "Bash(shasum *)" "Bash(seq *)" "Bash(basename *)" "Bash(dirname *)"
  "Bash(realpath *)" "Bash(readlink *)" "Bash(echo *)" "Bash(printf *)" "Bash(test *)"
  "Bash(true)" "Bash(date*)" "Bash(sleep *)" "Bash(which *)" "Bash(tee *)" "Bash(bc*)"
  "Bash(mkdir *)" "Bash(touch *)" "Bash(cp *)" "Bash(mv *)" "Bash(ln -s *)"
  "Bash(rm scratch/*)" "Bash(rm -f scratch/*)" "Bash(rm -rf scratch/*)"
  "Bash(uname*)" "Bash(sysctl *)" "Bash(pgrep *)" "Bash(ps *)" "Bash(curl *)"
  "Bash(git status*)" "Bash(git log*)" "Bash(git diff*)" "Bash(git show*)" "Bash(git add *)"
  "Bash(git commit *)" "Bash(git rev-parse *)" "Bash(git branch)" "Bash(git branch --show-current)"
  "Bash(git ls-files*)" "Bash(git ls-tree *)" "Bash(git cat-file *)" "Bash(git grep *)"
  "Bash(git mv *)" "Bash(git rm *)"
  "Bash(python3 *)" "Bash(scripts/cpu.sh *)" "Bash(scripts/mac.sh *)"
  "Bash($TOOLS/bg.sh *)" "Bash($TOOLS/fetch_ref.sh*)"
)

DENY=(
  "Bash(ssh*)" "Bash(scp*)" "Bash(rsync*)" "Bash(scripts/remote.sh*)"
  "Bash($TOOLS/gpu-window.sh*)" "Bash($TOOLS/run-sections.sh*)" "Bash($TOOLS/llama_ref.sh*)"
  "Bash(git push*)" "Bash(git pull*)" "Bash(git fetch*)" "Bash(git reset*)" "Bash(git clean*)"
  "Bash(git stash*)" "Bash(git restore*)" "Bash(git checkout*)" "Bash(git switch*)"
  "Bash(git rebase*)" "Bash(git merge*)" "Bash(git tag*)"
  # git branch che cambia i branch (non "git branch --show-current", permesso)
  "Bash(git branch -d*)" "Bash(git branch -D*)" "Bash(git branch -m*)" "Bash(git branch -M*)"
  "Bash(git branch -c*)" "Bash(git branch -C*)" "Bash(git branch -f*)" "Bash(git branch -u*)"
  "Bash(git branch --delete*)" "Bash(git branch --move*)" "Bash(git branch --copy*)"
  "Bash(git branch --force*)" "Bash(git branch --set-upstream*)" "Bash(git branch --unset-upstream*)"
  "Bash(git commit --amend*)" "Bash(git remote*)"
  "Bash(kill*)" "Bash(pkill*)" "Bash(killall*)" "Bash(sudo*)"
)

# Riassume lo stream JSON di Claude CLI: testo, comandi, errori, fine turno.
VIEWER=$(cat <<'PY'
import json, sys

def short(s, n=160):
    s = " ".join(str(s).split())
    return s if len(s) <= n else s[:n - 1] + "…"

def arg(i):
    if not isinstance(i, dict):
        return i
    return i.get("command") or i.get("file_path") or i.get("pattern") or i

def show(d, uses):
    t = d.get("type")
    msg = d.get("message")
    content = msg.get("content") if isinstance(msg, dict) else None
    if t == "assistant" and isinstance(content, list):
        for p in content:
            if not isinstance(p, dict):
                continue
            if p.get("type") == "text" and str(p.get("text", "")).strip():
                print("   · " + short(p["text"]), flush=True)
            elif p.get("type") == "tool_use":
                uses[p.get("id")] = p.get("input")
                print("   ▸ %s: %s" % (p.get("name"), short(arg(p.get("input")), 140)), flush=True)
    elif t == "user" and isinstance(content, list):
        for p in content:
            if isinstance(p, dict) and p.get("type") == "tool_result" and p.get("is_error"):
                c = p.get("content")
                if isinstance(c, list):
                    c = " ".join(str(x.get("text", "")) for x in c if isinstance(x, dict))
                print("   ✗ " + short(c), flush=True)
    elif t == "system" and d.get("subtype") == "permission_denied":
        cmd = arg(uses.get(d.get("tool_use_id"), "?"))
        print("   ⚠ permesso negato, %s: %s" % (d.get("tool_name"), short(cmd, 140)), flush=True)
    elif t == "result":
        mins = (d.get("duration_ms") or 0) / 60000
        how = "errore (%s)" % (d.get("terminal_reason") or d.get("subtype")) if d.get("is_error") else d.get("subtype")
        print("   ⏹ fine turno: %s, %s turni, %.0f min" % (how, d.get("num_turns"), mins), flush=True)
        denials = d.get("permission_denials") or []
        if denials:
            print("   ⚠ permessi negati (se servono, aggiungili in ALLOW):", flush=True)
            for x in denials:
                if isinstance(x, dict):
                    print("     - %s: %s" % (x.get("tool_name"), short(arg(x.get("tool_input")), 140)), flush=True)

uses = {}
for line in sys.stdin:
    try:
        d = json.loads(line)
        if isinstance(d, dict):
            show(d, uses)
    except Exception as e:
        print("   (riga del log non riassunta: %s)" % short(e, 100), flush=True)
PY
)

# Dal log di un tentativo: l'errore con cui Claude CLI è finito, o niente.
LAST_ERROR=$(cat <<'PY'
import json, sys
last = None
try:
    for line in open(sys.argv[1], encoding="utf-8", errors="replace"):
        try:
            d = json.loads(line)
        except ValueError:
            continue
        if isinstance(d, dict) and d.get("type") == "result":
            last = d
except OSError:
    pass
if last is None:
    print("Claude CLI è uscito senza risultato (exit %s)" % sys.argv[2])
elif last.get("is_error"):
    why = last.get("terminal_reason") or last.get("subtype") or "errore"
    text = " ".join(str(last.get("result") or "").split())
    print(("%s: %s" % (why, text))[:300])
PY
)

# Guardia contro i loop del modello: se le ultime chiamate agli strumenti sono
# la stessa (o lo stesso giro di 2-3 chiamate) ripetuta LOOP_REPEAT volte di
# fila, stampa cosa si ripete ed esce con 0. (S41, 2026-12-08: Qwen4 a
# temperatura 0 ha ripetuto lo stesso grep 163 volte in un'ora.)
LOOP_GUARD=$(cat <<'PY'
import json, sys
calls = []
try:
    for line in open(sys.argv[1], encoding="utf-8", errors="replace"):
        try:
            d = json.loads(line)
        except ValueError:
            continue
        if not isinstance(d, dict) or d.get("type") != "assistant":
            continue
        for c in (d.get("message") or {}).get("content") or []:
            if isinstance(c, dict) and c.get("type") == "tool_use":
                calls.append(c.get("name", "") + " " + json.dumps(c.get("input"), sort_keys=True))
except OSError:
    sys.exit(1)
n = int(sys.argv[2])
for p in (1, 2, 3):
    if len(calls) >= p * n and all(calls[-i] == calls[-i - p] for i in range(1, p * (n - 1) + 1)):
        what = " | ".join(" ".join(x.split())[:160] for x in calls[-p:])
        print("%d volte di fila: %s" % (n, what))
        sys.exit(0)
sys.exit(1)
PY
)

# Dal log di un tentativo: l'ID della sessione se il turno si è chiuso senza
# errore e senza testo finale (il modello ha scritto solo ragionamento), o niente.
EMPTY_END=$(cat <<'PY'
import json, sys
last = None
try:
    for line in open(sys.argv[1], encoding="utf-8", errors="replace"):
        try:
            d = json.loads(line)
        except ValueError:
            continue
        if isinstance(d, dict) and d.get("type") == "result":
            last = d
except OSError:
    pass
if last and not last.get("is_error") and last.get("subtype") == "success" \
        and not str(last.get("result") or "").strip() and last.get("session_id"):
    print(last["session_id"])
PY
)

# Copia del profilo con ANTHROPIC_BASE_URL su 127.0.0.1:PORTA (permessi 600:
# contiene il token). Stampa "host:porta-di-Strata nuovo-indirizzo".
TUNNEL_PY=$(cat <<'PY'
import json, os, sys
from urllib.parse import urlsplit, urlunsplit
src, dst, port = sys.argv[1], sys.argv[2], int(sys.argv[3])
d = json.load(open(src, encoding="utf-8"))
env = d.setdefault("env", {})
url = env.get("ANTHROPIC_BASE_URL") or "http://192.168.1.200:8000"
u = urlsplit(url)
if u.scheme != "http" or not u.hostname:
    sys.exit("il tunnel serve un ANTHROPIC_BASE_URL http://HOST:PORTA, il profilo ha %s" % url)
target = "%s:%d" % (u.hostname, u.port or 80)
new = urlunsplit(("http", "127.0.0.1:%d" % port, u.path.rstrip("/"), "", ""))
env["ANTHROPIC_BASE_URL"] = new
tmp = dst + ".tmp"
try:
    os.unlink(tmp)
except FileNotFoundError:
    pass
with os.fdopen(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as f:
    json.dump(d, f, indent=2)
os.replace(tmp, dst)
print(target, new)
PY
)

# Copia del profilo per il modello sul Mac o per Strata (permessi 600): ANTHROPIC_BASE_URL
# e CLAUDE_CODE_AUTO_COMPACT_WINDOW.
MAC_PY=$(cat <<'PY'
import json, os, sys
src, dst, url, window = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
d = json.load(open(src, encoding="utf-8"))
env = d.setdefault("env", {})
env["ANTHROPIC_BASE_URL"] = url
env["CLAUDE_CODE_AUTO_COMPACT_WINDOW"] = window
tmp = dst + ".tmp"
try:
    os.unlink(tmp)
except FileNotFoundError:
    pass
with os.fdopen(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as f:
    json.dump(d, f, indent=2)
os.replace(tmp, dst)
PY
)

say()    { printf '%s [runner] %s\n' "$(date +%H:%M:%S)" "$*"; }
notify() {
  [ "$NOTIFY" = 1 ] || return 0
  osascript -e 'on run argv' -e 'display notification (item 1 of argv) with title "pynference runner"' \
    -e 'end run' "$1" >/dev/null 2>&1 || true
}
stop()   { say "STOP: $*" >&2; notify "STOP: $*"; exit 1; }

parse_section() {
  local n=${1#[Ss]}
  case $n in ''|*[!0-9]*) stop "sezione non valida: $1" ;; esac
  n=$((10#$n))
  { [ "$n" -ge 1 ] && [ "$n" -le "$LAST_SECTION" ]; } || stop "sezione fuori da S1–S$LAST_SECTION: $1"
  echo "$n"
}

status_of() { sed -n 's/^- Stato:[[:space:]]*//p' "$REPORTS/S$1.md" 2>/dev/null | head -n 1; }
# Il job chiesto: il PRIMO "job SN-K" (N = la sezione) nel paragrafo dello Stato,
# cioè la riga "- Stato:" più le righe rientrate che la continuano. Il primo e
# non l'ultimo: dopo la richiesta l'agente cita spesso anche il job precedente
# ("In attesa GPU (job S17-8) — job S17-7: …"); prendendo l'ultimo lo script
# trovava un job già eseguito, non apriva la finestra e riprendeva l'agente a
# vuoto fino al limite di MAX_STALLS.
job_of() {
  awk '/^- Stato:/ { on = 1; print; next }
       on && /^[[:space:]]+[^[:space:]]/ { print; next }
       on { exit }' "$REPORTS/S$1.md" 2>/dev/null \
    | tr -s '[:space:]' ' ' | grep -o -E "job S$1-[0-9]+" | head -n 1 | cut -d' ' -f2
}
clean()     { [ -z "$(git status --porcelain)" ]; }

auto_rules() {
  cat <<EOF
Esecuzione automatica: nessuno legge i tuoi messaggi né risponde, e i comandi
non permessi vengono rifiutati.
- Non fare domande. Non chiudere il turno prima della fine della sezione,
  tranne in due casi: dopo aver chiesto un job GPU (Parte 2.4: report "In
  attesa GPU (job NOME)", commit, una riga di saluto) e, nelle schede con una
  sessione per passo, dopo il commit di ogni passo.
- Le GPU del PC le usa il modello che ti guida: non usarle mai fuori da un job
  GPU. Sul PC lavori solo con scripts/cpu.sh; ssh, scp, rsync,
  scripts/remote.sh, gpu-window.sh e llama_ref.sh fuori dai job sono vietati.
- Sul Mac, tutto ciò che importa torch o pynference passa da scripts/mac.sh
  (piano S40–S48): la GPU del Mac puoi usarla, un processo pesante alla volta.
- Dove la Parte 2 dice di chiedere o avvisare l'utente, o se un comando viene
  rifiutato e il piano non offre un'alternativa, segna "Stato: Bloccata
  (motivo)" nel report, scrivi i dettagli in "Problemi aperti", fai commit e
  fermati.
- Dopo ogni passo spunta il passo nel report, poi commit: una ripresa riparte
  dal primo passo non spuntato.
- Non scrivere mai i marker della chat con le loro parentesi, né nelle
  risposte né nel ragionamento, nemmeno quando citi codice, template o piano:
  il server li prende per segnali e il turno si interrompe. Nel ragionamento
  chiamali per nome in maiuscolo (IM_START, IM_END, ENDOFTEXT, THINK, /THINK,
  TOOL_CALL, TOOL_RESPONSE). Nei file scrivi il primo carattere di ogni token
  speciale come escape: \\x3c in Python, \\u003c in JSON (Parte 2.1).
- Se un comando viene rifiutato, prima riprova in forma più semplice: un
  comando per volta; codice Python di più righe in un file sotto scratch/
  (con Write) da lanciare con python3, invece di python3 -c.
- Comandi che possono superare 9 minuti: non usare run_in_background. Avviali con
  $TOOLS/bg.sh start NOME COMANDO ARGOMENTI...
  e poi ripeti
  $TOOLS/bg.sh wait NOME
  finché non stampa "finished". L'output completo è in scratch/logs/NOME.log.
- Vietati: kill, pkill, git reset, git clean, git stash, git checkout, git push,
  altri branch, sudo.
EOF
}

run_prompt() {
  cat <<EOF
Esegui la sezione S$1 del piano $(plan_of "$1").
Leggi prima la Parte 2 del piano e seguila alla lettera; poi leggi la scheda
S$1 nella Parte 4 e, della Parte 3, solo ciò che la scheda indica. Il piano è
lungo: trova le righe di ogni parte con
grep -n '^# Parte\|^## \|^### S' $(plan_of "$1")
e leggi solo quegli intervalli.
Lavora solo sul branch $BRANCH e modifica solo i file che la scheda permette.
Dopo ogni passo aggiorna $REPORTS/S$1.md e fai commit.
Alla fine segui la Parte 2.9 (report finale, commit) e fermati: non iniziare
la sezione successiva.

EOF
  auto_rules
}

resume_prompt() {
  cat <<EOF
Riprendi la sezione S$1 del piano $(plan_of "$1").
Leggi la Parte 2 del piano (in particolare 2.4, job GPU, e 2.8, ripresa), la
scheda S$1 e il report $REPORTS/S$1.md; poi continua dal primo passo non
completato. Il piano è lungo: trova le righe di ogni parte con
grep -n '^# Parte\|^## \|^### S' $(plan_of "$1")
e leggi solo gli intervalli che servono.
Se il report dice "In attesa GPU (job NOME)" e $JOBS/NOME.exit esiste, il job
è stato eseguito: leggi exit code e log (con grep e tail, non per intero),
rimetti "Stato: In corso" e prosegui.
Eccezione a 2.8: le modifiche non committate a file che la scheda S$1 permette
(e i risultati dei job in $JOBS/) vengono dalla sessione interrotta o dalla
finestra GPU: tienile, controllale e prosegui senza chiedere. Modifiche ad
altri file: Bloccata.
Se il report dice Bloccata, il problema è stato risolto: rimetti "Stato: In
corso" e riprendi dal passo che si era bloccato.

EOF
  auto_rules
}

nudge_prompt() {
  cat <<EOF
Il tuo ultimo messaggio conteneva solo ragionamento, senza testo né chiamate a
strumenti, e il turno si è chiuso. Nessuno ti ha risposto: prosegui la sezione
S$1 da dove eri, con lo strumento che avevi pianificato. Non chiudere il turno
finché la sezione non è finita, salvo dopo aver chiesto un job GPU o, se la
scheda chiede una sessione per passo, dopo il commit del passo. Valgono le
stesse regole di prima.
EOF
}

# La scheda S$1 chiede una sessione per passo?
per_step() {
  awk -v h="### S$1 — " 'index($0, h) == 1 { on = 1; next } on && /^### S/ { exit }
    on && /\*\*Una sessione per passo\.\*\*/ { found = 1 } END { exit !found }' "$(plan_of "$1")"
}

# Impronta del working tree: cambia se l'agente ha modificato file.
tree_sig() { { git status --porcelain; git diff HEAD; } 2>/dev/null | shasum | cut -c1-40; }

# Apre il tunnel ssh e aspetta che la porta locale sia in ascolto.
tunnel_start() {
  local i
  if [ -n "$TUNNEL_PID" ]; then kill "$TUNNEL_PID" 2>/dev/null; wait "$TUNNEL_PID" 2>/dev/null; fi
  TUNNEL_PID=""
  # un tunnel rimasto da un runner chiuso male tiene occupata la porta
  pkill -f -- "-L 127.0.0.1:$TUNNEL_PORT:$TUNNEL_TARGET" 2>/dev/null && sleep 1
  # Connessione sua, non quella condivisa (ControlMaster): il tunnel vive e
  # muore con questo processo. Se ssh dice che la chiave del PC è cambiata,
  # disattiva il port forwarding e il tunnel non parte (vedi tunnel.log).
  ssh -N -o BatchMode=yes -o ControlMaster=no -o ControlPath=none \
      -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 -o ServerAliveCountMax=3 \
      -L "127.0.0.1:$TUNNEL_PORT:$TUNNEL_TARGET" "$HOST" \
      </dev/null >>"$LOGDIR/tunnel.log" 2>&1 &
  TUNNEL_PID=$!
  for i in $(seq 40); do
    kill -0 "$TUNNEL_PID" 2>/dev/null || { TUNNEL_PID=""; return 1; }
    # curl esce con 7 finché la porta locale è chiusa
    curl -s -m 2 -o /dev/null "$TUNNEL_URL/health"
    [ $? = 7 ] || return 0
    sleep 0.5
  done
  return 1
}

# Il tunnel c'è e Strata risponde attraverso di esso; se no lo riapre (una volta).
ensure_tunnel() {
  [ "$TUNNEL" = 1 ] || return 0
  local code try
  for try in 1 2; do
    if [ -z "$TUNNEL_PID" ] || ! kill -0 "$TUNNEL_PID" 2>/dev/null; then
      [ -z "$TUNNEL_PID" ] || say "il tunnel ssh verso Strata si è chiuso: lo riapro"
      tunnel_start || { say "il tunnel ssh non parte (vedi $LOGDIR/tunnel.log)"; continue; }
    fi
    code=$(curl -s -m 10 -o /dev/null -w '%{http_code}' "$TUNNEL_URL/health")
    [ "$code" = 200 ] && return 0
    say "Strata non risponde attraverso il tunnel (HTTP $code): riapro il tunnel"
    kill "$TUNNEL_PID" 2>/dev/null; wait "$TUNNEL_PID" 2>/dev/null; TUNNEL_PID=""
  done
  if grep -q 'REMOTE HOST IDENTIFICATION HAS CHANGED' "$LOGDIR/tunnel.log" 2>/dev/null; then
    stop "il tunnel ssh non parte: ssh dice che la chiave del PC non è quella in ~/.ssh/known_hosts e blocca il port forwarding. Se il PC è stato reinstallato, aggiorna la chiave (piano, Parte 1.6), poi rilancia"
  fi
  stop "il tunnel ssh verso Strata ($TUNNEL_URL → $TUNNEL_TARGET via $HOST) non funziona: vedi $LOGDIR/tunnel.log (senza tunnel: PYI_TUNNEL=0)"
}

ensure_llm() {
  if [ "$LLM_HOST" = mac ]; then
    # non lo avviamo noi: aspettiamo al massimo 5 minuti (per esempio se sta caricando)
    local i code
    for i in $(seq 30); do
      code=$(curl -s -m 10 -o /dev/null -w '%{http_code}' "$MAC_URL/health")
      [ "$code" = 200 ] && return 0
      [ "$i" = 1 ] && say "il server del modello sul Mac non risponde (HTTP $code): aspetto fino a 5 minuti"
      sleep 10
    done
    stop "il server del modello sul Mac ($MAC_URL) non risponde: avvialo (il runner non lo avvia), poi rilancia"
  fi
  "$TOOLS/gpu-window.sh" strata-start || stop "Strata non risponde e non riparte (vedi ~/.cache/pynference-strata.log sul PC)"
  ensure_tunnel
}

gpu_window() { # $1 = sezione
  local job
  job=$(job_of "$1")
  [ -n "$job" ] || stop "S$1: il report dice In attesa GPU ma non nomina il job"
  [ -f "$JOBS/$job.sh" ] || stop "S$1: il report chiede il job $job ma manca $JOBS/$job.sh"
  say "S$1: finestra GPU per il job $job"
  notify "Finestra GPU: $job"
  if [ "$LLM_HOST" = mac ]; then
    "$TOOLS/gpu-window.sh" run "$job" --no-restart   # il modello è sul Mac: il PC resta libero
  else
    "$TOOLS/gpu-window.sh" run "$job"
  fi
  local rc=$?
  [ "$rc" = 0 ] || stop "S$1: finestra GPU per $job non riuscita (exit $rc); Strata potrebbe essere fermo"
  say "S$1: job $job eseguito (exit $(cat "$JOBS/$job.exit" 2>/dev/null)); riprendo la sezione"
}

# In background durante un tentativo: ogni 30 s controlla il log con
# LOOP_GUARD; se il modello è in loop chiude quel claude -p (solo lui, dal pid
# scritto in $2) e scrive in $3 cosa si ripeteva.
loop_watch() { # $1 = log, $2 = file con il pid di claude, $3 = file del loop
  local pid="" i what
  for i in $(seq 60); do
    pid=$(cat "$2" 2>/dev/null)
    [ -z "$pid" ] || break
    sleep 1
  done
  [ -n "$pid" ] || return 0
  while kill -0 "$pid" 2>/dev/null; do
    sleep 30
    if what=$(python3 -I -X utf8 -c "$LOOP_GUARD" "$1" "$LOOP_REPEAT" 2>/dev/null); then
      printf '%s\n' "$what" > "$3"
      kill -TERM "$pid" 2>/dev/null
      for i in $(seq 15); do kill -0 "$pid" 2>/dev/null || return 0; sleep 1; done
      kill -KILL "$pid" 2>/dev/null
      return 0
    fi
  done
}

run_claude() { # $1 = numero della sezione, $2 = prompt, $3 = sessione da continuare (opzionale)
  local log rc pidf loopf wpid
  local resume=()
  [ -z "${3:-}" ] || resume=(--resume "$3")
  log="$LOGDIR/S$1-$(date +%Y%m%d-%H%M%S).jsonl"
  pidf="$log.pid"; loopf="$log.loop"
  rm -f "$pidf" "$loopf"
  say "S$1: avvio Claude CLI (log completo: $log)"
  loop_watch "$log" "$pidf" "$loopf" &
  wpid=$!
  # Se il riassunto si interrompe, cat consuma il resto: claude non deve
  # ricevere SIGPIPE e morire a metà sezione. sh -c scrive il pid di claude
  # (exec tiene lo stesso pid) per la guardia contro i loop.
  printf '%s\n' "$2" | sh -c 'echo $$ > "$0"; exec "$@"' "$pidf" claude -p --settings "$CLAUDE_SETTINGS" ${resume[@]+"${resume[@]}"} \
      --permission-mode acceptEdits --permission-prompts none \
      --allowedTools "${ALLOW[@]}" --disallowedTools "${DENY[@]}" \
      ${ADD_DIRS[@]+--add-dir "${ADD_DIRS[@]}"} \
      --output-format stream-json --verbose \
    | tee "$log" | { python3 -I -X utf8 -u -c "$VIEWER"; cat >/dev/null; }
  rc=${PIPESTATUS[1]}
  kill "$wpid" 2>/dev/null; wait "$wpid" 2>/dev/null
  say "S$1: Claude CLI terminato (exit $rc)"
  rm -f "$pidf"
  if [ -s "$loopf" ]; then
    say "S$1: il modello era in loop ($(cat "$loopf")): ho chiuso la sessione, si riparte con una nuova"
    notify "S$1: loop del modello, sessione nuova"
    CLI_ERROR=""; EMPTY_SID=""
    return 0
  fi
  CLI_ERROR=$(python3 -I -X utf8 -c "$LAST_ERROR" "$log" "$rc" 2>/dev/null)
  [ -z "$CLI_ERROR" ] || say "S$1: il tentativo è finito con un errore: $CLI_ERROR"
  EMPTY_SID=""
  [ -n "$CLI_ERROR" ] || EMPTY_SID=$(python3 -I -X utf8 -c "$EMPTY_END" "$log" 2>/dev/null)
}

# --- Controlli iniziali ---------------------------------------------------

cd "$(git rev-parse --show-toplevel 2>/dev/null)" || stop "non sono in un repository git"

if [ "${1:-}" = --llm ]; then
  LLM_HOST=${2:-}
  shift; [ $# = 0 ] || shift
fi
case $LLM_HOST in
  pc|strata) ;;
  mac) TUNNEL=0 ;;   # il server è su questo Mac: niente tunnel
  *) stop "--llm vuole pc, mac o strata (PYI_LLM_HOST: ${LLM_HOST:-vuoto})" ;;
esac
if [ "${1:-}" = --status ]; then
  for n in $(seq 1 "$LAST_SECTION"); do
    title=$(sed -n "s/^### S$n — //p" "$(plan_of "$n")" 2>/dev/null | head -n 1)
    printf 'S%-3s %-34s %s\n' "$n" "$(status_of "$n" | cut -c1-34)" "$title"
  done
  exit 0
fi
CHECK=0
if [ "${1:-}" = --check ] && [ $# = 1 ]; then
  CHECK=1
else
  if [ $# -lt 1 ] || [ $# -gt 2 ]; then
    sed -n '2,/^$/p' "$0"; exit 2
  fi
  start=$(parse_section "$1") || exit 1
  end=$(parse_section "${2:-S$LAST_SECTION}") || exit 1
  [ "$start" -le "$end" ] || stop "S$start viene dopo S$end"
fi

# Variabili ereditate da un'altra sessione di Claude (per esempio il terminale
# dell'app desktop) prevalgono sul profilo: le togliamo, così server e modello
# vengono solo da $SETTINGS.
for v in $(env | sed -n -E 's/^((ANTHROPIC_|CLAUDE_CODE_|CLAUDE_AGENT_SDK_)[A-Za-z0-9_]*|CLAUDECODE)=.*/\1/p'); do
  unset "$v"
done

for n in "${start:-1}" "${end:-$LAST_SECTION}"; do
  [ -f "$(plan_of "$n")" ] || stop "manca $(plan_of "$n")"
done
[ -f "$SETTINGS" ] || stop "manca il profilo $SETTINGS (imposta PYI_SETTINGS)"
command -v claude >/dev/null || stop "claude non è nel PATH"
[ "$(git rev-parse --abbrev-ref HEAD)" = "$BRANCH" ] || stop "il branch attivo non è $BRANCH"
if pgrep -f -- "--settings $SETTINGS" >/dev/null 2>&1; then
  stop "c'è già una sessione di Claude CLI con $SETTINGS: chiudila prima"
fi
ssh -o BatchMode=yes -o ConnectTimeout=10 "$HOST" true 2>/dev/null \
  || stop "il PC ($HOST) non risponde via ssh"

mkdir -p "$LOGDIR"
mkdir "$LOGDIR/lock" 2>/dev/null \
  || stop "c'è già un run-sections.sh in corso (se non è vero: rmdir $LOGDIR/lock)"
cleanup() {
  if [ -n "$TUNNEL_PID" ]; then kill "$TUNNEL_PID" 2>/dev/null; fi
  [ "$TUNNEL" != 1 ] || rm -f "$TUNNEL_SETTINGS" "$TUNNEL_SETTINGS.tmp"
  [ "$LLM_HOST" != mac ] || rm -f "$MAC_SETTINGS" "$MAC_SETTINGS.tmp"
  [ "$LLM_HOST" != strata ] || rm -f "$STRATA_SETTINGS" "$STRATA_SETTINGS.tmp"
  rmdir "$LOGDIR/lock" 2>/dev/null
}
trap cleanup EXIT
caffeinate -i -w $$ >/dev/null 2>&1 &   # il Mac non va in stop finché lo script gira

if [ "$LLM_HOST" = strata ]; then
  # la Strata che gira già sul PC: indirizzo, contesto e come riavviarla
  info=$(ssh -o BatchMode=yes -o ConnectTimeout=15 "$HOST" 'python3 -' < "$TOOLS/strata_info.py" 2>/dev/null)
  if [ -n "$info" ]; then
    IFS=$'\037' read -r s_run s_name s_url s_ctx s_launch < <(printf '%s' "$info" | python3 -I -c '
import json, sys
d = json.load(sys.stdin)
print("\037".join(str(d.get(k) or "") for k in ("running", "name", "url", "ctx", "launch")))')
    if [ "$s_run" = True ]; then
      say "Strata gira già sul PC: ${s_name:-?} su $s_url${s_ctx:+, contesto $s_ctx}"
    else
      say "Strata non gira sul PC: avvio l'ultimo lancio (${s_name:-?}) se serve"
    fi
    [ -n "${PYI_STRATA_URL:-}" ] || STRATA_URL=$s_url
    if [ -z "${PYI_STRATA_LAUNCH:-}" ]; then
      [ -n "$s_launch" ] || stop "non so come (ri)avviare Strata (nessuna scelta salvata di strata launch: avviata dall'app?): imposta PYI_STRATA_LAUNCH"
      STRATA_LAUNCH=$s_launch
    fi
    if [ -z "${PYI_STRATA_COMPACT:-}" ] && [ -n "$s_ctx" ]; then
      STRATA_COMPACT=$((s_ctx * 85 / 100))
    fi
  else
    say "Strata non gira sul PC e non trovo lanci precedenti: uso PYI_STRATA_LAUNCH o il default"
  fi
  # gpu-window.sh ferma e riavvia Strata con questo comando
  export PYI_LLM=strata PYI_STRATA_START="$STRATA_LAUNCH"
  # profilo con l'indirizzo di Strata (visto dal PC): da qui leggono il tunnel e gpu-window.sh
  out=$(python3 -I -X utf8 -c "$MAC_PY" "$SETTINGS" "$STRATA_SETTINGS" "$STRATA_URL" "$STRATA_COMPACT" 2>&1) \
    || stop "non riesco a preparare il profilo per Strata: $out"
  SETTINGS=$STRATA_SETTINGS
  export PYI_SETTINGS=$SETTINGS
  CLAUDE_SETTINGS=$SETTINGS
  say "Strata sul PC: $STRATA_URL (dal PC), compattazione a $STRATA_COMPACT token; avvio e riavvio: $STRATA_LAUNCH"
  MAC_NOTE=" (Strata sul PC: $STRATA_URL)"
  case $STRATA_URL in
    http://127.0.0.1*|http://localhost*)
      [ "$TUNNEL" = 1 ] || stop "Strata ascolta solo sul PC ($STRATA_URL): serve il tunnel (PYI_TUNNEL=1)" ;;
  esac
fi

if [ "$TUNNEL" = 1 ]; then
  : > "$LOGDIR/tunnel.log"
  out=$(python3 -I -X utf8 -c "$TUNNEL_PY" "$SETTINGS" "$TUNNEL_SETTINGS" "$TUNNEL_PORT" 2>&1) \
    || stop "non riesco a preparare il profilo per il tunnel: $out (senza tunnel: PYI_TUNNEL=0)"
  TUNNEL_TARGET=${out%% *}
  TUNNEL_URL=${out#* }
  CLAUDE_SETTINGS=$TUNNEL_SETTINGS
fi

if [ "$LLM_HOST" = mac ]; then
  ensure_llm
  if [ -z "$MAC_COMPACT" ]; then
    nctx=$(curl -s -m 10 "$MAC_URL/props" | python3 -I -c 'import json,sys; print(json.load(sys.stdin)["default_generation_settings"]["n_ctx"])' 2>/dev/null)
    case $nctx in ''|*[!0-9]*) stop "non leggo n_ctx da $MAC_URL/props: imposta PYI_MAC_COMPACT" ;; esac
    MAC_COMPACT=$((nctx * 85 / 100))
  fi
  out=$(python3 -I -X utf8 -c "$MAC_PY" "$SETTINGS" "$MAC_SETTINGS" "$MAC_URL" "$MAC_COMPACT" 2>&1) \
    || stop "non riesco a preparare il profilo per il Mac: $out"
  CLAUDE_SETTINGS=$MAC_SETTINGS
  say "modello sul Mac: $MAC_URL${nctx:+ (contesto $nctx)}, compattazione a $MAC_COMPACT token"
  MAC_NOTE=" (modello sul Mac: $MAC_URL)"
fi

if [ "$CHECK" = 1 ]; then
  ensure_llm
  say "il server del modello risponde${TUNNEL_URL:+, anche attraverso il tunnel ($TUNNEL_URL → $TUNNEL_TARGET via $HOST)}"
  say "risposta di prova di Claude CLI (fino a qualche minuto se non raggiunge il server) ..."
  reply=$(claude -p --settings "$CLAUDE_SETTINGS" --max-turns 1 "Rispondi solo con la parola: ok" 2>&1 </dev/null)
  rc=$?
  # gli avvisi di Claude CLI (Code Mode, modello "local") non sono la risposta
  reply=$(printf '%s\n' "$reply" | grep -v -E '^(Warning: Code Mode|\[claude-code:|⚠ )')
  say "Claude CLI (exit $rc): $(printf '%s' "$reply" | tr '\n' ' ' | cut -c1-200)"
  [ "$rc" = 0 ] || exit 1
  printf '%s' "$reply" | grep -qi 'ok' || { say "la risposta non contiene \"ok\""; exit 1; }
  say "check superato"
  exit 0
fi

# --- Sezioni --------------------------------------------------------------

say "Sezioni S${start}–S${end}, branch $BRANCH, profilo $SETTINGS${TUNNEL_URL:+ (Claude CLI via tunnel ssh: $TUNNEL_URL)}${MAC_NOTE:-}"
for n in $(seq "$start" "$end"); do
  st=$(status_of "$n")
  case $st in Completata*) say "S$n è già completata: la salto"; continue ;; esac
  if [ "$n" -gt 1 ]; then
    prev=$(status_of $((n - 1)))
    case $prev in
      Completata*) ;;
      *) stop "S$((n - 1)) non è completata (stato: ${prev:-nessun report})" ;;
    esac
  fi
  if [ -z "$st" ]; then
    mode=run
    clean || stop "working tree non pulito prima di S$n"
  else
    mode=resume
    say "S$n ha già un report (stato: $st): la riprendo"
  fi

  finished=0
  attempt=0
  stalls=0
  nudges=0
  windows=0
  sid=""
  CLI_ERROR=""
  while :; do
    # Job GPU in attesa: prima la finestra, poi una ripresa nuova.
    case $(status_of "$n") in
      "In attesa GPU"*)
        if [ ! -f "$JOBS/$(job_of "$n").exit" ]; then
          windows=$((windows + 1))
          [ "$windows" -le "$MAX_GPU_WINDOWS" ] || stop "S$n: più di $MAX_GPU_WINDOWS finestre GPU"
          gpu_window "$n"
          stalls=0; nudges=0
        fi
        sid=""; mode=resume ;;
    esac
    ensure_llm
    if [ -n "$sid" ]; then
      was_nudge=1
      nudges=$((nudges + 1))
      say "S$n: continuo la stessa sessione (continuazione $nudges di $MAX_NUDGES senza progressi)"
      prompt=$(nudge_prompt "$n")
    else
      was_nudge=0
      attempt=$((attempt + 1))
      say "S$n: tentativo $attempt ($mode)"
      if [ "$mode" = run ]; then prompt=$(run_prompt "$n"); else prompt=$(resume_prompt "$n"); fi
    fi
    st_before=$(status_of "$n")
    head_before=$(git rev-parse HEAD)
    sig_before=$(tree_sig)
    run_claude "$n" "$prompt" "$sid"
    committed=0
    [ "$(git rev-parse HEAD)" = "$head_before" ] || committed=1
    progressed=$committed
    [ "$(tree_sig)" = "$sig_before" ] || progressed=1
    if [ "$progressed" = 1 ]; then
      stalls=0
      nudges=0
    elif [ "$was_nudge" = 0 ]; then
      stalls=$((stalls + 1))
    fi
    st=$(status_of "$n")
    sid=""
    case $st in
      Completata*)
        if clean; then finished=1; break; fi
        say "S$n: il report dice Completata, ma ci sono modifiche non committate" ;;
      Bloccata*)
        if [ "$progressed" = 0 ] && [ "$st" = "$st_before" ]; then
          say "S$n: il report dice ancora Bloccata come prima del tentativo: l'agente non l'ha ripresa"
        else
          stop "S$n: $st. Leggi $REPORTS/S$n.md e la 1.6, poi rilancia da S$n"
        fi ;;
      "In attesa GPU"*)
        job=$(job_of "$n")
        if [ -n "$job" ] && [ -f "$JOBS/$job.exit" ]; then
          say "S$n: il report chiede il job $job, che però è già stato eseguito (c'è $JOBS/$job.exit): l'agente deve leggerne i risultati o chiedere un job nuovo"
        else
          say "S$n: l'agente chiede il job ${job:-(nessun nome SN-K nello Stato)}"
        fi
        mode=resume
        [ "$stalls" -lt "$MAX_STALLS" ] || break
        [ "$attempt" -lt "$MAX_ATTEMPTS" ] || break
        continue ;;
      *)
        say "S$n non è finita (stato: ${st:-nessun report}; tentativi di fila senza progressi: $stalls)" ;;
    esac
    # Turno chiuso con solo ragionamento: si continua la stessa sessione, salvo
    # un passo appena committato in una scheda con una sessione per passo.
    if [ -n "$EMPTY_SID" ]; then
      if [ "$committed" = 1 ] && per_step "$n"; then
        say "S$n: passo committato, la scheda chiede una sessione per passo: sessione nuova"
      elif [ "$nudges" -lt "$MAX_NUDGES" ]; then
        say "S$n: il turno si è chiuso con solo ragionamento, senza testo né strumenti"
        sid=$EMPTY_SID
      else
        say "S$n: $MAX_NUDGES continuazioni di fila senza progressi: riparto con una sessione nuova"
        nudges=0
      fi
    fi
    if [ -z "$sid" ]; then
      [ "$stalls" -lt "$MAX_STALLS" ] || break
      [ "$attempt" -lt "$MAX_ATTEMPTS" ] || break
    fi
    if [ -n "$CLI_ERROR" ]; then
      say "S$n: riprovo fra $ERROR_PAUSE secondi"
      sleep "$ERROR_PAUSE"
    fi
    mode=resume
  done
  if [ "$finished" != 1 ]; then
    if [ "$stalls" -ge "$MAX_STALLS" ]; then why="$stalls tentativi di fila senza progressi"
    else why="raggiunto il limite di $MAX_ATTEMPTS tentativi"; fi
    [ -z "$CLI_ERROR" ] || why="$why; l'ultimo è finito con un errore: $CLI_ERROR"
    stop "S$n non completata ($why): leggi $REPORTS/S$n.md e i log in $LOGDIR"
  fi

  say "S$n completata: $(git log -1 --format='%h %s')"
  notify "S$n completata"
  case $CHECKPOINTS in
    *" $n "*)
      if [ "$n" -lt "$LAST_SECTION" ]; then
        say "⛔ Dopo S$n tocca a te: fai i controlli della 1.7, poi rilancia da S$((n + 1))"
      else
        say "⛔ Piano finito: fai i controlli finali della 1.7"
      fi
      notify "⛔ Controllo dopo S$n"
      exit 0 ;;
  esac
done
say "Fatto: S${start}–S${end} completate"
notify "S${start}–S${end} completate"
