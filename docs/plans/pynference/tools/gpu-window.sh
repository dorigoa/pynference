#!/bin/bash
# Finestra GPU: ferma Strata sul PC, esegue un job GPU di pynference, riporta
# i risultati sul Mac e riavvia Strata. Lo usa run-sections.sh; puoi lanciarlo
# anche a mano, dalla radice del repository.
#
#   gpu-window.sh run JOB [--no-restart] [--force]
#       esegue docs/plans/pynference/jobs/JOB.sh sul PC. Risultati:
#         docs/plans/pynference/jobs/JOB.log    output del job (tagliato a ~3000 righe)
#         docs/plans/pynference/jobs/JOB.exit   exit code
#         docs/plans/pynference/jobs/JOB.out/   copia di results/jobs/JOB/ del PC (se < 50 MB)
#       --no-restart: non riavvia Strata alla fine; --force: riesegue un job già eseguito
#       Il job gira con CUDA_VISIBLE_DEVICES=-1: usa solo le Intel, mai la NVIDIA.
#       E con CCL_KVS_IFACE=lo (PYI_CCL_KVS_IFACE): oneCCL si accorda sull'interfaccia
#       di loopback, non su quella di rete.
#   gpu-window.sh strata-start     avvia Strata se non risponde e aspetta /health
#   gpu-window.sh strata-stop      ferma Strata e aspetta che le GPU siano libere
#   gpu-window.sh strata-status    "up", "loading" oppure "down"
#
# Exit code: 0 finestra riuscita (anche se il job è fallito: vedi JOB.exit);
# 2 uso sbagliato; 3 Strata non si ferma o non riparte; 4 GPU occupate da altri.
#
# Variabili:
#   PYI_HOST (ubuntu), PYI_DIR (pynference, relativo alla home del PC)
#   PYI_SETTINGS (~/.claude/ubuntuhost-local-qwen4.json): da qui l'URL del server (ANTHROPIC_BASE_URL);
#     se l'host è 127.0.0.1 o localhost (Strata con --access local) è l'indirizzo
#     visto dal PC, e /health si controlla dal PC via ssh
#   PYI_STRATA_START (~/Strata/run-unsloth.sh --model iq4_xs-v31, script sul PC
#     con i suoi argomenti, eseguito con bash; chiama `strata launch ... --no-tui`;
#     oppure direttamente un comando "strata launch ...", eseguito così com'è)
#   PYI_STRATA_STOP ("strata launch --stop", comando sul PC)
#   (start e stop girano con ~/.local/bin nel PATH: lì c'è il comando strata)
#   PYI_STRATA_PATTERN (regex di pgrep -f per i processi di Strata)
#   PYI_STRATA_TIMEOUT (1800 s per tornare su), PYI_JOB_MAX_MIN (120)
#   PYI_LLM (auto): quale server del modello fermare e riavviare. auto = il
#     llama-server sulla porta di ANTHROPIC_BASE_URL se gira, se no Strata se
#     gira, se no l'ultimo llama-server salvato, se no Strata; oppure llama o
#     strata. Il llama-server si ferma con tools/llm_server.py (che prima ne
#     salva riga di comando, ambiente e directory in ~/.cache/pynference-llm/)
#     e si riavvia con PYI_LLM_START (comando sul PC; default
#     "cd ~/Llama && ./run-model.sh -model-family qwen4 -quant-model -port 8000
#     -host 192.168.1.200 -batch 512 -ctx 786432 -temp 0.6", lo stesso della
#     llm-console;
#     "replay" = rilancia la riga di comando salvata).
#     (I nomi strata-* dei comandi qui sopra valgono per entrambi.)

set -u

HOST=${PYI_HOST:-ubuntu}
RDIR=${PYI_DIR:-pynference}
SETTINGS=${PYI_SETTINGS:-$HOME/.claude/ubuntuhost-local-qwen4.json}
STRATA_START=${PYI_STRATA_START:-'$HOME/Strata/run-unsloth.sh --model iq4_xs-v31'}
STRATA_STOP=${PYI_STRATA_STOP:-'strata launch --stop'}
# PATH dei comandi di Strata sul PC (la shell di ssh non legge ~/.profile)
RPATH='export PATH="$HOME/.local/bin:$PATH"'
# Processi di Strata. Versione installata con `strata launch` (in
# ~/.local/share/strata/components): il servizio (`python -m
# strata_control.runtime`), il server (`python -m serve.server`), il motore
# (`engine/VERSIONE/strata --serve`) e il comando `strata launch` mentre
# prepara l'avvio. I modelli con un motore loro (per esempio Qwen4-35B-A3B,
# `strata-q4-lite`) hanno il motore in `shapes/FORMA/engine/VERSIONE/strata...`
# e il server avviato come `serve/server.py --engine ...`. Versione vecchia:
# ~/Strata/Strata/sycl/serve/server_intel.py e ~/Strata/engine/strata.
# (le parentesi quadre evitano che pgrep/pkill trovino la shell remota che li esegue)
STRATA_PATTERN=${PYI_STRATA_PATTERN:-'components/control/[^ ]*/bin/python[^ ]* -m (strata_control[.]runtim[e]|serve[.]serve[r])|components/engine/[^ ]*/strat[a] --serve|components/shapes/[^/ ]*/engine/[^ ]*/strat[a][-a-z0-9]* |components/control/[^ ]*/serve/serve[r][.]py --engin[e]|strata[.]py launc[h]|sycl/serve/server_inte[l][.]py|/Strata/engine/strat[a] --serve'}
STRATA_TIMEOUT=${PYI_STRATA_TIMEOUT:-1800}
JOB_MAX_MIN=${PYI_JOB_MAX_MIN:-120}
CCL_IFACE=${PYI_CCL_KVS_IFACE:-lo}
JOBS=docs/plans/pynference/jobs
# GPU processes that are not ours and may stay (desktop)
DESKTOP='gnome-shell|gjs|gnome-remote-desktop|Xwayland|Xorg|mutter|ptyxis'

say() { printf '%s [gpu-window] %s\n' "$(date +%H:%M:%S)" "$*"; }
die() { say "ERRORE: $2" >&2; exit "$1"; }
rsh() { ssh -n -o BatchMode=yes -o ConnectTimeout=15 "$HOST" "$@"; }

strata_url() {
  local u
  u=$(python3 -I -c 'import json,sys; print(json.load(open(sys.argv[1])).get("env",{}).get("ANTHROPIC_BASE_URL",""))' \
      "$SETTINGS" 2>/dev/null)
  echo "${u:-http://192.168.1.200:8000}"
}

# llama-server dell'utente (tools/llm_server.py sul PC, passato su stdin)
LLM=${PYI_LLM:-auto}
LLM_PY="$(cd "$(dirname "$0")" && pwd)/llm_server.py"
rpy() { ssh -o BatchMode=yes -o ConnectTimeout=15 "$HOST" python3 - "$@" < "$LLM_PY"; }
llm_port() { local u; u=$(strata_url); u=${u#*://}; u=${u%%/*}; echo "${u##*:}"; }
llama_pids() { rpy find "$(llm_port)" 2>/dev/null | xargs; }
LLM_START=${PYI_LLM_START:-'cd ~/Llama && ./run-model.sh -model-family qwen4 -quant-model -port 8000 -host 192.168.1.200 -batch 512 -ctx 786432 -temp 0.6'}
llama_start() { # stampa dove guardare il log
  if [ "$LLM_START" = replay ]; then rpy start; return; fi
  rsh "mkdir -p ~/.cache/pynference-llm && cd ~ && (setsid nohup bash -c '$LLM_START' < /dev/null > ~/.cache/pynference-llm/start.log 2>&1 &)" \
    && echo "~/.cache/pynference-llm/start.log e ~/Llama/llama-server-*.log"
}
llm_kind() {
  case $LLM in llama|strata) echo "$LLM"; return ;; esac
  if [ -n "$(llama_pids)" ]; then echo llama
  elif rsh "pgrep -f -- '$STRATA_PATTERN' >/dev/null"; then echo strata
  elif rpy has-state >/dev/null 2>&1; then echo llama
  else echo strata; fi
}

strata_status() {
  local code url
  url=$(strata_url)
  case $url in
    http://127.0.0.1[:/]*|http://localhost[:/]*|http://127.0.0.1|http://localhost)
      # il server ascolta solo sul PC: lo chiediamo da lì
      code=$(rsh "curl -s -m 5 -o /dev/null -w '%{http_code}' '$url/health'" 2>/dev/null) ;;
    *) code=$(curl -s -m 5 -o /dev/null -w '%{http_code}' "$url/health") ;;
  esac
  if [ "$code" = 200 ]; then echo up; return; fi
  if [ -n "$(llama_pids)" ] || rsh "pgrep -f -- '$STRATA_PATTERN' >/dev/null"; then echo loading; else echo down; fi
}

# Processi sulle GPU che non sono il desktop (xpu-smi ps), una riga per processo.
gpu_users() {
  rsh "xpu-smi ps 2>/dev/null | awk 'NR>1 && \$1 ~ /^[0-9]+\$/ {print \$1, \$2}' | grep -v -E '$DESKTOP' | sort -u" 2>/dev/null
}

strata_stop() {
  local i out rc
  if [ "$(llm_kind)" = llama ]; then
    if [ -z "$(llama_pids)" ]; then
      say "llama-server non è attivo"
    else
      say "fermo llama-server (porta $(llm_port); lo stato per riavviarlo è in ~/.cache/pynference-llm/ sul PC)"
      rpy stop "$(llm_port)" || die 3 "llama-server non si ferma"
    fi
  elif ! rsh "pgrep -f -- '$STRATA_PATTERN' >/dev/null"; then
    say "Strata non è attivo"
  else
    say "fermo Strata ($STRATA_STOP)"
    out=$(rsh "$RPATH; cd ~ && $STRATA_STOP" 2>&1); rc=$?
    [ -z "$out" ] || say "$STRATA_STOP: $(printf '%s\n' "$out" | tail -n 1)"
    [ "$rc" = 0 ] || say "$STRATA_STOP: exit $rc, provo con i segnali"
    # Strata avviato con la versione vecchia: lo ferma il suo server
    rsh "pkill -TERM -f -- 'sycl/serve/server_inte[l][.]py'" || true
    for i in $(seq 45); do rsh "pgrep -f -- '$STRATA_PATTERN' >/dev/null" || break; sleep 2; done
    if rsh "pgrep -f -- '$STRATA_PATTERN' >/dev/null"; then
      rsh "pkill -TERM -f -- '$STRATA_PATTERN'" || true
      for i in $(seq 30); do rsh "pgrep -f -- '$STRATA_PATTERN' >/dev/null" || break; sleep 2; done
    fi
    if rsh "pgrep -f -- '$STRATA_PATTERN' >/dev/null"; then
      rsh "pkill -KILL -f -- '$STRATA_PATTERN'" || true
      sleep 5
    fi
    rsh "pgrep -f -- '$STRATA_PATTERN' >/dev/null" && die 3 "Strata non si ferma"
  fi
  for i in $(seq 30); do
    [ -z "$(gpu_users)" ] && break
    sleep 2
  done
  [ -z "$(gpu_users)" ] || die 3 "dopo lo stop di Strata le GPU sono ancora occupate: $(echo $(gpu_users))"
  say "GPU libere"
}

# Altri processi sulle GPU oltre a Strata e al desktop: la finestra non parte.
check_other_users() {
  local others spids pid name
  # i processi di Strata non sono "altri", anche se xpu-smi non li chiama strata
  spids=" $(rsh "pgrep -f -- '$STRATA_PATTERN'" 2>/dev/null | tr '\n' ' ') $(llama_pids) "
  # (niente case dentro $(...): la bash 3.2 del Mac non lo legge)
  others=$(gpu_users | while read -r pid name; do
    [ "${name#strata}" != "$name" ] && continue
    [ "${spids#* $pid }" != "$spids" ] && continue
    echo "$pid $name"
  done)
  [ -z "$others" ] || die 4 "le GPU sono usate da altri processi (non li tocco): $(echo $others)"
}

strata_start() {
  local st i kind log
  st=$(strata_status)
  kind=$(llm_kind)
  if [ "$st" = up ]; then
    if [ "$kind" = llama ]; then
      rpy save "$(llm_port)" >/dev/null 2>&1 || true
      say "llama-server è già attivo"
    else
      say "Strata è già attivo"
    fi
    return 0
  fi
  if [ "$kind" = llama ]; then
    if [ "$st" = down ]; then
      say "riavvio llama-server ($LLM_START)"
      log=$(llama_start) || die 3 "riavvio di llama-server non riuscito"
      say "log sul PC: $log"
    else
      say "llama-server si sta caricando"
    fi
    for i in $(seq 0 10 "$STRATA_TIMEOUT"); do
      [ "$(strata_status)" = up ] && { say "llama-server risponde su $(strata_url)"; return 0; }
      [ $((i % 120)) -eq 0 ] && [ "$i" -gt 0 ] && say "aspetto llama-server ($i s)"
      if [ "$(strata_status)" = down ] && [ "$i" -ge 30 ]; then
        die 3 "llama-server si è chiuso durante l'avvio: guarda ${log:-il suo log} sul PC"
      fi
      sleep 10
    done
    die 3 "llama-server non risponde dopo $STRATA_TIMEOUT s"
  fi
  if [ "$st" = down ]; then
    say "avvio Strata ($STRATA_START)"
    # Solo setsid va in background, con tutti i file descriptor sul log: con
    # "a && b && c &" bash mette in background tutta la lista in una subshell che
    # tiene aperto l'output di ssh finché Strata gira, e ssh non torna più.
    # bash: lo script può non essere eseguibile; RPATH: lo script chiama strata.
    # Un comando "strata ..." gira così com'è.
    local cmd="bash $STRATA_START"
    case $STRATA_START in strata\ *) cmd=$STRATA_START ;; esac
    rsh "mkdir -p ~/.cache && cd ~ && $RPATH && (setsid nohup $cmd < /dev/null > ~/.cache/pynference-strata.log 2>&1 &)" \
      || die 3 "avvio di Strata non riuscito"
  else
    say "Strata si sta caricando"
  fi
  for i in $(seq 0 10 "$STRATA_TIMEOUT"); do
    [ "$(strata_status)" = up ] && { say "Strata risponde su $(strata_url)"; return 0; }
    [ $((i % 120)) -eq 0 ] && [ "$i" -gt 0 ] && say "aspetto Strata ($i s)"
    if [ "$(strata_status)" = down ] && [ "$i" -ge 30 ]; then
      die 3 "Strata si è chiuso durante l'avvio: guarda ~/.cache/pynference-strata.log sul PC"
    fi
    sleep 10
  done
  die 3 "Strata non risponde dopo $STRATA_TIMEOUT s: guarda ~/.cache/pynference-strata.log sul PC"
}

run_job() {
  local job=$1 restart=$2 force=$3 script log exitf out tmin rc lines t0
  case $job in ''|*/*|.*) die 2 "nome del job non valido: $job" ;; esac
  script=$JOBS/$job.sh; log=$JOBS/$job.log; exitf=$JOBS/$job.exit; out=$JOBS/$job.out
  [ -f "$script" ] || die 2 "manca $script"
  if [ -f "$exitf" ] && [ "$force" != 1 ]; then
    say "il job $job è già stato eseguito (exit $(cat "$exitf")): niente da fare"
    return 0
  fi
  tmin=$(sed -n 's/^# *timeout: *\([0-9][0-9]*\).*/\1/p' "$script" | head -n 1)
  tmin=${tmin:-30}
  [ "$tmin" -le "$JOB_MAX_MIN" ] || tmin=$JOB_MAX_MIN

  scripts/remote.sh || die 2 "sincronizzazione con il PC non riuscita"
  check_other_users
  strata_stop
  say "eseguo il job $job (timeout $tmin min)"
  t0=$(date +%s)
  rm -f "$exitf" "$log.full"
  # CUDA_VISIBLE_DEVICES=-1: la scheda NVIDIA del PC (dal 2026-11-21) non si usa
  # per l'inferenza; senza, Triton vede due backend (XPU e CUDA) e si ferma con
  # "2 active drivers".
  # CCL_KVS_IFACE: senza, oneCCL usa la prima interfaccia attiva che non è lo; dal
  # 2026-12-08 è enp42s0 (cavo per il Wake-on-LAN, profilo "Wake" senza IP) e i
  # job a 2 rank muoiono con "fill_local_host_ip: can't find interface" e
  # "onecclCommInitRank failed with code 11". I rank sono sulla stessa macchina:
  # basta lo.
  rsh "cd '$RDIR' && . .venv/bin/activate && rm -rf 'results/jobs/$job' && mkdir -p 'results/jobs/$job' && \
       CUDA_VISIBLE_DEVICES=-1 CCL_KVS_IFACE='$CCL_IFACE' PYI_JOB='$job' PYI_JOB_OUT='results/jobs/$job' timeout -k 60 ${tmin}m bash '$script'" > "$log.full" 2>&1
  rc=$?
  [ "$rc" = 124 ] && echo "[gpu-window] timeout dopo $tmin minuti" >> "$log.full"
  say "job $job finito: exit $rc in $(( ($(date +%s) - t0) / 60 )) min"
  # processi rimasti del job: solo i nostri (venv di pynference, llama.cpp avviato da llama_ref.sh)
  rsh "pkill -TERM -f -- '/$RDIR/[.]venv/bin/python' ; pkill -TERM -f -- 'alias pynference-re[f]'" 2>/dev/null || true
  sleep 3
  lines=$(wc -l < "$log.full" | tr -d ' ')
  if [ "$lines" -gt 3000 ]; then
    { head -n 300 "$log.full"; echo "[gpu-window] ... $((lines - 2800)) righe tolte ..."; tail -n 2500 "$log.full"; } > "$log"
    rm -f "$log.full"
  else
    mv "$log.full" "$log"
  fi
  rm -rf "$out"
  local kb
  kb=$(rsh "du -sk '$RDIR/results/jobs/$job' 2>/dev/null | cut -f1")
  if [ -n "$kb" ] && [ "$kb" -gt 4 ]; then
    if [ "$kb" -lt 51200 ]; then
      mkdir -p "$out" && rsync -az "$HOST:$RDIR/results/jobs/$job/" "$out/" \
        || say "copia di results/jobs/$job non riuscita"
    else
      say "results/jobs/$job è troppo grande ($((kb / 1024)) MB): resta solo sul PC"
    fi
  fi
  echo "$rc" > "$exitf"
  if [ "$restart" = 1 ]; then strata_start; else say "Strata resta fermo (--no-restart)"; fi
  return 0
}

cd "$(git rev-parse --show-toplevel 2>/dev/null)" || die 2 "non sono in un repository git"
case ${1:-} in
  run)
    job=${2:-}; restart=1; force=0
    shift 2 2>/dev/null || true
    for a in "$@"; do
      case $a in --no-restart) restart=0 ;; --force) force=1 ;; *) die 2 "opzione sconosciuta: $a" ;; esac
    done
    run_job "$job" "$restart" "$force" ;;
  strata-start) strata_start ;;
  strata-stop) check_other_users; strata_stop ;;
  strata-status) strata_status ;;
  *) sed -n '2,26p' "$0"; exit 2 ;;
esac
