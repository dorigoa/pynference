#!/usr/bin/env python3
"""llama-server del PC per le finestre GPU (lo usa gpu-window.sh).

Gira sul PC: gpu-window.sh lo passa a `ssh ubuntu python3 - COMANDO PORTA`.
Il server dell'utente è il llama-server in ascolto sulla porta di
ANTHROPIC_BASE_URL (non quello dei job, `--alias pynference-ref`).
Prima di fermarlo ne salva riga di comando, ambiente e directory in
~/.cache/pynference-llm/, così lo riavvia identico, comunque l'utente lo abbia
lanciato (run-model.sh, run-qwen4.sh, a mano).

  find PORTA    pid del server sulla porta (uno per riga); exit 1 se non c'è
  save PORTA    salva lo stato del server in esecuzione
  stop PORTA    salva lo stato, SIGTERM, aspetta fino a 90 s, poi SIGKILL
  start         riavvia il server salvato, staccato; stampa il log (solo con
                PYI_LLM_START=replay; di norma gpu-window.sh usa run-model.sh)
  has-state     exit 0 se c'è uno stato salvato
"""

import os
import signal
import subprocess
import sys
import time

STATE = os.path.expanduser("~/.cache/pynference-llm")


def procs(port):
    out = []
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                args = [a.decode(errors="replace") for a in f.read().split(b"\0") if a]
        except OSError:
            continue
        if not args or os.path.basename(args[0]) != "llama-server":
            continue
        if "pynference-ref" in args:
            continue
        if any(a == "--port" and i + 1 < len(args) and args[i + 1] == port
               for i, a in enumerate(args)):
            out.append(int(pid))
    return sorted(out)


def save(pid):
    os.makedirs(STATE, mode=0o700, exist_ok=True)
    for name in ("cmdline", "environ"):
        with open(f"/proc/{pid}/{name}", "rb") as f:
            data = f.read()
        path = os.path.join(STATE, name)
        with open(path + ".tmp", "wb") as f:
            f.write(data)
        os.chmod(path + ".tmp", 0o600)
        os.replace(path + ".tmp", path)
    with open(os.path.join(STATE, "cwd"), "w") as f:
        f.write(os.readlink(f"/proc/{pid}/cwd"))


def alive(pids):
    return [p for p in pids if os.path.exists(f"/proc/{p}")]


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    port = sys.argv[2] if len(sys.argv) > 2 else ""
    if cmd == "find":
        pids = procs(port)
        if pids:
            print("\n".join(map(str, pids)))
        return 0 if pids else 1
    if cmd == "save":
        pids = procs(port)
        if not pids:
            return 1
        save(pids[0])
        return 0
    if cmd == "stop":
        pids = procs(port)
        if not pids:
            return 0
        save(pids[0])
        for p in pids:
            os.kill(p, signal.SIGTERM)
        for _ in range(90):
            if not alive(pids):
                return 0
            time.sleep(1)
        for p in alive(pids):
            os.kill(p, signal.SIGKILL)
        time.sleep(3)
        return 1 if alive(pids) else 0
    if cmd == "has-state":
        return 0 if os.path.exists(os.path.join(STATE, "cmdline")) else 1
    if cmd == "start":
        with open(os.path.join(STATE, "cmdline"), "rb") as f:
            args = [a.decode() for a in f.read().split(b"\0") if a]
        with open(os.path.join(STATE, "environ"), "rb") as f:
            env = dict(e.decode(errors="replace").split("=", 1)
                       for e in f.read().split(b"\0") if b"=" in e)
        with open(os.path.join(STATE, "cwd")) as f:
            cwd = f.read().strip()
        if not os.path.isdir(cwd):
            cwd = os.path.expanduser("~")
        log = os.path.join(cwd, time.strftime("llama-server-%Y%m%d-%H%M%S.log"))
        with open(log, "ab") as out:
            subprocess.Popen(args, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                             stdout=out, stderr=subprocess.STDOUT,
                             start_new_session=True)
        print(log)
        return 0
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
