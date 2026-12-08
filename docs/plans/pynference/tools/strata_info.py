"""Which Strata is running on the PC, and how to start it again.

Runs on the PC (run-sections.sh passes it to `python3 -` over ssh). It looks for
Strata's server process (`python -m serve.server ...` started by `strata
launch`, or `serve/server.py --engine ...`) and prints one JSON line:

  {"running": true, "name": "ud-q6_k_xl-768k", "url": "http://192.168.1.200:8000",
   "ctx": 786432, "launch": "strata launch --model ud-q6_k_xl ... --no-tui"}

url: where the server listens, as seen from the PC (0.0.0.0 -> 127.0.0.1).
ctx: the context of the launch (its saved choices), else the server's
max_context from /health, else null.
launch: the `strata launch` line that gives the same server, rebuilt by
Strata's own flags_text() from the launch's saved choices
(~/.local/state/strata/launch/NAME.choices.json), with --no-api-key when the
launch had no key and --no-tui; null when there are no saved choices (a server
started by the desktop app or by an install script).

When no Strata server is running it describes the most recent `strata
launch` instead (the newest NAME.choices.json), with "running": false, so the
runner can start that one; exit 1 with no output when there is none either.
"""
import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

STRATA = Path.home() / ".local/share/strata"
CONTROL = STRATA / "components/control"
LAUNCH_DIR = Path.home() / ".local/state/strata/launch"

FLAGS = r"""
import json, sys
from strata_cli.launch import settings as S
s = S.LaunchSettings.from_dict(json.load(open(sys.argv[1], encoding="utf-8")))
line = S.flags_text(s)
if s.access != "local" and s.no_key and not s.api_key:
    line += " --no-api-key"
print(line + " --no-tui")
"""


def servers():
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            argv = Path("/proc", pid, "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        argv = [a.decode("utf-8", "replace") for a in argv if a]
        if len(argv) < 2 or "/components/control/" not in argv[0]:
            continue
        if argv[1:3] == ["-m", "serve.server"] or (argv[1].endswith("/serve/server.py") and "--engine" in argv):
            yield argv


def opt(argv, name):
    if name in argv and argv.index(name) + 1 < len(argv):
        return argv[argv.index(name) + 1]
    return None


def flags(python, control, choices):
    r = subprocess.run([python, "-c", FLAGS, str(choices)], cwd=control,
                       capture_output=True, text=True, timeout=60)
    out = r.stdout.strip()
    if r.returncode == 0 and out.startswith("strata launch"):
        return out.splitlines()[-1]
    return None


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def main():
    found = list(servers())
    if found:
        argv = found[0]
        host = opt(argv, "--host") or "127.0.0.1"
        port = opt(argv, "--port") or "8080"
        config = Path(opt(argv, "--config") or "")
        name = config.stem if config.name else None
        python = argv[0]
        control = Path(python).parents[2]      # .../components/control/VERSION/python/bin/python3.12
        choices = config.with_name(config.stem + ".choices.json") if config.name else None
    else:
        # nothing running: the most recent `strata launch` (its saved choices)
        found = sorted(LAUNCH_DIR.glob("*.choices.json"), key=lambda p: p.stat().st_mtime) if LAUNCH_DIR.is_dir() else []
        if not found:
            sys.exit(1)
        choices = found[-1]
        name = choices.name[:-len(".choices.json")]
        d = read_json(choices)
        host = d.get("listen") if d.get("access") == "address" and d.get("listen") else "127.0.0.1"
        port = str(d.get("port") or 8080)
        active = read_json(CONTROL / "active.json").get("folder")
        if not active:
            sys.exit(1)
        control = CONTROL / active
        python = str(control / "python/bin/python3.12")
    if host in ("0.0.0.0", "::", ""):
        host = "127.0.0.1"
    url = "http://%s:%s" % (host, port)

    ctx = None
    launch = None
    if choices and choices.is_file():
        ctx = read_json(choices).get("context")
        launch = flags(python, control, choices)
    if not ctx and found and isinstance(found[0], list):
        try:
            with urllib.request.urlopen(url + "/health", timeout=5) as f:
                ctx = json.load(f).get("max_context") or None
        except Exception:                      # noqa: BLE001 - still loading, or not HTTP yet
            pass
    print(json.dumps({"running": isinstance(found[0], list), "name": name, "url": url,
                      "ctx": ctx, "launch": launch}))


main()
