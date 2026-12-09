#!/usr/bin/env bash
# C19/C8 regression on this Mac: pynference (torch decode path) against the
# llama.cpp golden made on the SAME GGUF file (S40, tests/golden/<model>/).
# The Mac twin of scripts/regress.sh: one process (no torchrun), decode path
# torch by default, or fused (the Metal decode kernels, S45) as the optional
# second argument, perplexity on the GPL-3 text kept in tests/golden/text/.
# Run it inside scripts/mac.sh (the file is not executable on this checkout,
# hence /bin/bash), e.g.
#   scripts/mac.sh '/bin/bash scripts/regress_mac.sh gemma4-12b'
#   scripts/mac.sh '/bin/bash scripts/regress_mac.sh gemma4-12b fused'
#
# Two references per model (contract C19):
#   ref_*   the llama.cpp SYCL golden of the PC, on the same file (S40);
#   metal_* llama.cpp Metal on this Mac, generated here ONLY when missing and
#           then a fixed golden (regenerate by hand and on purpose, never to
#           make a run pass). The Mac limits are the max of C8's and 1.5x what
#           Metal itself shows over ref_*: compare_probs.py diff --strict
#           --noise applies them (printing every limit), the perplexity one is
#           applied here.
# Prints PASS or FAIL, exits 0 or 1. On a green torch run it saves
# ours_baseline.json / ours_ppl.txt into the golden folder; a fused run only
# feeds the checks (the torch golden stays). gemma4-q4 and
# qwen35-q4 are wired for S44.
#   usage: scripts/regress_mac.sh gemma4-12b|gemma4-q4|qwen35-q4 [torch|fused]
# Environment: LLAMA_BIN (default /opt/homebrew/bin, the Homebrew Metal build),
# REGRESS_MAC_PORT (port for the llama-server this script starts and stops).
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

case "${1:-}" in
  gemma4-12b) MODEL=/Volumes/Home/gguf/gemma-4-12b-it-UD-Q4_K_XL.gguf
              G=tests/golden/gemma4-12b ;;
  gemma4-q4)  MODEL=/Volumes/Home/Alvise/gguf/gemma-4-31B-it-qat-UD-Q4_K_XL.gguf
              G=tests/golden/gemma4-q4 ;;
  qwen35-q4)  MODEL=/Volumes/Home/Alvise/gguf/Qwen3.8-27B-Q4_0.gguf
              G=tests/golden/qwen35-q4 ;;
  *) echo "usage: scripts/regress_mac.sh gemma4-12b|gemma4-q4|qwen35-q4 [torch|fused]"; exit 2 ;;
esac
# Decode path (S45): torch by default (S43/S44 behaviour, the golden baseline),
# fused passes the Metal decode kernels to compare_probs.py ours.
DECODE=${2:-torch}
case "$DECODE" in
  torch|fused) ;;
  *) echo "usage: scripts/regress_mac.sh gemma4-12b|gemma4-q4|qwen35-q4 [torch|fused]"; exit 2 ;;
esac
echo "== regress_mac $1: decode mode $DECODE ($(date +%T))"
if [ ! -f "$MODEL" ] || [ ! -f "$G/ref_probs.json" ] || [ ! -f "$G/ref_ppl.txt" ]; then
  echo "FAIL: missing model or golden files"; exit 1
fi
TEXT=tests/golden/text/GPL-3
LLAMA_BIN=${LLAMA_BIN:-/opt/homebrew/bin}
OUT=$(mktemp -d /tmp/pynference-regress-mac-XXXX)
SERVER_PID=

# Stop only the llama-server this script started (never a process of anyone else).
stop_server() {
  [ -n "$SERVER_PID" ] || return 0
  kill "$SERVER_PID" 2>/dev/null
  wait "$SERVER_PID" 2>/dev/null
  SERVER_PID=
}
trap 'stop_server; rm -rf "$OUT"' EXIT

# bench/ scripts import the Gemma-only Tokenizer class; for the Qwen models the
# GGUF-aware factory (pynference.tokenizer.load_tokenizer, as in cli/server) is
# rebound at runtime instead - bench/ stays untouched (S17, same as regress.sh).
if [ "$1" = qwen35-q4 ]; then
  cat > "$OUT/run_bench.py" <<'PYEOF'
"""Run a bench/ script with load_tokenizer as its tokenizer factory (S17)."""
import os
import sys

sys.path.insert(0, os.getcwd())
from pynference.tokenizer import load_tokenizer  # noqa: E402

path, argv = sys.argv[1], sys.argv[2:]
# The caller passes a path ("bench/compare_probs.py"); __import__ needs a
# dotted module name ("bench.compare_probs").
module = path[:-3].replace("/", ".") if path.endswith(".py") else path.replace("/", ".")
mod = __import__(module, fromlist=["main"])
mod.Tokenizer = load_tokenizer
sys.argv = [path] + argv
mod.main()
PYEOF
  BENCH="$OUT/run_bench.py"
else
  BENCH=
fi
run_bench() {   # script path + args -> python [run_bench.py] script-path args...
  if [ -n "$BENCH" ]; then python "$BENCH" "$@"; else python "$@"; fi
}

free_port() {   # a TCP port of this Mac that nothing listens on (not 8000)
  python - <<'PYEOF'
import socket

for port in range(8123, 8173):
    s = socket.socket()
    try:
        s.bind(("127.0.0.1", port))
        s.close()
        print(port)
        break
    except OSError:
        s.close()
PYEOF
}

make_metal_reference() {   # the metal_* golden of C19, only if it is missing
  local missing="" f
  for f in metal_probs.json metal_ppl.txt metal_version.txt; do
    [ -f "$G/$f" ] || missing="$missing $f"
  done
  if [ -z "$missing" ]; then
    echo "== metal reference: $G has all three files, fixed golden (llama.cpp Metal)"
    return 0
  fi
  echo "== metal reference: generating$missing with llama.cpp Metal ($LLAMA_BIN)"
  if [ ! -x "$LLAMA_BIN/llama-server" ] || [ ! -x "$LLAMA_BIN/llama-perplexity" ]; then
    echo "FAIL: no llama.cpp for Metal in $LLAMA_BIN (plan 1.2 point 6); missing:$missing"
    return 1
  fi
  "$LLAMA_BIN/llama-server" --version > "$OUT/metal_version.txt" 2>&1 || {
    echo "FAIL: llama-server --version"; return 1; }
  local port=${REGRESS_MAC_PORT:-$(free_port)} i
  if [ -z "$port" ]; then echo "FAIL: no free TCP port for llama-server"; return 1; fi
  echo "== llama-server -m $MODEL -ngl 999 -c 4096 --host 127.0.0.1 --port $port"
  "$LLAMA_BIN/llama-server" -m "$MODEL" -ngl 999 -c 4096 --host 127.0.0.1 --port "$port" \
      > "$OUT/llama-server.log" 2>&1 &
  SERVER_PID=$!
  for i in $(seq 1 300); do   # the model has to load into the Metal backend
    kill -0 "$SERVER_PID" 2>/dev/null || break
    curl -sf -o /dev/null "http://127.0.0.1:$port/health" && break
    sleep 1
  done
  if ! curl -sf -o /dev/null "http://127.0.0.1:$port/health"; then
    echo "FAIL: llama-server is not answering (not enough memory? another model is running?)"
    tail -n 20 "$OUT/llama-server.log"
    return 1
  fi
  echo "== metal_probs.json: compare_probs fetch from the Metal server"
  run_bench bench/compare_probs.py fetch --url "http://127.0.0.1:$port" -m "$MODEL" \
      -o "$OUT/metal_probs.json" || { echo "FAIL: compare_probs fetch"; return 1; }
  stop_server
  echo "== metal_ppl.txt: llama-perplexity -c 512 -b 512 --chunks 8 -ngl 999"
  "$LLAMA_BIN/llama-perplexity" -m "$MODEL" -f "$TEXT" -c 512 -b 512 --chunks 8 -ngl 999 \
      > "$OUT/metal_ppl.log" 2>&1 || { echo "FAIL: llama-perplexity"; tail -n 20 "$OUT/metal_ppl.log"; return 1; }
  grep -E "Final estimate" "$OUT/metal_ppl.log" | tail -n 1 > "$OUT/metal_ppl.txt"
  if [ ! -s "$OUT/metal_ppl.txt" ]; then echo "FAIL: no PPL line in the llama-perplexity log"; return 1; fi
  cat "$OUT/metal_ppl.txt"
  cp "$OUT/metal_probs.json" "$OUT/metal_ppl.txt" "$OUT/metal_version.txt" "$G/" || return 1
  echo "== saved $G/metal_probs.json, $G/metal_ppl.txt, $G/metal_version.txt (commit them)"
  return 0
}

make_metal_reference || exit 1

echo "== regress_mac $1: ours --ref ($DECODE) $(date +%T)"
run_bench bench/compare_probs.py ours --ref "$G/ref_probs.json" -m "$MODEL" \
    --decode "$DECODE" -o "$OUT/ours_now.json"
rc=$?
echo "== ours exit $rc ($(date +%T))"
[ "$rc" -eq 0 ] || { echo "FAIL: compare_probs ours exited $rc"; exit 1; }

echo "== regress_mac $1: ppl $(date +%T)"
run_bench bench/ppl.py -m "$MODEL" -f "$TEXT" -c 512 --chunks 8 > "$OUT/ppl.log" 2>&1
rc=$?
echo "== ppl exit $rc ($(date +%T))"
grep -E "Final estimate" "$OUT/ppl.log" | tail -n 1
[ "$rc" -eq 0 ] || { echo "FAIL: ppl exited $rc"; exit 1; }

echo "== regress_mac $1: C8 (C19, limits vs llama.cpp Metal) and perplexity vs the golden"
python - "$G" "$OUT" <<'PYEOF'
import re, subprocess, sys

golden, out = sys.argv[1], sys.argv[2]

# C8 on the Mac: bench/compare_probs.py applies the C19 limits itself (every
# C8 limit or 1.5x llama.cpp Metal's own spread, printed line by line).
r = subprocess.run([sys.executable, "bench/compare_probs.py", "diff",
                    f"{golden}/ref_probs.json", f"{out}/ours_now.json",
                    "--strict", "--noise", f"{golden}/metal_probs.json"],
                   capture_output=True, text=True)
sys.stdout.write(r.stdout)
sys.stderr.write(r.stderr)
c8_ok = r.returncode == 0

pp = re.compile(r"PPL = ([0-9.]+)")
ref_ppl = float(pp.search(open(f"{golden}/ref_ppl.txt").read()).group(1))
now_ppl = float(pp.search(open(f"{out}/ppl.log").read()).group(1))
metal_ppl = float(pp.search(open(f"{golden}/metal_ppl.txt").read()).group(1))
rel = abs(now_ppl - ref_ppl) / ref_ppl
noise = abs(metal_ppl - ref_ppl) / ref_ppl
# C19 limits (owner decision 2026-12-09): C8's 1%, 1.5x what Metal itself is
# off by, and at least 5% when the golden perplexity is >= 100 (on the Gemmas
# the GPL-3 perplexity is chaotic and one Metal sample cannot set the noise).
terms = [("1% (C8)", 1e-2), (f"{1.5 * noise * 100:.3f}% (1.5x Metal noise)", 1.5 * noise)]
if ref_ppl >= 100:
    terms.append(("5% (C19, golden >= 100)", 5e-2))
limit = max(v for _, v in terms)
decided = next(name for name, v in terms if v == limit)
print(f"ppl: golden {ref_ppl:.4f}, ours {now_ppl:.4f} (rel diff {rel * 100:.3f}%), "
      f"llama.cpp Metal {metal_ppl:.4f} ({noise * 100:.3f}%); limit {limit * 100:.3f}% "
      f"decided by {decided}")
ppl_ok = rel <= limit

if c8_ok and ppl_ok:
    print("PASS")
    sys.exit(0)
if not c8_ok:
    print("FAIL: C8")
if not ppl_ok:
    print("FAIL: perplexity")
sys.exit(1)
PYEOF
rc=$?
[ "$rc" -eq 0 ] || exit 1

# Green torch run: keep today's numbers as the Mac baseline for the next run.
# A fused run does not touch the golden (the torch baseline stays, S45).
if [ "$DECODE" = torch ]; then
  cp "$OUT/ours_now.json" "$G/ours_baseline.json"
  cp "$OUT/ppl.log" "$G/ours_ppl.txt"
  echo "saved $G/ours_baseline.json and $G/ours_ppl.txt"
fi
echo "PASS"
exit 0