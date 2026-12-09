#!/usr/bin/env bash
# C19/C8 regression on this Mac: pynference (torch decode path) against the
# llama.cpp golden made on the SAME GGUF file (S40, tests/golden/<model>/).
# The Mac twin of scripts/regress.sh: one process (no torchrun), --decode torch
# (no fused/graph kernels on MPS until S45), perplexity on the GPL-3 text kept
# in tests/golden/text/. Run it inside scripts/mac.sh (the file is not
# executable on this checkout, hence /bin/bash), e.g.
#   scripts/mac.sh '/bin/bash scripts/regress_mac.sh gemma4-12b'
# Prints PASS or FAIL for C8 (compare_probs diff --strict) and for the
# perplexity (within 1% of the reference, C8), exits 0 or 1. On a green run it
# saves ours_baseline.json / ours_ppl.txt into the golden folder for the next
# self-consistency check. gemma4-q4 and qwen35-q4 are wired for S44.
#   usage: scripts/regress_mac.sh gemma4-12b|gemma4-q4|qwen35-q4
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
  *) echo "usage: scripts/regress_mac.sh gemma4-12b|gemma4-q4|qwen35-q4"; exit 2 ;;
esac
if [ ! -f "$MODEL" ] || [ ! -f "$G/ref_probs.json" ] || [ ! -f "$G/ref_ppl.txt" ]; then
  echo "FAIL: missing model or golden files"; exit 1
fi
TEXT=tests/golden/text/GPL-3
OUT=$(mktemp -d /tmp/pynference-regress-mac-XXXX)
trap 'rm -rf "$OUT"' EXIT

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

module, argv = sys.argv[1], sys.argv[2:]
mod = __import__(module, fromlist=["main"])
mod.Tokenizer = load_tokenizer
sys.argv = [module] + argv
mod.main()
PYEOF
  BENCH="$OUT/run_bench.py"
else
  BENCH=
fi
run_bench() {   # script path + args -> python [run_bench.py] script-path args...
  if [ -n "$BENCH" ]; then python "$BENCH" "$@"; else python "$@"; fi
}

echo "== regress_mac $1: ours --ref (torch) $(date +%T)"
run_bench bench/compare_probs.py ours --ref "$G/ref_probs.json" -m "$MODEL" \
    --decode torch -o "$OUT/ours_now.json"
rc=$?
echo "== ours exit $rc ($(date +%T))"
[ "$rc" -eq 0 ] || { echo "FAIL: compare_probs ours exited $rc"; exit 1; }

echo "== regress_mac $1: ppl $(date +%T)"
run_bench bench/ppl.py -m "$MODEL" -f "$TEXT" -c 512 --chunks 8 > "$OUT/ppl.log" 2>&1
rc=$?
echo "== ppl exit $rc ($(date +%T))"
grep -E "Final estimate" "$OUT/ppl.log" | tail -n 1
[ "$rc" -eq 0 ] || { echo "FAIL: ppl exited $rc"; exit 1; }

echo "== regress_mac $1: C8 and perplexity vs the golden"
python - "$G" "$OUT" <<'PYEOF'
import json, re, subprocess, sys

golden, out = sys.argv[1], sys.argv[2]

# C8 (contract): greedy identity, near-tie and partial-KL limits, applied by
# bench/compare_probs.py diff --strict itself (same thresholds as everywhere).
r = subprocess.run([sys.executable, "bench/compare_probs.py", "diff",
                    f"{golden}/ref_probs.json", f"{out}/ours_now.json", "--strict"],
                   capture_output=True, text=True)
sys.stdout.write(r.stdout)
c8_ok = r.returncode == 0

pp = re.compile(r"PPL = ([0-9.]+)")
ref_ppl = float(pp.search(open(f"{golden}/ref_ppl.txt").read()).group(1))
now_ppl = float(pp.search(open(f"{out}/ppl.log").read()).group(1))
rel = abs(now_ppl - ref_ppl) / ref_ppl
print(f"ppl: reference {ref_ppl:.4f}, ours {now_ppl:.4f}, rel diff {rel * 100:.3f}% (limit 1%)")
ppl_ok = rel <= 1e-2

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

# Green: keep today's numbers as the Mac baseline for the next run.
cp "$OUT/ours_now.json" "$G/ours_baseline.json"
cp "$OUT/ppl.log" "$G/ours_ppl.txt"
echo "saved $G/ours_baseline.json and $G/ours_ppl.txt"
echo "PASS"
exit 0