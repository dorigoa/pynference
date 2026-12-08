#!/usr/bin/env bash
# job: S40-1
# timeout: 120
# scopo: golden dei tre modelli del Mac (Gemma-4-12B, Gemma-4-31B Q4_0, Qwen3.8-27B Q4_0)
#   sul file del PC, con llama.cpp come unico motore: ref_probs.json (compare_probs.py
#   fetch, prompt di PROMPTS; per Qwen il tokenizer e' load_tokenizer come regress.sh),
#   ref_ppl.txt (llama_ref.sh ppl), tokens.json/template.json (llama_golden.py), e una
#   copia di /usr/share/common-licenses/GPL-3 per la perplexity sul Mac.
#   Nessun modello pynference in questo job: le referenze le produce solo llama.cpp.
set -uo pipefail
echo "== start $(date +%T)"
T=docs/plans/pynference/tools/llama_ref.sh
OUT=${PYI_JOB_OUT:?}
mkdir -p "$OUT/gemma4-12b" "$OUT/gemma4-q4" "$OUT/qwen35-q4"
cp /usr/share/common-licenses/GPL-3 "$OUT/GPL-3" && echo "== GPL-3 copied"

# wrapper per i modelli non-Gemma: Tokenizer -> load_tokenizer (come regress.sh, S17)
cat > /tmp/pynference-s40-run_bench.py <<'PYEOF'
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

rc_all=0
run_model() {
  name=$1; model=$2; dir=$3; wrapper=${4:-}
  echo "== $name: server-start $(date +%T)"
  $T server-start "$model" 8091
  rc=$?
  echo "== $name: server-start exit $rc"
  if [ $rc -eq 0 ]; then
    grep -i -m 4 "VRAM\|buffer size\|model size\|offloaded" "$OUT/llama-server-8091.log" | tail -n 4 || true
    echo "== $name: golden llama_golden.py $(date +%T)"
    python bench/llama_golden.py --url http://127.0.0.1:8091 --out "$OUT/$dir"
    echo "== $name: golden exit $?"
    echo "== $name: fetch compare_probs.py $(date +%T)"
    if [ -n "$wrapper" ]; then
      python /tmp/pynference-s40-run_bench.py bench.compare_probs fetch \
        --url http://127.0.0.1:8091 -m "$model" -o "$OUT/$dir/ref_probs.json"
    else
      python bench/compare_probs.py fetch \
        --url http://127.0.0.1:8091 -m "$model" -o "$OUT/$dir/ref_probs.json"
    fi
    echo "== $name: fetch exit $?"
    echo "== $name: ppl $(date +%T)"
    $T ppl "$model" "$OUT/$dir/ref_ppl.log"
    echo "== $name: ppl exit $?"
    grep "Final estimate" "$OUT/$dir/ref_ppl.log" > "$OUT/$dir/ref_ppl.txt" \
      || { echo "== $name: no Final estimate line"; rc_all=1; }
  else
    rc_all=1
  fi
  echo "== $name: server-stop $(date +%T)"
  $T server-stop 8091
  echo "== $name: server-stop exit $?"
}

run_model gemma4-12b /nvme/gguf/gemma-4/gemma-4-12b-it-UD-Q4_K_XL.gguf gemma4-12b
run_model gemma4-q4  /nvme/gguf/gemma-4/gemma-4-31B-it-qat-UD-Q4_K_XL.gguf gemma4-q4
run_model qwen35-q4  /nvme/gguf/qwen3.8/Qwen3.8-27B-Q4_0.gguf qwen35-q4 wrapper

echo "== summary rc_all=$rc_all"
ls -lR "$OUT"
echo "== end $(date +%T)"
exit $rc_all