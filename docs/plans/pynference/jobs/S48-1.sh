#!/usr/bin/env bash
# job: S48-1
# timeout: 60
# scopo: verifica finale del PC (S48 passo 3) dopo tutto il piano 3 e dopo le
#   modifiche di S48 a pynference/cli.py (--decode sul Mac come nel server,
#   --spec auto = off su MPS): tests/gpu, canaro di Gemma (C10) e regressione
#   qwen35-27b, come S45-1/S47-1.
set -uo pipefail
echo "== start $(date +%T)"

echo "== tests/gpu"
GEMMA_VERIFY_LEVEL=short python -m pytest -q tests/gpu 2>&1 | tail -n 80
echo "== tests/gpu exit ${PIPESTATUS[0]}"

echo "== regress gemma4"
scripts/regress.sh gemma4 2>&1 | grep -v -E "CCL_WARN|^W1" | tail -n 25
echo "== regress gemma4 exit ${PIPESTATUS[0]}"

echo "== regress qwen35-27b"
scripts/regress.sh qwen35-27b 2>&1 | grep -v -E "CCL_WARN|^W1" | tail -n 25
echo "== regress qwen35-27b exit ${PIPESTATUS[0]}"

echo "== end $(date +%T)"
