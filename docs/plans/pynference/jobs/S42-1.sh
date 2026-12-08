#!/usr/bin/env bash
# job: S42-1
# timeout: 60
# scopo: il PC resta identico dopo i caricatori MPS di S42 (codice condiviso):
#   tests/gpu, canaro di Gemma (C10), regressione qwen35-27b. Modello di
#   Appendice B, code più lunghe di S41-4 (80/25) per la diagnostica.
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