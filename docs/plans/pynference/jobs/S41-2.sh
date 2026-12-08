#!/usr/bin/env bash
# job: S41-2
# timeout: 60
# scopo: ri-esecuzione di S41-1 (rosso) dopo il fix di backend.pin:
# tests/gpu, canaro di Gemma, Qwen; più righe di log per diagnostica
set -uo pipefail
echo "== start $(date +%T)"
GEMMA_VERIFY_LEVEL=short python -m pytest -q tests/gpu 2>&1 | tail -n 80
echo "== tests/gpu exit ${PIPESTATUS[0]}"
scripts/regress.sh gemma4 2>&1 | grep -v -E "CCL_WARN|^W1" | tail -n 25
echo "== regress gemma4 exit ${PIPESTATUS[0]}"
scripts/regress.sh qwen35-27b 2>&1 | grep -v -E "CCL_WARN|^W1" | tail -n 25
echo "== regress qwen35-27b exit ${PIPESTATUS[0]}"
echo "== end $(date +%T)"