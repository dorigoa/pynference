#!/usr/bin/env bash
# job: S41-1
# timeout: 60
# scopo: il PC resta identico dopo il backend: tests/gpu, canaro di Gemma, Qwen
set -uo pipefail
echo "== start $(date +%T)"
GEMMA_VERIFY_LEVEL=short python -m pytest -q tests/gpu 2>&1 | tail -n 30
echo "== tests/gpu exit ${PIPESTATUS[0]}"
scripts/regress.sh gemma4 2>&1 | grep -v -E "CCL_WARN|^W1" | tail -n 12
echo "== regress gemma4 exit ${PIPESTATUS[0]}"
scripts/regress.sh qwen35-27b 2>&1 | grep -v -E "CCL_WARN|^W1" | tail -n 12
echo "== regress qwen35-27b exit ${PIPESTATUS[0]}"
echo "== end $(date +%T)"