#!/usr/bin/env bash
# job: S47-1
# timeout: 60
# scopo: il PC resta identico dopo S47 (codice condiviso): dispatch MPS in testa
#   ai kernel pubblici (pynference/kernels.py: attn_verify; pynference/deltanet.py:
#   verify/conv_rebuild) — come S45-1. tests/gpu, canaro di Gemma (C10) e
#   regressione qwen35-27b (deltanet.py toccato anche lui, come in S44-1/S45-1).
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