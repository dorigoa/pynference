#!/usr/bin/env bash
# job: S31-1
# timeout: 20
# purpose: S31 step 1, the new fused attention kernel. kernels.attn_verify
#   (T queries + the T rows they would write, against a read-only cache with the
#   ring position mask of 3.7) is checked against a vectorised torch reference on
#   small shapes and on the real per-rank Gemma-4-31B shapes: 16 query / 8 KV
#   heads of 256 with the 1024-slot ring (partially filled and wrapped), 16 query
#   / 2 KV heads of 512 with the 8192-slot full cache (tiny and 3000-key context).
#   tests/gpu/test_kernels.py runs too: this section only adds to kernels.py, and
#   the decode kernels must still be exact. Nothing outside $PYI_JOB_OUT is
#   written; no model file is touched.
set -uo pipefail
OUT="$PYI_JOB_OUT"
echo "== start $(date +%T)"

python -m pytest -q -rf --tb=short tests/gpu/test_attn_verify.py > "$OUT/attn-verify.log" 2>&1
RC=$?
echo "== tests/gpu/test_attn_verify.py exit $RC ($(date +%T))"
grep -E "^(FAILED|ERROR)" "$OUT/attn-verify.log" | head -n 40
tail -n 6 "$OUT/attn-verify.log"
grep -E "slowest|passed" "$OUT/attn-verify.log" | tail -n 6

python -m pytest -q -rf --tb=line tests/gpu/test_kernels.py > "$OUT/kernels.log" 2>&1
echo "== tests/gpu/test_kernels.py exit $? ($(date +%T))"
grep -E "^(FAILED|ERROR)" "$OUT/kernels.log" | head -n 20
tail -n 4 "$OUT/kernels.log"

uptime
ls -l "$OUT"
echo "== end $(date +%T)"
