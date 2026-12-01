#!/usr/bin/env bash
# job: S30-1
# timeout: 45
# purpose: the only GPU job of S30, a canary: everything this section adds
#   (contract C13/C14 loop, n-gram drafter, k controller) is CPU-side and is
#   covered by tests/cpu, so the job just proves the GPU side did not move.
#   Order: Gemma regression (C10) on the cold machine, second try only if the
#   first is red -> the whole GPU suite -> the regression again, so the report
#   has a PASS pair inside one window (the GPU suite leaves the device warm).
#   Nothing is written outside $PYI_JOB_OUT; no model file is touched.
set -uo pipefail
OUT="$PYI_JOB_OUT"
echo "== start $(date +%T)"

# 1. Gemma regression (C10)
scripts/regress.sh gemma4 > "$OUT/canary1.log" 2>&1; RC=$?
echo "== canary gemma4 try1 exit $RC ($(date +%T))"
grep -vE "CCL_WARN|^W1" "$OUT/canary1.log" | tail -n 14
if [ $RC -ne 0 ]; then
  scripts/regress.sh gemma4 > "$OUT/canary2.log" 2>&1; RC2=$?
  echo "== canary gemma4 try2 exit $RC2 ($(date +%T))"
  grep -vE "CCL_WARN|^W1" "$OUT/canary2.log" | tail -n 14
fi

# 2. GPU suite
python -m pytest -q -rf --tb=line tests/gpu > "$OUT/pytest-gpu.log" 2>&1; RC=$?
echo "== tests/gpu exit $RC ($(date +%T))"
grep -E "^(FAILED|ERROR)" "$OUT/pytest-gpu.log" | head -n 40
tail -n 4 "$OUT/pytest-gpu.log"

# 3. regression again, with the GPU used by the suite just before
scripts/regress.sh gemma4 > "$OUT/canary-after-pytest.log" 2>&1
echo "== canary gemma4 after pytest exit $? ($(date +%T))"
grep -vE "CCL_WARN|^W1" "$OUT/canary-after-pytest.log" | tail -n 14

uptime
ls -l "$OUT"
echo "== end $(date +%T)"
