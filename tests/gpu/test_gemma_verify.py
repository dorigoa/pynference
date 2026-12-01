"""S31 step 4: `Gemma4.verify` + `rollback` with the real Gemma-4-31B weights, on the
two GPUs (tensor-parallel: a worker under torchrun, like tests/gpu/test_gptoss_attn0.py).

`GEMMA_VERIFY_LEVEL` picks the battery the worker runs: `full` (lengths 5, 500, 1000,
1020, 1023, 1024, 1500; 20 verify+rollback rounds each; the 32 steps after the rollback
against a model that only got the kept tokens, C12; the cost of `verify` for T = 2, 4, 8)
is what the job runs on its own, `short` (one length, 3 rounds) keeps the whole
`pytest tests/gpu` suite cheap. The job exports `GEMMA_VERIFY_LEVEL=short` for the suite.

Run only inside a GPU job (2.4); skipped when the GPUs or the GGUF are missing.
"""
import os
import subprocess
import sys

import pytest
import torch

if not hasattr(torch, "xpu") or torch.xpu.device_count() == 0:
    pytest.skip("no XPU device available", allow_module_level=True)

MODEL = os.environ.get("GEMMA_GGUF", "/nvme/gguf/gemma-4/gemma-4-31B-it-Q8_0.gguf")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WORKER = os.path.join(ROOT, "tests", "gpu", "_gemma_verify_worker.py")


def test_gemma_verify_rollback():
    if not os.path.exists(MODEL):
        pytest.skip(f"{MODEL} not present")
    r = subprocess.run(
        [sys.executable, "-m", "torch.distributed.run", "--standalone",
         "--nproc_per_node=2", WORKER],
        cwd=ROOT, capture_output=True, text=True, timeout=5400,
        env={**os.environ, "GEMMA_GGUF": MODEL})
    out = r.stdout + "\n" + r.stderr
    # the level_zero/CCL backend of this machine dies on a collective now and then (jobs
    # S31-2 and S31-4 both lost the battery to it inside the first minute, at the first
    # all_gather). Say so, rather than report a C12 red for a crash that never measured
    # anything: the job retries it, and a red here then means "rerun", not "verify is wrong".
    if r.returncode != 0 and ("UR_RESULT_ERROR_OUT_OF_RESOURCES" in out
                             or "onecclAllGather] caught std::exception" in out):
        pytest.fail("oneCCL/level_zero failed a collective (OUT_OF_RESOURCES): the backend, "
                    "not verify/rollback -- rerun the battery (nothing was measured)")
    assert "RES len=" in out, out[-6000:]
    assert "ALL OK" in out and r.returncode == 0, out[-6000:]
