"""S35 step 3: `Qwen35.verify` + `rollback` with the real Qwen3.8-27B weights, on the two
GPUs (tensor-parallel: a worker under torchrun, like tests/gpu/test_gemma_verify.py).

`QWEN_VERIFY_LEVEL` picks the battery the worker runs: `full` (the card's four lengths, 5 /
100 / 1000 / 3000 tokens, 8 verify+rollback rounds each with T = 2/4/8 and a random
acceptance point; the first step after the rollback against the `decode` it replaces, C12;
the states and the conv histories against the decode chain; the hidden KV rows poisoned; the
32 free steps of both paths after the rounds; the cost of `verify` and `rollback`) is what
the job runs on its own, `short` (one length, 3 rounds, no timings) keeps the whole
`pytest tests/gpu` suite cheap. The job exports `QWEN_VERIFY_LEVEL=short` for the suite.

Run only inside a GPU job (2.4); skipped when the GPUs or the GGUF are missing.
"""
import os
import subprocess
import sys

import pytest
import torch

if not hasattr(torch, "xpu") or torch.xpu.device_count() == 0:
    pytest.skip("no XPU device available", allow_module_level=True)

MODEL = os.environ.get("QWEN_GGUF", "/nvme/gguf/qwen3.8/Qwen3.8-27B-Q8_0.gguf")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WORKER = os.path.join(ROOT, "tests", "gpu", "_qwen35_rollback_worker.py")


def test_qwen35_rollback():
    if not os.path.exists(MODEL):
        pytest.skip(f"{MODEL} not present")
    r = subprocess.run(
        [sys.executable, "-m", "torch.distributed.run", "--standalone",
         "--nproc_per_node=2", WORKER],
        cwd=ROOT, capture_output=True, text=True, timeout=5400,
        env={**os.environ, "QWEN_GGUF": MODEL})
    out = r.stdout + "\n" + r.stderr
    # the level_zero/CCL backend of this machine dies *or hangs* on a collective now and
    # then (jobs S31-2/S31-4/S31-6, and the Gemma verify battery four times over): say so
    # rather than report a rollback red for a run that never measured anything. The worker's
    # own watchdog prints "Timeout (h:mm:ss)!" with the stacks.
    backend = ("UR_RESULT_ERROR_OUT_OF_RESOURCES" in out
               or "onecclAllGather] caught std::exception" in out
               or "Timeout (" in out)
    if r.returncode != 0 and backend:
        pytest.fail("the oneCCL/level_zero backend failed or hung on a collective "
                    "(OUT_OF_RESOURCES / watchdog Timeout): not verify/rollback -- rerun "
                    "the battery (nothing was measured)")
    assert "RES len=" in out, out[-6000:]
    assert "ALL OK" in out and r.returncode == 0, out[-6000:]
