"""S34 step 2: the fused + captured `Gemma4MTP.step` of the MTP drafter, with the real
Gemma-4-31B weights and its real nextn head, on the two GPUs (tensor-parallel: a worker
under torchrun, like tests/gpu/test_gemma_verify.py).

`MTP_STEP_LEVEL` picks the battery the worker runs. Unlike S31/S32 the default here is
`short` (one depth 128, a chain of 3, 3 draft+verify cycles, no timings), so the whole
`pytest tests/gpu` suite stays cheap without the job having to remember to export anything;
`full` (depths 128 and 512, chains of 6, 8 cycles, and the median step/draft time of each
of the three paths) is what job S34-2 exports. See the worker's docstring for what each
group gates.

Run only inside a GPU job (2.4); skipped when the GPUs or either GGUF are missing.
"""
import os
import subprocess
import sys

import pytest
import torch

if not hasattr(torch, "xpu") or torch.xpu.device_count() == 0:
    pytest.skip("no XPU device available", allow_module_level=True)

MODEL = os.environ.get("GEMMA_GGUF", "/nvme/gguf/gemma-4/gemma-4-31B-it-Q8_0.gguf")
HEAD = os.environ.get("GEMMA_MTP_GGUF", "/nvme/gguf/gemma-4/mtp-gemma-4-31B-it-Q8_0.gguf")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WORKER = os.path.join(ROOT, "tests", "gpu", "_mtp_step_worker.py")


def test_mtp_step_fused_and_graph():
    for p in (MODEL, HEAD):
        if not os.path.exists(p):
            pytest.skip(f"{p} not present")
    r = subprocess.run(
        [sys.executable, "-m", "torch.distributed.run", "--standalone",
         "--nproc_per_node=2", WORKER],
        cwd=ROOT, capture_output=True, text=True, timeout=5400,
        env={**os.environ, "GEMMA_GGUF": MODEL, "GEMMA_MTP_GGUF": HEAD})
    out = r.stdout + "\n" + r.stderr
    # the level_zero/CCL backend of this machine dies *or hangs* on a collective now and
    # then (jobs S31-2, S31-4, S31-6), and a drafter step is 25 collectives per step: a red
    # that carries one of these signatures says "rerun", not "the fused step is wrong". The
    # worker's own watchdog prints "Timeout (h:mm:ss)!" with the stacks of both ranks.
    backend = ("UR_RESULT_ERROR_OUT_OF_RESOURCES" in out
               or "caught std::exception" in out
               or "Timeout (" in out)
    if r.returncode != 0 and backend:
        # The tail goes into the message: a hang is only diagnosable from the watchdog's
        # stacks, and a job that fails here would otherwise leave the log with this test's
        # source lines and nothing else (job S34-2).
        pytest.fail("the oneCCL/level_zero backend failed or hung on a collective "
                    "(OUT_OF_RESOURCES / watchdog Timeout): not the drafter's step -- rerun "
                    f"the battery (nothing was measured)\n--- worker tail ---\n{out[-5000:]}")
    assert "STEP reference (torch)" in out, out[-6000:]     # the battery really ran
    assert "DRAFT cycle 0" in out, out[-6000:]
    assert "ALL OK" in out and r.returncode == 0, out[-6000:]
