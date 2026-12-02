"""S32 step 4: the captured `verify` of the real Gemma-4-31B on the two GPUs, against the
eager body of the same model (tensor-parallel: a worker under torchrun, like
tests/gpu/test_gemma_verify.py).

What the worker answers: which widths get a graph and when (`CAPTURE`), that a replay's rows
are a buffer the next replay rewrites (`STATIC`), C12 between the graph and the eager body on
the same state -- the block's rows *and* the 32 decode steps over the `rollback` -- (`RES`),
and the time one `verify` + `rollback` costs per T, graph and eager (`TIME`).

`GEMMA_VERIFY_LEVEL` picks the battery: `full` (lengths 5, 1020, 1023, 1024, 1500; the three
cases T2/graph2, T3/graph3, T2/graph3-with-padding; 32 steps; the timings) is what the job
runs on its own, `short` (one length, two cases, 8 steps, no timings) keeps the whole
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
LEVEL = os.environ.get("GEMMA_VERIFY_LEVEL", "full")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WORKER = os.path.join(ROOT, "tests", "gpu", "_gemma_verify_graph_worker.py")


def test_gemma_verify_graph():
    if not os.path.exists(MODEL):
        pytest.skip(f"{MODEL} not present")
    r = subprocess.run(
        [sys.executable, "-m", "torch.distributed.run", "--standalone",
         "--nproc_per_node=2", WORKER],
        cwd=ROOT, capture_output=True, text=True, timeout=5400,
        env={**os.environ, "GEMMA_GGUF": MODEL, "GEMMA_VERIFY_LEVEL": LEVEL})
    out = r.stdout + "\n" + r.stderr
    # the level_zero/CCL backend of this machine dies *or hangs* on a collective now and then
    # (jobs S31-2, S31-4, S31-6). A graph capture is one more thing that can hang, and a red
    # here must not be read as "the graph is wrong" when nothing was measured: the job retries.
    backend = ("UR_RESULT_ERROR_OUT_OF_RESOURCES" in out
               or "onecclAllGather] caught std::exception" in out
               or "Timeout (" in out)
    if r.returncode != 0 and backend:
        pytest.fail("the oneCCL/level_zero backend failed or hung on a collective or a capture"
                    " (OUT_OF_RESOURCES / watchdog Timeout): not the graph -- rerun the battery"
                    " (nothing was measured)")
    assert "CAPTURE T=" in out, out[-6000:]
    assert "STATIC " in out, out[-6000:]
    assert "RES len=" in out, out[-6000:]
    if LEVEL == "full":
        assert "TIME T=" in out, out[-6000:]
    assert "ALL OK" in out and r.returncode == 0, out[-6000:]
