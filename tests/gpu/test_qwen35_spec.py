"""S36 step 4: the speculative **loop** with the real Qwen3.8-27B weights, on the two GPUs
(tensor-parallel: a worker under torchrun, like tests/gpu/test_qwen35_rollback.py).

Read tests/gpu/_qwen35_spec_worker.py for why this exists: the arms of `bench/spec_bench.py`
that run the loop have never finished on this model (jobs S36-1 and S36-3), while `verify` +
`rollback` alone are green at 2 ranks, and the bench's stacks cannot name the operation that
hangs because everything here is asynchronous. This worker puts a synchronize around every
`verify`/`rollback`/`draft`/`accept` of the loop and prints the call *before* making it, so
the log says which one never came back.

`QWEN_SPEC_LEVEL` picks the phases (worker module docstring): `full` runs the eight of them at
24 tokens, `short` the four that cost least -- the collective canary, the first `verify` after
a decode-graph capture, and both loops at 8 tokens -- which is what the `pytest tests/gpu`
suite of the job runs, and `long` the canary plus `long-graph-then-loop`, the bench's own
sequence (512 graph replays, then the first `verify` of the second `Session`), which is S36's
diagnosis. `QWEN_SPEC_FROM=<phase>` resumes a list from anywhere,
`QWEN_SPEC_LOG=<file>` keeps the worker's whole log in that file (a GPU job wants it on disk:
see the test body), and `PYI_VERIFY_SYNC=1` passes straight through to the model, where
`Qwen35._vprobe` names every operation a `verify` queues -- so the last `[vprobe` line of that
log is the kernel the device never came back from.

Run only inside a GPU job (2.4); skipped when the GPUs or the GGUF are missing.
"""
import os
import re
import subprocess
import sys

import pytest
import torch

if not hasattr(torch, "xpu") or torch.xpu.device_count() == 0:
    pytest.skip("no XPU device available", allow_module_level=True)

MODEL = os.environ.get("QWEN_GGUF", "/nvme/gguf/qwen3.8/Qwen3.8-27B-Q8_0.gguf")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WORKER = os.path.join(ROOT, "tests", "gpu", "_qwen35_spec_worker.py")


def digest(out: str) -> str:
    """The last phases, the last calls and the last buffer map of the worker's log.

    On a failure the job log should already carry the answer: which phase the worker was in
    (`PHASE <name> ok` lines mark the ones that passed), which instrumented call it printed
    and never closed, and whether a collective buffer changed address under it.

    With `PYI_VERIFY_SYNC=1` a single `verify` prints a few hundred lines, so the last 60 of
    the log are all inside one `verify` and say nothing about its shape: the geometry line of
    that `verify` (T, pos0, the workspace, `last_hidden`, the `_buf` map) is put back on top."""
    keep = [ln for ln in out.splitlines()
            if re.match(r"^\[|^PHASE ", ln) or "Timeout (" in ln]
    tail = keep[-60:] or out.splitlines()[-60:]
    geom = [ln for ln in keep if re.match(r"^\[vprobe r\d+\] verify \d+ T=", ln)]
    if geom and geom[-1] not in tail:
        tail = [f"[digest] geometry of the last probed verify: {geom[-1]}"] + tail
    return "\n".join(tail)


def test_qwen35_spec():
    if not os.path.exists(MODEL):
        pytest.skip(f"{MODEL} not present")
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone",
           "--nproc_per_node=2", WORKER]
    env = {**os.environ, "QWEN_GGUF": MODEL}
    # `QWEN_SPEC_LOG=<file>` puts the worker's raw output on disk instead of in the parent's
    # memory: a job cut by its own `timeout` would otherwise throw away the one answer it was
    # run for (the digest below is only ever printed by a completed pytest process).
    log = os.environ.get("QWEN_SPEC_LOG")
    if log:
        with open(log, "wb") as fh:
            r = subprocess.run(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT,
                               timeout=5400, env=env)
        with open(log, "rb") as fh:
            out = fh.read().decode("utf-8", "replace")
    else:
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True,
                           timeout=5400, env=env)
        out = r.stdout + "\n" + r.stderr
    # the level_zero/CCL backend of this machine dies *or hangs* on a collective now and
    # then (jobs S31-2/S31-4/S31-6, the Gemma verify battery four times over, and both
    # benches of S36): a run that died on this measured nothing, so it is not the loop's
    # verdict -- but note that S36-3 hit it only in the arms that verify a block.
    backend = ("UR_RESULT_ERROR_OUT_OF_RESOURCES" in out
               or "UR_RESULT_ERROR_DEVICE_LOST" in out
               or "onecclAllGather] caught std::exception" in out
               or "Timeout (" in out)
    if r.returncode != 0 and backend:
        # `PYI_VERIFY_SYNC=1` changes what this failure is worth: the signature is still not a
        # measurement, but a pass that ran under the probe leaves the operation that queued the
        # fault as its last line, and that is the thing the pass was run for (S36's reading).
        pytest.fail("the oneCCL/level_zero backend failed or hung on a collective "
                    "(OUT_OF_RESOURCES / DEVICE_LOST / watchdog Timeout): not the loop's "
                    "verdict -- rerun (nothing was measured), unless the log below ends in a"
                    " `[vprobe ...]` line: then the operation it names is where the device"
                    " stopped\n" + digest(out))
    assert "ALL OK" in out and r.returncode == 0, digest(out)
