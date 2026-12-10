# pynference

LLM inference engine in Python for 2× Intel Arc Pro B70 (tensor split), with
RAM offload and on-demand MoE experts.

Developed on the Mac, run and tested on the Ubuntu PC (`ssh ubuntu`).

## Workflow

```bash
scripts/remote.sh                         # rsync the repo to ubuntu:~/pynference
scripts/remote.sh scripts/setup_env.sh    # one-time: create .venv with PyTorch XPU
scripts/remote.sh python bench/env_check.py
```

`scripts/remote.sh` copies the repo to the PC and runs the command there. Every
command in this README can also run directly in a checkout on a machine that has
the GPUs: see the next section.

## Running locally (without `remote.sh`)

### On a Mac (Apple Silicon)

The engine also runs on an Apple Silicon Mac, on its GPU through PyTorch MPS,
in a single process. The device is chosen by `pynference/backend.py`: `xpu`
when PyTorch XPU is there, otherwise `mps`. The kernels are Metal
(`pynference/mps/`) instead of Triton. The PC runs (two GPUs, the large
models) still go through `scripts/remote.sh`.

**Requirements (once)**

- An Apple Silicon Mac with macOS. The reference Mac is a Mac Studio M4 Max
  with 36 GB of unified memory, macOS 27; there PyTorch MPS lets the GPU use
  up to 23.4 GiB (`torch.mps.recommended_max_memory()`), which decides which
  models fit (see [docs/models.md](docs/models.md)).
- Python 3.13. `scripts/setup_env_mac.sh` uses `~/miniforge3/bin/python3.13`;
  to use another interpreter, set `PYI_PYTHON=/path/to/python3.13`.

**Environment (once per checkout)**

From the repository root:

```bash
scripts/setup_env_mac.sh
```

It creates `.venv` with PyTorch (MPS backend), `requirements.txt` and the
`gguf` package from llama.cpp. The Mac `.venv` and the PC `.venv` never meet:
`scripts/remote.sh` does not copy `.venv/`.

**Running**

Run every command through `scripts/mac.sh`, which enters the venv and sets
the Mac variables, and **without `torchrun`** (one process, one GPU):

```bash
scripts/mac.sh 'python -m pynference.cli chat -m /Volumes/Home/gguf/gemma-4-12b-it-UD-Q4_K_XL.gguf'
scripts/mac.sh 'python -m pynference.server -m /Volumes/Home/gguf/gemma-4-12b-it-UD-Q4_K_XL.gguf --port 8090'
scripts/mac.sh 'python -m pytest -q tests/mps'
```

- `--decode`: `fused` (Metal kernels) is the fast path; `torch` is the plain
  PyTorch path, slower, used as the reference. MPS has no graphs, so the
  default `graph` runs `fused` and says so in one log line.
- `--spec ngram|mtp` works and gives the same text, but on the Mac it is not
  faster (×0.81–×1.05 on the golden prompts): verifying T tokens costs almost
  T decode steps there. Leave it `off` (the default; `--spec auto` picks `off`
  on the Mac too).
- The C8 regression against llama.cpp on the Mac is
  `scripts/mac.sh '/bin/bash scripts/regress_mac.sh gemma4-12b|gemma4-q4|qwen35-q4 [torch|fused]'`.

**Limits**

- Only the models that fit in the GPU memory above: Gemma-4-12B, Gemma-4-31B
  Q4 and Qwen3.8-27B Q4_0 on a 36 GB Mac. gpt-oss-120b and Qwen3.8-Flash-Next
  do not fit and are not a goal on the Mac.
- No graphs (`--decode graph` runs `fused`), one GPU only.

**Variables**

| Variable | When | Effect |
| --- | --- | --- |
| `PYI_DEVICE=mps` or `xpu` | tests, or to force the device | skips the automatic choice; an error if that device is missing |
| `PYTORCH_ENABLE_MPS_FALLBACK=0` | always (set by `scripts/mac.sh`) | an operation with no MPS implementation is an error, never a silent trip through the CPU |
| `PYI_PYTHON` | `scripts/setup_env_mac.sh` | the Python the venv is built from |

### On a Linux machine with Intel Arc GPUs

This is what the Ubuntu PC has. To run from a checkout on such a machine:

**Requirements (once)**

- Linux x86_64 with the `xe` kernel driver; the PC uses kernel 7.3 with 2× Arc Pro B70.
- Your user in the `render` and `video` groups (`groups` lists them).
- The GPU user-space runtime from the distribution packages. The PC uses
  Ubuntu with these packages:
  - `libze1` 1.32 (the Level Zero loader);
  - `libze-intel-gpu1` and `intel-opencl-icd` 26.27;
  - `libigc2` 2.40.
- Python 3.13. `scripts/setup_env.sh` uses `~/miniforge3/bin/python3.13`;
  to use another interpreter, set `PYI_PYTHON=/path/to/python3.13`.
- The oneAPI toolkit is **not** needed: the PyTorch XPU wheel brings its own
  runtime, and nothing here sources `setvars.sh`.

**Environment (once per checkout)**

From the repository root:

```bash
scripts/setup_env.sh
```

It does three things:

- creates `.venv` with PyTorch XPU and `requirements.txt`;
- if `/usr/include/level_zero` is missing, unpacks the Level Zero headers
  (`libze-dev`) into the venv. This step uses `apt-get download`, so on a
  non-Debian system install the distribution's Level Zero dev package instead;
- adds three variables to `.venv/bin/activate`, needed by Triton XPU and oneCCL:
  `LIBRARY_PATH`, `LD_LIBRARY_PATH` and `CPATH`.

You never set those three variables by hand: activating the venv sets them.

**Every new shell**

```bash
cd /path/to/pynference
. .venv/bin/activate
python bench/env_check.py          # should list the XPU devices
```

**Running**

Use the same commands as the rest of this README, without the
`scripts/remote.sh '...'` wrapper. Point `-m` at your own model file: the
`/nvme/gguf/...` paths are the PC's. For example:

```bash
torchrun --nproc_per_node=2 -m pynference.cli chat -m /path/to/model.gguf
```

**Variables that matter**

| Variable | When | Effect |
| --- | --- | --- |
| `CUDA_VISIBLE_DEVICES=-1` | the machine also has an NVIDIA card | keeps it out; the PC's jobs always set it |
| `ZE_AFFINITY_MASK=0,1` | to choose which Intel GPUs to use | Level Zero shows only these; `--nproc_per_node` must equal their number |
| `PYI_NONDETERMINISTIC=1` | A/B tests only | turns off the deterministic oneDNN GEMMs that the regression checks rely on |

`RANK`, `WORLD_SIZE` and `LOCAL_RANK` are set by `torchrun`; don't set them
yourself.

Without `torchrun`, the engine runs as a single process on `xpu:0` and the
collectives do nothing. That works only for a model that fits in one GPU's
memory. The models in [docs/models.md](docs/models.md) are measured on two GPUs.

Before you start, make sure no other process (for example an LLM server) holds
the GPU memory.

## Running a model

One process per GPU, started by torchrun:

```bash
scripts/remote.sh 'torchrun --nproc_per_node=2 -m pynference.generate \
    -m /nvme/gguf/gemma-4/gemma-4-31B-it-Q8_0.gguf --chat -p "Ciao, chi sei?"'
```

Options: `-n` tokens to generate, `--temp/--top-k/--top-p` (defaults from the
GGUF), `--ctx` max context, `--decode graph|fused|torch` decode path,
`--n-probs N` prints the top-N probabilities.

Supported (all verified against llama.cpp, `--decode graph` on 2× B70):
Gemma-4-31B Q8_0 (~29 tok/s decode, ~50 with `--spec auto`, ~890 tok/s prefill),
Qwen3.8-27B Q8_0 (~33/~404), gpt-oss-120b MXFP4 (~5.8/~364, experts streamed from a pinned
host cache), Qwen3.8-Flash-Next MoE IQ4_XS (~9.3/68, 4 shards). Per-model
files, memory and options: [docs/models.md](docs/models.md).

### Chat

```bash
scripts/remote.sh 'torchrun --nproc_per_node=2 -m pynference.cli chat \
    -m /nvme/gguf/gemma-4/gemma-4-31B-it-Q8_0.gguf --system "Sei breve."'
```

Rank 0 reads your lines; the others follow. Commands: `/reset` (new
conversation), `/system TEXT`, `/exit`. `--script FILE` feeds one user turn per
line (for tests), `-n` max answer tokens, `--temp 0` for greedy. After each
answer a line reports the new prompt tokens (conversation history is reused,
only the new tail is prefilled) and tok/s, plus — with any drafter — how many
of the proposed tokens the model confirmed. `--spec off|ngram|mtp|auto` (default
`off`) and `--spec-k N` (default 3) turn on speculative decoding: `ngram`
proposes up to N tokens the conversation already repeated, `mtp` runs the nextn
head the model ships beside itself, and `auto` chooses between them — or
neither — from the model and its files, never from a timing measurement. `verify`
checks every proposal in one pass, so the answer is the answer you would have got
token at a time, sampling included; a model without `verify` warns and generates
token at a time. On Gemma-4-31B `--spec auto` resolves to `mtp` and is worth
~1.8× on the six golden prompts, with no prompt slower than `off`: options,
numbers and limits are in [docs/models.md](docs/models.md).
`python -m pynference.cli generate` takes the same options as
`python -m pynference.generate`.

With `--decode graph` (the default) the `verify` pass is captured as a graph too,
at the two widths of `Gemma4.verify_graph_ts` (`(2, 3)`): the first block of a
width pays its capture — one step, ~0.3–0.4 s, excluded from the numbers of
`bench/spec_bench.py` by `--warmup` — the blocks after it replay. A proposal
shorter than the width that runs it is completed with its last token and the extra
rows count as rejected, so the ring rows the padding wrote are given back by the
`rollback` and the answer cannot change; a block wider than both widths runs
eager. The battery that checks a replay against the eager body of the same model —
the block's logits, the hidden rows `verify` leaves behind, and the 32 decode steps
after the `rollback` — is `tests/gpu/test_gemma_verify_graph.py`:

```bash
scripts/remote.sh 'GEMMA_VERIFY_LEVEL=short python -m pytest -q tests/gpu/test_gemma_verify_graph.py'
```

`GEMMA_VERIFY_LEVEL=full` runs the whole battery (lengths 5, 1020, 1023, 1024,
1500; T = 2 on its graph, T = 3 on its graph, T = 2 padded onto the wider one; the
milliseconds per T), `GEMMA_GRAPH_LENGTHS="1023,1500"` reruns a few lengths after
an attempt that died part-way. Needs the two GPUs.

### OpenAI-compatible server

```bash
scripts/remote.sh 'torchrun --nproc_per_node=2 -m pynference.server \
    -m /nvme/gguf/gemma-4/gemma-4-31B-it-Q8_0.gguf --host 127.0.0.1 --port 8090'
```

Serves `GET /health`, `GET /v1/models` and `POST /v1/chat/completions` with the
usual OpenAI fields (`messages`, `max_tokens` / `max_completion_tokens`,
`temperature`, `top_p`, `top_k`, `min_p`, `seed`, `stop`, `stream`), including
SSE streaming (`delta` chunks, `data: [DONE]`) and `usage`. One request at a
time; the others queue. Defaults: `--ctx 8192`, `-n 512` max tokens (overridden
per request), `--decode graph`, `--spec off` (`--spec auto` runs the drafter that
model can verify for every request — the log says `speculation: mtp, k=1` — and
serves the same answers as `--spec off`, see Chat). `bench/spec_server_probe.py`
checks a running server against a greedy reference over plain HTTP: streaming and
not, a stop string, `max_tokens`, temperature, two requests in a row, and that the
log names the drafter `auto` picked.
Stop with Ctrl-C / SIGTERM on rank 0 (waits for the running request, then all
ranks exit with "server stopped cleanly").

From the Mac, keep the PC-local bind and tunnel the port:

```bash
ssh -N -L 8090:127.0.0.1:8090 ubuntu   # in another terminal
curl -s http://127.0.0.1:8090/health
curl -s http://127.0.0.1:8090/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"gemma","messages":[{"role":"user","content":"Ciao!"}],"stream":false}'
```

(`--host 0.0.0.0` exposes the server on the LAN without any auth: at your own
risk.)

### Measuring speculation (`bench/spec_bench.py`)

Every prompt of `tests/golden/spec_prompts.json` (the 6 of S29) is answered
twice in the same process and the same model — token at a time, then with the
drafter — and the two are compared token by token (they must be identical) and
timed:

```bash
scripts/remote.sh 'torchrun --nproc_per_node=2 bench/spec_bench.py \
    -m /nvme/gguf/gemma-4/gemma-4-31B-it-Q8_0.gguf --spec ngram --spec-k 3'
scripts/remote.sh 'torchrun --nproc_per_node=2 bench/spec_bench.py \
    -m /nvme/gguf/gemma-4/gemma-4-31B-it-Q8_0.gguf \
    --spec mtp --spec-draft-model /nvme/gguf/gemma-4/mtp-gemma-4-31B-it-Q8_0.gguf --adaptive'
```

One JSON line per prompt (`tok_s_off`, `tok_s_on`, `speedup`, `drafted`,
`accepted`, `steps`, `identical`, `first_diff`, `gap`) plus a summary line; the
whole thing also goes to `-o FILE` (default `$PYI_JOB_OUT/spec_bench_<model>.json`).
When the two answers *do* differ the record also carries a `trace`: the logit pair
of the row the plain walk decided at `first_diff`, the row the speculative run
really took there, how far apart the two had come apart on that very token at the
steps before (median and max), how many accepted blocks it took, and whether the
run replayed the same text when replayed. That separates a flip of a near tie
from a row that had drifted — C12 forgives the first, and on a model that turns 1
ulp of one K element into a logit gap of 2 within 32 steps (S31 measured it) the
plain path's own margin cannot tell them apart. `--control-decode fused,torch`
then asks the *same* question of two paths with no drafter in them (untimed,
after the measurements) and puts the answer in the JSON's `control`: if the text
moves there too, `verify` is not the one who moved it.

Options: `--spec ngram|mtp` (the drafter; `off` is not offered — the bench *is*
the comparison), `--spec-k 3`, `--adaptive` (the controller picks k up to
`--spec-k`, which is what chat and the server do by default; without it k is
pinned, so a fixed arm stays comparable with the runs published before),
`--spec-draft-model FILE` (the nextn head), `--ctx 1024`, `--max-tokens 256`,
`--decode graph|fused|torch`, `--head auto|graph|fused|torch` (which path the
MTP head steps on), `--warmup 1` (discarded runs of each measured run: the first
block of a graph width pays its capture, so it is excluded unless you ask for it
with `--warmup 0`), `--control-decode fused,torch` (`""` skips that reading),
`--prompts FILE`, `--watch SECONDS` (a heartbeat naming the phase and the
drafter/controller counters, with a thread dump when a tick sees nothing move),
`--instrument` (one line per `verify`/`rollback`/`draft`). Greedy only. Goals:
mean speedup ≥ 1.5× on Gemma and no prompt below 0.97×; they are read out, never
enforced (the last run of the four arms, report S39: mean x1.45 n-gram,
x1.82–x1.84 with the MTP head; worst cell x1.06 for the n-gram on a fresh chat,
x1.52 for the adaptive MTP — the table is in
[docs/models.md](docs/models.md)). Qwen3.8-27B is not offered a speculative arm:
a speculative cycle on it loses the device, so `--spec auto` resolves to `off`
there (report S36, decision C). Exit code 1 if a prompt was skipped or its two
answers differ, 2 if the model cannot verify a block or `--control-decode` names
a path `--decode` does not offer.

## Layout

| Path | Content |
|---|---|
| `pynference/gguf.py` | GGUF reader (mmap, split files, row slices) |
| `pynference/tokenizer.py` | tokenizer from GGUF metadata, chat format |
| `pynference/quant.py` | Q8_0 repacking and Triton kernels (GEMV, dequant) |
| `pynference/kernels.py` | fused Triton kernels for the decode step (norms, RoPE, attention) |
| `pynference/parallel.py` | one process per GPU, xccl all-reduce/all-gather |
| `pynference/models/` | model architectures (`gemma4.py`, `gptoss.py`, `qwen35.py`, `qwen4exp.py`) |
| `pynference/generate.py` | command-line generation |
| `pynference/server.py` | OpenAI-compatible HTTP server (rank 0 serves, others follow) |
| `bench/ppl.py` | perplexity, same method as llama-perplexity |
| `bench/compare_probs.py` | greedy tokens and top probabilities vs llama-server |
| `bench/decode_profile.py` | decode time per token and per kernel |
| `bench/spec_bench.py` | tokens/s with and without speculation, same answers (needs 2 GPUs) |
| `bench/spec_server_probe.py` | OpenAI-client checks of a running server against a greedy reference (stdlib HTTP, no GPU of its own) |
| `scripts/regress.sh <model>` | regression vs llama.cpp golden (probabilities + ppl), 4 models (needs free GPUs) |
| `scripts/verify_gemma4.sh` | full comparison with llama.cpp for Gemma (needs free GPUs) |

## Phase 0a benchmarks (`bench/`)

| Script | Measures |
|---|---|
| `env_check.py` | torch/XPU/Triton/xccl versions, device properties, sanity matmul |
| `h2d.py` | RAM→GPU, GPU→RAM and GPU→GPU bandwidth vs transfer size, one and both GPUs |
| `devbw.py` | GPU memory bandwidth: torch read/copy, bf16 GEMV, Triton bf16/int8 GEMV |
| `allreduce.py` | all-reduce latency: xccl (torchrun, 2 procs) and host round-trip (1 proc) |
| `launch.py` | per-kernel launch overhead from Python, eager vs graph capture |
| `triton_smoke.py` | smallest Triton kernel; prints the full compile error if it fails |

Results and design consequences: [docs/phase0a.md](docs/phase0a.md).
Phase 0b (GGUF, Gemma 4): [docs/phase0b.md](docs/phase0b.md).

## Plan

The development plan (S1–S28, all completed) is in
[docs/plans/pynference-plan.md](docs/plans/pynference-plan.md), and the
speculative-decoding plan (S29–S39, all completed) in
[docs/plans/pynference-spec-plan.md](docs/plans/pynference-spec-plan.md), run in
sections by a local agent with
`docs/plans/pynference/tools/run-sections.sh` (GPU jobs run while the LLM
server on the PC is paused). Section reports:
`docs/plans/pynference/reports/`.
