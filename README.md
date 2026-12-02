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
Gemma-4-31B Q8_0 (~29 tok/s decode, ~890 tok/s prefill), Qwen3.8-27B Q8_0
(~33/~404), gpt-oss-120b MXFP4 (~5.8/~364, experts streamed from a pinned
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
only the new tail is prefilled) and tok/s, plus — with `--spec ngram` — how many
of the proposed tokens the model confirmed. `--spec off|ngram` (default `off`)
and `--spec-k N` (default 3) turn on speculative decoding: the n-gram drafter
proposes up to N tokens the conversation already repeated, `verify` checks them
in one pass, and the answer stays exactly the same. A model without `verify`
warns and generates token at a time. `python -m pynference.cli generate`
takes the same options as `python -m pynference.generate`.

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
per request), `--decode graph`, `--spec off` (`--spec ngram --spec-k 3` verifies
n-gram proposals for every request, same answers as `--spec off`, see Chat).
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

Options: `--spec ngram` (the drafter; `off` is not offered — the bench *is* the
comparison), `--spec-k 3`, `--ctx 1024`, `--max-tokens 256`,
`--decode graph|fused|torch`, `--warmup 1` (discarded runs of each measured
run: the first block of a graph width pays its capture, so it is excluded
unless you ask for it with `--warmup 0`), `--control-decode fused,torch`
(`""` skips that reading). Greedy only. Goals: mean speedup
≥ 1.5× on Gemma (≥ 1.3× on Qwen3.8-27B with MTP) and no prompt below 0.97×;
they are read out, never enforced. Exit code 1 if a prompt was skipped or its
two answers differ, 2 if the model cannot verify a block or `--control-decode`
names a path `--decode` does not offer.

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
[docs/plans/pynference-plan.md](docs/plans/pynference-plan.md), run in
sections by a local agent with
`docs/plans/pynference/tools/run-sections.sh` (GPU jobs run while the LLM
server on the PC is paused). Section reports:
`docs/plans/pynference/reports/`.
