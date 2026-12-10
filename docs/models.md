# Supported models

Validated end-to-end on the reference PC (2× Intel Arc Pro B70 31.9 GiB,
63.6 GiB host RAM, tensor parallel over 2 GPUs). All numbers below come from
the final validation (`docs/plans/pynference/reports/S28.md`, jobs S28-2/3/6/7,
2026-11-22), measured with `bench/decode_profile.py --mode graph --no-profile`
(2 ranks) and `scripts/regress.sh`. The speculative-decoding numbers come from
the re-validation of the same code with speculation in it
(`docs/plans/pynference/reports/S39.md`, job S39-2, 2026-12-04).

Start any model the same way, one process per GPU:

```bash
torchrun --nproc_per_node=2 -m pynference.cli chat -m <FILE> [options]
torchrun --nproc_per_node=2 -m pynference.server -m <FILE> [options]
```

The architecture and tokenizer are read from the GGUF; no per-model flags are
needed. Paths are the ones on the reference PC.

| Model | File (on the PC) | Size |
|---|---|---|
| Gemma-4-31B-it | `/nvme/gguf/gemma-4/gemma-4-31B-it-Q8_0.gguf` | 30.4 GiB |
| Qwen3.8-27B | `/nvme/gguf/qwen3.8/Qwen3.8-27B-Q8_0.gguf` | 27.1 GiB |
| gpt-oss-120b | `/nvme/gguf/gpt-oss-120b/gpt-oss-120b-MXFP4.gguf` | 59.0 GiB |
| Qwen3.8-Flash-Next (MoE) | `/nvme/Strata-data/models/unsloth-UD-IQ4_XS-v31/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf` (4 shards, pass the first) | 87.2 GiB |

## Speed and memory (C9 benchmark, `--decode graph`, `--ctx 8192`)

Decode = wall ms/token at the given prompt length; prefill = tokens/s on a
2000-token prompt. Memory = `torch` reserved per rank after load → after
decode (every GPU byte also pins ~1 GiB host RAM 1:1 on this PC, so host RAM
is the binding constraint).

| Model | decode @ctx~512 | prefill 2000 | decode @ctx~8192 | GPU memory per rank |
|---|---|---|---|---|
| Gemma-4-31B (Q8_0) | **29.0 tok/s** (34.4 ms) | 887 tok/s | 27.6 tok/s (36.2 ms) | 16.5 → 20.7 GiB |
| Qwen3.8-27B (Q8_0) | **33.1 tok/s** (30.2 ms) | 404 tok/s | 31.9 tok/s (31.4 ms) | 14.4 → 16.5 GiB (weights 13.3 G + cache ~0.4 G) |
| gpt-oss-120b (MXFP4) | **5.8 tok/s** (171.3 ms, expert store 16.7 GiB copied) | 364 tok/s | n/d (see below) | 22.4 → 23.2 GiB |
| Qwen3.8-Flash-Next (IQ4_XS) | **9.3 tok/s** (107.4 ms) | 68 tok/s | 5.7 tok/s (174.2 ms, store 165 GiB copied) | 19.9 → 23.5 GiB (weights 2.7 G + experts 16.9 G + 11.5 G pinned host) |

gpt-oss decode @ctx~8192 is **not obtainable** on this PC: a single ~8192-token
prompt stalls the first prefill (reproduced with both decode paths, graph 2/2
and fused 1/1 — a rank desync inside the dense attention prefill that
materialises ~17 GB of fp32 scores). Keep `--ctx 8192` and normal prompt
lengths; 2000-token prompts run fine.

## Recommended options

- **Gemma-4-31B**: defaults (`--decode graph`, `--ctx 8192`), plus
  `--spec auto` for chat and the server: it picks the nextn head that sits
  beside the model and is worth ~1.8× on the golden prompts (see
  "Speculative decoding" below). Reference model of the project: bit-exact
  regression canary (`scripts/regress.sh gemma4`).
- **Qwen3.8-27B**: defaults. It is a reasoning model: the answer arrives in
  `reasoning_content` first (in the server response) — the CLI hides it unless
  you pass `--show-reasoning`, and `--no-reasoning` renders a non-thinking
  prompt.
- **gpt-oss-120b**: defaults; keep prompts well under `--ctx` (see above).
  ~54% of the experts stay resident per rank, the rest streams from a pinned
  host cache — the decode rate above already includes the store misses
  (report the miss-inclusive rate per C9). Server load ≈ 40–45 s + warm-up.
- **Qwen3.8-Flash-Next**: defaults. Biggest model: experts stream from a
  ~12 GiB pinned host cache and the store copies a lot (hit rate drives the
  rate). Load 60–85 s + warm-up ~70 s on a server; right after another large
  model has evicted the page cache, its load can take minutes — allow up to
  ~12 min for `/health` on a cold server.
- Sampling defaults (temp/top-k/top-p) come from each GGUF when not given;
  `--temp 0` is greedy.

## Speculative decoding (`--spec`)

Same options on the CLI and on the server. Every proposal is checked by the
target model itself in one `verify` pass, so the answer is the answer the model
would have given token at a time — with sampling too: the same `Sampler` draws
each position and a proposal is kept when it matches (no rejection sampling).
A model that cannot verify a block says so and generates token at a time.

| Option | Default | Meaning |
|---|---|---|
| `--spec off\|ngram\|mtp\|auto` | `off` | drafter: n-gram proposes what the context already repeated, `mtp` runs the nextn head the model ships beside itself, `auto` picks between them (or neither) **from the model and its files only** — never from a timing measurement |
| `--spec-k N` | `3` | tokens proposed per cycle. In chat and on the server the controller is adaptive and this is the **ceiling** it may ask for; either way it is capped at `spec_max - 1` (7 on Gemma) |
| `--spec-draft-model FILE` | the head beside the model | nextn head GGUF for `mtp` (Gemma: `/nvme/gguf/gemma-4/mtp-gemma-4-31B-it-Q8_0.gguf`); a missing head asked for by name is an error, a missing head under `auto` falls back to n-gram with a note naming the path |

What `auto` resolves to, and why (all of this is a start-up note in the log, e.g.
`speculation: mtp, k=1` or `--spec auto: ... continuing without speculation`):

| Model | `--spec auto` | Why |
|---|---|---|
| Gemma-4-31B | `mtp` | it has a nextn head; `ngram` if that file is not there |
| Qwen3.8-27B | `off` | it can verify a block, but on this PC every speculative cycle loses the device (report S36, decision C) |
| gpt-oss-120b | `off` | no `verify` yet (`spec_max` 0), and a 2–4-row block costs 5.9–9.1 decodes/token on a MoE (report S37) |
| Qwen3.8-Flash-Next | `off` | same |

Measured on Gemma-4-31B (the only model with a drafter today): `bench/spec_bench.py`,
256 greedy tokens, the 6 golden prompts, 2 ranks, `--decode graph`, `off` measured in
the same process on the same model (report S39, job S39-2, 2026-12-04). Each cell is
`speedup  tok/s`; the last two arms run the adaptive controller that chat and the
server use, with `--spec-k` as its ceiling.

| prompt | off tok/s | n-gram k=3 | MTP k=3 | MTP adaptive k≤3 | MTP adaptive k≤7 |
|---|---|---|---|---|---|
| code-write | 28.33 | x1.14 32.4 | x2.05 58.0 | x2.04 57.8 | x2.04 57.8 |
| code-edit | 27.20 | x1.77 48.0 | x2.05 55.7 | x2.04 55.5 | x2.04 55.6 |
| summarize | 26.78 | x1.94 51.9 | x2.01 53.9 | x2.01 53.9 | x2.01 53.9 |
| chat-it | 28.61 | x1.07 30.6 | x1.43 41.1 | **x1.52 43.5** | **x1.52 43.5** |
| chat-en | 28.63 | x1.06 30.4 | x1.60 45.9 | x1.62 46.4 | x1.62 46.3 |
| json-extract | 27.96 | x1.73 48.3 | x1.79 50.0 | x1.77 49.6 | x1.78 49.8 |
| **mean / worst prompt** | – | x1.45 / x1.06 | x1.82 / x1.43 | **x1.83 / x1.52** | x1.84 / x1.52 |

Limits worth knowing:

- **No prompt is slower than `off`** (worst cell x1.06, the n-gram arm on a fresh
  chat, where there is nothing to repeat). The adaptive controller never asks for
  more than the fixed one does: it wins on the two chats (x1.43 → x1.52) by shortening
  and skipping proposals where they do not land, and is cell-for-cell the same where
  k = 3 already worked.
- **Raising the ceiling buys nothing.** With `--spec-k 7` the controller never
  actually went above k = 3 on any of the six prompts: the ceiling is a permission,
  not a request.
- **Text can differ by one token where the model was undecided.** Two prompts of the
  six flip at a near tie (logit gap 0.002–0.008 on the deciding row); the same two
  paths with no drafter at all (`--control-decode`) flip at the same places or
  earlier, so it is the sampler's own 1-ulp noise, not the speculation (contract
  C12). `bench/spec_bench.py` prints the row, the gap and the control for each.
- **Captured widths**: `verify` runs on a captured graph at widths 2 and 3
  (`Gemma4.verify_graph_ts`); a wider block runs eager, and the adaptive controller
  prices that (the `SPEC_COST` table measured in report S34) — one more reason the
  ceiling of `--spec-k` rarely gets used.

Re-measure with `bench/spec_bench.py`; check a *running server* against a greedy
reference with `bench/spec_server_probe.py` (streaming, stop strings, `max_tokens`,
temperature, two requests in a row, and that the log names the drafter `auto` chose).

## Verification status

All four pass the final validation: the two dense models pass the strict
regression (`scripts/regress.sh`, top-10 probabilities vs llama.cpp golden,
`max |dp| ≤ 3.3e-4`, ppl relative diff 0.000%); the two MoE pass the C8 gate
(`bench/compare_probs.py diff --strict`: 24/24 greedy tokens identical on all
4 prompts; gpt-oss ppl 1.6083 vs llama 1.5995, Flash-Next 1.0005 vs 1.0002).
Their rigid `regress.sh` snapshots deviate only by the documented ~1-ULP bf16
cross-process noise. All of it was re-run with the speculative code in the
tree (reports S29–S39): both MoE C8 gates and the two dense regressions are
green in job S39-1, and the Gemma canary again in job S39-2, which also ran
`pytest tests/gpu`: **268 passed, 7 skipped** (`GEMMA_VERIFY_LEVEL=short`; the
suite was 142 before the speculative work).

## On a Mac (Apple Silicon)

The three models that fit in a Mac's GPU memory also run on the Mac, one
process on MPS with Metal kernels (setup and commands: the README, "On a Mac
(Apple Silicon)"). Measured on a Mac Studio M4 Max, 36 GB, where PyTorch MPS
allows 23.4 GiB (`docs/plans/pynference/reports/S46.md` and `S47.md`,
2026-12-10), with `bench/mps_profile.py`, `--decode fused`, `--ctx 8192`;
llama.cpp is the Homebrew Metal build 1.1.1 (`llama-bench -r 3`) on the same
files.

| Model | File (on the Mac) | Size |
|---|---|---|
| Gemma-4-12B-it | `/Volumes/Home/gguf/gemma-4-12b-it-UD-Q4_K_XL.gguf` | 6.9 GiB |
| Gemma-4-31B-it Q4 | `/Volumes/Home/Alvise/gguf/gemma-4-31B-it-qat-UD-Q4_K_XL.gguf` | 16.1 GiB |
| Qwen3.8-27B Q4_0 | `/Volumes/Home/Alvise/gguf/Qwen3.8-27B-Q4_0.gguf` | 14.9 GiB |

| Model | decode @ctx~60 | decode @ctx~8100 | prefill 2000 | peak memory (torch / driver) | llama.cpp Metal decode @~60 |
|---|---|---|---|---|---|
| Gemma-4-12B | **20.0 tok/s** (49.9 ms) | 18.2 tok/s (55.0 ms) | 354 tok/s | 7.4 / 8.8 GiB | 41.0 tok/s (pynference 0.49×) |
| Gemma-4-31B Q4 | **13.3 tok/s** (75.2 ms) | 10.8 tok/s (92.8 ms) | 132 tok/s | 17.8 / 20.9 GiB | 19.6 tok/s (0.68×) |
| Qwen3.8-27B Q4_0 | **17.4 tok/s** (57.6 ms) | 14.5 tok/s (69.2 ms) | 155 tok/s | 15.5 / 18.8 GiB | 21.0 tok/s (0.83×) |

- Prefill is 0.74–0.81× of llama.cpp; unlike llama.cpp, the decode slows down
  with the context (the attention reads the KV cache every step).
- The 12B is furthest from llama.cpp: its Q4_K GEMV reads at ~86 GB/s, and many
  small kernels are launch-bound (S46 profile).
- Speculative decoding (`--spec ngram|mtp`) gives the identical text but is
  not faster on the Mac (×0.81–×1.05 on the golden prompts, S47): verifying T
  tokens costs almost T decode steps. `--spec auto` is `off` on MPS.
- gpt-oss-120b and Qwen3.8-Flash-Next do not fit and are not supported on the
  Mac.

Verification on the Mac: `scripts/regress_mac.sh` (C8 against llama.cpp on the
same file, with the limits of contract C19 relative to llama.cpp Metal's own
spread) passes for all three models; `tests/mps` 110 passed, `tests/cpu` 1030
passed / 125 skipped (2026-12-10, report S48).
