"""Compare greedy generations and top-token probabilities with llama.cpp.

Both engines get the same token ids (from pynference's tokenizer, which matches
llama.cpp's) and generate greedily; at every step the top-N probabilities of
the full softmax are recorded.

  # reference: a running llama-server
  python bench/compare_probs.py fetch --url http://localhost:8091 -m MODEL.gguf -o results/ref_probs.json
  # pynference
  torchrun --nproc_per_node=2 bench/compare_probs.py ours -m MODEL.gguf -o results/our_probs.json
  # pynference, prompt ids taken from a reference file (bench/llama_golden.py), not our tokenizer
  torchrun --nproc_per_node=2 bench/compare_probs.py ours -m MODEL.gguf --ref results/ref_probs.json -o results/our_probs.json
  # comparison (--strict applies contract C8 and exits 1 on violation)
  python bench/compare_probs.py diff results/ref_probs.json results/our_probs.json [--strict]
  # the same on a Mac (contract C19: the limits scale with llama.cpp Metal's own
  # spread over the same golden; without --noise the C8 thresholds are unchanged)
  python bench/compare_probs.py diff GOLDEN/ref_probs.json OURS.json --strict --noise GOLDEN/metal_probs.json
"""
import argparse
import json
import math
import os
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pynference.gguf import GGUFFile  # noqa: E402
from pynference.tokenizer import Tokenizer, chat_prompt  # noqa: E402

PROMPTS = [
    ("chat-it", chat_prompt([{"role": "user", "content": "Qual è la capitale d'Italia? Rispondi in una frase."}])),
    ("chat-en", chat_prompt([{"role": "user", "content": "Write a haiku about the sea."}])),
    ("code", "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n"),
    ("raw", "The history of the Roman Empire began in 27 BC when"),
]
N_PREDICT, N_PROBS = 24, 10


def prompts_ids(model_path):
    tok = Tokenizer(GGUFFile(model_path))
    return tok, [(name, tok.encode(text)) for name, text in PROMPTS]


def softmax64(logits):
    """Full softmax in float64.

    MPS has no float64 (S43 report): move to CPU first there; the result is
    bit-identical on every device because the input bits are unchanged."""
    import torch
    if logits.device.type == "mps":
        logits = logits.cpu()
    return torch.softmax(logits.double(), dim=-1)


def fetch(args):
    _, prompts = prompts_ids(args.model)
    out = []
    for name, ids in prompts:
        req = {"prompt": ids, "n_predict": N_PREDICT, "n_probs": N_PROBS, "temperature": 0.0,
               "cache_prompt": False, "post_sampling_probs": False, "ignore_eos": False}
        r = urllib.request.Request(args.url + "/completion", data=json.dumps(req).encode(),
                                   headers={"Content-Type": "application/json"})
        res = json.load(urllib.request.urlopen(r))
        steps = []
        for st in res.get("completion_probabilities", []):
            if "top_logprobs" in st:
                top = [{"id": t["id"], "token": t["token"], "p": math.exp(t["logprob"])} for t in st["top_logprobs"]]
                steps.append({"id": st["id"], "top": top})
            else:   # older format
                top = [{"id": t.get("id"), "token": t["tok_str"], "p": t["prob"]} for t in st["probs"]]
                steps.append({"id": top[0]["id"], "top": top})
        out.append({"name": name, "prompt": ids, "steps": steps, "text": res.get("content", "")})
        print(f"{name}: {res.get('content', '')[:80]!r}")
    json.dump(out, open(args.out, "w"), ensure_ascii=False, indent=1)


def ours(args):
    import torch
    from pynference.models import load_model
    from pynference.parallel import TP
    tp = TP()
    tok = Tokenizer(GGUFFile(args.model))
    if args.ref:   # prompt ids from a reference file: independent of our tokenizer
        prompts = [(e["name"], e["prompt"]) for e in json.load(open(args.ref))]
    else:
        prompts = [(name, tok.encode(text)) for name, text in PROMPTS]
    g = GGUFFile(args.model)
    model = load_model(g, tp, max_ctx=1024)
    model.fast_decode = args.decode != "torch"
    model.use_graph = args.decode == "graph"
    out = []
    for name, ids in prompts:
        model.reset()
        if args.tokenwise:      # every prompt token through the fp32 decode path (no bf16 prefill)
            for t in ids:
                logits = model.forward([t])
        else:
            logits = model.forward(ids)
        steps, gen = [], []
        for _ in range(N_PREDICT):
            p = softmax64(logits)
            v, i = p.topk(N_PROBS)
            top = [{"id": int(t), "token": tok.tokens[int(t)], "p": float(pv)} for pv, t in zip(v, i)]
            nxt = top[0]["id"]
            steps.append({"id": nxt, "top": top})
            if nxt in tok.eog_ids:
                break
            gen.append(nxt)
            logits = model.forward([nxt])
        out.append({"name": name, "prompt": ids, "steps": steps, "text": tok.decode(gen)})
        if tp.is_main:
            print(f"{name}: {tok.decode(gen)[:80]!r}", flush=True)
    if tp.is_main:
        json.dump(out, open(args.out, "w"), ensure_ascii=False, indent=1)
    tp.close()


NEAR_TIE, MAX_KL = 0.15, 1e-2   # contract C8 thresholds
NOISE = 1.5                     # contract C19: Mac limits, relative to llama.cpp Metal's own spread


def step_compare(r, o):
    """Compare one prompt up to the first greedy divergence.

    Returns (same, max_dp, mean_kl, divergence) where divergence is None or
    (step_index, ref_top1_minus_top2)."""
    same, max_dp, kl_terms, div = 0, 0.0, [], None
    for i, (rs, os_) in enumerate(zip(r["steps"], o["steps"])):
        rp = {t["id"]: t["p"] for t in rs["top"]}
        op = {t["id"]: t["p"] for t in os_["top"]}
        common = rp.keys() & op.keys()
        max_dp = max([max_dp] + [abs(rp[k] - op[k]) for k in common])
        kl_terms.append(sum(rp[k] * math.log(rp[k] / op[k]) for k in common if rp[k] > 0 and op[k] > 0))
        if rs["id"] != os_["id"]:
            top = sorted((t["p"] for t in rs["top"]), reverse=True)
            div = (i, top[0] - (top[1] if len(top) > 1 else 0.0))
            break
        same += 1
    return same, max_dp, sum(kl_terms) / max(len(kl_terms), 1), div


def strict_problems(ref, our):
    """Violations of contract C8; an empty list means the contract holds."""
    problems, identical = [], 0
    if len(ref) != len(our):
        problems.append(f"prompt count differs: {len(ref)} in ref, {len(our)} in ours")
    stats = []
    for r, o in zip(ref, our):
        if r["name"] != o["name"]:
            problems.append(f"prompt order differs: {r['name']} vs {o['name']}")
            continue
        if r["prompt"] != o["prompt"]:
            problems.append(f"{r['name']}: prompt ids differ")
            continue
        stats.append((r["name"], step_compare(r, o)))
    for name, (_, _, mean_kl, div) in stats:
        if div is None:
            identical += 1
        elif div[1] >= NEAR_TIE:
            problems.append(f"{name}: greedy diverges at step {div[0]} but the reference gap is "
                            f"{div[1]:.3f} >= {NEAR_TIE} (not a near-tie)")
        if mean_kl > MAX_KL:
            problems.append(f"{name}: mean partial KL {mean_kl:.2e} > {MAX_KL}")
    need = len(ref) - 1 if len(ref) >= 4 else len(ref)   # at least 3 of the 4 prompts match fully
    if identical < need:
        problems.append(f"greedy-identical prompts: {identical}/{len(ref)}, {need} required")
    return problems


def noise_problems(ref, our, metal):
    """Violations of C8 on a Mac (contract C19), measured against llama.cpp Metal.

    Every limit is the max of the C8 one and NOISE times what llama.cpp Metal
    itself shows over the same golden: the KL limit grows with Metal's KL, a
    greedy divergence is allowed on a near-tie or wherever Metal diverges at
    the same step or earlier, and the number of identical prompts may drop to
    Metal's own. Returns (problems, lines); every line prints the limit applied
    to its number. `metal` is the metal_probs.json of the same model."""
    problems, lines = [], []
    if not len(ref) == len(our) == len(metal):
        return ([f"prompt count differs: {len(ref)} in ref, {len(our)} in ours, {len(metal)} in metal"], lines)
    identical, metal_identical = 0, 0
    for r, o, m in zip(ref, our, metal):
        if not r["name"] == o["name"] == m["name"]:
            problems.append(f"prompt order differs: {r['name']} in ref, {o['name']} in ours, {m['name']} in metal")
            continue
        if not r["prompt"] == o["prompt"] == m["prompt"]:
            problems.append(f"{r['name']}: prompt ids differ between ref, ours and metal")
            continue
        _, _, mean_kl, div = step_compare(r, o)
        m_kl, m_div = step_compare(r, m)[2:]
        kl_limit = max(MAX_KL, NOISE * m_kl)
        lines.append(f"{r['name']:8s} mean partial KL {mean_kl:.2e}, limit {kl_limit:.2e} "
                     f"(C8 {MAX_KL:g}, or {NOISE:g} x Metal's {m_kl:.2e})")
        if div is None:
            identical += 1
        if m_div is None:
            metal_identical += 1
        if mean_kl > kl_limit:
            problems.append(f"{r['name']}: mean partial KL {mean_kl:.2e} > {kl_limit:.2e}")
        if div is None:
            continue
        if div[1] < NEAR_TIE:
            lines.append(f"         diverges at step {div[0]}, reference gap {div[1]:.3f} < {NEAR_TIE}: near-tie")
        elif m_div is not None and m_div[0] <= div[0]:
            lines.append(f"         diverges at step {div[0]}, Metal too (at step {m_div[0]})")
        else:
            where = "Metal never diverges" if m_div is None else f"Metal diverges only at step {m_div[0]}"
            problems.append(f"{r['name']}: greedy diverges at step {div[0]} but the reference gap is "
                            f"{div[1]:.3f} >= {NEAR_TIE} and {where}")
    need = min(len(ref) - 1 if len(ref) >= 4 else len(ref), metal_identical)
    lines.append(f"greedy-identical prompts {identical}/{len(ref)}, limit {need} "
                 f"(C8 minimum, or Metal's own {metal_identical})")
    if identical < need:
        problems.append(f"greedy-identical prompts: {identical}/{len(ref)}, {need} required")
    return problems, lines


def diff(args):
    ref, our = json.load(open(args.ref)), json.load(open(args.ours))
    metal = json.load(open(args.noise)) if args.noise else None
    for r, o in zip(ref, our):
        assert r["prompt"] == o["prompt"], r["name"]
        same, max_dp, mean_kl, _ = step_compare(r, o)
        n = min(len(r["steps"]), len(o["steps"]))
        print(f"{r['name']:8s} same greedy tokens {same}/{n}, max |dp| top-{N_PROBS} {max_dp:.4f}, "
              f"mean partial KL {mean_kl:.2e}")
        print(f"   ref:  {r['text'][:100]!r}\n   ours: {o['text'][:100]!r}")
    if args.strict:
        if metal is None:
            problems = strict_problems(ref, our)
        else:
            problems, lines = noise_problems(ref, our, metal)
            for line in lines:
                print(line)
        for p in problems:
            print(f"C8 FAIL: {p}")
        if problems:
            print("C8 strict: FAIL")
            sys.exit(1)
        print("C8 strict: PASS" if metal is None else "C8 strict (C19, limits vs llama.cpp Metal): PASS")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("fetch")
    a.add_argument("--url", default="http://localhost:8091")
    a.add_argument("-m", "--model", required=True)
    a.add_argument("-o", "--out", required=True)
    a = sub.add_parser("ours")
    a.add_argument("-m", "--model", required=True)
    a.add_argument("-o", "--out", required=True)
    a.add_argument("--ref", help="reference file (bench/llama_golden.py): take prompt ids from it, not our tokenizer")
    a.add_argument("--tokenwise", action="store_true", help="feed the prompt one token at a time (fp32 path)")
    a.add_argument("--decode", choices=["graph", "fused", "torch"], default="graph")
    a = sub.add_parser("diff")
    a.add_argument("ref")
    a.add_argument("ours")
    a.add_argument("--strict", action="store_true", help=f"apply contract C8 (near-tie {NEAR_TIE}, KL <= {MAX_KL}) and exit 1 on violation")
    a.add_argument("--noise", metavar="METAL_PROBS", default=None,
                   help="with --strict, apply contract C19: the limits become the max of the C8 ones and "
                        f"{NOISE:g} x what llama.cpp Metal shows over the same golden (METAL_PROBS)")
    args = ap.parse_args()
    {"fetch": fetch, "ours": ours, "diff": diff}[args.cmd](args)


if __name__ == "__main__":
    main()
