"""How many tokens would an n-gram drafter get accepted? (S29 step 5)

Reads the greedy generations written by `bench/spec_cost.py --generate`
(`spec_gen_<model>.json` in a job's output directory: token ids, the prompt
ids, whether the logits stayed finite and how often the most frequent token
came back) and replays them against a pure-Python n-gram drafter:

  propose: the continuation, up to k tokens, of the most recent earlier
           occurrence of the last max_n tokens (longest suffix first, 2 ..
           max_n); nothing if the suffix never occurred before;
  accept:  greedy sampling only keeps a proposed token when it is exactly the
           one the target would have picked, so a proposal is accepted while
           it matches the real greedy tokens; each cycle then costs one verify
           and consumes the accepted tokens + 1 (the target's own token).

Prints, for every model and prompt, the mean accepted tokens per cycle for
k = 1..7 and max_n = 3, 4, 5, and flags the prompts whose acceptance does not
mean anything (non-finite logits, or one token dominating the generation:
plan S29 trap). Only the standard library: it runs on the Mac, no GPU.

    python3 bench/spec_sim.py                       # every jobs/*.out/spec_gen_*.json
    python3 bench/spec_sim.py FILE [FILE...] --ks 2 4 --max-n 4
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_GLOB = os.path.join(ROOT, "docs", "plans", "pynference", "jobs",
                            "*.out", "spec_gen_*.json")
KS = [1, 2, 3, 4, 5, 6, 7]        # plan S29 step 5
MAX_NS = [3, 4, 5]
MIN_MATCH = 2                     # a drafter needs at least a bigram to guess
TOP1_FRAC_BAD = 0.5               # one token in more than half the generation


def ngram_propose(hist: list[int], max_n: int, k: int) -> list[int]:
    """The k tokens an n-gram drafter proposes after `hist`.

    Longest suffix of `hist` (up to max_n tokens, at least MIN_MATCH) that
    occurred earlier in `hist`, most recent occurrence first; the proposal is
    what followed that occurrence, which the drafter can only know as far as
    `hist` goes. Empty when no suffix has been seen before.
    """
    for n in range(min(max_n, len(hist) - MIN_MATCH), MIN_MATCH - 1, -1):
        key = hist[-n:]
        # MIN_MATCH keeps the search clear of the suffix itself and of matches
        # at the very end, which would have nothing left to propose
        for start in range(len(hist) - n - MIN_MATCH, -1, -1):
            if hist[start:start + n] == key:
                return hist[start + n:start + n + k]
    return []


def simulate(seq: list[int], first: int, max_n: int, k: int) -> tuple[int, int]:
    """(accepted tokens, cycles) over one greedy sequence.

    `seq` is the whole token sequence (prompt ids + generated ids) and
    `first` the index of the last token the model has consumed when the loop
    starts (len(prompt) - 1): the drafter sees `seq[:j + 1]`, proposes, the
    target verifies, and the cycle consumes the accepted tokens plus the
    target's own token. Returns (0, 0) when there is nothing to generate.
    """
    j, accepted, cycles = first, 0, 0
    while j + 1 < len(seq):
        prop = ngram_propose(seq[:j + 1], max_n, k)
        a = 0
        while a < len(prop) and j + 1 + a < len(seq) and seq[j + 1 + a] == prop[a]:
            a += 1
        accepted += a
        cycles += 1
        j += a + 1
    return accepted, cycles


def mean_accepted(seq: list[int], first: int, max_n: int, k: int) -> float:
    """Accepted tokens per speculative cycle (0.0 when there are no cycles)."""
    accepted, cycles = simulate(seq, first, max_n, k)
    return accepted / cycles if cycles else 0.0


def flaw(rec: dict) -> str | None:
    """Why this generation says nothing about acceptance, or None."""
    gen = rec.get("gen") or []
    if len(gen) < 16:
        return f"only {len(gen)} tokens generated"
    if rec.get("all_finite") is False:
        return "non-finite logits"
    top, cnt = Counter(gen).most_common(1)[0]
    if cnt / len(gen) > TOP1_FRAC_BAD:
        return f"token {top} in {cnt}/{len(gen)} generations (n-gram acceptance is fake)"
    return None


def analyze(rec: dict, ks=KS, max_ns=MAX_NS) -> dict:
    """Mean accepted tokens per cycle for every (max_n, k) of one generation."""
    prompt = rec.get("prompt") or []
    seq = list(prompt) + list(rec.get("gen") or [])
    first = len(prompt) - 1
    return {"name": rec["name"],
            "n_prompt": len(prompt),
            "n_gen": len(rec.get("gen") or []),
            "flaw": flaw(rec),
            "acc": {f"{max_n}/{k}": mean_accepted(seq, first, max_n, k)
                    for max_n in max_ns for k in ks}}


def _fmt(rec: dict, ks, max_ns) -> list[str]:
    out = [f"  {rec['name']:<12s}" + "".join(
        f"{rec['acc'][f'{m}/{k}']:6.2f}" for m in max_ns for k in ks)
        + (f"   <- {rec['flaw']}" if rec["flaw"] else "")]
    for m in max_ns:                       # machine-readable lines for the report
        for k in ks:
            out.append(f"SIM {rec['name']} max_n={m} k={k} acc={rec['acc'][f'{m}/{k}']:.3f}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("files", nargs="*", help="spec_gen_*.json (default: every job output)")
    ap.add_argument("--ks", type=int, nargs="+", default=KS, help="tokens proposed per cycle")
    ap.add_argument("--max-n", type=int, nargs="+", default=MAX_NS, help="n-gram order")
    args = ap.parse_args(argv)

    files = args.files or sorted(glob.glob(DEFAULT_GLOB))
    if not files:
        print(f"no spec_gen_*.json found ({DEFAULT_GLOB}): run bench/spec_cost.py --generate",
              file=sys.stderr)
        return 1
    print("# n-gram drafter replayed on greedy generations: mean accepted tokens per cycle "
          f"(k = {args.ks}, max_n = {args.max_n})")
    for path in files:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        print(f"\n[{data['model']}] {os.path.basename(path)}")
        print(" " * 14 + "".join(f"{str(m) + '/' + str(k):>6s}"
                                 for m in args.max_n for k in args.ks) + "   (max_n/k)")
        good: dict[str, list[float]] = {}
        for rec in data["prompts"]:
            if rec.get("too_long"):
                print(f"  {rec['name']:<12s}   skipped: prompt {rec.get('n_prompt')} tokens"
                      f" does not fit the context")
                continue
            a = analyze(rec, args.ks, args.max_n)
            print("\n".join(_fmt(a, args.ks, args.max_n)))
            if not a["flaw"]:
                good[a["name"]] = [a["acc"][key] for key in a["acc"]]
        if good:
            mean = [sum(v[i] for v in good.values()) / len(good)
                    for i in range(len(next(iter(good.values()))))]
            print(f"  {'MODEL MEAN':<12s}" + "".join(f"{v:6.2f}" for v in mean)
                  + f"   over {len(good)} sound prompts")
    return 0


if __name__ == "__main__":
    sys.exit(main())
