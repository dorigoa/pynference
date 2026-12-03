"""Design check for S34 step 3: drive the real adaptive `SpecController` over the
per-position acceptance the S33 battery measured, and compare it with every fixed k on the
**same** measurement (tokens per decode step, with the standard error of the mean): the
rule cannot see that optimum, it can only estimate it from the moving average, so what is
worth knowing is how far the estimate lands and how much it costs when it lands wrong.

Two things the per-prompt table cannot show are printed after it: what a sleeping controller
costs on text where speculation is worthless, and how long it takes to notice that the text
changed. `test_spec_controller.py` asserts the conclusions this settled; the numbers here are
how the thresholds (`WINDOW`, `TAIL`, `GAIN_MIN`, `LOW_LIMIT`, `RETRY`) were chosen, and are
the reason the sleep asks for one proposal on its retry instead of the k it likes.

Not a test: nothing is asserted, it prints. It lives in `tests/cpu/` because that is a path
the CPU machine gets synced to (`scripts/remote.sh` excludes `scratch/`), under a name pytest
ignores; `test_spec_controller.py` imports `PROFILES` and `run` from it, so the two cannot
drift apart. Run it with the GPUs hidden:

    scripts/cpu.sh 'python -I -q tests/cpu/_s34_controller_sim.py'
"""
import random
import statistics
import sys

sys.path.insert(0, ".")
from pynference.spec import SpecController, spec_cost  # noqa: E402

# the per-position acceptance of the S33 battery (k = 3), the same rows S33's report prints,
# plus the two the sheet's "nessun prompt sotto 0,97x" bar needs: a drafter that is rarely
# right, and one that never is (a head on a target it does not fit, an n-gram on random text)
PROFILES = {
    "code-write": (0.944, 0.861, 0.750),
    "code-edit": (0.957, 0.871, 0.829),
    "summarize": (0.900, 0.886, 0.871),
    "json-extract": (0.868, 0.776, 0.724),
    "chat-en": (0.717, 0.609, 0.446),
    "chat-it": (0.683, 0.452, 0.327),
    "hopeless": (0.10, 0.05, 0.02),
    "broken": (0.0, 0.0, 0.0),
}


def rate(profile, i):
    """The measured rate of position i, extended past the measured ones as the rule does."""
    p = profile
    return p[i] if i < len(p) else p[-1] * SpecController.TAIL ** (i - len(p) + 1)


def phases(profiles, cycles):
    """[(name, profile, cycles)]: one profile, or the same number of cycles of each."""
    if isinstance(profiles, tuple):
        return [("one", profiles, cycles)]
    n = cycles // len(profiles)
    return [(f"{i}:{name}", prof, n if i < len(profiles) - 1 else cycles - n * (len(profiles) - 1))
            for i, (name, prof) in enumerate(profiles)]


def run(profiles, k_max=7, cycles=1200, seed=7, drafter="mtp", forced=None):
    """One arm over `profiles` (a per-position tuple, or a list of names to switch between).

    Returns (tokens per decode step, {k: the ratios it produced}, sleeping cycles, the
    controller). The engine is modelled as it is: a cycle that proposes nothing (k = 0) emits
    one token, costs one decode step, and is never reported to `update`, because the engine
    takes its token-at-a-time branch and never reaches the drafter."""
    rng = random.Random(seed)
    c = SpecController(k_max, drafter)
    per_k: dict[int, list[float]] = {}
    asleep = 0
    left = list(phases(profiles, cycles))
    for _ in range(cycles):
        while left and left[0][2] == 0:
            left.pop(0)
        name, prof, _ = left[0]
        left[0] = (name, prof, left[0][2] - 1)
        k = forced if forced is not None else c.k()
        if k == 0:
            asleep += 1
            per_k.setdefault(0, []).append(1.0)          # 1 token / 1 decode step
            continue
        accepted = 0
        for i in range(k):                               # a chain stops at the first rejection
            if rng.random() < rate(prof, i):
                accepted += 1
            else:
                break
        if forced is None:
            c.update(k, accepted)
        per_k.setdefault(k, []).append((1.0 + accepted) / spec_cost(drafter, k))
    vals = [v for rows in per_k.values() for v in rows]
    return sum(vals) / len(vals), per_k, asleep, c


def mean_se(vals):
    """Mean and standard error of a list of per-cycle ratios: the arms below differ by a few
    percent, so an arm whose spread is printed is an arm whose difference is believed."""
    if len(vals) < 2:
        return sum(vals), 0.0
    return statistics.mean(vals), statistics.stdev(vals) / len(vals) ** 0.5


def _ks(per_k):
    return " ".join(f"k{i}:{len(r)}" for i, r in sorted(per_k.items()))


def main(cycles=1200):
    print("cost in decode steps, k = 0..7 (the rows spec.py ships):")
    print("  mtp  ", [round(spec_cost("mtp", k), 3) for k in range(8)])
    print("  ngram", [round(spec_cost("ngram", k), 3) for k in range(8)])
    print()

    for name, prof in PROFILES.items():
        rows = [(k,) + run(prof, cycles=cycles, forced=k)[:3]
                for k in (1, 2, 3, 4, 5, 6, 7, None)]
        best = max(rows, key=lambda r: r[1])
        print(f"== {name}: measured tok/step (mean +- sem, {cycles} cycles)")
        for k, tot, per_k, asleep in rows:
            tag = "adattivo" if k is None else f"k={k}"
            sem = mean_se([v for r in per_k.values() for v in r])[1]
            print(f"   {tag:9s} {tot:5.3f} +- {sem:5.4f}   asleep {asleep:4d}   {_ks(per_k)}"
                  + ("   <- migliore" if k == best[0] else ""))
        adap = [r for r in rows if r[0] is None][0][1]
        print(f"   vs off (1.000): meglio {best[1]:.2f}x, adattivo {adap:.2f}x "
              f"({adap / best[1]:.3f} del migliore), k=3 {[r for r in rows if r[0] == 3][0][1]:.2f}x")
        print()

    print("== the sleep, on text where speculation is worthless")
    for name in ("hopeless", "broken"):
        tot, per_k, asleep, _ = run(PROFILES[name], cycles=3 * cycles)
        wrong = run(PROFILES[name], cycles=3 * cycles, forced=3)[0]
        print(f"   {name:9s} adattivo {tot:5.3f}  k=3 {wrong:5.3f}  off 1.000  "
              f"asleep {asleep:4d}/{3 * cycles}  {_ks(per_k)}")
    print()

    print("== a prompt that changes halfway: chat-it, then code-write")
    tot, per_k, asleep, _ = run([("chat-it", PROFILES["chat-it"]),
                                 ("code-write", PROFILES["code-write"])], cycles=cycles)
    halves = [run(p, cycles=cycles // 2)[0] for p in
              (PROFILES["chat-it"], PROFILES["code-write"])]
    print(f"   adattivo {tot:5.3f} over both halves, {sum(halves) / 2:.3f} the best of both; "
          f"k used: {_ks(per_k)}, asleep {asleep}")
    print()

    print("== the ngram row, same profiles (a captured head costs 0,03 per extra proposal)")
    for name in ("chat-it", "code-write"):
        tot, per_k, _, _ = run(PROFILES[name], drafter="ngram")
        print(f"   {name:11s} adattivo {tot:5.3f}  k used {_ks(per_k)}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1200)
