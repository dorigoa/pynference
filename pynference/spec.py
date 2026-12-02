"""Speculative decoding, engine side (contract C13): the drafter interface, an
n-gram drafter and the controller that picks k.

Nothing here touches a device or the clock: proposals come from the token ids
the session already has and `SpecController` counts tokens, so both ranks of a
tensor-parallel run propose and decide exactly the same things (3.4). The loop
that drives them is `Session._generate_spec` in `engine.py` (contract C14).

The n-gram search follows `bench/spec_sim.py` (plan S29 step 5), whose
acceptance rates were measured on real generations: the longest suffix of the
context (at most `max_n` tokens, at least `min_n`) that occurred earlier, most
recent occurrence first, proposing what followed it, up to `k` tokens. A match
only counts when `MIN_FOLLOW` tokens follow it inside the context: a match at
the very end has nothing to propose, and matching the suffix with one token of
room is the pending token echoing itself, not a prediction.
"""
from __future__ import annotations

MIN_FOLLOW = 2      # tokens that must follow a match for it to propose anything
KEEP = MIN_FOLLOW + 2   # occurrences kept per n-gram: enough to skip the ones
                        # too close to the end to propose (see _index)


class Drafter:
    """Contract C13: propose the tokens the target model is likely to emit.

    A drafter is stateless as far as the engine is concerned: it is told where
    the conversation stands (`begin`, `accept`) and asked for proposals
    (`draft`). The engine may call `draft` with a context longer than what it
    has confirmed (the sampled token still being verified)."""

    def begin(self, tokens: list[int]) -> None:
        """A generation starts on this context (called right after prefill)."""

    def draft(self, tokens: list[int], k: int) -> list[int]:
        """At most `k` proposed tokens after `tokens`; possibly none."""
        return []

    def accept(self, tokens: list[int]) -> None:
        """The real context, once the verification rolled back what it rejected."""


class NGramDrafter(Drafter):
    """Repeats what the model repeated before (contract C13).

    Incremental index: `dict` from an n-gram tuple to the start positions of
    its `KEEP` most recent occurrences, extended a few keys per token as the
    context grows. Only the confirmed context is indexed, so a rollback never
    invalidates a key; when the context stops extending the index is rebuilt
    from scratch. `KEEP` covers every occurrence that is too close to the end
    to propose (`MIN_FOLLOW` of them at most), so the first usable one is
    always in the list."""

    def __init__(self, max_n: int = 4, min_n: int = 2):
        if not 1 <= min_n <= max_n:
            raise ValueError(f"need 1 <= min_n <= max_n, got min_n={min_n}, max_n={max_n}")
        self.max_n, self.min_n = max_n, min_n
        self.seq: list[int] = []                                   # confirmed context
        self.index: dict[tuple[int, ...], list[int]] = {}          # n-gram -> last starts
        self.scanned: dict[int, int] = {n: 0 for n in range(min_n, max_n + 1)}

    def begin(self, tokens: list[int]) -> None:
        self._confirm(tokens)

    def accept(self, tokens: list[int]) -> None:
        self._confirm(tokens)

    def _confirm(self, tokens: list[int]) -> None:
        """Index every n-gram of the confirmed context, rebuilding if it diverged."""
        tokens = list(tokens)
        if len(tokens) < len(self.seq) or tokens[: len(self.seq)] != self.seq:
            self.seq, self.index = [], {}
            self.scanned = {n: 0 for n in range(self.min_n, self.max_n + 1)}
        if len(tokens) > len(self.seq):
            self.seq.extend(tokens[len(self.seq):])
        self._index(len(self.seq))

    def _index(self, length: int) -> None:
        seq = self.seq
        for n in range(self.min_n, self.max_n + 1):
            for p in range(self.scanned[n], length - n + 1):
                starts = self.index.get(tuple(seq[p:p + n]))
                if starts is None:
                    self.index[tuple(seq[p:p + n])] = [p]
                else:                              # positions arrive in order: last is most recent
                    starts.append(p)
                    if len(starts) > KEEP:
                        del starts[:-KEEP]
            self.scanned[n] = max(self.scanned[n], length - n + 1)

    def draft(self, tokens: list[int], k: int) -> list[int]:
        if k <= 0:
            return []
        hist = list(tokens)
        if hist[: len(self.seq)] != self.seq:      # caller lost the confirmed prefix
            self._confirm(hist)
        limit = len(hist) - MIN_FOLLOW
        for n in range(min(self.max_n, limit), self.min_n - 1, -1):
            for p in reversed(self.index.get(tuple(hist[-n:]), ())):
                if p + n <= limit:                 # enough room left to propose from
                    return hist[p + n:p + n + k]
        return []


class SpecController:
    """How many tokens to ask for (contract C13).

    Token counters only, no clock and no device reads: the two ranks of a TP
    run must choose the same k, or one waits forever on a collective (3.4).
    This first version keeps `k` at `k_max`; the adaptive rules come with the
    speed sections."""

    def __init__(self, k_max: int):
        if k_max < 1:
            raise ValueError(f"k_max must be >= 1, got {k_max}")
        self.k_max = k_max
        self.blocks = 0        # verification cycles run
        self.drafted = 0       # tokens proposed
        self.accepted = 0      # of those, the ones the model agreed with

    def k(self) -> int:
        return self.k_max

    def update(self, drafted: int, accepted: int) -> None:
        """One cycle ended: `drafted` proposed, `accepted` of them verified."""
        self.blocks += 1
        self.drafted += drafted
        self.accepted += accepted

    def stats(self) -> dict:
        rate = self.accepted / self.drafted if self.drafted else 0.0
        return {"blocks": self.blocks, "drafted": self.drafted,
                "accepted": self.accepted, "accept_rate": rate}


SPEC_KINDS = ("off", "ngram")
# the drafters a `--spec` option can ask for: `off` is the token-at-a-time loop the
# engine ran before speculation existed, `ngram` the drafter above (S32 step 2). A
# model with its own proposal head will add its own kind when it grows one.


def make_spec(kind: str, k: int, model, warn=lambda msg: None):
    """The `(drafter, controller)` a `--spec` option asks for, or `(None, None)` to
    generate exactly the way the engine did before speculation (C14: the session picks
    the loop by looking at the drafter, so `off` needs no second switch).

    Decided by the option and `model.spec_max` alone — no device, no clock, no random —
    so every rank of a tensor-parallel run builds the same pair and walks the same path
    through `Session.generate` (3.4). A model that cannot verify a block (`spec_max`
    below 2, e.g. one that has no `verify` yet) is not an error: `warn` says so and
    generation goes on token at a time.

    `k` is capped at `spec_max - 1` because the loop verifies `[pending] + draft`, which
    is `spec_max` rows at most. A `k` below 1 proposes nothing, which is `off` with
    extra steps, so it warns and turns speculation off too."""
    if kind not in SPEC_KINDS:
        raise ValueError(f"--spec must be one of {SPEC_KINDS}, got {kind!r}")
    if kind == "off":
        return None, None
    spec_max = getattr(model, "spec_max", 0)
    if spec_max < 2:
        warn(f"--spec {kind} needs a model that verifies a block (spec_max >= 2), "
             f"this one reports spec_max={spec_max}: continuing without speculation")
        return None, None
    k = min(int(k), spec_max - 1)
    if k < 1:
        warn(f"--spec-k {int(k)} proposes nothing: continuing without speculation")
        return None, None
    return NGramDrafter(), SpecController(k)
