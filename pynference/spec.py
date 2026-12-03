"""Speculative decoding, engine side (contract C13): the drafter interface, an
n-gram drafter, the nextn (MTP) drafter that runs a model's own proposal head,
and the controller that picks k.

Nothing here reads the clock: n-gram proposals come from the token ids the
session already has, `SpecController` counts tokens, and `MTPDrafter` takes the
proposals off a logit both ranks share (its head `all_gather`s it) and then
broadcasts them from rank 0, so both ranks of a tensor-parallel run propose and
decide exactly the same things (3.4). The loop that drives them is
`Session._generate_spec` in `engine.py` (contract C14).

The n-gram search follows `bench/spec_sim.py` (plan S29 step 5), whose
acceptance rates were measured on real generations: the longest suffix of the
context (at most `max_n` tokens, at least `min_n`) that occurred earlier, most
recent occurrence first, proposing what followed it, up to `k` tokens. A match
only counts when `MIN_FOLLOW` tokens follow it inside the context: a match at
the very end has nothing to propose, and matching the suffix with one token of
room is the pending token echoing itself, not a prediction.
"""
from __future__ import annotations

import torch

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


class MTPDrafter(Drafter):
    """A nextn head as a drafter (contract C13, plan S33): `head.step(token, h, pos)`
    returns the logits of the token following `token` and the hidden state for the step
    after that, so `k` proposals are `k` steps that feed each other.

    Two things make it different from the n-gram drafter, and they come from the head
    reading the *target's* KV instead of its own (plan 3.7):

    - every step of a cycle sits at the same position, the one of the pending token,
      which is `model.n_past` while the block has not been verified yet;
    - the head needs the target's post-norm hidden state of the last confirmed token
      (`h`), which the engine never hands over: the drafter reads it off the model
      (C11's `last_hidden`, plus `hidden_hook` for the tokens a `forward`/`decode`
      adds, which `verify` does not report — `accept` picks the row itself).

    Nothing is kept about the KV and nothing is rolled back: the target's cache *is*
    the drafter's state, and `model.rollback` moves both. The proposals are the greedy
    token of each step, broadcast from rank 0 (`tp.broadcast`) so the ranks cannot
    diverge on a last bit of an otherwise identical logit (3.4). `steps` and `desync`
    are counters for the report; a `desync` costs acceptance, never correctness — the
    target verifies every proposal.

    A head with `own_kv` (the Qwen3.8 block of S36, plan 3.8) is the other case: it
    attends a cache of its own, so keeping *that* aligned is the drafter's job too.
    Every token the model takes through `forward`/`decode` adds one row — row `p` is
    `(embedding(token_p), hidden of token_{p-1})`, and the predecessor is the hook's
    newest row or `h` itself — while the rows the steps of a cycle wrote from their own
    hidden states are dropped in `accept` and rewritten from the target rows of the
    tokens it kept. Positions then advance across a cycle, one per proposal, and a cache
    that does not line up is counted and clamped, never raised over: a stale row costs
    draft quality, never text."""

    def __init__(self, head, model=None, tp=None):
        self.head = head
        self.model = head.target if model is None else model
        self.tp = head.tp if tp is None else tp
        self.conf = 0                        # confirmed context length `h` was taken at
        self.h: torch.Tensor | None = None   # [1, D] hidden of its last token
        self._hook_h: torch.Tensor | None = None
        self._hook_pos = -1                  # position that hidden belongs to
        self._prev_hook = getattr(self.model, "hidden_hook", None)
        self.own = bool(getattr(head, "own_kv", False))   # the head keeps its own KV (S36)
        self.steps = 0        # head steps run
        self.desync = 0       # confirms/proposals the model state did not line up with
        self.model.hidden_hook = self._on_hidden

    # ---- keeping the hidden state of the last confirmed token ----
    def _on_hidden(self, tokens, hidden, pos0) -> None:
        """C11's hook: `forward`/`decode` just added `tokens` at `pos0`; remember the
        hidden state of the newest one (a clone: the model's rows are static buffers),
        and hand the piece to a head with its own cache before that row moves."""
        if self.own:
            self._fill_own(list(tokens), hidden, pos0)
        self._hook_h = hidden[-1:].clone()
        self._hook_pos = pos0 + len(tokens) - 1
        if self._prev_hook is not None:      # another consumer keeps working
            self._prev_hook(list(tokens), hidden, pos0)

    # ---- a head with a cache of its own: keeping that cache the context's length ----
    def _before(self, pos0: int) -> torch.Tensor | None:
        """The target hidden state of the token at `pos0 - 1`, the predecessor the rows
        about to be written are conditioned on: the newest row the hook reported when that
        is its token, else `h`, which is exactly that row whenever `conf == pos0` says the
        drafter is aligned with the context. A context the drafter never followed has no
        honest answer: count it and answer `None` (zeros), which costs draft quality and
        never text."""
        if self._hook_h is not None and self._hook_pos == pos0 - 1:
            return self._hook_h
        if self.h is not None and self.conf == pos0:
            return self.h
        self.desync += 1
        return None

    def _fill_own(self, tokens: list[int], hidden: torch.Tensor, pos0: int) -> None:
        """The rows `pos0`.. of the block's cache, from the hook's report: row `p` is
        built from `hidden[p - pos0]`'s predecessor, so the piece needs one row in front
        of it and none at `pos0 == 0`, where the context (and the cache) starts over."""
        if pos0 == 0:
            self.head.reset()               # the rows of the old context are gone
            prev = None
        else:
            prev = self._before(pos0)
        if self.head.n_kv != pos0:
            # a cache that does not stop where the context does: the surplus rows are
            # proposals the model never took, the gap ones rows we were never told about.
            # Both are counted and cut -- an exception here would cost a whole request.
            self.desync += 1
            self.head.n_kv = pos0
        self.head.fill(tokens, hidden, pos0, prev)

    def begin(self, tokens: list[int]) -> None:
        self.conf = 0                       # a new generation: nothing we knew applies
        if self.own and self.head.n_kv != len(tokens):
            self.desync += 1                # a prompt row did not come through the hook
        self._confirm(tokens, first=True)

    def accept(self, tokens: list[int]) -> None:
        self._confirm(tokens)

    def _confirm(self, tokens: list[int], first: bool = False) -> None:
        """Point `h` at the hidden state of the last token of the confirmed context.

        The model's `last_hidden` holds the rows of its last call: one row for a
        `forward`/`decode`, `T` rows for a `verify` (C11), and a `verify` is exactly the
        case where the engine rolls back and calls `accept`, so the row of the last kept
        token is `len(tokens) - 1 - self.conf` — its position minus the position the
        verify started at, which is the length we confirmed before it."""
        n = len(tokens)
        want = n - 1                        # position of the last confirmed token
        added = n - self.conf               # tokens the model took since the last confirm
        h: torch.Tensor | None = None
        lh = getattr(self.model, "last_hidden", None)
        if lh is not None:
            if lh.dim() == 1:
                lh = lh[None]
            if lh.shape[0] == 1:
                if added == 1 or (first and self.conf == 0):
                    h = lh                  # forward/decode/prefill: the row is the newest token
            elif 0 <= want - self.conf < lh.shape[0]:
                h = lh[want - self.conf:want - self.conf + 1]     # the rows of a verify
        if h is None and self._hook_pos == want:
            h = self._hook_h
        if self.own:
            self._realign_own(tokens, lh)   # runs on the old `h`: see its docstring
        if h is not None:
            self.h = h.clone().float()      # C11: those buffers are static, always copy
        elif self.conf != n:
            self.desync += 1                # stale hidden: drafts get worse, never wrong
        self.conf = n

    def _realign_own(self, tokens: list[int], lh: torch.Tensor | None) -> None:
        """Rewrite the rows of the last cycle from the target's own hidden states.

        The steps of that cycle wrote one row per proposal, each conditioned on the
        hidden state the *previous proposal* got out of the block -- the head's own, not
        the model's. `verify` decided which of those tokens the model keeps and left its
        rows in `last_hidden`, so the rows `conf`..`n - 1` of the block's cache go back
        with the model's hidden states in front of them, `self.h` (the state of the token
        before the block) being the predecessor of the first. The row of `conf` comes out
        identical to the one the first step wrote -- it is conditioned on a confirmed
        token -- and rewriting it too keeps one rule for the whole block (plan S36).

        Must run before `self.h` moves to the last kept token, and after a `rollback`,
        which is where the engine calls `accept`: the model's rows are still the verify's."""
        start = self.conf                   # where the verify started: the rewrite starts too
        if lh is None or lh.shape[0] <= 1:
            return                          # a plain forward/decode: the hook wrote that row
        kept = len(tokens) - start          # 1..T: pending, plus the proposals that stayed
        if kept <= 0:
            return
        if lh.shape[0] < kept:              # fewer rows than tokens kept: no honest rewrite
            self.desync += 1
            return
        self.head.n_kv = start              # drop the rows of the proposals it did not take
        self.head.fill(tokens[start:], lh[:kept], start, self.h)

    # ---- proposing ----
    def draft(self, tokens: list[int], k: int) -> list[int]:
        """`k` greedy proposals after `tokens` (= the confirmed context + the pending
        token): the first step is fed the pending token and the hidden state of the
        token before it, each later one its own token and its own hidden state, and all
        of them the position `model.n_past` (3.7) -- except in a head with its own cache,
        where each proposal sits one position further than the last, because each one is
        written as a row of that cache and read by the next step (3.8).

        Only the first token comes from the host: a step's `argmax` is handed to the next
        step as it stands on the device, so a `k`-step cycle is one host round trip at the
        end (the `tolist()` of the broadcast) instead of `k` of them (S34 step 2 -- the step
        is launch-bound, and a sync in the middle of it is the one thing a captured graph
        could not survive)."""
        if k <= 0 or self.h is None or not tokens:
            return []
        if len(tokens) - 1 != self.conf:    # not the context we are aligned with
            self.desync += 1
        pos = int(self.model.n_past)
        if self.own and self.head.n_kv != pos:
            # the block's cache has to stop exactly where the context does, or its steps
            # would write rows over the wrong position. An empty draft costs this cycle's
            # speed-ups and nothing else, and the hook of the next step re-aligns it.
            self.desync += 1
            return []
        tok, h, ids = tokens[-1], self.h, []
        for i in range(k):
            logit, h = self.head.step(tok, h, pos + i if self.own else pos)
            self.steps += 1
            tok = logit.argmax()            # `step` takes a device token: no host in between
            ids.append(tok)
        t = torch.stack(ids).to(torch.int32)
        return [int(i) for i in self.tp.broadcast(t, src=0).tolist()]


# ------------------------------------------------------------------ the cycle's price
#
# `SPEC_COST[drafter][T]` is what a verification cycle of `T` rows costs (`T = k + 1`, the
# pending token plus its `k` proposals; `spec_cost` takes the `k` and does that step),
# measured in units of one decode step of the same path (so `k = 0`, the plain step the
# engine falls back to, costs exactly 1.0 and its gain is 1.0 by construction). A cycle
# verifies `k + 1` rows — the pending token plus the proposals — and pays the proposals
# themselves, the rollback and the `k + 1` samplings:
#
#     cost(k) = (verify(k+1) + rollback + draft(k) + (k+1)·sample) / (decode + sample)
#
# Job S34-2 measured each piece at prefill 128, the depth of the bench's prompts, with
# the head `step` on its captured graph (the default: `Gemma4MTP.use_graph = True`), and
# the same section measured that the price does not move with the prompt (78 vs 513 ids
# agree within 0,3%) nor with the depth of the cache (128 vs 512: +0,7%). That is what
# lets the controller carry these as **code constants**: it never reads a clock, which
# is also the only way the two ranks can agree on a k (3.4, and the trap of the sheet).
#
# The `ngram` row is **derived, not measured**: the same `verify` + `rollback` + `sample`
# without the proposal term, because the n-gram drafter was measured at 0,001-0,003 ms
# (a dictionary lookup on ids both ranks already have). With the head captured the two
# rows are nearly the same (within 0,18 of a decode step at k = 7), so the choice of k is
# decided by the acceptance, not by the price of a proposal any more.
SPEC_COST: dict[str, tuple[float, ...]] = {
    #          T =  0    1    2     3     4     5     6     7     8
    "mtp":   (0.00, 1.00, 1.20, 1.41, 1.70, 2.05, 2.33, 2.60, 2.91),
    "ngram": (0.00, 1.00, 1.20, 1.38, 1.64, 1.96, 2.21, 2.45, 2.73),
}


def spec_cost(drafter: str, k: int) -> float:
    """The cost in decode steps of a cycle that proposes `k` tokens (S34 step 1 and 2).

    Past the measured table the price grows linearly with the rows: `verify` is already
    eager from T = 4 (`verify_graph_ts = (2, 3)`, S32) and every piece of the cycle is
    linear in T there, so one more row costs what the last measured one did. Nothing
    asks for that in practice — `make_spec` caps k at `spec_max - 1`, which is exactly
    the last column — it is here so a model with a wider `spec_max` degrades by
    extrapolating instead of crashing on the rank that has it."""
    if drafter not in SPEC_COST:
        raise ValueError(f"no measured cost for a {drafter!r} drafter, "
                         f"SPEC_COST has {sorted(SPEC_COST)}")
    row = SPEC_COST[drafter]
    T = int(k) + 1
    if T < len(row):
        return row[T]
    return row[-1] + (T - len(row) + 1) * (row[-1] - row[-2])


class SpecController:
    """How many tokens to ask for (contract C13).

    Token counters only, no clock and no device reads: the two ranks of a TP run
    must choose the same k, or one waits forever on a collective (3.4). Everything
    the choice reads is a counter `update` was handed about ids both ranks already
    have, so the two ranks walk the same sequence of k forever — including the
    sleeping and the retries.

    The rule (plan S34 step 3) is what the profile above pays for. A cycle that
    proposes `k` tokens brings back `1 + E[accepted | k]` of them — the pending one
    the model always confirms, plus the proposals it agreed with — and costs
    `spec_cost(drafter, k)` decode steps, so the tokens per unit of time it buys are

        gain(k) = (1 + E[accepted | k]) / spec_cost(drafter, k)

    and the k to ask for is the one that maximizes it: the k the drafter is *worth*
    at, not the deepest one it is able to reach. `E[accepted | k]` sums the moving
    average of the acceptance of each **position** of the draft over the last
    `WINDOW` cycles (the acceptance of a position = how often a proposal that deep
    was right; a position nobody proposed is not a rejection), because the deeper
    the proposal the less often it is right, and a drafter that is right 94% at
    position 0 and 75% at position 2 earns nothing by going past that.

    Until a position has been proposed the controller does not let a k that deep
    win, so a fresh controller climbs one step per cycle rather than betting the
    first block on a k it has never seen; the positions past the deepest ever
    drafted are estimated from the last measured one times `TAIL` per step (the
    S33 battery's per-position decay, 0,7-0,85 on real prompts), which is what a
    k one step beyond the evidence is judged on. That estimate is also what stops
    the climb, so `k_max` is a ceiling and not a target: on the battery no prompt
    had a better fixed k than 3, and a controller fed a perfect drafter stops at 3
    too, which is the price of extrapolating instead of exploring.

    `GAIN_MIN`/`LOW_LIMIT`/`RETRY` are the sheet's sleep: after `LOW_LIMIT`
    verifications in a row whose best estimated gain is under `GAIN_MIN` it stops
    proposing (k = 0, which makes `Session._generate_spec` take its plain
    token-at-a-time branch), and since a sleeping cycle emits exactly one token the
    counter of sleeping cycles *is* the counter of tokens, so it retries once every
    `RETRY` tokens — one proposal, the cheapest test there is. The retry's own
    verification is what the window hears, so it reopens the controller if the text
    improved and re-arms the sleep if it did not: a drafter that is never worth it
    pays one proposal per `RETRY` tokens and nothing else, 3% of a decode step where
    proposing anyway would pay a whole verification, and a sleep that was wrong
    forgets its evidence in the `WINDOW` retries it takes to replace it.

    `adaptive=False` pins k at `k_max`, the way the controller worked through S32 and
    S33: `bench/spec_bench.py` runs the two side by side, and the engine's contract
    tests (C14) want a k they can predict.
    """

    WINDOW = 32         # cycles the moving average of the acceptance runs on
    TAIL = 0.7          # decay estimated onto positions the window never saw proposed
    PRIOR = 0.69        # acceptance of the first proposal of a context with no history:
                        # the mean per-proposal acceptance the S33 battery measured
    GAIN_MIN = 1.05     # gain under which proposing is not worth a plain step
    LOW_LIMIT = 8       # verifications in a row at `GAIN_MIN` or less: sleep
    RETRY = 32          # tokens (sleeping cycles) between the retries

    def __init__(self, k_max: int, drafter: str = "mtp", adaptive: bool = True):
        if k_max < 1:
            raise ValueError(f"k_max must be >= 1, got {k_max}")
        if drafter not in SPEC_COST:
            raise ValueError(f"drafter must be one of {sorted(SPEC_COST)}, got {drafter!r}")
        self.k_max, self.drafter, self.adaptive = int(k_max), drafter, bool(adaptive)
        self.blocks = 0        # verification cycles run
        self.drafted = 0       # tokens proposed
        self.accepted = 0      # of those, the ones the model agreed with
        self.gain = 1.0        # the estimated gain of the k `k()` last chose
        self._seen: list[tuple[int, int]] = []   # the window: (drafted, accepted) per cycle
        self._choices = [0] * (self.k_max + 1)   # how many times each k was chosen
        self._low = 0          # cycles in a row worth less than GAIN_MIN
        self._asleep = False
        self._since_try = 0    # tokens taken at k = 0 since the last retry

    # ---- what the window says about this drafter, right now ----
    def _rate(self, i: int) -> float | None:
        """How often a proposal at position `i` was right over the window, or None when
        the window never proposed that deep. The denominator counts the cycles that
        **proposed** it: a chain cut short at position 2 says nothing about 3."""
        tried = kept = 0
        for drafted, accepted in self._seen:
            if drafted > i:
                tried += 1
                kept += 1 if accepted > i else 0
        return kept / tried if tried else None

    def _expect(self, k: int) -> float:
        """E[accepted | k]: the expected number of proposals the model will confirm.

        The `TAIL` on a position never drafted is what makes a controller **stop** climbing:
        the marginal proposal at the frontier is worth about `rate · TAIL` tokens for
        `Δcost` steps, so once the average gain of the block is above it (2,1 with the
        acceptance of the best prompt of the battery, where `rate · TAIL` is 0,64) the deeper
        k cannot win, whatever the cap allows. `k_max` is therefore a ceiling, not a target:
        with the head and the target of this section, no prompt has a better fixed k than
        k = 3 (see the `k=1..7` rows of `tests/cpu/_s34_controller_sim.py`)."""
        total, last = 0.0, self.PRIOR
        for i in range(k):
            rate = self._rate(i)
            if rate is None:
                rate = last if i == 0 else last * self.TAIL
            total, last = total + rate, rate
        return total

    def _deepest(self) -> int:
        """The deepest position the window saw proposed, -1 when the window is empty."""
        return max((drafted - 1 for drafted, _ in self._seen), default=-1)

    def _pick(self) -> int:
        """The k with the best estimated gain; ties go to the smaller k, which is the
        cheaper one and the same tie on every rank. Only the adaptive controller is ever
        asked to estimate (`k()` returns `k_max` straight away for a pinned one)."""
        top = min(self.k_max, self._deepest() + 2)
        best_k, best_gain = 1, 0.0
        for k in range(1, top + 1):
            gain = (1.0 + self._expect(k)) / spec_cost(self.drafter, k)
            if gain > best_gain:
                best_k, best_gain = k, gain
        self.gain = best_gain
        return best_k

    # ---- the two calls `Session._generate_spec` makes ----
    def k(self) -> int:
        """Proposals to ask for this cycle. Called once per cycle, and the only place the
        sleeping advances: `update` never runs on a cycle that proposed nothing (the engine
        takes its token-at-a-time branch and never reaches the counter), so the sleep could
        be counted nowhere else — and a sleeping cycle emits exactly one token, which is
        what makes `RETRY` a number of tokens and not of cycles.

        A retry asks for **one** proposal, not for the k the estimate likes: the estimate
        that put it to sleep is the least trustworthy thing it owns, and one proposal costs
        1,20 of a decode step where a deep one costs up to 2,91 — a retry that had to pay
        the deepest price to test the least trusted evidence would make the sleep cost more
        than the speculation it is meant to escape."""
        if not self.adaptive:                 # pinned: no estimate, no sleep, no window
            self._choices[self.k_max] += 1
            return self.k_max
        if self._asleep:
            if self._since_try < self.RETRY:
                self._since_try += 1        # one token at a time until the retry
                return 0
            self._since_try = 0             # this cycle is the retry; `update` judges it
            k = 1
        else:
            k = self._pick()
        self._choices[k] += 1
        return k

    def update(self, drafted: int, accepted: int) -> None:
        """One cycle ended: `drafted` proposed, `accepted` of them verified."""
        self.blocks += 1
        self.drafted += drafted
        self.accepted += accepted
        if not self.adaptive:
            return
        self._seen.append((int(drafted), int(accepted)))
        if len(self._seen) > self.WINDOW:
            del self._seen[0]
        self._pick()                    # the new window, so `gain` is the next cycle's
        if self.gain < self.GAIN_MIN:
            self._low += 1
            if self._low >= self.LOW_LIMIT:
                self._asleep, self._since_try = True, 0
        else:
            self._low, self._asleep = 0, False

    # ---- what it reports ----
    def stats(self) -> dict:
        """The counters contract C15 reports (the `[stats]` line, the bench's table).
        These four keys are what the server and the bench read; the knobs are in `tune()`.
        A pinned and an adaptive controller report the same four, so nothing downstream
        can tell them apart."""
        rate = self.accepted / self.drafted if self.drafted else 0.0
        return {"blocks": self.blocks, "drafted": self.drafted,
                "accepted": self.accepted, "accept_rate": rate}

    def tune(self) -> dict:
        """What the controller believes right now: the moving average per position, the
        expectation built on it, the price of each k, how many times each k was chosen
        and the state of the sleep. Counters and estimates only — like `k()`, readable on
        both ranks with nothing to disagree about."""
        return {"drafter": self.drafter, "adaptive": self.adaptive, "k_max": self.k_max,
                "gain": round(self.gain, 4), "asleep": self._asleep, "low": self._low,
                "since_try": self._since_try, "window": len(self._seen),
                "rates": [self._rate(i) for i in range(self.k_max)],
                "expect": [round(self._expect(k), 3) for k in range(1, self.k_max + 1)],
                "cost": [round(spec_cost(self.drafter, k), 3) for k in range(1, self.k_max + 1)],
                "choices": self._choices[1:]}


def _mtp_drafter(target, draft_model, warn=lambda msg: None):
    """The nextn drafter of a model that has a proposal head (S33): the target's
    architecture alone decides which head fits it, so both ranks ask for the same one.

    The head is loaded here, because `make_spec` runs on every rank with the same
    arguments and the ranks must end up with the same drafter (3.4). The head is a
    `Gemma4MTP`-like object; the target is already loaded — `make_spec` is called right
    after `load_model`, which is what the head needs it for. Where the head lives is the
    model's own module's business:

    - `gemma4`: a separate `gemma4-assistant` GGUF — the option's path, or the default of
      the module (S33);
    - `qwen35`: `blk.{n_layer}` of the model file itself, so there is no file to name and
      `--spec-draft-model` has nothing to point at — said so, not obeyed (S36, plan 3.8).
    """
    arch = getattr(getattr(target, "g", None), "arch", None)
    if arch == "qwen35":
        from .models.qwen35_mtp import load_head      # after the target, on every rank
        if draft_model is not None and str(draft_model).strip():
            warn("Qwen3.8 ships its MTP block inside the model file: "
                 "--spec-draft-model is ignored")
        return MTPDrafter(load_head(target))          # head.target/.tp drive the wrapping
    if arch != "gemma4":
        raise ValueError(f"--spec mtp has no nextn head for a {arch!r} target yet "
                         f"(gemma4 and qwen35 are the only ones so far, plans S33/S36)")
    from .models.gemma4_mtp import load_head          # after the target, on every rank
    return MTPDrafter(load_head(draft_model, target), target)


SPEC_KINDS = ("off", "ngram", "mtp")
# the drafters a `--spec` option can ask for: `off` is the token-at-a-time loop the
# engine ran before speculation existed, `ngram` the drafter of S32 step 2, `mtp` the
# nextn head a model ships beside itself (S33 step 4) — a separate file for gemma4
# (`--spec-draft-model`, or the module's default), the model file itself for qwen35 (S36).


def make_spec(kind: str, k: int, model, warn=lambda msg: None, draft_model=None,
              adaptive: bool = True):
    """The `(drafter, controller)` a `--spec` option asks for, or `(None, None)` to
    generate exactly the way the engine did before speculation (C14: the session picks
    the loop by looking at the drafter, so `off` needs no second switch).

    Decided by the option, `model.spec_max` and `draft_model` alone — no device, no
    clock, no random — so every rank of a tensor-parallel run builds the same pair and
    walks the same path through `Session.generate` (3.4). A model that cannot verify a
    block (`spec_max` below 2, e.g. one that has no `verify` yet) is not an error: `warn`
    says so and generation goes on token at a time.

    `draft_model` is the nextn GGUF of `--spec mtp`; the model's own module picks the
    default, and a head that is not there or does not fit the target is an error rather
    than a quiet `off`, because the user asked for it by name.

    `k` is capped at `spec_max - 1` because the loop verifies `[pending] + draft`, which
    is `spec_max` rows at most. A `k` below 1 proposes nothing, which is `off` with
    extra steps, so it warns and turns speculation off too.

    With `adaptive` (the default) that k is the **ceiling** the controller may ask for,
    and the controller picks a smaller one — or none, and sleeps — from the acceptance
    it measures as it goes (S34 step 3). `adaptive=False` asks for exactly k each cycle,
    which is what the bench runs the adaptive one against. Which drafter it is gets
    carried to the controller because the two have different prices for a proposal
    (`SPEC_COST`), and it is decided here rather than asked of the drafter so that both
    ranks build the same controller from the same arguments (3.4)."""
    if kind not in SPEC_KINDS:
        raise ValueError(f"--spec must be one of {SPEC_KINDS}, got {kind!r}")
    if draft_model is not None and kind != "mtp":
        warn(f"--spec-draft-model is a --spec mtp option: ignored with --spec {kind}")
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
    if kind == "mtp":
        return _mtp_drafter(model, draft_model, warn), SpecController(k, "mtp", adaptive)
    return NGramDrafter(), SpecController(k, "ngram", adaptive)
