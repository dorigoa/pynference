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
    target verifies every proposal."""

    def __init__(self, head, model=None, tp=None):
        self.head = head
        self.model = head.target if model is None else model
        self.tp = head.tp if tp is None else tp
        self.conf = 0                        # confirmed context length `h` was taken at
        self.h: torch.Tensor | None = None   # [1, D] hidden of its last token
        self._hook_h: torch.Tensor | None = None
        self._hook_pos = -1                  # position that hidden belongs to
        self._prev_hook = getattr(self.model, "hidden_hook", None)
        self.steps = 0        # head steps run
        self.desync = 0       # confirms/proposals the model state did not line up with
        self.model.hidden_hook = self._on_hidden

    # ---- keeping the hidden state of the last confirmed token ----
    def _on_hidden(self, tokens, hidden, pos0) -> None:
        """C11's hook: `forward`/`decode` just added `tokens` at `pos0`; remember the
        hidden state of the newest one (a clone: the model's rows are static buffers)."""
        self._hook_h = hidden[-1:].clone()
        self._hook_pos = pos0 + len(tokens) - 1
        if self._prev_hook is not None:      # another consumer keeps working
            self._prev_hook(list(tokens), hidden, pos0)

    def begin(self, tokens: list[int]) -> None:
        self.conf = 0                       # a new generation: nothing we knew applies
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
        if h is not None:
            self.h = h.clone().float()      # C11: those buffers are static, always copy
        elif self.conf != n:
            self.desync += 1                # stale hidden: drafts get worse, never wrong
        self.conf = n

    # ---- proposing ----
    def draft(self, tokens: list[int], k: int) -> list[int]:
        """`k` greedy proposals after `tokens` (= the confirmed context + the pending
        token): the first step is fed the pending token and the hidden state of the
        token before it, each later one its own token and its own hidden state, and all
        of them the position `model.n_past` (3.7).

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
        tok, h, ids = tokens[-1], self.h, []
        for _ in range(k):
            logit, h = self.head.step(tok, h, pos)
            self.steps += 1
            tok = logit.argmax()            # `step` takes a device token: no host in between
            ids.append(tok)
        t = torch.stack(ids).to(torch.int32)
        return [int(i) for i in self.tp.broadcast(t, src=0).tolist()]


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


def _mtp_drafter(target, draft_model):
    """The nextn drafter of a model that has a proposal head (S33): the target's
    architecture alone decides which head file fits it, so both ranks ask for the same one.

    The head is loaded here, from the option's path (or the default of the model's own
    module), because `make_spec` runs on every rank with the same arguments and the ranks
    must end up with the same drafter (3.4). The head is a `Gemma4MTP`-like object reading
    the target's cache; the target is already loaded — `make_spec` is called right after
    `load_model`, which is what the head needs it for."""
    arch = getattr(getattr(target, "g", None), "arch", None)
    if arch != "gemma4":
        raise ValueError(f"--spec mtp has no nextn head for a {arch!r} target yet "
                         f"(gemma4 is the only one so far, plan S33)")
    from .models.gemma4_mtp import load_head        # after the target, on every rank
    return MTPDrafter(load_head(draft_model, target), target)


SPEC_KINDS = ("off", "ngram", "mtp")
# the drafters a `--spec` option can ask for: `off` is the token-at-a-time loop the
# engine ran before speculation existed, `ngram` the drafter of S32 step 2, `mtp` the
# nextn head a model ships beside itself (S33 step 4), which needs the target's
# `--spec-draft-model` file (or its own default).


def make_spec(kind: str, k: int, model, warn=lambda msg: None, draft_model=None):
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
    extra steps, so it warns and turns speculation off too."""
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
        return _mtp_drafter(model, draft_model), SpecController(k)
    return NGramDrafter(), SpecController(k)
