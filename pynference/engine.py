"""Generation engine (contract C4): sessions with prefix reuse, driven by
commands replayed on every rank.

`Session` keeps the exact list of ids the model has consumed, so `prefill`
can feed only the new tail when the new prompt extends the old one. `Engine`
broadcasts each rank-0 command on the TP control channel (`broadcast_obj`)
and executes it everywhere; since the logits are identical on the ranks and
sampling is deterministic from the seed, all ranks generate the same tokens
without further messages."""
from __future__ import annotations

from .sampling import Sampler
from .spec import SpecController
from .tokenizer import StreamDecoder


class Session:
    """One conversation over one model instance (contract C4).

    With a `drafter` (contract C13) and a model that supports `verify`
    (contract C11, `spec_max >= 2`) generation goes through the speculative
    loop `_generate_spec`; without one it is the token-at-a-time loop, and the
    two produce the same tokens (contract C14). `controller` picks k and keeps
    the draft statistics; the default asks for the longest block the model
    accepts."""

    def __init__(self, model, tok, drafter=None, controller=None):
        self.model, self.tok = model, tok
        self.drafter = drafter
        if drafter is not None and controller is None and getattr(model, "spec_max", 0) >= 2:
            controller = SpecController(model.spec_max - 1)
        self.controller = controller
        self.tokens: list[int] = []          # exactly the ids fed to the model
        self.last_stop: int | None = None    # stop id that ended the last generate
        self.last_truncated: bool = False    # it ended on max_tokens: everything fed came back

    def reset(self) -> None:
        self.model.reset()
        self.tokens = []
        self.last_stop = None
        self.last_truncated = False

    def prefill(self, ids: list[int]):
        """Logits of the last of `ids`. If `ids` extends `tokens`, only the new
        tail goes through the model; otherwise the context is reset and `ids`
        are all re-prefilled."""
        ids = list(ids)
        if ids[: len(self.tokens)] != self.tokens:
            self.reset()
        new = ids[len(self.tokens):]
        if not new:                       # nothing new: replay everything (rare)
            self.reset()
            new = ids
        self.tokens = ids
        return self.model.forward(new)

    def generate(self, ids: list[int], max_tokens: int, sampling, stop_ids,
                 stop_strings=(), on_token=None) -> list[int]:
        """Prefill `ids`, then sample at most `max_tokens` tokens.

        `sampling` is a dict (contract C4: temp, top_k, top_p, min_p, seed) or
        a `Sampler`. Stops at a token in `stop_ids` (not returned, remembered
        in `last_stop`) or when the decoded text contains one of
        `stop_strings` (tokens from the match on are trimmed). `on_token(id,
        text)` sees every generated token as it arrives. After the call
        `tokens` equals `ids` + the tokens fed to the model: normally
        `ids + result`, but a stop string may cut the result earlier than the
        model's progress (the fed part stays in the context). So the next call
        can extend `tokens` exactly only when `last_stop` is set (the stop id
        still has to be fed) or `last_truncated` is True (`max_tokens` cut it:
        `result` covers everything fed)."""
        sampler = Sampler(**sampling) if isinstance(sampling, dict) else sampling
        stop_ids = set(stop_ids)
        if self.drafter is not None and getattr(self.model, "spec_max", 0) >= 2:
            return self._generate_spec(ids, max_tokens, sampler, stop_ids,
                                       stop_strings, on_token)
        return self._generate_one(ids, max_tokens, sampler, stop_ids, stop_strings, on_token)

    def _generate_one(self, ids, max_tokens, sampler, stop_ids, stop_strings, on_token):
        """The token-at-a-time loop: one `forward` and one sample per token."""
        logits = self.prefill(ids)
        generated: list[int] = []
        out = StreamDecoder(self.tok)
        self.last_stop = None
        self.last_truncated = False
        while len(generated) < max_tokens:
            nxt = sampler(logits)
            if nxt in stop_ids:
                self.last_stop = nxt
                break
            if on_token is not None:
                on_token(nxt, out.push(nxt))
            else:
                out.push(nxt)
            generated.append(nxt)
            if stop_strings:
                cut = self._stop_string_cut(generated, stop_strings)
                if cut is not None:
                    del generated[cut:]
                    break
            logits = self.model.forward([nxt])
            self.tokens.append(nxt)
        else:                               # no break: cut at max_tokens
            self.last_truncated = True
        return generated

    def _generate_spec(self, ids, max_tokens, sampler, stop_ids, stop_strings, on_token):
        """The speculative loop (contract C14): `verify` a block of proposals
        and keep the leading ones the model agrees with.

        Same contract as `_generate_one` on every field it returns and on
        `last_stop` / `last_truncated` / `tokens`, and the same number of
        `sampler` calls, so with a temperature the random stream is the same
        and the text is identical. Invariants that keep the ranks in step
        (3.4): the draft is built from ids both ranks have, `k` comes from
        counters only, and a cycle always calls `verify` (or `forward`) once.

        `verify` gets `[pending] + draft` — at least 2 tokens, never the block
        alone — and the context is rolled back to the last token the model
        confirmed before anything else touches it."""
        model, drafter, controller = self.model, self.drafter, self.controller
        generated: list[int] = []
        out = StreamDecoder(self.tok)
        self.last_stop = None
        self.last_truncated = False

        def emit(tid: int) -> None:
            if on_token is not None:
                on_token(tid, out.push(tid))
            else:
                out.push(tid)
            generated.append(tid)

        def stop_string_hit() -> bool:
            return bool(stop_strings) and self._stop_string_cut(generated, stop_strings) is not None

        def cut_stop_string() -> None:
            del generated[self._stop_string_cut(generated, stop_strings):]

        logits = self.prefill(ids)
        drafter.begin(self.tokens)
        if max_tokens <= 0:                   # like _generate_one: nothing is drawn
            self.last_truncated = True
            return []
        pending = sampler(logits)
        while True:
            if pending in stop_ids:
                self.last_stop = pending
                break
            emit(pending)
            if stop_string_hit():             # pending never reaches the context
                cut_stop_string()
                break
            if len(generated) == max_tokens:  # everything that came back is fed, as today
                model.forward([pending])
                self.tokens.append(pending)
                drafter.accept(self.tokens)   # the drafter keeps up with the context
                self.last_truncated = True
                break
            room = min(max_tokens - len(generated), model.max_ctx - model.n_past - 1,
                       model.spec_max - 1)
            k = min(controller.k(), room)
            draft = drafter.draft(self.tokens + [pending], k) if k > 0 else []
            if not draft:                     # nothing to check: one plain step
                logits = model.forward([pending])
                self.tokens.append(pending)
                drafter.accept(self.tokens)
                pending = sampler(logits)
                continue
            base = model.n_past
            rows = model.verify([pending] + draft)
            self.tokens.append(pending)
            done, kept, nxt = None, 0, None
            for i, proposed in enumerate(draft):
                nxt = sampler(rows[i])        # the model's own next token
                if nxt != proposed or nxt in stop_ids:
                    break                     # rejected: it becomes the new pending
                emit(nxt)
                if stop_string_hit():
                    done = "stop"             # nxt stays out of the context
                    break
                kept += 1
                self.tokens.append(nxt)
                if len(generated) == max_tokens:
                    done = "len"
                    break
            else:
                nxt = sampler(rows[len(draft)])    # every proposal was right
            model.rollback(base + 1 + kept)
            drafter.accept(self.tokens)
            controller.update(len(draft), kept)
            if done == "stop":
                cut_stop_string()
                break
            if done == "len":
                self.last_truncated = True
                break
            pending = nxt
        return generated

    def _stop_string_cut(self, generated: list[int], stop_strings) -> int | None:
        """Tokens to keep so the decoded text ends before the first stop string."""
        text = self.tok.decode(generated)
        hit = min((i for i in (text.find(s) for s in stop_strings) if i >= 0), default=-1)
        if hit < 0:
            return None
        cut = len(generated)
        while cut > 0 and len(self.tok.decode(generated[:cut])) > hit:
            cut -= 1
        return cut


class Engine:
    """Executes commands on every rank (contract C4).

    `run(cmd)` on rank 0 broadcasts and executes; `follow()` on the other
    ranks executes what arrives until `{"op": "stop"}`. With `tp=None` the
    engine is single-process (no broadcast) — used by the CPU tests.
    `drafter`/`controller` are handed to the session and decide whether
    `generate` runs speculatively; the commands themselves do not change."""

    def __init__(self, model, tok, tp=None, drafter=None, controller=None):
        self.model, self.tok, self.tp = model, tok, tp
        self.session = Session(model, tok, drafter, controller)

    def run(self, cmd: dict, on_token=None):
        if self.tp is not None:
            self.tp.broadcast_obj(cmd)
        return self._execute(cmd, on_token)

    def follow(self) -> None:
        while True:
            cmd = self.tp.broadcast_obj(None)
            if cmd["op"] == "stop":
                return
            self._execute(cmd)

    def _execute(self, cmd: dict, on_token=None):
        op = cmd["op"]
        if op == "generate":
            return self.session.generate(cmd["ids"], cmd["max_tokens"], cmd["sampling"],
                                         cmd.get("stop_ids", ()), cmd.get("stop_strings", ()),
                                         on_token)
        if op in ("reset", "stop"):
            if op == "reset":
                self.session.reset()
            return None
        raise ValueError(f"unknown engine command {op!r}")
