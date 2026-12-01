"""A fake model and tokenizer that satisfy contracts C3 and C11 on the CPU.

The logits are a deterministic function of the context: the greedy token is
`(sum(context) % 12) + 1`, in 1..12, never the (fake) eog 0. Tests predict the
whole greedy stream and check prefix reuse, stop handling and token counts.
`reset()` keeps `forward_sizes` so tests can still see the call history.

`verify`/`rollback` add the speculative half of C11: `verify` feeds its tokens
to the context like `forward` and returns one row per token, `rollback` trims
the context back and only works right after a `verify` (both raise `ValueError`
out of contract). `verify_sizes`, `rollbacks` and `hook_calls` record those
calls the same way."""
import torch


class FakeTok:
    bos_id, eos_id = 2, 0
    eog_ids = {0}

    def token_bytes(self, tid: int, special: bool = True) -> bytes:
        return str(tid).encode()

    def decode(self, ids, special: bool = False) -> str:
        return " ".join(str(i) for i in ids)


class FakeModel:
    n_vocab = 16
    hidden_size = 4
    spec_max = 8                          # C11: verify accepts 2..spec_max tokens

    def __init__(self):
        self.cfg = {}
        self.tp = None
        self.max_ctx = 4096
        self.n_past = 0
        self.load_seconds = 0.0
        self.fast_decode = False
        self.use_graph = False
        self.forward_sizes: list[int] = []    # tokens fed, one entry per forward
        self.verify_sizes: list[int] = []     # tokens fed, one entry per verify
        self.rollbacks: list[int] = []        # the n of every accepted rollback
        self.hook_calls: list[tuple[int, int]] = []   # (tokens, pos0) per hook call
        self.ctx: list[int] = []              # the ids the model consumed
        self.hidden_hook = None               # C11: f(tokens, hidden [T, D], pos0)
        self.last_hidden = self.hidden_for([], 0)     # C11: [1, D] before any step
        self._ctx_before_verify: int | None = None    # context length before verify

    def forward(self, tokens, chunk: int = 512, all_logits: bool = False) -> torch.Tensor:
        self._ctx_before_verify = None
        self.forward_sizes.append(len(tokens))
        pos0 = len(self.ctx)
        self.ctx.extend(tokens)
        self.n_past = len(self.ctx)
        hidden = self.hidden_for(tokens, pos0)
        if self.hidden_hook is not None:
            self.hook_calls.append((len(tokens), pos0))
            self.hidden_hook(list(tokens), hidden, pos0)
        self.last_hidden = hidden[-1:]      # only the last token, like a real decode
        return self.logits_for(self.ctx)

    def decode(self, token: int) -> torch.Tensor:
        return self.forward([token])

    def verify(self, tokens: list[int]) -> torch.Tensor:
        """C11: `forward` for a short block, one logit row per token."""
        tokens = list(tokens)
        if not 2 <= len(tokens) <= self.spec_max:
            raise ValueError(f"verify needs 2..{self.spec_max} tokens, got {len(tokens)}")
        self._ctx_before_verify = None
        self.verify_sizes.append(len(tokens))
        pos0 = len(self.ctx)
        self.ctx.extend(tokens)
        self.n_past = len(self.ctx)
        self.last_hidden = self.hidden_for(tokens, pos0)      # every token of the verify
        self._ctx_before_verify = pos0
        return torch.stack([self.logits_for(self.ctx[:pos0 + i + 1]) for i in range(len(tokens))])

    def rollback(self, n: int) -> None:
        """C11: trim the context back, only right after a `verify`."""
        if self._ctx_before_verify is None:
            raise ValueError("rollback is only allowed right after verify")
        n_prima, n_past = self._ctx_before_verify, self.n_past
        if not n_prima + 1 <= n <= n_past:
            raise ValueError(f"rollback to {n} outside [{n_prima + 1}, {n_past}]")
        self.rollbacks.append(n)
        self._ctx_before_verify = None
        self.ctx = self.ctx[:n]
        self.n_past = n

    def reset(self) -> None:
        self.ctx = []
        self.n_past = 0
        self._ctx_before_verify = None
        self.last_hidden = self.hidden_for([], 0)

    def kv_bytes(self) -> int:
        return 0

    def memory_report(self) -> dict:
        return {}

    @staticmethod
    def logits_for(ctx) -> torch.Tensor:
        target = (sum(ctx) % 12) + 1
        logits = torch.zeros(FakeModel.n_vocab, dtype=torch.float32)
        logits[target] = 2.0
        return logits

    @staticmethod
    def hidden_for(tokens, pos0: int) -> torch.Tensor:
        """A stand-in for "after the final norm": one float32 row per token."""
        rows = [[float(t), float(pos0 + i), float(t + pos0 + i), float(t * (pos0 + i) % 7)]
                for i, t in enumerate(tokens)]
        if not rows:
            rows = [[0.0] * FakeModel.hidden_size]
        return torch.tensor(rows, dtype=torch.float32)


GREEDY = {"temp": 0.0, "top_k": 40, "top_p": 0.95, "min_p": 0.0, "seed": 1234}
