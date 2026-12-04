"""A live server asked the way an OpenAI client asks it (D3/C14, plan S39 step 3).

Run inside a job, beside a `pynference.server` that was started with `--spec auto`
(and beside a reference answer produced by the same model with speculation off):

  python bench/spec_server_probe.py --url http://127.0.0.1:8090 \
      --ref-file REF.txt --prompt "Ciao! Presentati in due frasi." \
      [--n 64] [--expect-spec mtp] [--server-log server.log]

`REF.txt` is the stdout of `python -m pynference.cli generate -m MODEL --chat
-p PROMPT -n N --temp 0` — the path that never sees a drafter — so every greedy
answer the server gives has to come back the same text (C14 over HTTP, with the
drafter `auto` chose for this model, not one named on the command line).

The checks, in the order they are asked (each prints one `[probe] NAME ...` line):

  health-models              /health and /v1/models name one model
  greedy-matches-ref         a greedy request answers the reference text
  two-in-a-row               the same request again answers the same, with the
                             same usage: the loop's state (drafter, controller,
                             cache) is not left carrying anything into the next
                             request, which is the one thing a single request
                             cannot show
  stream-matches-completion  the same request with stream: true streams exactly
                             the answer, in that many chunks, and ends [DONE]
  stop-string                a stop string from the answer truncates it, prefix
                             of the full answer, finish "stop"
  max-tokens-length          a small max_tokens stops at it with finish "length"
  temperature                temperature > 0 answers, and the same seed twice
                             answers the same (C4: the stream is seeded)
  greedy-after-temperature   and the greedy request right after it still answers
                             the reference: what a sampled, speculative request
                             left behind is not in the next answer
  spec-line                  the server's own log names the drafter `--spec auto`
                             resolved to, so the server that was probed is the
                             speculative one (an `off` server passes every text
                             check while testing nothing here)

Only stdlib HTTP, like `tests/gpu/test_server_live.py`: the check is of this
server's OpenAI surface, not of a third-party SDK. Every check is a pure
function over already-read answers (`tests/cpu/test_spec_server_probe.py` runs
them and `main` with a fake client); the HTTP here only reads. Nothing in this
file needs a GPU, so `--url` has to point at a server that is already running.
"""
import argparse
import json
import sys
import urllib.request
from http.client import HTTPConnection


def get_json(url: str, path: str) -> dict:
    with urllib.request.urlopen(url + path, timeout=60) as r:
        return json.loads(r.read())


def post(url: str, body: dict) -> dict:
    req = urllib.request.Request(url + "/v1/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())


def stream(url: str, body: dict) -> tuple[str, str | None, int]:
    """POST with stream: true; returns (content, finish_reason, n_content_chunks)."""
    conn = HTTPConnection(url.split("//", 1)[1], timeout=600)
    conn.request("POST", "/v1/chat/completions", json.dumps(dict(body, stream=True)),
                 {"Content-Type": "application/json"})
    r = conn.getresponse()
    raw = r.read().decode()
    conn.close()
    if r.status != 200:
        raise RuntimeError(f"stream request answered {r.status}: {raw[:200]}")
    events = [e[len("data: "):] for e in raw.split("\n\n") if e.startswith("data: ")]
    if not events or events[-1] != "[DONE]":
        raise RuntimeError(f"no [DONE] at the end of the stream: {raw[-200:]}")
    content, finish, nchunks = "", None, 0
    for e in events[:-1]:
        c = json.loads(e)
        d = c["choices"][0]["delta"]
        if d.get("content"):
            content += d["content"]
            nchunks += 1
        if c["choices"][0]["finish_reason"]:
            finish = c["choices"][0]["finish_reason"]
    return content, finish, nchunks


class Client:
    """The three HTTP calls `main` makes, so the CPU tests can hand it another one."""

    def __init__(self, url: str, timeout: int = 600):
        self.url, self.timeout = url.rstrip("/"), timeout

    def get(self, path):
        return get_json(self.url, path)

    def post(self, body):
        return post(self.url, body)

    def stream(self, body):
        return stream(self.url, body)


# --------------------------------------------------------------------- checks
# A check returns a list of strings: empty is a pass, one line per reason. Nothing
# here touches the network, so a canned answer tests the same rule the device runs.

def check_health(health: dict, models: dict) -> list[str]:
    if health.get("status") != "ok":
        return [f"/health status is {health.get('status')!r}"]
    ids = [d.get("id") for d in models.get("data", [])]
    if health.get("model") not in ids or len(ids) != 1:
        return [f"/health names {health.get('model')!r}, /v1/models has {ids}"]
    return []


def check_greedy(body: dict, ref: str, n: int) -> list[str]:
    """One greedy answer against the reference of the non-speculative path."""
    bad = []
    content = body["choices"][0]["message"]["content"]
    if content.strip() != ref:
        bad.append(f"answer is not the reference ({len(content)} chars vs {len(ref)}): "
                   f"{content[:80]!r} vs {ref[:80]!r}")
    finish = body["choices"][0]["finish_reason"]
    usage = body["usage"]
    if finish != "stop":
        bad.append(f"finish_reason is {finish!r}, not 'stop' (the answer should close "
                   f"its turn below max_tokens={n})")
    if not 0 < usage["completion_tokens"] < n:
        bad.append(f"completion_tokens {usage['completion_tokens']} not in (0, {n})")
    if usage["prompt_tokens"] <= 10:
        bad.append(f"prompt_tokens {usage['prompt_tokens']} is not a chat prompt")
    if usage["total_tokens"] != usage["prompt_tokens"] + usage["completion_tokens"]:
        bad.append(f"total_tokens {usage['total_tokens']} != prompt + completion")
    return bad


def check_repeat(a: dict, b: dict) -> list[str]:
    """The same request twice, back to back: same text, same counters."""
    bad = []
    ta = a["choices"][0]["message"]["content"]
    tb = b["choices"][0]["message"]["content"]
    if ta != tb:
        i = next((i for i in range(min(len(ta), len(tb))) if ta[i] != tb[i]),
                 min(len(ta), len(tb)))
        bad.append(f"the second answer differs from the first at char {i}: "
                   f"{ta[max(0, i - 30):i + 30]!r} vs {tb[max(0, i - 30):i + 30]!r}")
    if a["usage"] != b["usage"]:
        bad.append(f"usage differs: {a['usage']} vs {b['usage']}")
    return bad


def check_stream(content: str, finish: str | None, nchunks: int, body: dict) -> list[str]:
    bad = []
    want = body["choices"][0]["message"]["content"]
    if content != want:
        bad.append(f"streamed text is not the answer ({len(content)} vs {len(want)} chars): "
                   f"{content[-60:]!r} vs {want[-60:]!r}")
    if finish != body["choices"][0]["finish_reason"]:
        bad.append(f"stream finish is {finish!r}, the answer's is "
                   f"{body['choices'][0]['finish_reason']!r}")
    if nchunks != body["usage"]["completion_tokens"]:
        bad.append(f"{nchunks} content chunks for "
                   f"{body['usage']['completion_tokens']} completion tokens")
    return bad


def check_stop(full_body: dict, stopped_body: dict, word: str) -> list[str]:
    bad = []
    full = full_body["choices"][0]["message"]["content"]
    cut = stopped_body["choices"][0]["message"]["content"]
    if stopped_body["choices"][0]["finish_reason"] != "stop":
        bad.append(f"finish_reason is {stopped_body['choices'][0]['finish_reason']!r}, "
                   f"not 'stop'")
    if not (0 < len(cut) < len(full)):
        bad.append(f"stop={word!r} kept {len(cut)} chars of {len(full)}")
    if not full.startswith(cut):
        bad.append(f"the truncated answer is not a prefix of the full one: {cut[-40:]!r}")
    if word in cut:
        bad.append(f"the stop string {word!r} is still in the answer")
    return bad


def check_max_tokens(body: dict, m: int) -> list[str]:
    bad = []
    if body["choices"][0]["finish_reason"] != "length":
        bad.append(f"finish_reason is {body['choices'][0]['finish_reason']!r}, not 'length'")
    if body["usage"]["completion_tokens"] != m:
        bad.append(f"completion_tokens {body['usage']['completion_tokens']} != {m}")
    return bad


def check_sampled(bodies: list[dict], temp: float) -> list[str]:
    """A sampled request answers, and the same seed answers the same way twice."""
    bad = []
    texts = []
    for b in bodies:
        content = b["choices"][0]["message"]["content"]
        finish = b["choices"][0]["finish_reason"]
        if not content.strip():
            bad.append(f"temperature {temp} produced an empty answer")
        if finish not in ("stop", "length"):
            bad.append(f"finish_reason is {finish!r}")
        if b["usage"]["completion_tokens"] <= 0:
            bad.append("completion_tokens is not positive")
        texts.append(content)
    if len(set(texts)) > 1:
        bad.append("the same seed and temperature answered twice with different text "
                   "(C4: the stream is seeded)")
    return bad


def check_spec_log(log_text: str, kind: str) -> list[str]:
    """The server's log names the drafter `--spec auto` resolved to.

    `off` has no drafter, so it is recognised the other way round: the warning
    `auto_spec_kind` prints when it decides against a drafter, and no
    `speculation:` line.
    """
    started = [ln for ln in log_text.splitlines() if "speculation: " in ln]
    if kind == "off":
        bad = []
        if not any("without speculation" in ln for ln in log_text.splitlines()):
            bad.append("the log never says it is continuing without speculation")
        if started:
            bad.append(f"the log started a drafter although auto chose off: "
                       f"{started[0].strip()!r}")
        return bad
    if not any(f"speculation: {kind}," in ln for ln in started):
        return [f"the log never says 'speculation: {kind}' "
                f"(it says: {[ln.strip() for ln in started] or 'nothing'}); "
                f"the server probed is not the one --spec auto was asked to be"]
    return []


# ------------------------------------------------------------------------- run

def main(argv=None, client=None, open_log=open) -> int:
    ap = argparse.ArgumentParser(prog="bench/spec_server_probe.py")
    ap.add_argument("--url", required=True, help="http://host:port of a running server")
    ap.add_argument("--ref-file", required=True,
                    help="greedy reference answer (cli generate --chat --temp 0, no drafter)")
    ap.add_argument("--prompt", required=True, help="the prompt the reference was made from")
    ap.add_argument("--n", type=int, default=64, help="max_tokens of the greedy requests")
    ap.add_argument("--small", type=int, default=8, help="max_tokens of the length check")
    ap.add_argument("--temp", type=float, default=0.8, help="temperature of the sampled one")
    ap.add_argument("--sample-tokens", type=int, default=32)
    ap.add_argument("--stop-word", default=None,
                    help="stop string to try (default: a word of the answer)")
    ap.add_argument("--expect-spec", choices=["off", "ngram", "mtp"], default=None,
                    help="require the server log to name this drafter")
    ap.add_argument("--server-log", default=None, help="the server's own log file")
    args = ap.parse_args(argv)

    ref = open(args.ref_file, encoding="utf-8").read().strip()
    if not ref:
        print("[probe] ref-file is empty: nothing to compare the answers to", flush=True)
        return 1
    cli = client or Client(args.url)
    req = {"messages": [{"role": "user", "content": args.prompt}],
           "temperature": 0, "max_tokens": args.n}

    def ask(name, fn):
        """One check: run it, print one line, keep the answer for the summary."""
        try:
            bad = fn()
        except Exception as exc:                       # a lost request is a failed check
            bad = [f"{type(exc).__name__}: {exc}"]
        print(f"[probe] {name} {'ok' if not bad else 'FAIL'}"
              + "".join(f"\n[probe]   {b}" for b in bad), flush=True)
        return bad

    fails, asked = [], 0

    def run(name, fn):
        nonlocal asked
        asked += 1
        fails.extend(ask(name, fn))

    run("health-models", lambda: check_health(cli.get("/health"), cli.get("/v1/models")))
    first = cli.post(req)
    run("greedy-matches-ref", lambda: check_greedy(first, ref, args.n))
    second = cli.post(req)
    run("two-in-a-row", lambda: check_repeat(first, second))
    run("stream-matches-completion",
        lambda: check_stream(*(cli.stream(req)), body=first))
    word = args.stop_word or (ref.split()[3] if len(ref.split()) > 3 else ref.split()[0])
    run("stop-string", lambda: check_stop(first, cli.post(dict(req, stop=[word])), word))
    run("max-tokens-length", lambda: check_max_tokens(cli.post(dict(req, max_tokens=args.small)),
                                                      args.small))
    sreq = {"messages": req["messages"], "temperature": args.temp, "top_k": 40,
            "seed": 1234, "max_tokens": args.sample_tokens}
    sampled = [cli.post(sreq), cli.post(sreq)]
    run("temperature", lambda: check_sampled(sampled, args.temp))
    after = cli.post(req)
    run("greedy-after-temperature", lambda: check_greedy(after, ref, args.n))
    if args.expect_spec:
        if not args.server_log:
            print("[probe] --expect-spec needs --server-log", flush=True)
            fails.append("no server log to read")
        else:
            run("spec-line", lambda: check_spec_log(
                open_log(args.server_log, encoding="utf-8", errors="replace").read(),
                args.expect_spec))

    print(f"[probe] {asked} checks, {len(fails)} failed: "
          + ("PASS" if not fails else "FAIL"), flush=True)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
