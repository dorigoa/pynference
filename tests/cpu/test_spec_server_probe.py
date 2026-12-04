"""CPU tests for `bench/spec_server_probe.py` (plan S39 step 3).

The probe needs a live server on two GPUs to say anything, but every rule it
applies to an answer is host-side: what text makes a greedy answer match its
reference, what "the same request twice" must have kept equal, what a stream has
to reproduce, what `stop` and `max_tokens` and a seeded temperature owe back, and
which line of the server's log proves the drafter `--spec auto` resolved to is
the one that actually started. Each is tested here on both sides — an answer that
passes and the near-miss that must not — with canned answers, and then `main` is
run end to end against a fake client that answers like a healthy server, like a
server that changes its mind on the second request, and like one whose port is
dead.

Nothing here opens a socket: the HTTP in the probe is only read, and the fake
client answers the same three calls.
"""
import importlib.util
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("spec_server_probe_mod",
                                               ROOT / "bench" / "spec_server_probe.py")
sp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sp)

REF = "Ciao! Sono un modello di linguaggio e sono qui per aiutare."
SAMPLED = "Certamente! Ecco una risposta scelta a caso dal campionario."
WORD = REF.split()[3]                      # the stop string the probe picks by default


def completion(text, finish="stop", prompt_tokens=24, completion_tokens=None):
    return {"id": "chatcmpl-x", "object": "chat.completion",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                         "finish_reason": finish}],
            "usage": {"prompt_tokens": prompt_tokens,
                      "completion_tokens": (len(text.split()) if completion_tokens is None
                                            else completion_tokens),
                      "total_tokens": prompt_tokens + (len(text.split())
                                                       if completion_tokens is None
                                                       else completion_tokens)}}


# ------------------------------------------------------------------ each check

def test_health_ok_and_wrong_model():
    health = {"status": "ok", "model": "gemma"}
    models = {"data": [{"id": "gemma"}]}
    assert sp.check_health(health, models) == []
    assert sp.check_health({"status": "loading", "model": "gemma"}, models)
    assert sp.check_health(health, {"data": [{"id": "gemma"}, {"id": "other"}]})


def test_greedy_matches_reference():
    assert sp.check_greedy(completion(REF), REF, 64) == []
    bad = sp.check_greedy(completion(REF + " (ma con una parola in più)"), REF, 64)
    assert any("not the reference" in b for b in bad)
    assert any("finish_reason" in b for b in
               sp.check_greedy(completion(REF, finish="length"), REF, 64))
    body = completion(REF, completion_tokens=64)
    assert any("completion_tokens" in b for b in sp.check_greedy(body, REF, 64))
    body = completion(REF, prompt_tokens=4)
    assert any("prompt_tokens" in b for b in sp.check_greedy(body, REF, 64))


def test_two_requests_in_a_row_must_agree():
    a, b = completion(REF), completion(REF)
    assert sp.check_repeat(a, b) == []
    moved = completion(REF.replace("modello", "rete"))
    bad = sp.check_repeat(a, moved)
    assert any("differs from the first" in b for b in bad)
    other = completion(REF, prompt_tokens=30)
    assert any("usage differs" in b for b in sp.check_repeat(a, other))


def test_stream_reproduces_the_answer():
    assert sp.check_stream(REF, "stop", len(REF.split()), completion(REF)) == []
    assert sp.check_stream(REF[:-4], "stop", len(REF.split()), completion(REF))
    assert sp.check_stream(REF, "length", len(REF.split()), completion(REF))
    assert sp.check_stream(REF, "stop", len(REF.split()) - 1, completion(REF))


def test_stop_string_truncates_and_keeps_the_prefix():
    cut = " ".join(REF.split()[:3])
    assert sp.check_stop(completion(REF), completion(cut), WORD) == []
    assert sp.check_stop(completion(REF), completion(REF), WORD)
    assert sp.check_stop(completion(REF), completion("Altro inizio che non c'entra"), WORD)
    assert sp.check_stop(completion(REF), completion(REF + " " + WORD), WORD)


def test_max_tokens_stops_at_length():
    assert sp.check_max_tokens(completion("otto parole soltanto qui dentro ora",
                                          finish="length", completion_tokens=8), 8) == []
    assert sp.check_max_tokens(completion(REF, completion_tokens=8), 8)
    assert sp.check_max_tokens(completion("x", finish="length", completion_tokens=7), 8)


def test_temperature_answers_and_is_seeded():
    good = [completion(SAMPLED), completion(SAMPLED)]
    assert sp.check_sampled(good, 0.8) == []
    assert any("empty" in b for b in sp.check_sampled([completion("")], 0.8))
    assert any("different text" in b for b in
               sp.check_sampled([completion(SAMPLED), completion("Un'altra ancora.")], 0.8))
    assert any("finish_reason" in b for b in
               sp.check_sampled([completion(SAMPLED, finish="content_filter")], 0.8))


def test_the_log_names_the_drafter_auto_chose():
    log = ("[pynference] serving on http://127.0.0.1:8090\n"
           "[pynference] speculation: mtp, k=3\n")
    assert sp.check_spec_log(log, "mtp") == []
    assert sp.check_spec_log(log, "ngram")
    assert sp.check_spec_log("no drafter here\n", "mtp")
    off = ("--spec auto: a speculative cycle on Qwen3.8-27B still loses the device: "
           "continuing without speculation\n")
    assert sp.check_spec_log(off, "off") == []
    assert sp.check_spec_log("serving quietly\n", "off")
    assert sp.check_spec_log(off + "[pynference] speculation: ngram, k=3\n", "off")


# ----------------------------------------------------------------------- main

class Server:
    """A canned OpenAI server: the same greedy answer every time, `stop` and
    `max_tokens` honoured, and one knob to break exactly one behaviour."""

    def __init__(self, n=64, small=8, second_text=None, stream_text=None, log=None):
        self.n, self.small = n, small
        self.second_text, self.stream_text = second_text, stream_text
        self.log = log
        self.posts, self.streams = [], 0

    def get(self, path):
        if path == "/health":
            return {"status": "ok", "model": "gemma"}
        return {"object": "list", "data": [{"id": "gemma"}]}

    def post(self, body):
        self.posts.append(body)
        if body["temperature"]:
            return completion(SAMPLED)
        if body["max_tokens"] == self.small:
            return completion(" ".join(REF.split()[:self.small]), finish="length",
                              completion_tokens=self.small)
        text = REF
        if len(self.posts) == 2 and self.second_text is not None:
            text = self.second_text
        stop = body.get("stop") or []
        if stop:
            head, sep, _ = text.partition(stop[0])
            return completion(head.rstrip(), completion_tokens=len(head.split()))
        return completion(text, completion_tokens=len(text.split()))

    def stream(self, body):
        self.streams += 1
        text = self.stream_text if self.stream_text is not None else REF
        return text, "stop", len(text.split())


def _run(tmp_path, server, extra=()):
    ref = tmp_path / "ref.txt"
    ref.write_text(REF + "\n", encoding="utf-8")
    argv = ["--url", "http://127.0.0.1:9", "--ref-file", str(ref),
            "--prompt", "Ciao!", "--n", "64", "--small", "8", *extra]
    return sp.main(argv, client=server)


def test_main_passes_a_healthy_server(tmp_path, capsys):
    assert _run(tmp_path, Server()) == 0
    out = capsys.readouterr().out
    assert "FAIL" not in out
    for name in ("health-models", "greedy-matches-ref", "two-in-a-row",
                 "stream-matches-completion", "stop-string", "max-tokens-length",
                 "temperature", "greedy-after-temperature"):
        assert f"[probe] {name} ok" in out
    assert "8 checks, 0 failed: PASS" in out


def test_main_streams_only_when_asked(tmp_path):
    srv = Server()
    assert _run(tmp_path, srv) == 0
    assert srv.streams == 1                       # the streamed check asks exactly once
    assert any(b.get("stream") is None for b in srv.posts)   # the rest are plain POSTs


def test_main_fails_when_the_second_answer_moves(tmp_path, capsys):
    moved = REF.replace("modello", "rete")
    assert _run(tmp_path, Server(second_text=moved)) == 1
    out = capsys.readouterr().out
    assert "[probe] two-in-a-row FAIL" in out
    assert "1 failed: FAIL" in out


def test_main_fails_when_the_stream_moves(tmp_path, capsys):
    assert _run(tmp_path, Server(stream_text=REF + "?")) == 1
    assert "[probe] stream-matches-completion FAIL" in capsys.readouterr().out


def test_main_counts_a_dead_port_as_a_failure(tmp_path, capsys):
    class Dead(Server):
        def get(self, path):
            raise OSError("connection refused")

    assert _run(tmp_path, Dead()) == 1
    out = capsys.readouterr().out
    assert "[probe] health-models FAIL" in out and "OSError" in out


def test_main_needs_a_non_empty_reference(tmp_path, capsys):
    (tmp_path / "ref.txt").write_text("  \n", encoding="utf-8")
    assert sp.main(["--url", "http://127.0.0.1:9", "--ref-file", str(tmp_path / "ref.txt"),
                    "--prompt", "Ciao!"], client=Server()) == 1
    assert "empty" in capsys.readouterr().out


def test_main_reads_the_server_log_for_the_drafter(tmp_path, capsys):
    logf = tmp_path / "server.log"
    logf.write_text("[pynference] speculation: mtp, k=3\n", encoding="utf-8")
    assert _run(tmp_path, Server(), ["--expect-spec", "mtp",
                                     "--server-log", str(logf)]) == 0
    assert "[probe] spec-line ok" in capsys.readouterr().out
    logf.write_text("[pynference] speculation: ngram, k=3\n", encoding="utf-8")
    assert _run(tmp_path, Server(), ["--expect-spec", "mtp",
                                     "--server-log", str(logf)]) == 1


def test_main_says_off_is_off(tmp_path):
    logf = tmp_path / "server.log"
    logf.write_text("--spec auto: ... continuing without speculation\n", encoding="utf-8")
    assert _run(tmp_path, Server(), ["--expect-spec", "off",
                                     "--server-log", str(logf)]) == 0


def test_main_without_a_log_for_expect_spec(tmp_path, capsys):
    assert _run(tmp_path, Server(), ["--expect-spec", "mtp"]) == 1
    assert "--expect-spec needs --server-log" in capsys.readouterr().out


def test_probe_needs_no_network_at_import():
    assert sp.Client("http://127.0.0.1:8090/").url == "http://127.0.0.1:8090"
