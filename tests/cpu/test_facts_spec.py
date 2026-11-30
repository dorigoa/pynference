"""CPU tests: MTP/nextn facts for speculative decoding (S29) against plan 3.7 and 3.8.

spec_facts.json lives in git (tests/golden/) and holds what S29 read from the GGUF
files of plan 3.1. Tensor shapes are in GGUF order, as `GGUFFile` reports them:
`shape[0]` is the innermost (contiguous) dim, so a module weight [N, K] is stored
as [K, N]. The tests that open the model files are skipped when the file is absent
(it lives only on the PC, /nvme). See report S29 for the extracted table.
"""
import json
import os
import pathlib

import pytest

from pynference.gguf import GGUFFile

ROOT = pathlib.Path(__file__).resolve().parents[2]
GOLDEN = ROOT / "tests" / "golden"
FACTS = json.loads((GOLDEN / "spec_facts.json").read_text(encoding="utf-8"))
M = FACTS["models"]


def tk(model, key):
    """Metadata of a model, architecture prefix already resolved."""
    return M[model]["meta"][f"{M[model]['arch']}.{key}"]


def mtk(model, key):
    """Same, for the metadata of a separate MTP file."""
    return M[model]["mtp_meta"][f"{M[model]['mtp_arch']}.{key}"]


def t(model, name):
    """A tensor from the facts: (ggml shape, type)."""
    f = M[model]
    d = f.get("mtp_tensors", {}).get(name) or f["mtp_tensors_extra"][name]
    return tuple(d["shape"]), d["type"]


def mk(model):
    return pytest.mark.skipif(
        not os.path.exists(M[model]["main_path"]), reason=f"{M[model]['main_path']} not present")


def mk_mtp(model):
    return pytest.mark.skipif(
        not os.path.exists(M[model].get("mtp_path") or ""),
        reason=f"MTP file for {model} not present")


# ---------- facts.json vs plan 3.7 / 3.8 (no model file needed) ----------

def test_facts_json_has_no_raw_markers():
    assert chr(0x3C) not in (GOLDEN / "spec_facts.json").read_text(encoding="utf-8")


def test_gemma_mtp_matches_plan_37():
    f = M["gemma4"]
    assert f["mtp_arch"] == "gemma4-assistant"
    assert mtk("gemma4", "block_count") == 4
    assert mtk("gemma4", "nextn_predict_layers") == 4
    # hidden 1024, FFN 8192 (GELU tanh gate.up)
    assert t("gemma4", "blk.0.attn_norm.weight") == ((1024,), "F32")
    assert t("gemma4", "blk.0.ffn_gate.weight")[0] == (1024, 8192)    # [N, K] = [8192, 1024]
    assert t("gemma4", "blk.0.ffn_down.weight")[0] == (8192, 1024)    # [N, K] = [1024, 8192]
    # 32 heads: dim 256 in the window layers 0-2, dim 512 in the full layer 3
    for i in (0, 1, 2):
        assert t("gemma4", f"blk.{i}.attn_q.weight")[0] == (1024, 8192)   # 32*256
        assert t("gemma4", f"blk.{i}.attn_q_norm.weight") == ((256,), "F32")
        assert t("gemma4", f"blk.{i}.attn_output.weight")[0] == (8192, 1024)
    assert t("gemma4", "blk.3.attn_q.weight")[0] == (1024, 16384)         # 32*512
    assert t("gemma4", "blk.3.attn_q_norm.weight") == ((512,), "F32")
    assert t("gemma4", "blk.3.attn_output.weight")[0] == (16384, 1024)
    # no K/V of its own: it reads the KV of the target (3.7)
    assert not [n for n in f["mtp_tensors_extra"] if "attn_k" in n or "attn_v" in n]
    # input concat(x, h) = 2 * 5376 -> 1024; output h for the next step: 1024 -> 5376
    d = tk("gemma4", "embedding_length")
    assert d == 5376 and 2 * d == 10752
    assert t("gemma4", "nextn.pre_projection.weight")[0] == (10752, 1024)
    assert t("gemma4", "nextn.post_projection.weight")[0] == (1024, d)
    # its own head (262144 x 1024) and final norm
    assert t("gemma4", "token_embd.weight")[0] == (1024, 262144)
    assert t("gemma4", "token_embd.weight")[1] == "Q8_0"
    assert t("gemma4", "output_norm.weight") == ((1024,), "F32")
    assert t("gemma4", "rope_freqs.weight") == ((256,), "F32")
    # target side, for the KV layers and the RoPE bases of 3.7
    assert tk("gemma4", "block_count") == 60          # KV read at 58 (swa) and 59 (full)
    assert tk("gemma4", "attention.head_count") == 32
    assert (tk("gemma4", "attention.key_length_swa"), tk("gemma4", "attention.key_length")) == (256, 512)
    assert (tk("gemma4", "rope.freq_base_swa"), tk("gemma4", "rope.freq_base")) == (1e4, 1e6)
    assert tk("gemma4", "attention.sliding_window") == 1024   # the ring of 3.7
    # sizes and bytes of the drafter (3.1: 0,48 GiB)
    assert f["mtp_bytes"] / 2 ** 30 == pytest.approx(0.46, abs=0.02)


def test_qwen38_mtp_matches_plan_38():
    f = M["qwen35"]
    assert tk("qwen35", "nextn_predict_layers") == 1
    assert tk("qwen35", "block_count") == 65          # 64 + the MTP layer blk.64
    assert f["mtp_in_main"] and all(n.startswith("blk.64.") for n in f["mtp_in_main"])
    assert len(f["mtp_tensors"]) == 15
    assert {t("qwen35", n)[1] for n in f["mtp_in_main"]} == {"Q8_0", "F32"}   # plan 3.8
    d = tk("qwen35", "embedding_length")
    assert d == 5120 and tk("qwen35", "feed_forward_length") == 17408
    assert t("qwen35", "blk.64.nextn.eh_proj.weight")[0] == (10240, 5120)     # 2*d -> d
    for n in ("enorm", "hnorm", "shared_head_norm"):
        assert t("qwen35", f"blk.64.nextn.{n}.weight") == ((d,), "F32")
    # one full attention layer like the model's: gated Q, GQA 24/4, head 256
    assert (tk("qwen35", "attention.head_count"), tk("qwen35", "attention.head_count_kv")) == (24, 4)
    assert tk("qwen35", "attention.key_length") == 256
    assert tk("qwen35", "rope.dimension_count") == 64
    assert t("qwen35", "blk.64.attn_q.weight")[0] == (d, 24 * 256 * 2)        # gate interlaced
    assert t("qwen35", "blk.64.attn_k.weight")[0] == (d, 4 * 256)
    assert t("qwen35", "blk.64.attn_v.weight")[0] == (d, 4 * 256)
    assert t("qwen35", "blk.64.attn_output.weight")[0] == (24 * 256, d)
    assert t("qwen35", "blk.64.attn_q_norm.weight") == ((256,), "F32")
    assert t("qwen35", "blk.64.attn_k_norm.weight") == ((256,), "F32")
    assert t("qwen35", "blk.64.ffn_gate.weight")[0] == (d, 17408)
    # embedding, norms and head are the model's: no own embedding/head tensors
    assert not [n for n in f["mtp_in_main"]
                if "token_embd" in n or "output.weight" in n and "attn_output" not in n]


def test_flash_next_mtp_is_a_separate_file():
    f = M["qwen4exp"]
    assert tk("qwen4exp", "block_count") == 48                  # main file has no MTP layer
    assert f["mtp_in_main"] == []                               # plan 3.1 / E8
    assert mtk("qwen4exp", "block_count") == 49                 # MTP file: blk.48
    assert mtk("qwen4exp", "nextn_predict_layers") == 1
    sel = set(M["qwen4exp"]["mtp_tensors_extra"])
    assert {n for n in sel if not n.startswith("blk.48.")} == {"token_embd.weight", "output.weight"}
    assert t("qwen4exp", "blk.48.nextn.eh_proj.weight")[0] == (5120, 2560)   # 2*d -> d
    # hyper-connection width 4*2560 = 10240: hnorm sees the HC state, enorm the embedding
    hc = tk("qwen4exp", "hyper_connection.count") * tk("qwen4exp", "embedding_length")
    assert hc == 10240
    assert t("qwen4exp", "blk.48.nextn.hnorm.weight") == ((10240,), "F32")
    assert t("qwen4exp", "blk.48.nextn.enorm.weight") == ((2560,), "F32")
    # the file ships its own embedding and head (S37 decides whether to use them, E8)
    assert t("qwen4exp", "token_embd.weight")[0][1] == 248320
    assert t("qwen4exp", "output.weight")[0][1] == 248320
    assert f["mtp_bytes"] / 2 ** 30 == pytest.approx(2.59, abs=0.02)   # plan 3.1: 2,59 GiB


def test_gpt_oss_has_no_mtp_head():
    f = M["gpt-oss"]
    assert f["mtp_in_main"] == [] and "mtp_path" not in f
    assert tk("gpt-oss", "block_count") == 36
    assert "MXFP4" in f["tensor_types"]


# ---------- spec_prompts.json (S29 step 2, used by S29 step 5 and by C15) ----------

PROMPTS = json.loads((GOLDEN / "spec_prompts.json").read_text(encoding="utf-8"))
NAMES = ["code-write", "code-edit", "summarize", "chat-it", "chat-en", "json-extract"]


def body(p):
    return p["text"] if "text" in p else " ".join(m["content"] for m in p["messages"])


def test_spec_prompts_shape():
    assert [p["name"] for p in PROMPTS] == NAMES
    for p in PROMPTS:                       # the format of prompts.json
        assert set(p) in ({"name", "text"}, {"name", "messages"})
        assert body(p).strip()
        assert chr(0x3C) not in json.dumps(p, ensure_ascii=False)   # no raw chat markers
    chat = [p for p in PROMPTS if "messages" in p]
    assert [p["name"] for p in chat] == ["chat-it", "chat-en"]
    assert all(len(p["messages"]) == 1 and p["messages"][0]["role"] == "user" for p in chat)


def test_spec_prompts_cover_the_six_tasks():
    by = {p["name"]: body(p) for p in PROMPTS}
    assert "parse_duration" in by["code-write"] and "doctest" in by["code-write"]
    code = by["code-edit"].split("```python")[1]
    assert len([ln for ln in code.splitlines() if ln.strip()]) >= 30   # a ~40-line function
    assert "```" in by["code-edit"]
    assert len(by["summarize"].split()) >= 250                          # the ~300-word text
    assert any(ord(c) >= 0xE0 for c in by["chat-it"])                   # Italian
    assert "JSON" in by["json-extract"] and by["json-extract"].count("\n") > 5


# ---------- facts.json vs the GGUF files (skipped when the file is absent) ----------

@pytest.fixture
def g_gemma():
    g = GGUFFile(M["gemma4"]["mtp_path"])
    yield g
    g.close()


@pytest.fixture
def g_qwen():
    g = GGUFFile(M["qwen35"]["main_path"])
    yield g
    g.close()


@pytest.fixture
def g_flash():
    g = GGUFFile(M["qwen4exp"]["mtp_path"])
    yield g
    g.close()


@mk_mtp("gemma4")
def test_gemma_mtp_tensors_match_the_file(g_gemma):
    assert g_gemma.get("general.architecture") == "gemma4-assistant"
    for name, d in M["gemma4"]["mtp_tensors_extra"].items():
        ti = g_gemma.tensors[name]
        assert list(ti.shape) == d["shape"] and ti.type == d["type"], name
    assert len(g_gemma.tensors) == len(M["gemma4"]["mtp_tensors_extra"])
    assert sum(g_gemma.tensors[n].nbytes for n in g_gemma.tensors) == M["gemma4"]["mtp_bytes"]


@mk("qwen35")
def test_qwen_mtp_tensors_match_the_file(g_qwen):
    names = [n for n in g_qwen.tensors if n.startswith("blk.64.")]
    assert sorted(names) == M["qwen35"]["mtp_in_main"]
    for name in names:
        ti = g_qwen.tensors[name]
        d = M["qwen35"]["mtp_tensors"][name]
        assert list(ti.shape) == d["shape"] and ti.type == d["type"], name
    assert g_qwen.get("block_count") == 65
    assert not [n for n in g_qwen.tensors if "nextn" in n and not n.startswith("blk.64.")]


@mk_mtp("qwen4exp")
def test_flash_mtp_tensors_match_the_file(g_flash):
    assert g_flash.get("block_count") == 49
    assert len(g_flash.tensors) == len(M["qwen4exp"]["mtp_tensors_extra"])
    for name, d in M["qwen4exp"]["mtp_tensors_extra"].items():
        ti = g_flash.tensors[name]
        assert list(ti.shape) == d["shape"] and ti.type == d["type"], name


@mk("gemma4")
def test_main_files_have_no_nextn_where_the_plan_has_none():
    """Gemma target and Flash-Next main files: the MTP lives elsewhere (plan 3.1)."""
    for tag in ("gemma4", "qwen4exp"):
        g = GGUFFile(M[tag]["main_path"])
        try:
            assert [n for n in g.tensors if "nextn" in n] == M[tag]["mtp_in_main"], tag
            assert g.get("general.architecture") == M[tag]["arch"], tag
        finally:
            g.close()
