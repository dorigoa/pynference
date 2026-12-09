"""S45 step 1: the Metal twins of the norm-family fused kernels against the
fp32 CPU references, with small shapes and the real shapes of the Mac's
models (Gemma-4-12B: n_embd 3840, ffn 15360, heads 16, head_dim 512 full /
256 swa; Qwen3.8-27B: n_embd 5120, ffn 17408, heads 24, head_dim 256,
n_rot 64).

The public functions of `pynference/kernels.py` dispatch at the top to the
MPS twins in `pynference/mps/kernels.py` (C17) when the tensors live on MPS,
so these tests exercise the dispatch itself (on the Mac they would fail with
"Triton kernels need an XPU device" if a dispatch were missing).

References: the same formulas as the Triton kernels, transcribed to torch and
run on CPU in fp32 (rule 3.4). Random data only; skipped everywhere but the
Mac. Run with `-s` to print the per-shape max errors for the report.
"""
import numpy as np
import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.backends.mps.is_available(),
    reason="MPS not available (not the Mac)")

from pynference import kernels as K

EPS = 1e-6
REL_TOL = 1e-5          # fp32 vs fp32, different reduction orders


# ---------------------------------------------------------------- references
def _rms(x, w, eps):
    """rms_norm on CPU fp32: x * rsqrt(sum(x^2)/N + eps) (* w)."""
    r = torch.rsqrt(x.pow(2).sum(-1, keepdim=True) / x.shape[-1] + eps)
    y = x * r
    return y * w if w is not None else y


def _add_norm_ref(x, a, w1, eps, scale=None, w2=None):
    xo = x + _rms(a, w1, eps)
    if scale is not None:
        xo = xo * scale
    return xo, (_rms(xo, w2, eps) if w2 is not None else None)


def _res_norm_ref(x, a, w2, eps):
    xo = x + a
    return xo, _rms(xo, w2, eps)


def _norm_rope_ref(x, w, eps, cos, sin, pos):
    """[T, H, D] out, no slot: per-head RMSNorm + NEOX RoPE on the first
    2*cos.shape[1] dims (the pairing of `_norm_rope_k`)."""
    T, H, D = x.shape
    xn = _rms(x, w, eps)
    out = torch.empty_like(xn)
    half = cos.shape[1] if cos is not None else 0
    for t in range(T):
        p = int(pos[t])
        for h in range(H):
            v = xn[t, h].clone()
            for d in range(2 * half):
                lo = d < half
                i = d + half if lo else d - half
                j = d if lo else d - half
                sgn = -1.0 if lo else 1.0
                v[d] = v[d] * cos[p, j] + sgn * xn[t, h, i] * sin[p, j]
            out[t, h] = v
    return out


def _gelu_mul_ref(gu):
    F = gu.shape[1] // 2
    g, u = gu[:, :F], gu[:, F:]
    z = 0.7978845608028654 * (g + 0.044715 * g * g * g)
    t = 1.0 - 2.0 / (torch.exp(2.0 * z) + 1.0)
    return 0.5 * g * (1.0 + t) * u


def _silu_mul_gu_ref(gu):
    F = gu.shape[1] // 2
    g, u = gu[:, :F], gu[:, F:]
    return g * torch.sigmoid(g) * u


def _sigmoid_gate_ref(a, gu, D):
    M, ND = a.shape
    Hq = ND // D
    gate = gu.view(M, Hq, 2 * D)[:, :, D:]
    return (a.view(M, Hq, D) * torch.sigmoid(gate)).view(M, ND)


# ---------------------------------------------------------------- helpers
def _rel_err(a, b):
    if torch.is_tensor(a):
        a = a.detach().cpu()
    if torch.is_tensor(b):
        b = b.detach().cpu()
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    denom = max(float(np.linalg.norm(b)), 1e-12)
    return float(np.linalg.norm(a - b) / denom)


def _check(got, ref, tag):
    err = _rel_err(got, ref)
    if err > REL_TOL:
        pytest.fail(f"{tag}: rel-L2 {err:.3e} > {REL_TOL:g}")
    print(f"  {tag:55s} rel-L2 {err:.3e}")
    return err


def _tensors(rng, *shapes):
    """(cpu, mps) pairs of random fp32 tensors of the given shapes."""
    gen = torch.Generator().manual_seed(int(rng.integers(1 << 31)))
    pairs = []
    for s in shapes:
        c = torch.randn(*s, generator=gen)
        pairs.append((c, c.to("mps")))
    return pairs


@pytest.fixture
def rng():
    return np.random.default_rng(45)


# ---------------------------------------------------------------- tests
def test_rms_norm(rng):
    for M, N in [(1, 3840), (1, 5120), (1, 6144), (3, 96), (3, 1536)]:
        (xc, xm), = _tensors(rng, (M, N))
        (wc, wm), = _tensors(rng, (N,))
        _check(K.rms_norm(xm, wm, EPS), _rms(xc, wc, EPS), f"rms_norm w [{M},{N}]")
        _check(K.rms_norm(xm, None, EPS), _rms(xc, None, EPS), f"rms_norm   [{M},{N}]")


def test_add_norm(rng):
    for M, N in [(1, 3840), (1, 5120), (3, 96)]:
        (xc, xm), (ac, am), (w1c, w1m) = _tensors(rng, (M, N), (M, N), (N,))
        (w2c, w2m), = _tensors(rng, (N,))
        got = K.add_norm(xm, am, w1m, EPS, w2=w2m)
        ref = _add_norm_ref(xc, ac, w1c, EPS, w2=w2c)
        _check(got[0], ref[0], f"add_norm w2 [{M},{N}]")
        _check(got[1], ref[1], f"add_norm h2 [{M},{N}]")
        got = K.add_norm(xm, am, w1m, EPS, scale=0.7, w2=w2m)
        ref = _add_norm_ref(xc, ac, w1c, EPS, scale=0.7, w2=w2c)
        _check(got[0], ref[0], f"add_norm scale+w2 [{M},{N}]")
        got = K.add_norm(xm, am, w1m, EPS)
        ref = _add_norm_ref(xc, ac, w1c, EPS)
        _check(got, ref[0], f"add_norm alone [{M},{N}]")


def test_res_norm(rng):
    for M, N in [(1, 3840), (1, 5120), (3, 96)]:
        (xc, xm), (ac, am), (w2c, w2m) = _tensors(rng, (M, N), (M, N), (N,))
        got = K.res_norm(xm, am, w2m, EPS)
        ref = _res_norm_ref(xc, ac, w2c, EPS)
        _check(got[0], ref[0], f"res_norm xo [{M},{N}]")
        _check(got[1], ref[1], f"res_norm ho [{M},{N}]")


@pytest.mark.parametrize("T,H,D,half,slot,dtype", [
    # gemma4-12B: swa query rows (full rotation, fp32 out), full-layer key
    # rows into the fp16 cache at ring slots, the raw V rows (no norm weight,
    # no rope) into the cache, and the qwen35 partial rope (n_rot 64).
    (1, 16, 256, 128, False, torch.float32),
    (1, 8, 512, 256, True, torch.float16),
    (1, 8, 512, 0, True, torch.float16),
    (1, 24, 256, 32, False, torch.float32),
    (1, 4, 256, 32, True, torch.float16),
    (2, 3, 64, 16, False, torch.float32),
])
def test_norm_rope(rng, T, H, D, half, slot, dtype):
    S = 8 if slot else 0
    (xc, xm), (cos_c, cos_m), (sin_c, sin_m) = _tensors(rng, (T, H, D), (16, half or 1), (16, half or 1))
    if half == 0:                       # V rows: no weight, no rope, no pos
        w_m, pos_m, slot_m = None, None, None
        w_c = None
    else:
        (wc, wm), = _tensors(rng, (D,))
        pos = torch.tensor([int(p) for p in rng.integers(0, 16, T)], dtype=torch.int64)
        pos_m = pos.to("mps")
        w_c, w_m = wc, wm
    out = torch.zeros(*( (H, S, D) if slot else (T, H, D) ), dtype=dtype, device="mps")
    if slot:
        sl = torch.tensor([int(s) for s in rng.integers(0, S, T)], dtype=torch.int64)
        slot_m = sl.to("mps")
    else:
        slot_m = None
    got = K.norm_rope(xm, w_m, EPS,
                      cos=None if half == 0 else cos_m,
                      sin=None if half == 0 else sin_m,
                      pos=pos_m, out=out, slot=slot_m)
    ref = _norm_rope_ref(xc, w_c, EPS,
                         None if half == 0 else cos_c,
                         None if half == 0 else sin_c,
                         pos if half else torch.zeros(T, dtype=torch.int64))
    if slot:
        sl = slot_m.cpu().numpy()
        ref = ref.permute(1, 0, 2)                 # [H, T, D], token order
    # the fp16 KV cache rounds the result: its own eps (2^-11 ~ 5e-4) sets
    # the tolerance, the fp32 outputs the fp32 one.
    tol = 2e-3 if dtype == torch.float16 else REL_TOL
    err = _rel_err(got if not slot else got[:, sl], ref)   # cache rows in slot order
    if err > tol:
        pytest.fail(f"norm_rope T{T} H{H} D{D} half{half} slot{slot} {dtype}: "
                    f"rel-L2 {err:.3e} > {tol:g}")
    print(f"  norm_rope T{T} H{H} D{D} half{half} slot={slot} {str(dtype):15s} rel-L2 {err:.3e}")


def test_gelu_mul(rng):
    for M, F in [(1, 15360), (1, 17408), (3, 100)]:
        (gc, gm), = _tensors(rng, (M, 2 * F))
        _check(K.gelu_mul(gm), _gelu_mul_ref(gc), f"gelu_mul [{M},{F}]")


def test_silu_mul_gu(rng):
    for M, F in [(1, 17408), (3, 100)]:
        (gc, gm), = _tensors(rng, (M, 2 * F))
        _check(K.silu_mul_gu(gm), _silu_mul_gu_ref(gc), f"silu_mul_gu [{M},{F}]")


def test_sigmoid_gate(rng):
    for M, Hq, D in [(1, 24, 256), (1, 16, 512), (3, 6, 8)]:
        ND = Hq * D
        (ac, am), (gc, gm) = _tensors(rng, (M, ND), (M, 2 * ND))
        _check(K.sigmoid_gate(am, gm, D), _sigmoid_gate_ref(ac, gc, D),
               f"sigmoid_gate [{M},{Hq}x{D}]")