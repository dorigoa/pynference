// S45 (C17): the Metal twins of the fused decode kernels of
// pynference/kernels.py that are not attention: the norm family
// (rms_norm, add_norm, res_norm, norm_rope) and the elementwise tails
// (gelu_mul, silu_mul_gu, sigmoid_gate). They reproduce the Triton kernels
// `_rmsnorm_k` / `_add_norm_k` / `_res_norm_k` / `_norm_rope_k` /
// `_gelu_mul_k` / `_silu_mul_gu_k` / `_sigmoid_gate_k` of that file in fp32
// (rule 3.4): same formulas, same eps placement, same NEOX RoPE pairing.
//
// Conventions (S40 "Valori"): activations and weights are float32 (the MPS
// GEMVs output fp32, the norm weights are loaded fp32); only the KV cache is
// float16, hence the `norm_rope_f16` variant that stores half. Row kernels
// run TP threads per row (one threadgroup per row) and reduce through a
// small threadgroup array — no atomics, and no `min` either (Mac MSL).
#include <metal_stdlib>
using namespace metal;

#define TP 256          // threads per row; must match _TP of mps/kernels.py

// Reduce `v` over the whole threadgroup into sh[0]; `sh` must hold TP/32
// floats and the caller must barrier after (the value stays in sh[0]).
inline float tg_sum(threadgroup float* sh, float v, uint tid) {
    v = simd_sum(v);
    uint lane = tid & 31u, wid = tid >> 5;
    if (lane == 0) { sh[wid] = v; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wid == 0) {
        float w = (lane < uint(TP / 32)) ? sh[lane] : 0.0f;
        w = simd_sum(w);
        if (lane == 0) { sh[0] = w; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return sh[0];
}

// ---------------------------------------------------------------- RMSNorm
// `_rmsnorm_k`: Y[row] = X[row] * rsqrt(sum(X^2)/N + eps) (* W). One
// threadgroup per row, threads = M * TP, group_size = TP.
kernel void rms_norm(device const float* const X,
                     device const float* const W,
                     device float* const Y,
                     constant int& N,
                     constant int& stride_x, constant int& stride_y,
                     constant float& eps, constant int& has_w,
                     uint tid [[thread_position_in_threadgroup]],
                     uint gid [[threadgroup_position_in_grid]]) {
    threadgroup float sh[TP / 32];
    device const float* x = X + gid * stride_x;
    float acc = 0.0f;
    for (int i = int(tid); i < N; i += TP) {
        float v = x[i];
        acc += v * v;
    }
    float r = rsqrt(tg_sum(sh, acc, tid) / float(N) + eps);
    device float* y = Y + gid * stride_y;
    for (int i = int(tid); i < N; i += TP) {
        float v = x[i] * r;
        y[i] = has_w ? v * W[i] : v;
    }
}

// ---------------------------------------------------------------- add + norm (gemma4)
// `_add_norm_k`: XO = (X + rmsnorm(A) * W1) (* SCL);  HO = rmsnorm(XO) * W2.
// Rows are contiguous (stride N), like the Triton kernel. The second norm
// reloads XO after a barrier (same threadgroup wrote it).
kernel void add_norm(device const float* const X,
                     device const float* const A,
                     device const float* const W1,
                     device const float* const SCL,
                     device const float* const W2,
                     device float* const XO,
                     device float* const HO,
                     constant int& N, constant float& eps,
                     constant int& has_s, constant int& has_w2,
                     uint tid [[thread_position_in_threadgroup]],
                     uint gid [[threadgroup_position_in_grid]]) {
    threadgroup float sh[TP / 32];
    device const float* x = X + gid * N;
    device const float* a = A + gid * N;
    device float* xo = XO + gid * N;
    float acc = 0.0f;
    for (int i = int(tid); i < N; i += TP) {
        float v = a[i];
        acc += v * v;
    }
    float r = rsqrt(tg_sum(sh, acc, tid) / float(N) + eps);
    for (int i = int(tid); i < N; i += TP) {
        float v = x[i] + a[i] * r * W1[i];
        xo[i] = has_s ? v * SCL[0] : v;
    }
    if (has_w2) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        acc = 0.0f;
        for (int i = int(tid); i < N; i += TP) {
            float v = xo[i];
            acc += v * v;
        }
        float r2 = rsqrt(tg_sum(sh, acc, tid) / float(N) + eps);
        device float* ho = HO + gid * N;
        for (int i = int(tid); i < N; i += TP) {
            ho[i] = xo[i] * r2 * W2[i];
        }
    }
}

// ---------------------------------------------------------------- residual + norm (qwen35)
// `_res_norm_k`: XO = X + A;  HO = rmsnorm(XO) * W2 (qwen35 adds the block
// output raw and normalizes the sum).
kernel void res_norm(device const float* const X,
                     device const float* const A,
                     device const float* const W2,
                     device float* const XO,
                     device float* const HO,
                     constant int& N, constant float& eps,
                     uint tid [[thread_position_in_threadgroup]],
                     uint gid [[threadgroup_position_in_grid]]) {
    threadgroup float sh[TP / 32];
    device float* xo = XO + gid * N;
    for (int i = int(tid); i < N; i += TP) {
        xo[i] = X[gid * N + i] + A[gid * N + i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float acc = 0.0f;
    for (int i = int(tid); i < N; i += TP) {
        float v = xo[i];
        acc += v * v;
    }
    float r = rsqrt(tg_sum(sh, acc, tid) / float(N) + eps);
    device float* ho = HO + gid * N;
    for (int i = int(tid); i < N; i += TP) {
        ho[i] = xo[i] * r * W2[i];
    }
}

// ---------------------------------------------------------------- head norm + RoPE (+ KV store)
// `_norm_rope_k`: one thread per (token, head): the whole head row is read,
// normalized and rotated by that single thread, so the NEOX pairing
// (d <-> d +/- HALF) needs no cross-thread exchange. OUT is float (out=None)
// or half (the fp16 KV cache); `has_slot` selects the cache row (Gemma ring).
// The body is shared by the two store types through the macro (MSL
// templates are not relied on).
#define NORM_ROPE_BODY(SET)                                                      \
    int t = int(tid) / H;                                                        \
    int h = int(tid) - t * H;                                                    \
    if (t >= T) { return; }                                                      \
    device const float* xb = X + t * stride_xt + h * stride_xh;                  \
    float acc = 0.0f;                                                            \
    for (int d = 0; d < D; ++d) { float v = xb[d]; acc += v * v; }               \
    float r = rsqrt(acc / float(D) + eps);                                       \
    int row = has_slot ? int(SLOT[t]) : t;                                       \
    device SET* ob = OUT + row * stride_ot + h * stride_oh;                      \
    int pos = int(POS[t]);                                                       \
    for (int d = 0; d < D; ++d) {                                                \
        float v = xb[d] * r;                                                     \
        if (has_w) { v *= W[d]; }                                                \
        if (d < 2 * half_n) {                                                    \
            int i = (d < half_n) ? d + half_n : d - half_n;                      \
            float xp = xb[i] * r;                                                \
            if (has_w) { xp *= W[i]; }                                           \
            int j = d - (d < half_n ? 0 : half_n);   /* d % half_n */            \
            float cs = COS[pos * half_n + j];                                    \
            float sn = SIN[pos * half_n + j];                                    \
            float sgn = (d < half_n) ? -1.0f : 1.0f;                             \
            v = v * cs + sgn * xp * sn;                                          \
        }                                                                        \
        ob[d] = (SET)v;                                                          \
    }

kernel void norm_rope(device const float* const X,
                      device const float* const W,
                      device const float* const COS,
                      device const float* const SIN,
                      device const long* const POS,
                      device float* const OUT,
                      device const long* const SLOT,
                      constant int& T, constant int& H, constant int& D,
                      constant int& stride_xt, constant int& stride_xh,
                      constant int& stride_ot, constant int& stride_oh,
                      constant int& half_n, constant float& eps,
                      constant int& has_w, constant int& has_slot,
                      uint tid [[thread_position_in_grid]]) {
    NORM_ROPE_BODY(float)
}

kernel void norm_rope_f16(device const float* const X,
                          device const float* const W,
                          device const float* const COS,
                          device const float* const SIN,
                          device const long* const POS,
                          device half* const OUT,
                          device const long* const SLOT,
                          constant int& T, constant int& H, constant int& D,
                          constant int& stride_xt, constant int& stride_xh,
                          constant int& stride_ot, constant int& stride_oh,
                          constant int& half_n, constant float& eps,
                          constant int& has_w, constant int& has_slot,
                          uint tid [[thread_position_in_grid]]) {
    NORM_ROPE_BODY(half)
}

// ---------------------------------------------------------------- elementwise tails
// `_gelu_mul_k`: GU [M, 2F] = [gate | up] -> Y = gelu_tanh(gate) * up.
// One thread per output element (threads = M * F, padded to the group).
kernel void gelu_mul(device const float* const GU,
                     device float* const Y,
                     constant int& M, constant int& F,
                     uint tid [[thread_position_in_grid]]) {
    int row = int(tid) / F;
    if (row >= M) { return; }
    int c = int(tid) - row * F;
    float g = GU[row * 2 * F + c];
    float u = GU[row * 2 * F + F + c];
    float z = 0.7978845608028654f * (g + 0.044715f * g * g * g);
    float t = 1.0f - 2.0f / (exp(2.0f * z) + 1.0f);      // tanh(z), as Triton
    Y[row * F + c] = 0.5f * g * (1.0f + t) * u;
}

// `_silu_mul_gu_k`: same split, SiLU gate: Y = silu(gate) * up.
kernel void silu_mul_gu(device const float* const GU,
                        device float* const Y,
                        constant int& M, constant int& F,
                        uint tid [[thread_position_in_grid]]) {
    int row = int(tid) / F;
    if (row >= M) { return; }
    int c = int(tid) - row * F;
    float g = GU[row * 2 * F + c];
    float u = GU[row * 2 * F + F + c];
    Y[row * F + c] = g / (1.0f + exp(-g)) * u;
}

// `_sigmoid_gate_k`: a [M, Hq*D] *= sigmoid(gate), the gate living in rows
// D..2D of each 2*D head block of the interleaved attn_q projection gu.
kernel void sigmoid_gate(device const float* const A,
                         device const float* const GU,
                         device float* const Y,
                         constant int& M, constant int& ND, constant int& D,
                         uint tid [[thread_position_in_grid]]) {
    int row = int(tid) / ND;
    if (row >= M) { return; }
    int c = int(tid) - row * ND;
    int h = c / D;
    int d = c - h * D;
    float g = GU[row * 2 * ND + (h * 2 + 1) * D + d];
    Y[row * ND + c] = A[row * ND + c] / (1.0f + exp(-g));
}