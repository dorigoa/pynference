// S44 (C17): the DeltaNet pieces the MPS twins need on Metal — causal
// depthwise conv1d + SiLU and the gated delta-rule recurrence — reproducing
// the Triton kernels `_conv_prefill_k` / `_delta_prefill_k` of
// pynference/deltanet.py in fp32 (rule 3.4). Same in-place state contract:
// `conv_prefill` reads ST and writes the K-1 newest rows to STN (the Python
// twin then copies STN into the caller's conv_state); `delta_prefill` reads
// and writes the [S, S] state in place, one threadgroup per value head.
//
// The Triton delta kernel holds the whole 128x128 state in registers; the
// Mac's threadgroup memory caps at 32 KiB per threadgroup (measured in S44:
// a 64 KiB static array fails at pipeline creation), so the state lives in
// per-thread registers here instead: CHUNK rows of column j per thread,
// TP = ceil(S/CHUNK)*S threads per threadgroup (512 for the model's S=128),
// with the per-column dot products reduced through a small threadgroup array
// (no atomics, S40 "Valori"). No `min` either.
#include <metal_stdlib>
using namespace metal;

// ---------------------------------------------------------------- conv
// Causal depthwise conv (kernel width K, no bias) over a token chunk, then
// SiLU. X [T, C] the conv input rows; W [C, K] the taps; ST [K-1, C] the
// history (read-only); Y [T, C] the SiLU output; STN [K-1, C] the K-1
// newest rows of the padded input [ST; X]. One thread per channel,
// sequential in t: every channel is read and written by exactly one thread,
// so no races and no barriers.
kernel void conv_prefill(device const float* const X,
                         device const float* const ST,
                         device float* const STN,
                         device const float* const W,
                         device float* const Y,
                         constant int& T, constant int& C, constant int& K,
                         uint cid [[thread_position_in_grid]]) {
    if (cid >= uint(C)) { return; }
    // padded input row r: history while r < K-1, else X[r - (K-1)]
    for (int t = 0; t < T; ++t) {
        float acc = 0.0f;
        for (int i = 0; i < K; ++i) {
            int r = t + i;
            float v = (r < K - 1) ? ST[r * C + cid]
                                  : X[(r - (K - 1)) * C + cid];
            acc += v * W[cid * K + i];
        }
        Y[t * C + cid] = acc / (1.0f + exp(-acc));      // SiLU, fp32
    }
    for (int u = 0; u < K - 1; ++u) {                   // new history rows
        int r = T + u;
        STN[u * C + cid] = (r < K - 1) ? ST[r * C + cid]
                                       : X[(r - (K - 1)) * C + cid];
    }
}

// ---------------------------------------------------------------- delta
// Gated delta rule over a token chunk: sequential in t, one threadgroup per
// value head, like `_delta_prefill_k`. Y [T, C] the post-conv rows split
// q | k | v (value head h reads key head h % H_K); G/BETA [T, H_v];
// OUT [T, H_v, S]; ST [H_v, S, S] natural layout, updated in place.
// Thread `tid` owns column j = tid % S and the rows [cg*CHUNK, cg*CHUNK +
// CHUNK) of that column, cg = tid / S; the state stays in `reg` across the
// t loop and is written back once at the end (single writer per head). The
// q/k L2 norms (eps inside the sqrt, as the Triton kernel) and the per-token
// decay/gate happen inside, on the post-conv rows.
// CHUNK/`MAXS`/`MAXTP` must match the Python twin: S <= MAXS,
// TP = ceil(S/CHUNK)*S rounded up to a multiple of 32, <= MAXTP.
#define CHUNK 32
#define MAXS 128
#define MAXTP 512

kernel void delta_prefill(device const float* const Y,
                          device const float* const G,
                          device const float* const BETA,
                          device float* const ST,
                          device float* const OUT,
                          constant int& T, constant int& H_K, constant int& S,
                          constant int& NCH, constant float& eps,
                          constant float& scale, constant int& stride_y,
                          constant int& stride_g, constant int& stride_out,
                          uint tid [[thread_position_in_threadgroup]],
                          uint gid [[threadgroup_position_in_grid]]) {
    int h = int(gid);
    int j = int(tid % uint(S));
    int cg = int(tid / uint(S));
    int i0 = cg * CHUNK;

    thread float reg[CHUNK];
    device const float* st = ST + h * S * S;
    for (int r = 0; r < CHUNK; ++r) {
        int i = i0 + r;
        reg[r] = (i < S) ? st[i * S + j] : 0.0f;
    }

    int km = h % H_K;
    int q0 = km * S;
    int k0 = (H_K + km) * S;
    int v0 = (2 * H_K + h) * S;

    threadgroup float tkg[MAXS], tgq[MAXS], tgv[MAXS];
    threadgroup float pd[MAXTP], po[MAXTP];

    for (int t = 0; t < T; ++t) {
        device const float* yrow = Y + t * stride_y;
        if (int(tid) < S) {                             // stage this token
            int i = int(tid);
            tkg[i] = yrow[k0 + i];
            tgq[i] = yrow[q0 + i];
            tgv[i] = yrow[v0 + i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // L2 norms of k and q, redundantly per thread (S values, cheap);
        // every thread computes the same rk/rq from the same values.
        float sk = 0.0f, sq = 0.0f;
        for (int i = 0; i < S; ++i) {
            sk += tkg[i] * tkg[i];
            sq += tgq[i] * tgq[i];
        }
        float rk = rsqrt(sk + eps);
        float rq = rsqrt(sq + eps);
        float e = exp(G[t * stride_g + h]);
        float beta = BETA[t * stride_g + h];
        // decay, then the partial dot of my rows: pdot = sum_i (M*e)[i][j]*k[i]
        float pdot = 0.0f;
        for (int r = 0; r < CHUNK; ++r) {
            int i = i0 + r;
            if (i < S) {
                float m = reg[r] * e;
                reg[r] = m;
                pdot += m * (tkg[i] * rk);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        pd[cg * S + j] = pdot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float dot = 0.0f;
        for (int c = 0; c < NCH; ++c) { dot += pd[c * S + j]; }
        float delta = (tgv[j] - dot) * beta;
        // rank-one update, then the partial output: pout = sum_i Mnew[i][j]*q[i]
        float pout = 0.0f;
        for (int r = 0; r < CHUNK; ++r) {
            int i = i0 + r;
            if (i < S) {
                float m = reg[r] + (tkg[i] * rk) * delta;
                reg[r] = m;
                pout += m * (tgq[i] * rq);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        po[cg * S + j] = pout;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (cg == 0) {
            float o = 0.0f;
            for (int c = 0; c < NCH; ++c) { o += po[c * S + j]; }
            OUT[t * stride_out + h * S + j] = o * scale;
        }
    }
    device float* stw = ST + h * S * S;                 // in-place write-back
    for (int r = 0; r < CHUNK; ++r) {
        int i = i0 + r;
        if (i < S) { stw[i * S + j] = reg[r]; }
    }
}

// S47 (C11/C17): the Metal twin of `_delta_verify_k` of pynference/deltanet.py
// — `delta_prefill` for a speculative block, with the live state left alone:
// ST [H_v, S, S] is read once at the start and never written; the state after
// every token t goes to STN + t * stride_stn ([T, H_v, S, S], the caller's
// static buffer), so `rollback` can commit the row the kept prefix ends on.
// Everything else (layouts, register scheme, norms, decay) is `delta_prefill`.
kernel void delta_verify(device const float* const Y,
                         device const float* const G,
                         device const float* const BETA,
                         device const float* const ST,
                         device float* const STN,
                         device float* const OUT,
                         constant int& T, constant int& H_K, constant int& S,
                         constant int& NCH, constant float& eps,
                         constant float& scale, constant int& stride_y,
                         constant int& stride_g, constant int& stride_out,
                         constant int& stride_stn,
                         uint tid [[thread_position_in_threadgroup]],
                         uint gid [[threadgroup_position_in_grid]]) {
    int h = int(gid);
    int j = int(tid % uint(S));
    int cg = int(tid / uint(S));
    int i0 = cg * CHUNK;

    thread float reg[CHUNK];
    device const float* st = ST + h * S * S;
    for (int r = 0; r < CHUNK; ++r) {
        int i = i0 + r;
        reg[r] = (i < S) ? st[i * S + j] : 0.0f;
    }

    int km = h % H_K;
    int q0 = km * S;
    int k0 = (H_K + km) * S;
    int v0 = (2 * H_K + h) * S;

    threadgroup float tkg[MAXS], tgq[MAXS], tgv[MAXS];
    threadgroup float pd[MAXTP], po[MAXTP];

    for (int t = 0; t < T; ++t) {
        device const float* yrow = Y + t * stride_y;
        if (int(tid) < S) {                             // stage this token
            int i = int(tid);
            tkg[i] = yrow[k0 + i];
            tgq[i] = yrow[q0 + i];
            tgv[i] = yrow[v0 + i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // L2 norms of k and q, redundantly per thread (S values, cheap);
        // every thread computes the same rk/rq from the same values.
        float sk = 0.0f, sq = 0.0f;
        for (int i = 0; i < S; ++i) {
            sk += tkg[i] * tkg[i];
            sq += tgq[i] * tgq[i];
        }
        float rk = rsqrt(sk + eps);
        float rq = rsqrt(sq + eps);
        float e = exp(G[t * stride_g + h]);
        float beta = BETA[t * stride_g + h];
        // decay, then the partial dot of my rows: pdot = sum_i (M*e)[i][j]*k[i]
        float pdot = 0.0f;
        for (int r = 0; r < CHUNK; ++r) {
            int i = i0 + r;
            if (i < S) {
                float m = reg[r] * e;
                reg[r] = m;
                pdot += m * (tkg[i] * rk);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        pd[cg * S + j] = pdot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float dot = 0.0f;
        for (int c = 0; c < NCH; ++c) { dot += pd[c * S + j]; }
        float delta = (tgv[j] - dot) * beta;
        // rank-one update, then the partial output: pout = sum_i Mnew[i][j]*q[i]
        float pout = 0.0f;
        for (int r = 0; r < CHUNK; ++r) {
            int i = i0 + r;
            if (i < S) {
                float m = reg[r] + (tkg[i] * rk) * delta;
                reg[r] = m;
                pout += m * (tgq[i] * rq);
            }
        }
        // the state after this token, to the caller's buffer (never to ST)
        device float* stn = STN + t * stride_stn + h * S * S;
        for (int r = 0; r < CHUNK; ++r) {
            int i = i0 + r;
            if (i < S) { stn[i * S + j] = reg[r]; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        po[cg * S + j] = pout;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (cg == 0) {
            float o = 0.0f;
            for (int c = 0; c < NCH; ++c) { o += po[c * S + j]; }
            OUT[t * stride_out + h * S + j] = o * scale;
        }
    }
}

// ---------------------------------------------------------------- decode (S45)
// The T == 1 twins the S44 decode ran through the prefill kernels: one token,
// no t loop. Same layouts, same register scheme, same in-place contracts.

// `_conv_decode_k`: one token through the causal depthwise conv + SiLU.
// X [C] the raw conv input; ST [K-1, C] the history, shifted **in place**
// (one thread per channel: every channel is read and written by that thread
// alone, so the shift needs no staging buffer, as in the Triton kernel);
// W [C, K] the taps; Y [C] the SiLU output.
kernel void conv_decode(device const float* const X,
                        device float* const ST,
                        device const float* const W,
                        device float* const Y,
                        constant int& C, constant int& stride_st,
                        constant int& K,
                        uint cid [[thread_position_in_grid]]) {
    if (cid >= uint(C)) { return; }
    float acc = X[cid] * W[cid * K + K - 1];
    for (int i = 0; i < K - 1; ++i) {
        acc += ST[i * stride_st + cid] * W[cid * K + i];
    }
    Y[cid] = acc / (1.0f + exp(-acc));                  // SiLU, fp32
    for (int u = 0; u < K - 1; ++u) {                   // row u <- old row u+1 (or x)
        ST[u * stride_st + cid] = (u + 1 < K - 1) ? ST[(u + 1) * stride_st + cid]
                                                  : X[cid];
    }
}

// `_delta_decode_k`: one token of the gated delta rule, one threadgroup per
// value head; the [S, S] state stays in the per-thread registers (CHUNK rows
// of column j each) and is written back in place, as in `delta_prefill`.
// Y [C] the post-conv rows split q | k | v (value head h reads key head
// h % H_K); G/BETA [H_v]; OUT [H_v, S]. NCH = ceil(S/CHUNK), TP as prefill.
kernel void delta_decode(device const float* const Y,
                         device const float* const G,
                         device const float* const BETA,
                         device float* const ST,
                         device float* const OUT,
                         constant int& H_K, constant int& S,
                         constant int& NCH, constant float& eps,
                         constant float& scale,
                         uint tid [[thread_position_in_threadgroup]],
                         uint gid [[threadgroup_position_in_grid]]) {
    int h = int(gid);
    int j = int(tid % uint(S));
    int cg = int(tid / uint(S));
    int i0 = cg * CHUNK;

    thread float reg[CHUNK];
    device const float* st = ST + h * S * S;
    for (int r = 0; r < CHUNK; ++r) {
        int i = i0 + r;
        reg[r] = (i < S) ? st[i * S + j] : 0.0f;
    }

    int km = h % H_K;
    int q0 = km * S;
    int k0 = (H_K + km) * S;
    int v0 = (2 * H_K + h) * S;

    threadgroup float tkg[MAXS], tgq[MAXS], tgv[MAXS];
    threadgroup float pd[MAXTP], po[MAXTP];
    if (int(tid) < S) {
        int i = int(tid);
        tkg[i] = Y[k0 + i];
        tgq[i] = Y[q0 + i];
        tgv[i] = Y[v0 + i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // L2 norms of k and q, redundantly per thread (as `delta_prefill`)
    float sk = 0.0f, sq = 0.0f;
    for (int i = 0; i < S; ++i) {
        sk += tkg[i] * tkg[i];
        sq += tgq[i] * tgq[i];
    }
    float rk = rsqrt(sk + eps);
    float rq = rsqrt(sq + eps);
    float e = exp(G[h]);
    float beta = BETA[h];
    // decay, then the partial dot of my rows
    float pdot = 0.0f;
    for (int r = 0; r < CHUNK; ++r) {
        int i = i0 + r;
        if (i < S) {
            float m = reg[r] * e;
            reg[r] = m;
            pdot += m * (tkg[i] * rk);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    pd[cg * S + j] = pdot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float dot = 0.0f;
    for (int c = 0; c < NCH; ++c) { dot += pd[c * S + j]; }
    float delta = (tgv[j] - dot) * beta;
    // rank-one update, then the partial output
    float pout = 0.0f;
    for (int r = 0; r < CHUNK; ++r) {
        int i = i0 + r;
        if (i < S) {
            float m = reg[r] + (tkg[i] * rk) * delta;
            reg[r] = m;
            pout += m * (tgq[i] * rq);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    po[cg * S + j] = pout;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (cg == 0) {
        float o = 0.0f;
        for (int c = 0; c < NCH; ++c) { o += po[c * S + j]; }
        OUT[h * S + j] = o * scale;
    }
    device float* stw = ST + h * S * S;                 // in-place write-back
    for (int r = 0; r < CHUNK; ++r) {
        int i = i0 + r;
        if (i < S) { stw[i * S + j] = reg[r]; }
    }
}

// ---------------------------------------------------------------- decode gates / norms (S45)
// `_delta_gates_k`: g = a_log * softplus(alpha + dt_bias), beta = sigmoid
// (beta_raw); AB [2H] = [alpha | beta_raw], one token's rows. The softplus
// threshold 20 matches F.softplus (as in the Triton kernel).
kernel void delta_gates(device const float* const AB,
                        device const float* const A_LOG,
                        device const float* const DT,
                        device float* const G,
                        device float* const BETA,
                        constant int& H,
                        uint tid [[thread_position_in_grid]]) {
    if (int(tid) >= H) { return; }
    float x = AB[tid] + DT[tid];
    float sp = (x > 20.0f) ? x : log(1.0f + exp(x));
    G[tid] = A_LOG[tid] * sp;
    BETA[tid] = 1.0f / (1.0f + exp(-AB[H + tid]));
}

// `_norm_gated_k` / `_norm_sigmoid_k`: per-head RMSNorm over the S channels
// with weight, gated by SiLU (`z * sigmoid(z)`, qwen35) or by plain sigmoid
// (Flash-Next, S24). One threadgroup per value head, TP threads striding the
// channels; `z` rows may stride over a wider GEMV output (stride_z).
#define NORM_GATE_BODY(GATE)                                                  \
    int h = int(gid);                                                         \
    device const float* yb = Y + h * S;                                       \
    device const float* zb = Z + h * stride_z;                                \
    float acc = 0.0f;                                                         \
    for (int s = int(tid); s < S; s += TP) {                                  \
        float v = yb[s];                                                      \
        acc += v * v;                                                         \
    }                                                                         \
    /* threadgroup sum of acc */                                              \
    acc = simd_sum(acc);                                                      \
    uint lane = tid & 31u, wid = tid >> 5;                                    \
    threadgroup float sh[TP / 32];                                            \
    if (lane == 0) { sh[wid] = acc; }                                         \
    threadgroup_barrier(mem_flags::mem_threadgroup);                          \
    if (wid == 0) {                                                           \
        float w = (lane < uint(TP / 32)) ? sh[lane] : 0.0f;                   \
        w = simd_sum(w);                                                      \
        if (lane == 0) { sh[0] = w; }                                         \
    }                                                                         \
    threadgroup_barrier(mem_flags::mem_threadgroup);                          \
    float r = rsqrt(sh[0] / float(S) + eps);                                  \
    device float* ob = OUT + h * S;                                           \
    for (int s = int(tid); s < S; s += TP) {                                  \
        float n = yb[s] * r * W[s];                                           \
        float z = zb[s];                                                      \
        float sig = 1.0f / (1.0f + exp(-z));                                  \
        ob[s] = GATE ? n * z * sig : n * sig;                                 \
    }

#define TP 128          // threads per value head in the norm-gate kernels

kernel void norm_gated(device const float* const Y,
                       device const float* const Z,
                       device const float* const W,
                       device float* const OUT,
                       constant int& S, constant float& eps,
                       constant int& stride_z,
                       uint tid [[thread_position_in_threadgroup]],
                       uint gid [[threadgroup_position_in_grid]]) {
    NORM_GATE_BODY(true)
}

kernel void norm_sigmoid(device const float* const Y,
                         device const float* const Z,
                         device const float* const W,
                         device float* const OUT,
                         constant int& S, constant float& eps,
                         constant int& stride_z,
                         uint tid [[thread_position_in_threadgroup]],
                         uint gid [[threadgroup_position_in_grid]]) {
    NORM_GATE_BODY(false)
}