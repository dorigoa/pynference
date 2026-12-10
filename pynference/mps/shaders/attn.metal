// S45 (C17): the Metal twin of the decode attention (`attn_decode` +
// `attn_combine` of pynference/kernels.py): one query token, GQA, the key
// context split into `n_split` slices of at most `split` keys each. The
// partial softmax of every slice stays in fp32 (rule 3.4); the K/V caches
// are float16 (the models' kv_dtype) and are read as half.
//
// `attn_decode`: one threadgroup per (query head, split). Phase 1: every
// thread scores the keys start+tid, start+tid+TP, ... of its slice into the
// threadgroup array `sc`. Phase 2: the slice max (threadgroup reduction).
// Phase 3: p = exp(score - max) back into `sc`, the slice sum of p. Phase 4:
// every thread accumulates its d-slice of sum_s p[s] * V[s, d]. The partial
// (max, sum, accumulator) go to PM/PL/PO indexed hq * NSP + sp.
//
// `attn_combine`: one threadgroup per query head; every thread recomputes
// the (small) per-split weights and accumulates its d-slice of the weighted
// partial outputs, divided by the total weight. Optional per-head softmax
// sinks (gpt-oss, S16) join the max and the denominator only, as in Triton.
//
// Mac MSL conventions (S40 "Valori"): no `min`, no atomics; reductions via
// `simd_*` + a small threadgroup array.
#include <metal_stdlib>
using namespace metal;

#define TPA 128        // threads per threadgroup; must match _TP_A of mps/kernels.py
#define MAXSP 1024     // max keys per slice; must match _MAXSP of mps/kernels.py

// Max/sum of `v` over the whole threadgroup into sh[0] (sh: TPA/32 floats,
// the caller barriers after; `fill` is the neutral element for empty lanes).
inline float tg_reduce(threadgroup float* sh, float v, uint tid, float fill,
                       bool is_max) {
    v = is_max ? simd_max(v) : simd_sum(v);
    uint lane = tid & 31u, wid = tid >> 5;
    if (lane == 0) { sh[wid] = v; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wid == 0) {
        float w = (lane < uint(TPA / 32)) ? sh[lane] : fill;
        w = is_max ? simd_max(w) : simd_sum(w);
        if (lane == 0) { sh[0] = w; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return sh[0];
}

kernel void attn_decode(device const float* const Q,
                        device const half* const K,
                        device const half* const V,
                        device const long* const NLEN,
                        device float* const PM,
                        device float* const PL,
                        device float* const PO,
                        constant int& S, constant int& D, constant int& G,
                        constant int& SPLIT, constant int& NSP,
                        uint tid [[thread_position_in_threadgroup]],
                        uint gid [[threadgroup_position_in_grid]]) {
    int hq = int(gid / uint(NSP));
    int sp = int(gid) - hq * NSP;
    int hk = hq / G;
    int n = int(NLEN[0]);
    int start = sp * SPLIT;
    int end = (start + SPLIT < n) ? start + SPLIT : n;
    int idx = hq * NSP + sp;

    threadgroup float sc[MAXSP];
    threadgroup float sh[TPA / 32];

    if (start >= n) {                       // empty slice: the combine skips it
        if (tid == 0) { PM[idx] = -INFINITY; PL[idx] = 0.0f; }
        for (int d = int(tid); d < D; d += TPA) { PO[idx * D + d] = 0.0f; }
        return;
    }

    device const float* qb = Q + hq * D;
    device const half* kb = K + hk * S * D;
    device const half* vb = V + hk * S * D;

    // phase 1: the scores of my keys
    for (int s = start + int(tid); s < end; s += TPA) {
        float acc = 0.0f;
        device const half* krow = kb + s * D;
        for (int d = 0; d < D; ++d) {
            acc += float(krow[d]) * qb[d];
        }
        sc[s - start] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // phase 2: the slice max
    float m = -INFINITY;
    for (int s = start + int(tid); s < end; s += TPA) {
        m = (sc[s - start] > m) ? sc[s - start] : m;
    }
    m = tg_reduce(sh, m, tid, -INFINITY, true);

    // phase 3: p = exp(score - max), and the slice sum of p
    float l = 0.0f;
    for (int s = start + int(tid); s < end; s += TPA) {
        float p = exp(sc[s - start] - m);
        sc[s - start] = p;
        l += p;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    l = tg_reduce(sh, l, tid, 0.0f, false);

    // phase 4: my d-slice of sum_s p[s] * V[s, d]
    for (int d = int(tid); d < D; d += TPA) {
        float acc = 0.0f;
        for (int s = start; s < end; ++s) {
            acc += sc[s - start] * float(vb[s * D + d]);
        }
        PO[idx * D + d] = acc;
    }
    if (tid == 0) { PM[idx] = m; PL[idx] = l; }
}

kernel void attn_combine(device const float* const PM,
                         device const float* const PL,
                         device const float* const PO,
                         device const float* const SINKS,
                         device float* const O,
                         constant int& NSP, constant int& D,
                         constant int& HAS_SINK,
                         uint tid [[thread_position_in_threadgroup]],
                         uint gid [[threadgroup_position_in_grid]]) {
    int hq = int(gid);

    // every thread walks the (few) splits: the weights are recomputed, not
    // staged, nsp <= MAXSP but in practice <= 32.
    float mx = -INFINITY;
    for (int sp = 0; sp < NSP; ++sp) {
        mx = (PM[hq * NSP + sp] > mx) ? PM[hq * NSP + sp] : mx;
    }
    float sink = 0.0f;
    if (HAS_SINK) {
        sink = SINKS[hq];
        mx = (sink > mx) ? sink : mx;
    }
    float den = 0.0f;
    for (int sp = 0; sp < NSP; ++sp) {
        float m = PM[hq * NSP + sp];
        if (m > -INFINITY) {
            den += exp(m - mx) * PL[hq * NSP + sp];
        }
    }
    if (HAS_SINK) {
        den += exp(sink - mx);
    }
    device float* ob = O + hq * D;
    for (int d = int(tid); d < D; d += TPA) {
        float acc = 0.0f;
        for (int sp = 0; sp < NSP; ++sp) {
            float m = PM[hq * NSP + sp];
            if (m > -INFINITY) {
                acc += exp(m - mx) * PO[(hq * NSP + sp) * D + d];
            }
        }
        ob[d] = acc / den;
    }
}

// S47 (C11/C17): the Metal twin of the verify attention (`attn_verify` of
// pynference/kernels.py): T query rows (2 <= T <= 8, a speculative block)
// against the read-only KV caches plus the T new rows the write would put in
// them. One threadgroup per (row, query head, split), the same split + combine
// scheme as `attn_decode` — and `attn_combine` itself serves the T*Hq output
// rows unchanged (its `hq * NSP + sp` indexing is exactly `pid * NSP + sp`).
// Row i sits at position POS0[0] + i; slot s holds position KPOS[s] (-1 =
// empty) and is visible when POS0+i-KPOS[s] is in [0, WND) (WND == 0: every
// written slot). The T new rows KN/VN [T, Hkv, D] are added by split 0 only,
// so every key is counted once: row i sees new row ip when ip <= i (and in
// the window). Scale 1.0, the caches are float16.
kernel void attn_verify(device const float* const Q,
                        device const half* const K,
                        device const half* const V,
                        device const half* const KN,
                        device const half* const VN,
                        device const int* const KPOS,
                        device const int* const POS0,
                        device const int* const NLEN,
                        device float* const PM,
                        device float* const PL,
                        device float* const PO,
                        constant int& T, constant int& HQ, constant int& HKV,
                        constant int& S, constant int& D, constant int& G,
                        constant int& WND, constant int& SPLIT, constant int& NSP,
                        uint tid [[thread_position_in_threadgroup]],
                        uint gid [[threadgroup_position_in_grid]]) {
    int sp = int(gid % uint(NSP));
    int pid = int(gid / uint(NSP));
    int row = pid / HQ;
    int hq = pid - row * HQ;
    int hk = hq / G;
    int idx = pid * NSP + sp;
    int pos = int(POS0[0]) + row;
    int n = int(NLEN[0]);
    int start = sp * SPLIT;
    int end = (start + SPLIT < n) ? start + SPLIT : n;
    int ncache = end - start;                  // keys of the cache in my slice
    int cnt = ncache + ((sp == 0) ? T : 0);    // scores in sc[0..cnt)

    threadgroup float sc[MAXSP + 8];           // T <= 8 new rows on top
    threadgroup float sh[TPA / 32];

    if (cnt <= 0) {                            // empty slice: the combine skips it
        if (tid == 0) { PM[idx] = -INFINITY; PL[idx] = 0.0f; }
        for (int d = int(tid); d < D; d += TPA) { PO[idx * D + d] = 0.0f; }
        return;
    }

    device const float* qb = Q + pid * D;
    device const half* kb = K + hk * S * D;
    device const half* vb = V + hk * S * D;

    // phase 1: the scores of my slice, -INFINITY where not visible
    for (int s = start + int(tid); s < end; s += TPA) {
        int kp = KPOS[s];
        bool vis = (kp >= 0) && (pos >= kp);
        if (WND > 0) { vis = vis && (pos - kp < WND); }
        float acc = 0.0f;
        if (vis) {
            device const half* krow = kb + s * D;
            for (int d = 0; d < D; ++d) {
                acc += float(krow[d]) * qb[d];
            }
        }
        sc[s - start] = vis ? acc : -INFINITY;
    }
    if (sp == 0 && int(tid) < T) {             // the T new rows of split 0
        int ip = int(tid);
        bool visn = (ip <= row) && ((WND == 0) || (row - ip < WND));
        float acc = 0.0f;
        if (visn) {
            device const half* kn = KN + (ip * HKV + hk) * D;
            for (int d = 0; d < D; ++d) {
                acc += float(kn[d]) * qb[d];
            }
        }
        sc[ncache + ip] = visn ? acc : -INFINITY;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // phase 2: the max of the slice (a row always sees its own new row in
    // split 0, so at least one split has a finite max; an all-invisible slice
    // keeps -INFINITY and phase 3 zeroes it)
    float m = -INFINITY;
    for (int s = int(tid); s < cnt; s += TPA) {
        m = (sc[s] > m) ? sc[s] : m;
    }
    m = tg_reduce(sh, m, tid, -INFINITY, true);

    // phase 3: p = exp(score - max) back into sc, and the sum of p
    float l = 0.0f;
    for (int s = int(tid); s < cnt; s += TPA) {
        float p = (sc[s] > -INFINITY) ? exp(sc[s] - m) : 0.0f;
        sc[s] = p;
        l += p;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    l = tg_reduce(sh, l, tid, 0.0f, false);

    // phase 4: my d-slice of sum_s p[s] * V[s, d], cache rows then new rows
    for (int d = int(tid); d < D; d += TPA) {
        float acc = 0.0f;
        for (int s = 0; s < ncache; ++s) {
            acc += sc[s] * float(vb[(start + s) * D + d]);
        }
        if (sp == 0) {
            for (int ip = 0; ip < T; ++ip) {
                acc += sc[ncache + ip] * float(VN[(ip * HKV + hk) * D + d]);
            }
        }
        PO[idx * D + d] = acc;
    }
    if (tid == 0) { PM[idx] = m; PL[idx] = l; }
}