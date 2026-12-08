// S42 (C17): dequantization and GEMV (M = 1) of the six dense GGUF types.
// Block layouts mirror gguf-py (pynference/quant/ref.py) and the _LAYOUT
// table of pynference/quant/kernels.py; one thread per GGUF block writes the
// block's elements. Scales are fp16 at even byte offsets (Q6_K's sub-scales
// are int8). No `min`, no atomics (S40 "Valori").
#include <metal_stdlib>
using namespace metal;

static inline float h16(device const uchar* p, uint byte_off) {
    return float(*(device const half*)(p + byte_off));
}

// Q4_0 (18 B): d fp16, 16 nibble bytes; byte (e & 15) holds element e (low
// nibble) and element e + 16 (high nibble) -- the card's trap; value = d*(q-8).
kernel void q4_0_dequant(device const uchar* raw, device bfloat* out,
                         constant int& nblocks,
                         uint idx [[thread_position_in_grid]]) {
    if (idx >= uint(nblocks)) { return; }
    device const uchar* b = raw + idx * 18;
    float d = h16(b, 0);
    device bfloat* o = out + idx * 32;
    for (uint e = 0; e < 32; ++e) {
        uint q = b[2 + (e & 15)];
        o[e] = bfloat(d * float(int((q >> ((e >> 4) * 4)) & 0xF) - 8));
    }
}

// Q4_1 (20 B): d fp16, m fp16, 16 nibble bytes (as Q4_0); value = d * q + m.
kernel void q4_1_dequant(device const uchar* raw, device bfloat* out,
                         constant int& nblocks,
                         uint idx [[thread_position_in_grid]]) {
    if (idx >= uint(nblocks)) { return; }
    device const uchar* b = raw + idx * 20;
    float d = h16(b, 0);
    float m = h16(b, 2);
    device bfloat* o = out + idx * 32;
    for (uint e = 0; e < 32; ++e) {
        uint q = b[4 + (e & 15)];
        o[e] = bfloat(d * float((q >> ((e >> 4) * 4)) & 0xF) + m);
    }
}

// Q8_0 (34 B): d fp16, 32 int8; value = d * q.
kernel void q8_0_dequant(device const uchar* raw, device bfloat* out,
                         constant int& nblocks,
                         uint idx [[thread_position_in_grid]]) {
    if (idx >= uint(nblocks)) { return; }
    device const uchar* b = raw + idx * 34;
    float d = h16(b, 0);
    device bfloat* o = out + idx * 32;
    for (uint e = 0; e < 32; ++e) {
        char q = *(device const char*)(b + 2 + e);
        o[e] = bfloat(d * float(q));
    }
}

// Q4_K (144 B): d fp16, dmin fp16, 12 scale bytes, 128 qs bytes; 8 sub-blocks
// of 32. Scales unpack as in gguf-py Q4_K.get_scale_min: bytes 0-3 (d), 4-7
// (m) hold the low 6 bits of the scales/mins, bytes 8-11 (m_d) pack them
// ("eeeeEEEE": low nibble = scale, high nibble = min). For s >= 4 the packed
// byte is S[s+4]: sc = (S[s+4] & 0x0F) | ((S[s-4] >> 2) & 0x30) (from d),
// mn = (S[s+4] >> 4) | ((S[s] >> 2) & 0x30) (from m). qs: sub-block s reads
// bytes (s >> 1) * 32 .. + 31, low nibbles for even s, high nibbles for odd
// s. Value = (d * sc) * q - (dmin * mn).
kernel void q4_k_dequant(device const uchar* raw, device bfloat* out,
                         constant int& nblocks,
                         uint idx [[thread_position_in_grid]]) {
    if (idx >= uint(nblocks)) { return; }
    device const uchar* b = raw + idx * 144;
    float d = h16(b, 0);
    float dm = h16(b, 2);
    device const uchar* S = b + 4;
    device const uchar* qs = b + 16;
    device bfloat* o = out + idx * 256;
    for (uint s = 0; s < 8; ++s) {
        float sc, mn;
        if (s < 4) {
            sc = float(S[s] & 0x3F);
            mn = float(S[s + 4] & 0x3F);
        } else {
            sc = float((S[s + 4] & 0x0F) | ((S[s - 4] >> 2) & 0x30));
            mn = float((S[s + 4] >> 4) | ((S[s] >> 2) & 0x30));
        }
        float dsc = d * sc;
        float dmn = dm * mn;
        device const uchar* q = qs + (s >> 1) * 32;
        uint sh = (s & 1) * 4;
        for (uint j = 0; j < 32; ++j) {
            o[s * 32 + j] = bfloat(dsc * float((q[j] >> sh) & 0xF) - dmn);
        }
    }
}

// Q5_K (176 B): d, dmin, 12 scale bytes (as Q4_K), then 32 qh bytes and 128
// qs bytes. The 5th bit of element j of sub-block s is bit s of qh[j].
// Value = (d * sc) * (q | bit << 4) - (dmin * mn). Same scale unpack as Q4_K.
kernel void q5_k_dequant(device const uchar* raw, device bfloat* out,
                         constant int& nblocks,
                         uint idx [[thread_position_in_grid]]) {
    if (idx >= uint(nblocks)) { return; }
    device const uchar* b = raw + idx * 176;
    float d = h16(b, 0);
    float dm = h16(b, 2);
    device const uchar* S = b + 4;
    device const uchar* qh = b + 16;
    device const uchar* qs = b + 48;
    device bfloat* o = out + idx * 256;
    for (uint s = 0; s < 8; ++s) {
        float sc, mn;
        if (s < 4) {
            sc = float(S[s] & 0x3F);
            mn = float(S[s + 4] & 0x3F);
        } else {
            sc = float((S[s + 4] & 0x0F) | ((S[s - 4] >> 2) & 0x30));
            mn = float((S[s + 4] >> 4) | ((S[s] >> 2) & 0x30));
        }
        float dsc = d * sc;
        float dmn = dm * mn;
        device const uchar* q = qs + (s >> 1) * 32;
        uint sh = (s & 1) * 4;
        for (uint j = 0; j < 32; ++j) {
            float lo = float((q[j] >> sh) & 0xF);
            float hi = float((qh[j] >> s) & 1);
            o[s * 32 + j] = bfloat(dsc * (lo + hi * 16.0) - dmn);
        }
    }
}

// Q6_K (210 B): 128 ql bytes, 64 qh bytes, 16 int8 sub-scales, d fp16.
// Element e: half = e >> 7 (which 128-element half), n3 = (e >> 5) & 3 (the
// 32-element group inside the half), j = e & 31; ql byte at half * 64 +
// (n3 & 1) * 32 + j (low nibble for n3 < 2, high for n3 >= 2), qh byte at
// 128 + half * 32 + j (2 bits at 2 * n3). Value = (d * sc) * (q - 32).
kernel void q6_k_dequant(device const uchar* raw, device bfloat* out,
                         constant int& nblocks,
                         uint idx [[thread_position_in_grid]]) {
    if (idx >= uint(nblocks)) { return; }
    device const uchar* b = raw + idx * 210;
    float d = h16(b, 208);
    device const uchar* ql = b;
    device const uchar* qh = b + 128;
    device const char* S = (device const char*)(b + 192);
    device bfloat* o = out + idx * 256;
    for (uint e = 0; e < 256; ++e) {
        uint hh = e >> 7;
        uint n3 = (e >> 5) & 3;
        uint j = e & 31;
        uchar lo_b = ql[hh * 64 + (n3 & 1) * 32 + j];
        uchar hi_b = qh[hh * 32 + j];
        float lo = float((lo_b >> ((n3 >> 1) * 4)) & 0xF);
        float hi = float((hi_b >> (n3 * 2)) & 3);
        float q = lo + hi * 16.0 - 32.0;
        float sc = float(S[e >> 4]);
        o[e] = bfloat(d * sc * q);
    }
}

// ---------------------------------------------------------------------------
// GEMV M = 1: y[row] = sum_k W[row, k] * x[k], W the raw GGUF bytes, fp32
// accumulation (3.4). One threadgroup of GROUP threads per output row; each
// thread walks the row's GGUF blocks with stride GROUP, dequantizes on the
// fly and accumulates in fp32; reduction with simd_sum (S40: no atomics on
// this Mac, simd_sum works). The macro below expects the kernel parameters
// named `lane`, `row` and `y`, and the accumulator `acc`.
// GROUP must match `_GROUP` in pynference/mps/quant.py.
#define GROUP 256

#define GEMV_REDUCE(acc) \
    threadgroup float _part[GROUP / 32]; \
    acc = simd_sum(acc); \
    if ((lane & 31) == 0) { _part[lane >> 5] = acc; } \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    float _v = 0.0f; \
    for (uint _i = 0; _i < GROUP / 32; ++_i) { _v += _part[_i]; } \
    if (lane == 0) { y[row] = _v; }

kernel void q4_0_gemv(device const uchar* raw, device const float* x,
                      device float* y, constant int& nblocks,
                      constant int& row_bytes, constant int& nrows,
                      uint lane [[thread_index_in_threadgroup]],
                      uint row [[threadgroup_position_in_grid]]) {
    if (int(row) >= nrows) { return; }
    device const uchar* w = raw + uint(row) * uint(row_bytes);
    float acc = 0.0f;
    for (uint b = uint(lane); int(b) < nblocks; b += GROUP) {
        device const uchar* blk = w + b * 18;
        float d = h16(blk, 0);
        for (uint j = 0; j < 32; ++j) {
            uint q = blk[2 + (j & 15)];
            acc += d * float(int((q >> ((j >> 4) * 4)) & 0xF) - 8) * x[b * 32 + j];
        }
    }
    GEMV_REDUCE(acc)
}

kernel void q4_1_gemv(device const uchar* raw, device const float* x,
                      device float* y, constant int& nblocks,
                      constant int& row_bytes, constant int& nrows,
                      uint lane [[thread_index_in_threadgroup]],
                      uint row [[threadgroup_position_in_grid]]) {
    if (int(row) >= nrows) { return; }
    device const uchar* w = raw + uint(row) * uint(row_bytes);
    float acc = 0.0f;
    for (uint b = uint(lane); int(b) < nblocks; b += GROUP) {
        device const uchar* blk = w + b * 20;
        float d = h16(blk, 0);
        float m = h16(blk, 2);
        for (uint j = 0; j < 32; ++j) {
            uint q = blk[4 + (j & 15)];
            acc += (d * float((q >> ((j >> 4) * 4)) & 0xF) + m) * x[b * 32 + j];
        }
    }
    GEMV_REDUCE(acc)
}

kernel void q8_0_gemv(device const uchar* raw, device const float* x,
                      device float* y, constant int& nblocks,
                      constant int& row_bytes, constant int& nrows,
                      uint lane [[thread_index_in_threadgroup]],
                      uint row [[threadgroup_position_in_grid]]) {
    if (int(row) >= nrows) { return; }
    device const uchar* w = raw + uint(row) * uint(row_bytes);
    float acc = 0.0f;
    for (uint b = uint(lane); int(b) < nblocks; b += GROUP) {
        device const uchar* blk = w + b * 34;
        float d = h16(blk, 0);
        for (uint j = 0; j < 32; ++j) {
            char q = *(device const char*)(blk + 2 + j);
            acc += d * float(q) * x[b * 32 + j];
        }
    }
    GEMV_REDUCE(acc)
}

// K types: same scale unpack as the dequant kernels above (see the comments
// there); the element value is accumulated in fp32, not rounded to bf16.
kernel void q4_k_gemv(device const uchar* raw, device const float* x,
                      device float* y, constant int& nblocks,
                      constant int& row_bytes, constant int& nrows,
                      uint lane [[thread_index_in_threadgroup]],
                      uint row [[threadgroup_position_in_grid]]) {
    if (int(row) >= nrows) { return; }
    device const uchar* w = raw + uint(row) * uint(row_bytes);
    float acc = 0.0f;
    for (uint b = uint(lane); int(b) < nblocks; b += GROUP) {
        device const uchar* blk = w + b * 144;
        float d = h16(blk, 0);
        float dm = h16(blk, 2);
        device const uchar* S = blk + 4;
        device const uchar* qs = blk + 16;
        for (uint s = 0; s < 8; ++s) {
            float sc, mn;
            if (s < 4) {
                sc = float(S[s] & 0x3F);
                mn = float(S[s + 4] & 0x3F);
            } else {
                sc = float((S[s + 4] & 0x0F) | ((S[s - 4] >> 2) & 0x30));
                mn = float((S[s + 4] >> 4) | ((S[s] >> 2) & 0x30));
            }
            float dsc = d * sc;
            float dmn = dm * mn;
            device const uchar* q = qs + (s >> 1) * 32;
            uint sh = (s & 1) * 4;
            for (uint j = 0; j < 32; ++j) {
                acc += (dsc * float((q[j] >> sh) & 0xF) - dmn) * x[b * 256 + s * 32 + j];
            }
        }
    }
    GEMV_REDUCE(acc)
}

kernel void q5_k_gemv(device const uchar* raw, device const float* x,
                      device float* y, constant int& nblocks,
                      constant int& row_bytes, constant int& nrows,
                      uint lane [[thread_index_in_threadgroup]],
                      uint row [[threadgroup_position_in_grid]]) {
    if (int(row) >= nrows) { return; }
    device const uchar* w = raw + uint(row) * uint(row_bytes);
    float acc = 0.0f;
    for (uint b = uint(lane); int(b) < nblocks; b += GROUP) {
        device const uchar* blk = w + b * 176;
        float d = h16(blk, 0);
        float dm = h16(blk, 2);
        device const uchar* S = blk + 4;
        device const uchar* qh = blk + 16;
        device const uchar* qs = blk + 48;
        for (uint s = 0; s < 8; ++s) {
            float sc, mn;
            if (s < 4) {
                sc = float(S[s] & 0x3F);
                mn = float(S[s + 4] & 0x3F);
            } else {
                sc = float((S[s + 4] & 0x0F) | ((S[s - 4] >> 2) & 0x30));
                mn = float((S[s + 4] >> 4) | ((S[s] >> 2) & 0x30));
            }
            float dsc = d * sc;
            float dmn = dm * mn;
            device const uchar* q = qs + (s >> 1) * 32;
            uint sh = (s & 1) * 4;
            for (uint j = 0; j < 32; ++j) {
                float lo = float((q[j] >> sh) & 0xF);
                float hi = float((qh[j] >> s) & 1);
                acc += (dsc * (lo + hi * 16.0) - dmn) * x[b * 256 + s * 32 + j];
            }
        }
    }
    GEMV_REDUCE(acc)
}

kernel void q6_k_gemv(device const uchar* raw, device const float* x,
                      device float* y, constant int& nblocks,
                      constant int& row_bytes, constant int& nrows,
                      uint lane [[thread_index_in_threadgroup]],
                      uint row [[threadgroup_position_in_grid]]) {
    if (int(row) >= nrows) { return; }
    device const uchar* w = raw + uint(row) * uint(row_bytes);
    float acc = 0.0f;
    for (uint b = uint(lane); int(b) < nblocks; b += GROUP) {
        device const uchar* blk = w + b * 210;
        float d = h16(blk, 208);
        device const uchar* ql = blk;
        device const uchar* qh = blk + 128;
        device const char* S = (device const char*)(blk + 192);
        for (uint e = 0; e < 256; ++e) {
            uint hh = e >> 7;
            uint n3 = (e >> 5) & 3;
            uint j = e & 31;
            uchar lo_b = ql[hh * 64 + (n3 & 1) * 32 + j];
            uchar hi_b = qh[hh * 32 + j];
            float lo = float((lo_b >> ((n3 >> 1) * 4)) & 0xF);
            float hi = float((hi_b >> (n3 * 2)) & 3);
            float q = lo + hi * 16.0 - 32.0;
            float sc = float(S[e >> 4]);
            acc += d * sc * q * x[b * 256 + e];
        }
    }
    GEMV_REDUCE(acc)
}