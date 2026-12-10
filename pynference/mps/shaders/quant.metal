// S42 (C17): dequantization and GEMV (M = 1) of the six dense GGUF types;
// S47: the M-row GEMV (2 <= M <= 8, `*_gemv_m`) for the speculative verify.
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
// accumulation (3.4). S46: one threadgroup of GROUP threads per output row;
// each thread walks the row's 32-element *chunks* with stride GROUP -- a
// GGUF block for Q4_0/Q4_1/Q8_0, a sub-block for Q4_K/Q5_K, a 32-element
// segment for Q6_K -- so a K = 3840 Q4_K row keeps 120 threads busy instead
// of 15. The quantized bytes load as words where the alignment allows (the
// block layouts are not word-aligned for Q4_0/Q8_0/Q6_K: ushort there, uint
// for Q4_1/Q4_K/Q5_K whose nibble arrays sit at 4-aligned offsets; raw and x
// are 16-byte aligned, `gemv_native` enforces it, so x loads as float4 or
// float2). The scales fold the dot product into one pass over x: e.g. a Q4_K
// chunk contributes dsc * sum(q * x) - dmn * sum(x) instead of one fma per
// element. Reduction with simd_sum (S40: no atomics on this Mac, simd_sum
// works). The macro below expects the kernel parameters named `lane`, `row`
// and `y`, and the accumulator `acc`.
// GROUP must match `_GROUP` in pynference/mps/quant.py.
#define GROUP 256

// Signed byte i (little-endian) of the word u, as float (Q8_0).
static inline float sbyte(uint u, uint i) {
    int b = int((u >> (8 * i)) & 0xFF);
    return float((b ^ 0x80) - 0x80);
}

#define GEMV_REDUCE(acc) \
    threadgroup float _part[GROUP / 32]; \
    acc = simd_sum(acc); \
    if ((lane & 31) == 0) { _part[lane >> 5] = acc; } \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    float _v = 0.0f; \
    for (uint _i = 0; _i < GROUP / 32; ++_i) { _v += _part[_i]; } \
    if (lane == 0) { y[row] = _v; }

// Q4_0 (block = chunk): byte k (k < 16) at offset 2 + k holds element k (low
// nibble) and element k + 16 (high nibble); value = d * (q - 8), so the
// chunk contributes d * (sum(q * x) - 8 * sum(x)). The 16 quantized bytes sit
// at a 2-aligned offset: ushort loads, x as float2 pairs (2v, 2v+1) and
// (2v+16, 2v+17).
kernel void q4_0_gemv(device const uchar* raw, device const float* x,
                      device float* y, constant int& nblocks,
                      constant int& row_bytes, constant int& nrows,
                      uint lane [[thread_index_in_threadgroup]],
                      uint row [[threadgroup_position_in_grid]]) {
    if (int(row) >= nrows) { return; }
    device const uchar* w = raw + uint(row) * uint(row_bytes);
    float acc = 0.0f;
    for (int b = int(lane); b < nblocks; b += GROUP) {
        device const uchar* blk = w + uint(b) * 18;
        float d = h16(blk, 0);
        device const ushort* qs = (device const ushort*)(blk + 2);
        device const float2* xf = (device const float2*)(x + uint(b) * 32);
        float p = 0.0f, sx = 0.0f;
        for (uint v = 0; v < 8; ++v) {
            uint u = qs[v];                    // bytes 2v (low), 2v+1 (high)
            float2 xlo = xf[v];                // elements 2v, 2v+1
            float2 xhi = xf[v + 8];            // elements 2v+16, 2v+17
            p += float(u & 0xF) * xlo.x
               + float((u >> 4) & 0xF) * xhi.x
               + float((u >> 8) & 0xF) * xlo.y
               + float((u >> 12) & 0xF) * xhi.y;
            sx += xlo.x + xlo.y + xhi.x + xhi.y;
        }
        acc += d * (p - 8.0f * sx);
    }
    GEMV_REDUCE(acc)
}

// Q4_1 (block = chunk): byte k at offset 4 + k (4-aligned: uint loads),
// elements k and k + 16; value = d * q + m -> d * sum(q * x) + m * sum(x).
kernel void q4_1_gemv(device const uchar* raw, device const float* x,
                      device float* y, constant int& nblocks,
                      constant int& row_bytes, constant int& nrows,
                      uint lane [[thread_index_in_threadgroup]],
                      uint row [[threadgroup_position_in_grid]]) {
    if (int(row) >= nrows) { return; }
    device const uchar* w = raw + uint(row) * uint(row_bytes);
    float acc = 0.0f;
    for (int b = int(lane); b < nblocks; b += GROUP) {
        device const uchar* blk = w + uint(b) * 20;
        float d = h16(blk, 0);
        float m = h16(blk, 2);
        device const uint* qs = (device const uint*)(blk + 4);
        device const float4* xv = (device const float4*)(x + uint(b) * 32);
        float p = 0.0f, sx = 0.0f;
        for (uint t = 0; t < 4; ++t) {
            uint u = qs[t];                    // bytes 4t..4t+3
            float4 xa = xv[t];                 // elements 4t..4t+3
            float4 xb = xv[t + 4];             // elements 4t+16..4t+19
            p += float(u & 0xF) * xa.x + float((u >> 8) & 0xF) * xa.y
               + float((u >> 16) & 0xF) * xa.z + float((u >> 24) & 0xF) * xa.w
               + float((u >> 4) & 0xF) * xb.x + float((u >> 12) & 0xF) * xb.y
               + float((u >> 20) & 0xF) * xb.z + float((u >> 28) & 0xF) * xb.w;
            sx += xa.x + xa.y + xa.z + xa.w + xb.x + xb.y + xb.z + xb.w;
        }
        acc += d * p + m * sx;
    }
    GEMV_REDUCE(acc)
}

// Q8_0 (block = chunk): 32 int8 at offset 2 (2-aligned: ushort loads rebuilt
// into words); value = d * q -> d * sum(q * x).
kernel void q8_0_gemv(device const uchar* raw, device const float* x,
                      device float* y, constant int& nblocks,
                      constant int& row_bytes, constant int& nrows,
                      uint lane [[thread_index_in_threadgroup]],
                      uint row [[threadgroup_position_in_grid]]) {
    if (int(row) >= nrows) { return; }
    device const uchar* w = raw + uint(row) * uint(row_bytes);
    float acc = 0.0f;
    for (int b = int(lane); b < nblocks; b += GROUP) {
        device const uchar* blk = w + uint(b) * 34;
        float d = h16(blk, 0);
        device const ushort* qs = (device const ushort*)(blk + 2);
        device const float4* xv = (device const float4*)(x + uint(b) * 32);
        float p = 0.0f;
        for (uint t = 0; t < 4; ++t) {
            uint u0 = uint(qs[2 * t]) | (uint(qs[2 * t + 1]) << 16);     // qbytes 4t..4t+3
            uint u1 = uint(qs[2 * t + 8]) | (uint(qs[2 * t + 9]) << 16); // qbytes 16+4t..19
            float4 xa = xv[t];                    // elements 4t..4t+3
            float4 xb = xv[t + 4];                // elements 16+4t..19
            p += sbyte(u0, 0) * xa.x + sbyte(u0, 1) * xa.y
               + sbyte(u0, 2) * xa.z + sbyte(u0, 3) * xa.w
               + sbyte(u1, 0) * xb.x + sbyte(u1, 1) * xb.y
               + sbyte(u1, 2) * xb.z + sbyte(u1, 3) * xb.w;
        }
        acc += d * p;
    }
    GEMV_REDUCE(acc)
}

// K types: same scale unpack as the dequant kernels above (see the comments
// there); the element value is accumulated in fp32, not rounded to bf16.
// Chunk = sub-block s of block b (chunk c = b * 8 + s), 32 elements at
// c * 32; the nibble bytes of the sub-block are 32 contiguous bytes at a
// 16-aligned offset (uint loads), x as float4.
kernel void q4_k_gemv(device const uchar* raw, device const float* x,
                      device float* y, constant int& nblocks,
                      constant int& row_bytes, constant int& nrows,
                      uint lane [[thread_index_in_threadgroup]],
                      uint row [[threadgroup_position_in_grid]]) {
    if (int(row) >= nrows) { return; }
    device const uchar* w = raw + uint(row) * uint(row_bytes);
    int nchunks = nblocks * 8;
    float acc = 0.0f;
    for (int c = int(lane); c < nchunks; c += GROUP) {
        device const uchar* blk = w + uint(c >> 3) * 144;
        uint s = uint(c) & 7;
        float d = h16(blk, 0);
        float dm = h16(blk, 2);
        device const uchar* S = blk + 4;
        float sc, mn;
        if (s < 4) {
            sc = float(S[s] & 0x3F);
            mn = float(S[s + 4] & 0x3F);
        } else {
            sc = float((S[s + 4] & 0x0F) | ((S[s - 4] >> 2) & 0x30));
            mn = float((S[s + 4] >> 4) | ((S[s] >> 2) & 0x30));
        }
        device const uint* qs = (device const uint*)(blk + 16 + (s >> 1) * 32);
        device const float4* xv = (device const float4*)(x + uint(c) * 32);
        uint sh = (s & 1) * 4;
        float dsc = d * sc, dmn = dm * mn;
        float p = 0.0f, sx = 0.0f;
        for (uint t = 0; t < 8; ++t) {
            uint u = qs[t];
            float4 x4 = xv[t];
            p += float((u >> sh) & 0xF) * x4.x
               + float((u >> (sh + 8)) & 0xF) * x4.y
               + float((u >> (sh + 16)) & 0xF) * x4.z
               + float((u >> (sh + 24)) & 0xF) * x4.w;
            sx += x4.x + x4.y + x4.z + x4.w;
        }
        acc += dsc * p - dmn * sx;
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
    int nchunks = nblocks * 8;
    float acc = 0.0f;
    for (int c = int(lane); c < nchunks; c += GROUP) {
        device const uchar* blk = w + uint(c >> 3) * 176;
        uint s = uint(c) & 7;
        float d = h16(blk, 0);
        float dm = h16(blk, 2);
        device const uchar* S = blk + 4;
        float sc, mn;
        if (s < 4) {
            sc = float(S[s] & 0x3F);
            mn = float(S[s + 4] & 0x3F);
        } else {
            sc = float((S[s + 4] & 0x0F) | ((S[s - 4] >> 2) & 0x30));
            mn = float((S[s + 4] >> 4) | ((S[s] >> 2) & 0x30));
        }
        device const uint* qh = (device const uint*)(blk + 16);   // 5th bit: bit s of byte j
        device const uint* qs = (device const uint*)(blk + 48 + (s >> 1) * 32);
        device const float4* xv = (device const float4*)(x + uint(c) * 32);
        uint sh = (s & 1) * 4;
        float dsc = d * sc, dmn = dm * mn;
        float p = 0.0f, sx = 0.0f;
        for (uint t = 0; t < 8; ++t) {
            uint u = qs[t], uh = qh[t];
            float4 x4 = xv[t];
            p += float((u >> sh) & 0xF) * x4.x
               + float((u >> (sh + 8)) & 0xF) * x4.y
               + float((u >> (sh + 16)) & 0xF) * x4.z
               + float((u >> (sh + 24)) & 0xF) * x4.w;
            p += 16.0f * (float((uh >> s) & 1) * x4.x
                        + float((uh >> (s + 8)) & 1) * x4.y
                        + float((uh >> (s + 16)) & 1) * x4.z
                        + float((uh >> (s + 24)) & 1) * x4.w);
            sx += x4.x + x4.y + x4.z + x4.w;
        }
        acc += dsc * p - dmn * sx;
    }
    GEMV_REDUCE(acc)
}

// Q6_K (210-byte blocks are not word-aligned: ushort loads for the quantized
// bytes): chunk = 32-element segment (hh, n3) of the block, chunk c = b * 8
// + hh * 4 + n3; the segment's 32 ql bytes sit at hh * 64 + (n3 & 1) * 32 and
// its 32 qh bytes at 128 + hh * 32, contiguous. Element j of the segment:
// q = ((ql >> sh) & 0xF) + ((qh >> (2 * n3)) & 3) * 16 - 32; the first 16
// elements use scale S[hh * 8 + n3 * 2], the last 16 the next one.
kernel void q6_k_gemv(device const uchar* raw, device const float* x,
                      device float* y, constant int& nblocks,
                      constant int& row_bytes, constant int& nrows,
                      uint lane [[thread_index_in_threadgroup]],
                      uint row [[threadgroup_position_in_grid]]) {
    if (int(row) >= nrows) { return; }
    device const uchar* w = raw + uint(row) * uint(row_bytes);
    int nchunks = nblocks * 8;
    float acc = 0.0f;
    for (int c = int(lane); c < nchunks; c += GROUP) {
        device const uchar* blk = w + uint(c >> 3) * 210;
        uint hh = (uint(c) & 7) >> 2;
        uint n3 = uint(c) & 3;
        float d = h16(blk, 208);
        device const char* S = (device const char*)(blk + 192);
        float sc0 = float(S[hh * 8 + n3 * 2]);
        float sc1 = float(S[hh * 8 + n3 * 2 + 1]);
        device const ushort* ql = (device const ushort*)(blk + hh * 64 + (n3 & 1) * 32);
        device const ushort* qh = (device const ushort*)(blk + 128 + hh * 32);
        device const float2* xf = (device const float2*)(x + uint(c) * 32);
        uint sh = (n3 >> 1) * 4;
        uint shh = n3 * 2;
        float p0 = 0.0f, p1 = 0.0f;
        for (uint t = 0; t < 8; ++t) {         // elements 2t, 2t+1 (scale sc0)
            uint ul = ql[t], uh = qh[t];
            float2 x2 = xf[t];
            float q0 = float((ul & 0xFF) >> sh & 0xF) + float((uh & 0xFF) >> shh & 3) * 16.0 - 32.0;
            float q1 = float((ul >> 8 & 0xFF) >> sh & 0xF) + float((uh >> 8 & 0xFF) >> shh & 3) * 16.0 - 32.0;
            p0 += q0 * x2.x + q1 * x2.y;
        }
        for (uint t = 8; t < 16; ++t) {        // elements 2t, 2t+1 (scale sc1)
            uint ul = ql[t], uh = qh[t];
            float2 x2 = xf[t];
            float q0 = float((ul & 0xFF) >> sh & 0xF) + float((uh & 0xFF) >> shh & 3) * 16.0 - 32.0;
            float q1 = float((ul >> 8 & 0xFF) >> sh & 0xF) + float((uh >> 8 & 0xFF) >> shh & 3) * 16.0 - 32.0;
            p1 += q0 * x2.x + q1 * x2.y;
        }
        acc += d * (sc0 * p0 + sc1 * p1);
    }
    GEMV_REDUCE(acc)
}

// ---------------------------------------------------------------------------
// GEMV with M rows (2 <= M <= 8, contract C18; the speculative verify of
// C11): the same chunk decomposition as the M = 1 kernels above, but each
// thread keeps M fp32 accumulators and reads the quantized bytes and the
// scales ONCE per chunk for all M rows -- the weights are read one time
// instead of M (x is read M times: small and cache-resident). y is [M,
// nrows] row-major. `M` is a runtime parameter (the accumulators live in a
// fixed-size local array); GROUP must match `_GROUP` in pynference/mps/quant.py.
#define GEMM_REDUCE(acc, M) \
    threadgroup float _part[8][GROUP / 32]; \
    for (uint _m = 0; _m < uint(M); ++_m) { acc[_m] = simd_sum(acc[_m]); } \
    if ((lane & 31) == 0) { \
        for (uint _m = 0; _m < uint(M); ++_m) { _part[_m][lane >> 5] = acc[_m]; } \
    } \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    if (lane < uint(M)) { \
        float _v = 0.0f; \
        for (uint _i = 0; _i < GROUP / 32; ++_i) { _v += _part[lane][_i]; } \
        y[lane * uint(nrows) + row] = _v; \
    }

kernel void q4_0_gemv_m(device const uchar* raw, device const float* x,
                        device float* y, constant int& nblocks,
                        constant int& row_bytes, constant int& nrows,
                        constant int& M,
                        uint lane [[thread_index_in_threadgroup]],
                        uint row [[threadgroup_position_in_grid]]) {
    if (int(row) >= nrows) { return; }
    device const uchar* w = raw + uint(row) * uint(row_bytes);
    int K = nblocks * 32;
    float acc[8];
    for (uint m = 0; m < 8; ++m) { acc[m] = 0.0f; }
    for (int b = int(lane); b < nblocks; b += GROUP) {
        device const uchar* blk = w + uint(b) * 18;
        float d = h16(blk, 0);
        device const ushort* qs = (device const ushort*)(blk + 2);
        for (uint m = 0; m < uint(M); ++m) {
            device const float2* xf = (device const float2*)(x + uint(m) * uint(K) + uint(b) * 32);
            float p = 0.0f, sx = 0.0f;
            for (uint v = 0; v < 8; ++v) {
                uint u = qs[v];
                float2 xlo = xf[v];
                float2 xhi = xf[v + 8];
                p += float(u & 0xF) * xlo.x
                   + float((u >> 4) & 0xF) * xhi.x
                   + float((u >> 8) & 0xF) * xlo.y
                   + float((u >> 12) & 0xF) * xhi.y;
                sx += xlo.x + xlo.y + xhi.x + xhi.y;
            }
            acc[m] += d * (p - 8.0f * sx);
        }
    }
    GEMM_REDUCE(acc, M)
}

kernel void q4_1_gemv_m(device const uchar* raw, device const float* x,
                        device float* y, constant int& nblocks,
                        constant int& row_bytes, constant int& nrows,
                        constant int& M,
                        uint lane [[thread_index_in_threadgroup]],
                        uint row [[threadgroup_position_in_grid]]) {
    if (int(row) >= nrows) { return; }
    device const uchar* w = raw + uint(row) * uint(row_bytes);
    int K = nblocks * 32;
    float acc[8];
    for (uint m = 0; m < 8; ++m) { acc[m] = 0.0f; }
    for (int b = int(lane); b < nblocks; b += GROUP) {
        device const uchar* blk = w + uint(b) * 20;
        float d = h16(blk, 0);
        float dm = h16(blk, 2);
        device const uint* qs = (device const uint*)(blk + 4);
        for (uint m = 0; m < uint(M); ++m) {
            device const float4* xv = (device const float4*)(x + uint(m) * uint(K) + uint(b) * 32);
            float p = 0.0f, sx = 0.0f;
            for (uint t = 0; t < 4; ++t) {
                uint u = qs[t];
                float4 xa = xv[t];
                float4 xb = xv[t + 4];
                p += float(u & 0xF) * xa.x + float((u >> 8) & 0xF) * xa.y
                   + float((u >> 16) & 0xF) * xa.z + float((u >> 24) & 0xF) * xa.w
                   + float((u >> 4) & 0xF) * xb.x + float((u >> 12) & 0xF) * xb.y
                   + float((u >> 20) & 0xF) * xb.z + float((u >> 28) & 0xF) * xb.w;
                sx += xa.x + xa.y + xa.z + xa.w + xb.x + xb.y + xb.z + xb.w;
            }
            acc[m] += d * p + dm * sx;
        }
    }
    GEMM_REDUCE(acc, M)
}

kernel void q8_0_gemv_m(device const uchar* raw, device const float* x,
                        device float* y, constant int& nblocks,
                        constant int& row_bytes, constant int& nrows,
                        constant int& M,
                        uint lane [[thread_index_in_threadgroup]],
                        uint row [[threadgroup_position_in_grid]]) {
    if (int(row) >= nrows) { return; }
    device const uchar* w = raw + uint(row) * uint(row_bytes);
    int K = nblocks * 32;
    float acc[8];
    for (uint m = 0; m < 8; ++m) { acc[m] = 0.0f; }
    for (int b = int(lane); b < nblocks; b += GROUP) {
        device const uchar* blk = w + uint(b) * 34;
        float d = h16(blk, 0);
        device const ushort* qs = (device const ushort*)(blk + 2);
        for (uint m = 0; m < uint(M); ++m) {
            device const float4* xv = (device const float4*)(x + uint(m) * uint(K) + uint(b) * 32);
            float p = 0.0f;
            for (uint t = 0; t < 4; ++t) {
                uint u0 = uint(qs[2 * t]) | (uint(qs[2 * t + 1]) << 16);
                uint u1 = uint(qs[2 * t + 8]) | (uint(qs[2 * t + 9]) << 16);
                float4 xa = xv[t];
                float4 xb = xv[t + 4];
                p += sbyte(u0, 0) * xa.x + sbyte(u0, 1) * xa.y
                   + sbyte(u0, 2) * xa.z + sbyte(u0, 3) * xa.w
                   + sbyte(u1, 0) * xb.x + sbyte(u1, 1) * xb.y
                   + sbyte(u1, 2) * xb.z + sbyte(u1, 3) * xb.w;
            }
            acc[m] += d * p;
        }
    }
    GEMM_REDUCE(acc, M)
}

// K types and Q6_K: chunk = sub-block / segment as in the M = 1 kernels; the
// scale factors are computed once per chunk and shared by the M rows.
kernel void q4_k_gemv_m(device const uchar* raw, device const float* x,
                        device float* y, constant int& nblocks,
                        constant int& row_bytes, constant int& nrows,
                        constant int& M,
                        uint lane [[thread_index_in_threadgroup]],
                        uint row [[threadgroup_position_in_grid]]) {
    if (int(row) >= nrows) { return; }
    device const uchar* w = raw + uint(row) * uint(row_bytes);
    int K = nblocks * 256;
    int nchunks = nblocks * 8;
    float acc[8];
    for (uint m = 0; m < 8; ++m) { acc[m] = 0.0f; }
    for (int c = int(lane); c < nchunks; c += GROUP) {
        device const uchar* blk = w + uint(c >> 3) * 144;
        uint s = uint(c) & 7;
        float d = h16(blk, 0);
        float dm = h16(blk, 2);
        device const uchar* S = blk + 4;
        float sc, mn;
        if (s < 4) {
            sc = float(S[s] & 0x3F);
            mn = float(S[s + 4] & 0x3F);
        } else {
            sc = float((S[s + 4] & 0x0F) | ((S[s - 4] >> 2) & 0x30));
            mn = float((S[s + 4] >> 4) | ((S[s] >> 2) & 0x30));
        }
        device const uint* qs = (device const uint*)(blk + 16 + (s >> 1) * 32);
        uint sh = (s & 1) * 4;
        float dsc = d * sc, dmn = dm * mn;
        for (uint m = 0; m < uint(M); ++m) {
            device const float4* xv = (device const float4*)(x + uint(m) * uint(K) + uint(c) * 32);
            float p = 0.0f, sx = 0.0f;
            for (uint t = 0; t < 8; ++t) {
                uint u = qs[t];
                float4 x4 = xv[t];
                p += float((u >> sh) & 0xF) * x4.x
                   + float((u >> (sh + 8)) & 0xF) * x4.y
                   + float((u >> (sh + 16)) & 0xF) * x4.z
                   + float((u >> (sh + 24)) & 0xF) * x4.w;
                sx += x4.x + x4.y + x4.z + x4.w;
            }
            acc[m] += dsc * p - dmn * sx;
        }
    }
    GEMM_REDUCE(acc, M)
}

kernel void q5_k_gemv_m(device const uchar* raw, device const float* x,
                        device float* y, constant int& nblocks,
                        constant int& row_bytes, constant int& nrows,
                        constant int& M,
                        uint lane [[thread_index_in_threadgroup]],
                        uint row [[threadgroup_position_in_grid]]) {
    if (int(row) >= nrows) { return; }
    device const uchar* w = raw + uint(row) * uint(row_bytes);
    int K = nblocks * 256;
    int nchunks = nblocks * 8;
    float acc[8];
    for (uint m = 0; m < 8; ++m) { acc[m] = 0.0f; }
    for (int c = int(lane); c < nchunks; c += GROUP) {
        device const uchar* blk = w + uint(c >> 3) * 176;
        uint s = uint(c) & 7;
        float d = h16(blk, 0);
        float dm = h16(blk, 2);
        device const uchar* S = blk + 4;
        float sc, mn;
        if (s < 4) {
            sc = float(S[s] & 0x3F);
            mn = float(S[s + 4] & 0x3F);
        } else {
            sc = float((S[s + 4] & 0x0F) | ((S[s - 4] >> 2) & 0x30));
            mn = float((S[s + 4] >> 4) | ((S[s] >> 2) & 0x30));
        }
        device const uint* qh = (device const uint*)(blk + 16);
        device const uint* qs = (device const uint*)(blk + 48 + (s >> 1) * 32);
        uint sh = (s & 1) * 4;
        float dsc = d * sc, dmn = dm * mn;
        for (uint m = 0; m < uint(M); ++m) {
            device const float4* xv = (device const float4*)(x + uint(m) * uint(K) + uint(c) * 32);
            float p = 0.0f, sx = 0.0f;
            for (uint t = 0; t < 8; ++t) {
                uint u = qs[t], uh = qh[t];
                float4 x4 = xv[t];
                p += float((u >> sh) & 0xF) * x4.x
                   + float((u >> (sh + 8)) & 0xF) * x4.y
                   + float((u >> (sh + 16)) & 0xF) * x4.z
                   + float((u >> (sh + 24)) & 0xF) * x4.w;
                p += 16.0f * (float((uh >> s) & 1) * x4.x
                            + float((uh >> (s + 8)) & 1) * x4.y
                            + float((uh >> (s + 16)) & 1) * x4.z
                            + float((uh >> (s + 24)) & 1) * x4.w);
                sx += x4.x + x4.y + x4.z + x4.w;
            }
            acc[m] += dsc * p - dmn * sx;
        }
    }
    GEMM_REDUCE(acc, M)
}

kernel void q6_k_gemv_m(device const uchar* raw, device const float* x,
                        device float* y, constant int& nblocks,
                        constant int& row_bytes, constant int& nrows,
                        constant int& M,
                        uint lane [[thread_index_in_threadgroup]],
                        uint row [[threadgroup_position_in_grid]]) {
    if (int(row) >= nrows) { return; }
    device const uchar* w = raw + uint(row) * uint(row_bytes);
    int K = nblocks * 256;
    int nchunks = nblocks * 8;
    float acc[8];
    for (uint m = 0; m < 8; ++m) { acc[m] = 0.0f; }
    for (int c = int(lane); c < nchunks; c += GROUP) {
        device const uchar* blk = w + uint(c >> 3) * 210;
        uint hh = (uint(c) & 7) >> 2;
        uint n3 = uint(c) & 3;
        float d = h16(blk, 208);
        device const char* S = (device const char*)(blk + 192);
        float sc0 = float(S[hh * 8 + n3 * 2]);
        float sc1 = float(S[hh * 8 + n3 * 2 + 1]);
        device const ushort* ql = (device const ushort*)(blk + hh * 64 + (n3 & 1) * 32);
        device const ushort* qh = (device const ushort*)(blk + 128 + hh * 32);
        uint sh = (n3 >> 1) * 4;
        uint shh = n3 * 2;
        for (uint m = 0; m < uint(M); ++m) {
            device const float2* xf = (device const float2*)(x + uint(m) * uint(K) + uint(c) * 32);
            float p0 = 0.0f, p1 = 0.0f;
            for (uint t = 0; t < 8; ++t) {         // elements 2t, 2t+1 (scale sc0)
                uint ul = ql[t], uh = qh[t];
                float2 x2 = xf[t];
                float q0 = float((ul & 0xFF) >> sh & 0xF) + float((uh & 0xFF) >> shh & 3) * 16.0 - 32.0;
                float q1 = float((ul >> 8 & 0xFF) >> sh & 0xF) + float((uh >> 8 & 0xFF) >> shh & 3) * 16.0 - 32.0;
                p0 += q0 * x2.x + q1 * x2.y;
            }
            for (uint t = 8; t < 16; ++t) {        // elements 2t, 2t+1 (scale sc1)
                uint ul = ql[t], uh = qh[t];
                float2 x2 = xf[t];
                float q0 = float((ul & 0xFF) >> sh & 0xF) + float((uh & 0xFF) >> shh & 3) * 16.0 - 32.0;
                float q1 = float((ul >> 8 & 0xFF) >> sh & 0xF) + float((uh >> 8 & 0xFF) >> shh & 3) * 16.0 - 32.0;
                p1 += q0 * x2.x + q1 * x2.y;
            }
            acc[m] += d * (sc0 * p0 + sc1 * p1);
        }
    }
    GEMM_REDUCE(acc, M)
}