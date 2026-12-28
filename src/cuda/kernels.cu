// CUDA kernels for ThetaSpool, compiled at start-up by NVRTC (see mod.rs).
// Same maths as the Metal kernels and the CPU path.
//
// Matrix kernels read GGML blocks as stored in the GGUF file (no repacking)
// and keep activations in f32. A row is cut into 32-value pieces ("subs"):
// a Q8_0 block, one eighth of a Q4_K super-block, or 32 floats.

typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;

#define NEG_INF __int_as_float(0xff800000)
#define PI_F 3.14159265f

// Type ids; keep in step with `TYPES` in mod.rs.
#define T_F32 0
#define T_F16 1
#define T_BF16 2
#define T_Q8_0 3
#define T_Q4_0 4
#define T_Q4_1 5
#define T_Q5_0 6
#define T_Q5_1 7
#define T_IQ4NL 8
#define T_MXFP4 9
#define T_IQ4XS 10
#define T_Q4K 11
#define T_Q5K 12
#define T_Q6K 13

__constant__ signed char KV_IQ4NL[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                         1,    13,   25,  38,  53,  69,  89,  113};
// FP4 (E2M1) values times 2; the E8M0 scale is halved to match (as ggml does).
__constant__ signed char KV_MXFP4[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

__device__ __forceinline__ float h2f(const u8 *p) {
    u32 h = p[0] | ((u32)p[1] << 8);
    u32 sign = (h >> 15) << 31, e = (h >> 10) & 0x1f, m = h & 0x3ff, bits;
    if (e == 0) {
        if (m == 0) {
            bits = sign;
        } else {
            u32 sh = __clz(m) - 21;
            bits = sign | ((113 - sh) << 23) | (((m << sh) & 0x3ff) << 13);
        }
    } else if (e == 0x1f) {
        bits = sign | 0x7f800000u | (m << 13);
    } else {
        bits = sign | ((e + 112) << 23) | (m << 13);
    }
    return __uint_as_float(bits);
}

// Attention keys and values are f16 (ADR 45), converted as `Half` in kv.rs
// does: nearest, ties to even, out of range stops at the largest value of its
// sign, and NaN stays NaN.
__device__ __forceinline__ u16 f32_half(float x) {
    if (x != x) return ((__float_as_uint(x) >> 16) & 0x8000) | 0x7e00;
    x = x > 65504.0f ? 65504.0f : x < -65504.0f ? -65504.0f : x;
    u32 u;
    asm("{ .reg .b16 h; cvt.rn.f16.f32 h, %1; cvt.u32.u16 %0, h; }" : "=r"(u) : "f"(x));
    return u;
}

__device__ __forceinline__ float half_f32(u32 h) {
    float x;
    asm("{ .reg .b16 h; cvt.u16.u32 h, %1; cvt.f32.f16 %0, h; }" : "=f"(x) : "r"(h));
    return x;
}

// Four of them, 8 bytes in one load.
__device__ __forceinline__ float4 half_f32x4(uint2 h) {
    return make_float4(half_f32(h.x & 0xffff), half_f32(h.x >> 16), half_f32(h.y & 0xffff),
                       half_f32(h.y >> 16));
}

// New keys and values into their caches: `n` values each. Grid (n / 256); 256
// threads.
extern "C" __global__ void kv_half(const float *k, u16 *kc, const float *v, u16 *vc, u32 n) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    kc[i] = f32_half(k[i]);
    vc[i] = f32_half(v[i]);
}

__device__ __forceinline__ float e8m0_half(u8 e) {
    return __uint_as_float(e < 2 ? (0x00200000u << e) : (((u32)e - 1) << 23));
}

__device__ __forceinline__ void scale_min_k4(u32 j, const u8 *q, float &s, float &m) {
    if (j < 4) {
        s = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        s = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

// The 32 weights of sub `s` of a row.
template <int TY> __device__ __forceinline__ void load32(const u8 *row, u32 s, float *w) {
    if (TY == T_F32) {
        // 16 bytes a load: one by one they do not coalesce across the lanes.
        const float4 *p = (const float4 *)row + 8 * s;
        for (int i = 0; i < 8; i++) {
            float4 v = p[i];
            w[4 * i] = v.x, w[4 * i + 1] = v.y, w[4 * i + 2] = v.z, w[4 * i + 3] = v.w;
        }
    } else if (TY == T_F16) {
        const u8 *p = row + 64 * s;
        for (int i = 0; i < 32; i++) w[i] = h2f(p + 2 * i);
    } else if (TY == T_BF16) {
        const uint4 *p = (const uint4 *)row + 4 * s;
        for (int i = 0; i < 4; i++) {
            uint4 v = p[i];
            u32 q[4] = {v.x, v.y, v.z, v.w};
            for (int j = 0; j < 4; j++) {
                w[8 * i + 2 * j] = __uint_as_float(q[j] << 16);
                w[8 * i + 2 * j + 1] = __uint_as_float(q[j] & 0xffff0000u);
            }
        }
    } else if (TY == T_Q8_0) {
        const u8 *b = row + 34 * s;
        float d = h2f(b);
        for (int i = 0; i < 32; i++) w[i] = d * (float)(signed char)b[2 + i];
    } else if (TY == T_Q4_0) {
        const u8 *b = row + 18 * s;
        float d = h2f(b);
        for (int j = 0; j < 16; j++) {
            u8 q = b[2 + j];
            w[j] = d * (float)((int)(q & 0xF) - 8);
            w[j + 16] = d * (float)((int)(q >> 4) - 8);
        }
    } else if (TY == T_Q4_1) {
        const u8 *b = row + 20 * s;
        float d = h2f(b), m = h2f(b + 2);
        for (int j = 0; j < 16; j++) {
            u8 q = b[4 + j];
            w[j] = d * (float)(q & 0xF) + m;
            w[j + 16] = d * (float)(q >> 4) + m;
        }
    } else if (TY == T_Q5_0 || TY == T_Q5_1) {
        const u8 *b = row + (TY == T_Q5_0 ? 22 : 24) * s;
        float d = h2f(b), m = TY == T_Q5_1 ? h2f(b + 2) : 0.0f;
        const u8 *qp = b + (TY == T_Q5_0 ? 2 : 4);
        u32 qh = qp[0] | ((u32)qp[1] << 8) | ((u32)qp[2] << 16) | ((u32)qp[3] << 24);
        for (int j = 0; j < 16; j++) {
            u8 q = qp[4 + j];
            u32 lo = (q & 0xF) | (((qh >> j) << 4) & 0x10);
            u32 hi = (q >> 4) | ((qh >> (j + 12)) & 0x10);
            if (TY == T_Q5_0) {
                w[j] = d * (float)((int)lo - 16);
                w[j + 16] = d * (float)((int)hi - 16);
            } else {
                w[j] = d * (float)lo + m;
                w[j + 16] = d * (float)hi + m;
            }
        }
    } else if (TY == T_IQ4NL || TY == T_MXFP4) {
        const u8 *b = row + (TY == T_IQ4NL ? 18 : 17) * s;
        float d = TY == T_IQ4NL ? h2f(b) : e8m0_half(b[0]);
        const u8 *qs = b + (TY == T_IQ4NL ? 2 : 1);
        for (int j = 0; j < 16; j++) {
            u8 q = qs[j];
            if (TY == T_IQ4NL) {
                w[j] = d * (float)KV_IQ4NL[q & 0xF];
                w[j + 16] = d * (float)KV_IQ4NL[q >> 4];
            } else {
                w[j] = d * (float)KV_MXFP4[q & 0xF];
                w[j + 16] = d * (float)KV_MXFP4[q >> 4];
            }
        }
    } else if (TY == T_IQ4XS) {
        const u8 *b = row + 136 * (s / 8);
        u32 ib = s % 8;
        float d = h2f(b);
        u32 sh = b[2] | ((u32)b[3] << 8);
        int ls = ((b[4 + ib / 2] >> (4 * (ib % 2))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
        float dl = d * (float)(ls - 32);
        const u8 *qs = b + 8 + 16 * ib;
        for (int j = 0; j < 16; j++) {
            w[j] = dl * (float)KV_IQ4NL[qs[j] & 0xF];
            w[j + 16] = dl * (float)KV_IQ4NL[qs[j] >> 4];
        }
    } else if (TY == T_Q4K || TY == T_Q5K) {
        const u8 *b = row + (TY == T_Q4K ? 144 : 176) * (s / 8);
        u32 i = s % 8;
        float d = h2f(b), dmin = h2f(b + 2), sc, m;
        scale_min_k4(i, b + 4, sc, m);
        const u8 *q = b + (TY == T_Q4K ? 16 : 48) + 32 * (i / 2);
        for (int l = 0; l < 32; l++) {
            u32 v = (i & 1) ? (q[l] >> 4) : (q[l] & 0xF);
            if (TY == T_Q5K && (b[16 + l] & (1u << i))) v += 16;
            w[l] = d * sc * (float)v - dmin * m;
        }
    } else if (TY == T_Q6K) {
        const u8 *b = row + 210 * (s / 8);
        u32 i = s % 8, n = i / 4, j = i % 4;
        float d = h2f(b + 208);
        const u8 *ql = b + 64 * n, *qh = b + 128 + 32 * n, *sc = b + 192 + 8 * n;
        for (int l = 0; l < 32; l++) {
            u8 qv = ql[l + 32 * (j & 1)];
            u32 nib = j >= 2 ? (qv >> 4) : (qv & 0xF);
            int q = (int)(nib | (((qh[l] >> (2 * j)) & 3) << 4)) - 32;
            w[l] = d * (float)(signed char)sc[l / 16 + 2 * j] * (float)q;
        }
    }
}

// Users (token rows) per thread block of the matrix kernel.
// Rows per warp for float weights (`FR` in mod.rs).
#define FR 2
#define NT 8

// y[u][r] = W[r] . x[idx[u] or u] + bias[bid or 0][r], one warp per row, at
// most NT users per block. With `wtab`, matrix z = blockIdx.z is at wtab[z]
// and serves users off[z] .. off[z+1]. Grid (rows / 8, users / NT, matrices);
// 256 threads.
template <int TY, int N>
__device__ __forceinline__ void mm_body(const u8 *W, const u64 *wtab, const u32 *off,
                                        const float *x, const u32 *idx, float *y,
                                        const float *bias, const u32 *bid, u32 rows, u32 cols,
                                        u32 row_bytes, u32 ntok) {
    // Float types share each load of x between FR rows.
    constexpr u32 R = TY == T_F32 || TY == T_F16 || TY == T_BF16 ? FR : 1;
    u32 z = blockIdx.z;
    if (wtab) W = (const u8 *)wtab[z];
    u32 u0 = off ? off[z] : 0, u1 = off ? off[z + 1] : ntok;
    u32 t0 = u0 + blockIdx.y * N;
    if (t0 >= u1) return;
    u32 nt = min((u32)N, u1 - t0);
    u32 lane = threadIdx.x & 31, r0 = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * R;
    if (r0 >= rows) return;
    const float *xr[N];
#pragma unroll
    for (u32 k = 0; k < N; k++) {
        u32 u = t0 + min(k, nt - 1);
        xr[k] = x + (u64)(idx ? idx[u] : u) * cols;
    }
    float acc[R][N] = {};
    float w[R][32];
    for (u32 s = lane; s < cols / 32; s += 32) {
#pragma unroll
        for (u32 r = 0; r < R; r++) load32<TY>(W + (u64)min(r0 + r, rows - 1) * row_bytes, s, w[r]);
#pragma unroll
        for (u32 k = 0; k < N; k++) {
            if (k < nt) {
                const float4 *xp = (const float4 *)(xr[k] + 32 * s);
                float a[R] = {};
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    float4 v = xp[i];
#pragma unroll
                    for (u32 r = 0; r < R; r++)
                        a[r] += w[r][4 * i] * v.x + w[r][4 * i + 1] * v.y +
                                w[r][4 * i + 2] * v.z + w[r][4 * i + 3] * v.w;
                }
#pragma unroll
                for (u32 r = 0; r < R; r++) acc[r][k] += a[r];
            }
        }
    }
#pragma unroll
    for (u32 r = 0; r < R; r++) {
#pragma unroll
        for (u32 k = 0; k < N; k++) {
            float v = acc[r][k];
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            acc[r][k] = v;
        }
    }
    if (lane != 0) return;
#pragma unroll
    for (u32 r = 0; r < R; r++) {
        if (r0 + r >= rows) break;
        float b = bias ? bias[(u64)(bid ? bid[z] : 0) * rows + r0 + r] : 0.0f;
        for (u32 k = 0; k < nt; k++) y[(u64)(t0 + k) * rows + r0 + r] = acc[r][k] + b;
    }
}

#define MM_N(name, TY, N)                                                                       \
    extern "C" __global__ void __launch_bounds__(256)                                           \
        name(const u8 *W, const u64 *wtab, const u32 *off, const float *x, const u32 *idx,      \
             float *y, const float *bias, const u32 *bid, u32 rows, u32 cols, u32 row_bytes,    \
             u32 ntok) {                                                                        \
        mm_body<TY, N>(W, wtab, off, x, idx, y, bias, bid, rows, cols, row_bytes, ntok);        \
    }
#define MM(name, TY) MM_N(name, TY, NT) MM_N(name##_4, TY, 4) MM_N(name##_1, TY, 1)

MM(mm_f32, T_F32)
MM(mm_f16, T_F16)
MM(mm_bf16, T_BF16)
MM(mm_q8_0, T_Q8_0)
MM(mm_q4_0, T_Q4_0)
MM(mm_q4_1, T_Q4_1)
MM(mm_q5_0, T_Q5_0)
MM(mm_q5_1, T_Q5_1)
MM(mm_iq4_nl, T_IQ4NL)
MM(mm_mxfp4, T_MXFP4)
MM(mm_iq4_xs, T_IQ4XS)
MM(mm_q4_k, T_Q4K)
MM(mm_q5_k, T_Q5K)
MM(mm_q6_k, T_Q6K)

// Float weights with many users (a prompt): a 64 x 64 tile per block, 16
// columns at a time through shared memory; a thread takes 4 rows x 4 users.
// Same arguments as mm_body. Grid (rows / 64, users / 64, matrices); 256
// threads.
template <int TY>
__device__ __forceinline__ void mm_tile(const u8 *W, const u64 *wtab, const u32 *off,
                                        const float *x, const u32 *idx, float *y,
                                        const float *bias, const u32 *bid, u32 rows, u32 cols,
                                        u32 row_bytes, u32 ntok) {
    __shared__ __align__(16) float ws[16][64], xs[16][64];
    u32 z = blockIdx.z;
    if (wtab) W = (const u8 *)wtab[z];
    u32 u0 = off ? off[z] : 0, u1 = off ? off[z + 1] : ntok;
    u32 t0 = u0 + blockIdx.y * 64, r0 = blockIdx.x * 64;
    if (t0 >= u1) return;
    u32 nt = min(64u, u1 - t0), nr = min(64u, rows - r0);
    u32 i = threadIdx.x >> 2, c = threadIdx.x & 3, ti = threadIdx.x >> 4, tj = threadIdx.x & 15;
    u32 u = t0 + min(i, nt - 1);
    const float *xr = x + (u64)(idx ? idx[u] : u) * cols;
    const u8 *wr = W + (u64)(r0 + min(i, nr - 1)) * row_bytes;
    float acc[4][4] = {};
    for (u32 k0 = 0; k0 < cols; k0 += 16) {
        __syncthreads();
        u32 k = k0 + 4 * c;
        float4 w, v = ((const float4 *)xr)[k >> 2];
        if (TY == T_F32) {
            w = ((const float4 *)wr)[k >> 2];
        } else if (TY == T_BF16) {
            uint2 q = ((const uint2 *)wr)[k >> 2];
            w = make_float4(__uint_as_float(q.x << 16), __uint_as_float(q.x & 0xffff0000u),
                            __uint_as_float(q.y << 16), __uint_as_float(q.y & 0xffff0000u));
        } else {
            const u8 *p = wr + 2 * k;
            w = make_float4(h2f(p), h2f(p + 2), h2f(p + 4), h2f(p + 6));
        }
        ws[4 * c][i] = w.x, ws[4 * c + 1][i] = w.y, ws[4 * c + 2][i] = w.z, ws[4 * c + 3][i] = w.w;
        xs[4 * c][i] = v.x, xs[4 * c + 1][i] = v.y, xs[4 * c + 2][i] = v.z, xs[4 * c + 3][i] = v.w;
        __syncthreads();
        // Each block of columns sums apart, then joins the total: one long
        // running sum rounds ten times worse.
        float part[4][4] = {};
#pragma unroll
        for (int n = 0; n < 16; n++) {
            float4 a = *(const float4 *)&ws[n][4 * ti], b = *(const float4 *)&xs[n][4 * tj];
            float wv[4] = {a.x, a.y, a.z, a.w}, xv[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
            for (int r = 0; r < 4; r++)
#pragma unroll
                for (int q = 0; q < 4; q++) part[r][q] += wv[r] * xv[q];
        }
#pragma unroll
        for (int r = 0; r < 4; r++)
#pragma unroll
            for (int q = 0; q < 4; q++) acc[r][q] += part[r][q];
    }
    const float *bi = bias ? bias + (u64)(bid ? bid[z] : 0) * rows : 0;
#pragma unroll
    for (u32 r = 0; r < 4; r++)
#pragma unroll
        for (u32 q = 0; q < 4; q++) {
            u32 row = 4 * ti + r, user = 4 * tj + q;
            if (row < nr && user < nt)
                y[(u64)(t0 + user) * rows + r0 + row] = acc[r][q] + (bi ? bi[r0 + row] : 0.0f);
        }
}

#define MM_T(name, TY)                                                                             \
    extern "C" __global__ void __launch_bounds__(256)                                              \
        name##_t(const u8 *W, const u64 *wtab, const u32 *off, const float *x, const u32 *idx,     \
                 float *y, const float *bias, const u32 *bid, u32 rows, u32 cols, u32 row_bytes,   \
                 u32 ntok) {                                                                       \
        mm_tile<TY>(W, wtab, off, x, idx, y, bias, bid, rows, cols, row_bytes, ntok);              \
    }
MM_T(mm_f32, T_F32)
MM_T(mm_f16, T_F16)
MM_T(mm_bf16, T_BF16)

// ---------- integer path: activations as int8 per 32 values ----------
// As the CPU path (quant.rs, `Q8`): d = max|x| / 127, q = round(x / d), and
// the block sum of q. Weights become int8 and meet x in __dp4a.

// One warp per 32-value block of x; n blocks in all. 256 threads. coarse: one
// scale per 256 values (8 blocks, as ggml's Q8_K; n then a multiple of 8).
extern "C" __global__ void quant_q8(const float *x, signed char *q, float *d, int *s, u32 n,
                                    u32 coarse) {
    __shared__ float mx[8];
    u32 b = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (b >= n) return;
    float v = x[(u64)b * 32 + lane], a = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    if (coarse) {
        if (lane == 0) mx[threadIdx.x / 32] = a;
        __syncthreads();
        for (int i = 0; i < 8; i++) a = fmaxf(a, mx[i]);
    }
    float sc = a / 127.0f;
    float inv = sc > 0.0f ? 1.0f / sc : 0.0f;
    int qv = (int)roundf(v * inv), sum = qv;
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    q[(u64)b * 32 + lane] = (signed char)qv;
    if (lane == 0) {
        d[b] = sc;
        s[b] = sum;
    }
}

__device__ __forceinline__ u32 ld1(const u8 *p) {
    return p[0] | ((u32)p[1] << 8) | ((u32)p[2] << 16) | ((u32)p[3] << 24);
}
__device__ __forceinline__ u32 ld2(const u8 *p) {
    const u16 *q = (const u16 *)p;
    return q[0] | ((u32)q[1] << 16);
}
__device__ __forceinline__ u32 ld4(const u8 *p) { return *(const u32 *)p; }

// Spread 4 bits to bit 4 of each byte.
__device__ __forceinline__ u32 bit4(u32 n) {
    return ((n & 1) << 4) | ((n & 2) << 11) | ((n & 4) << 18) | ((n & 8) << 25);
}

__device__ __forceinline__ u32 lut4(u32 w, const signed char *t) {
    return (u32)(u8)t[w & 0xF] | ((u32)(u8)t[(w >> 8) & 0xF] << 8) |
           ((u32)(u8)t[(w >> 16) & 0xF] << 16) | ((u32)(u8)t[(w >> 24) & 0xF] << 24);
}

// Sub `s` of a row as 32 int8 weights (8 words) and coefficients: its dot
// with x block (q, d, sum) is d * (a * q.w[0..16] + a2 * q.w[16..32] - b * sum).
struct Sub {
    int w[8];
    float a, a2, b;
};

// lut: the type's 16 values in shared memory (constant memory serialises a
// warp's differing indices).
template <int TY>
__device__ __forceinline__ void qsub(const u8 *row, u32 s, Sub &o, const signed char *lut) {
    o.b = 0.0f;
    if (TY == T_Q8_0) {
        const u8 *b = row + 34 * s;
        // Aligned words: the 34-byte sub starts 0 or 2 bytes into one, and
        // one u16 load per two weights is half the kernel's time.
        const u32 *p = (const u32 *)((u64)b & ~3ull);
        u32 v[9];
        for (int i = 0; i < 8; i++) v[i] = p[i];
        u16 d;
        if ((u64)b & 2) {
            d = v[0] >> 16;
            v[8] = p[8];
            for (int i = 0; i < 8; i++) o.w[i] = v[i + 1];
        } else {
            d = v[0];
            v[8] = *(const u16 *)(p + 8); // not past the last row
            for (int i = 0; i < 8; i++) o.w[i] = (v[i] >> 16) | (v[i + 1] << 16);
        }
        o.a = o.a2 = h2f((const u8 *)&d);
    } else if (TY == T_Q4_0 || TY == T_IQ4NL || TY == T_MXFP4) {
        const u8 *b = row + (TY == T_MXFP4 ? 17 : 18) * s;
        o.a = o.a2 = TY == T_MXFP4 ? e8m0_half(b[0]) : h2f(b);
        for (int i = 0; i < 4; i++) {
            u32 q = TY == T_MXFP4 ? ld1(b + 1 + 4 * i) : ld2(b + 2 + 4 * i);
            u32 lo = q & 0x0F0F0F0F, hi = (q >> 4) & 0x0F0F0F0F;
            if (TY == T_Q4_0) {
                o.w[i] = __vsub4(lo, 0x08080808);
                o.w[i + 4] = __vsub4(hi, 0x08080808);
            } else {
                o.w[i] = lut4(lo, lut);
                o.w[i + 4] = lut4(hi, lut);
            }
        }
    } else if (TY == T_Q4_1) {
        const u8 *b = row + 20 * s;
        o.a = o.a2 = h2f(b);
        o.b = -h2f(b + 2);
        for (int i = 0; i < 4; i++) {
            u32 q = ld2(b + 4 + 4 * i);
            o.w[i] = q & 0x0F0F0F0F;
            o.w[i + 4] = (q >> 4) & 0x0F0F0F0F;
        }
    } else if (TY == T_Q5_1) {
        const u8 *b = row + 24 * s;
        o.a = o.a2 = h2f(b);
        o.b = -h2f(b + 2);
        u32 qh = ld2(b + 4);
        for (int i = 0; i < 4; i++) {
            u32 q = ld2(b + 8 + 4 * i);
            o.w[i] = (q & 0x0F0F0F0F) | bit4((qh >> (4 * i)) & 0xF);
            o.w[i + 4] = ((q >> 4) & 0x0F0F0F0F) | bit4((qh >> (16 + 4 * i)) & 0xF);
        }
    } else if (TY == T_IQ4XS) {
        const u8 *b = row + 136 * (s / 8);
        u32 ib = s % 8;
        u32 sh = b[2] | ((u32)b[3] << 8);
        int ls = ((b[4 + ib / 2] >> (4 * (ib % 2))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
        o.a = o.a2 = h2f(b) * (float)(ls - 32);
        for (int i = 0; i < 4; i++) {
            u32 q = ld2(b + 8 + 16 * ib + 4 * i);
            o.w[i] = lut4(q & 0x0F0F0F0F, lut);
            o.w[i + 4] = lut4((q >> 4) & 0x0F0F0F0F, lut);
        }
    } else if (TY == T_Q5K) {
        const u8 *b = row + 176 * (s / 8);
        u32 i = s % 8;
        float d = h2f(b), sc, m;
        scale_min_k4(i, b + 4, sc, m);
        o.a = o.a2 = d * sc;
        o.b = h2f(b + 2) * m;
        // 32 nibbles of one half of a group of 64 weights, and their fifth
        // bits, one a byte of `qh`.
        const u8 *qs = b + 48 + 32 * (i / 2), *qh = b + 16;
        for (int k = 0; k < 8; k++) {
            u32 l = ld2(qs + 4 * k);
            u32 nib = (i & 1) ? (l >> 4) & 0x0F0F0F0F : l & 0x0F0F0F0F;
            o.w[k] = nib | (((ld2(qh + 4 * k) >> i) & 0x01010101) << 4);
        }
    } else if (TY == T_Q5_0) {
        const u8 *b = row + 22 * s;
        o.a = o.a2 = h2f(b);
        u32 qh = ld2(b + 2);
        for (int i = 0; i < 4; i++) {
            u32 q = ld2(b + 6 + 4 * i);
            u32 lo = (q & 0x0F0F0F0F) | bit4((qh >> (4 * i)) & 0xF);
            u32 hi = ((q >> 4) & 0x0F0F0F0F) | bit4((qh >> (16 + 4 * i)) & 0xF);
            o.w[i] = __vsub4(lo, 0x10101010);
            o.w[i + 4] = __vsub4(hi, 0x10101010);
        }
    } else if (TY == T_Q6K) {
        const u8 *b = row + 210 * (s / 8);
        u32 i = s % 8, n = i / 4, j = i % 4;
        float d = h2f(b + 208);
        const u8 *ql = b + 64 * n + 32 * (j & 1), *qh = b + 128 + 32 * n, *sc = b + 192 + 8 * n;
        o.a = d * (float)(signed char)sc[2 * j];
        o.a2 = d * (float)(signed char)sc[2 * j + 1];
        for (int k = 0; k < 8; k++) {
            u32 l = ld2(ql + 4 * k);
            u32 nib = j >= 2 ? (l >> 4) & 0x0F0F0F0F : l & 0x0F0F0F0F;
            u32 h = ((ld2(qh + 4 * k) >> (2 * j)) & 0x03030303) << 4;
            o.w[k] = __vsub4(nib | h, 0x20202020);
        }
    }
}

// Rows per warp in the integer kernel: each x block loaded is used R times.

// As mm_body, with x as int8 blocks (xq, xd, xs from quant_q8). Grid
// (rows / (8 * QR), users / NT, matrices); 256 threads.
template <int TY, int N>
__device__ __forceinline__ void mmq_body(const u8 *W, const u64 *wtab, const u32 *off,
                                         const signed char *xq, const float *xd, const int *xs,
                                         const u32 *idx, float *y, const float *bias,
                                         const u32 *bid, u32 rows, u32 cols, u32 row_bytes,
                                         u32 ntok) {
    constexpr u32 QR = 2; // rows per warp
    __shared__ signed char lut[16];
    if (threadIdx.x < 16) lut[threadIdx.x] = (TY == T_MXFP4 ? KV_MXFP4 : KV_IQ4NL)[threadIdx.x];
    __syncthreads();
    u32 z = blockIdx.z;
    if (wtab) W = (const u8 *)wtab[z];
    u32 u0 = off ? off[z] : 0, u1 = off ? off[z + 1] : ntok;
    u32 t0 = u0 + blockIdx.y * N;
    if (t0 >= u1) return;
    u32 nt = min((u32)N, u1 - t0);
    u32 lane = threadIdx.x & 31, r0 = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * QR;
    if (r0 >= rows) return;
    u32 nsub = cols / 32;
    u32 xr[N];
#pragma unroll
    for (u32 k = 0; k < N; k++) {
        u32 u = t0 + min(k, nt - 1);
        xr[k] = idx ? idx[u] : u;
    }
    float acc[QR][N];
#pragma unroll
    for (u32 r = 0; r < QR; r++)
#pragma unroll
        for (u32 k = 0; k < N; k++) acc[r][k] = 0.0f;
    for (u32 s = lane; s < nsub; s += 32) {
        int4 xa[N], xb[N];
        float dx[N];
        int sx[N];
#pragma unroll
        for (u32 k = 0; k < N; k++) {
            if (k < nt) {
                const int4 *p = (const int4 *)(xq + (u64)xr[k] * cols + 32 * s);
                xa[k] = p[0];
                xb[k] = p[1];
                dx[k] = xd[(u64)xr[k] * nsub + s];
                sx[k] = xs[(u64)xr[k] * nsub + s];
            }
        }
#pragma unroll
        for (u32 r = 0; r < QR; r++) {
            if (r0 + r >= rows) break;
            Sub w;
            qsub<TY>(W + (u64)(r0 + r) * row_bytes, s, w, lut);
#pragma unroll
            for (u32 k = 0; k < N; k++) {
                if (k < nt) {
                    int lo = __dp4a(w.w[0], xa[k].x, 0);
                    lo = __dp4a(w.w[1], xa[k].y, lo);
                    lo = __dp4a(w.w[2], xa[k].z, lo);
                    lo = __dp4a(w.w[3], xa[k].w, lo);
                    int hi = __dp4a(w.w[4], xb[k].x, 0);
                    hi = __dp4a(w.w[5], xb[k].y, hi);
                    hi = __dp4a(w.w[6], xb[k].z, hi);
                    hi = __dp4a(w.w[7], xb[k].w, hi);
                    acc[r][k] += dx[k] * (w.a * (float)lo + w.a2 * (float)hi - w.b * (float)sx[k]);
                }
            }
        }
    }
#pragma unroll
    for (u32 r = 0; r < QR; r++)
#pragma unroll
        for (u32 k = 0; k < N; k++) {
            float v = acc[r][k];
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            acc[r][k] = v;
        }
    if (lane == 0)
        for (u32 r = 0; r < QR && r0 + r < rows; r++) {
            float b = bias ? bias[(u64)(bid ? bid[z] : 0) * rows + r0 + r] : 0.0f;
            for (u32 k = 0; k < nt; k++) y[(u64)(t0 + k) * rows + r0 + r] = acc[r][k] + b;
        }
}

#define Q4K_ARGS                                                                                \
    const u8 *W, const u64 *wtab, const u32 *off, const signed char *xq, const float *xd,       \
        const int *xs, const u32 *idx, float *y, const float *bias, const u32 *bid, u32 rows,   \
        u32 cols, u32 row_bytes, u32 ntok

#if __CUDA_ARCH__ >= 750 // m8n8k16 on int8
// Many users (a prompt): int8 x int8 on the tensor cores. A block is 64 rows
// x 64 users, four subs at a time through shared memory; a warp takes 8 rows,
// as eight 8 x 8 x 16 products twice. For one scale per weight sub (not Q6_K).
// The float sum runs over subs in order, so it rounds unlike mmq_body's.
// Same arguments as mmq_body; grid (rows / 64, users / 64, matrices); 256
// threads.
__device__ __forceinline__ void mma8(u32 a, u32 b, int &c0, int &c1) {
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%4,%5};"
                 : "=r"(c0), "=r"(c1)
                 : "r"(a), "r"(b), "r"(c0), "r"(c1));
}

template <int TY, int RR = 1>
__device__ __forceinline__ void mmq_tile(const u8 *W, const u64 *wtab, const u32 *off,
                                         const signed char *xq, const float *xd, const int *xs,
                                         const u32 *idx, float *y, const float *bias,
                                         const u32 *bid, u32 rows, u32 cols, u32 row_bytes,
                                         u32 ntok) {
    __shared__ signed char lut[16];
    __shared__ u32 raw[64 * RR * 34];
    __shared__ u32 ws[4][RR == 1 ? 64 : 1][8], xw[4][64][8];
    __shared__ float wa[4][RR == 1 ? 64 : 1], wb[4][RR == 1 ? 64 : 1], xd1[4][64], xs1[4][64];
    if (threadIdx.x < 16) lut[threadIdx.x] = (TY == T_MXFP4 ? KV_MXFP4 : KV_IQ4NL)[threadIdx.x];
    u32 z = blockIdx.z;
    if (wtab) W = (const u8 *)wtab[z];
    u32 u0 = off ? off[z] : 0, u1 = off ? off[z + 1] : ntok;
    // Two row groups put the user blocks first in the grid: the blocks that
    // share weight rows then follow one another.
    u32 t0 = u0 + (RR == 1 ? blockIdx.y : blockIdx.x) * 64;
    u32 r0 = (RR == 1 ? blockIdx.x : blockIdx.y) * 64 * RR;
    if (t0 >= u1) return;
    u32 nt = min(64u, u1 - t0), nr = min(64u * RR, rows - r0), nsub = cols / 32;
    u32 t = threadIdx.x, lane = t & 31, wr = (t >> 5) * 8 * RR;
    u32 ux = t0 + min(t >> 2, nt - 1), us = t0 + min(t & 63, nt - 1), sub = t >> 6;
    u64 x_at = (u64)(idx ? idx[ux] : ux) * cols, s_at = (u64)(idx ? idx[us] : us) * nsub;
    const u8 *row = W + (u64)(r0 + min(t & 63, nr - 1)) * row_bytes;
    float acc[RR][8][2] = {};
    // Four subs per round: each thread unpacks one (row, sub).
    for (u32 s0 = 0; s0 < nsub; s0 += 4) {
        __syncthreads();
        // Q8_0: copy the raw rows (136 B per 4 subs, aligned when cols is a
        // multiple of 128) in order, then take the words from shared memory.
        if (TY == T_Q8_0 && cols % 128 == 0) {
            for (u32 i = t; i < 64 * RR * 34; i += 256) {
                u32 rr = i / 34;
                raw[i] = ((const u32 *)(W + (u64)(r0 + min(rr, nr - 1)) * row_bytes +
                                        34 * s0))[i % 34];
            }
        } else if (s0 + sub < nsub) {
            Sub w;
            qsub<TY>(row, s0 + sub, w, lut);
            for (int i = 0; i < 8; i++) ws[sub][t & 63][i] = w.w[i];
            wa[sub][t & 63] = w.a, wb[sub][t & 63] = w.b;
        }
#pragma unroll
        for (u32 q = 0; q < 4; q++)
            if (s0 + q < nsub) {
                const u32 *px = (const u32 *)(xq + x_at + 32 * (s0 + q)) + 2 * (t & 3);
                xw[q][t >> 2][2 * (t & 3)] = px[0], xw[q][t >> 2][2 * (t & 3) + 1] = px[1];
                if (t < 64) xd1[q][t] = xd[s_at + s0 + q], xs1[q][t] = (float)xs[s_at + s0 + q];
            }
        __syncthreads();
        u32 i = lane >> 2, k = lane & 3;
        // Summed apart per round, as in mm_tile.
        float part[RR][8][2] = {};
        for (u32 q = 0; q < min(4u, nsub - s0); q++) {
#pragma unroll
            for (u32 g = 0; g < RR; g++) {
                u32 r = wr + 8 * g + i;
                float a = wa[q][r], b = wb[q][r];
                u32 w0 = ws[q][r][k], w1 = ws[q][r][4 + k];
                if (TY == T_Q8_0 && cols % 128 == 0) {
                    const u32 *p = raw + 34 * r;
                    u32 at = 34 * q + 2 + 4 * k;
                    a = h2f((const u8 *)p + 34 * q);
                    u32 j = at >> 2, sh = (at & 3) * 8;
                    w0 = sh ? (p[j] >> sh) | (p[j + 1] << (32 - sh)) : p[j];
                    j += 4;
                    w1 = sh ? (p[j] >> sh) | (p[j + 1] << (32 - sh)) : p[j];
                }
#pragma unroll
                for (u32 v = 0; v < 8; v++) {
                    int c0 = 0, c1 = 0;
                    mma8(w0, xw[q][8 * v + i][k], c0, c1);
                    mma8(w1, xw[q][8 * v + i][4 + k], c0, c1);
                    u32 u = 8 * v + 2 * k;
                    // The types with a minimum (b * sum of x). Q4_K has its
                    // own kernels.
                    float f0 = a * (float)c0, f1 = a * (float)c1;
                    if (TY == T_Q4_1 || TY == T_Q5_1 || TY == T_Q5K)
                        f0 -= b * xs1[q][u], f1 -= b * xs1[q][u + 1];
                    part[g][v][0] = fmaf(xd1[q][u], f0, part[g][v][0]);
                    part[g][v][1] = fmaf(xd1[q][u + 1], f1, part[g][v][1]);
                }
            }
        }
#pragma unroll
        for (u32 g = 0; g < RR; g++)
#pragma unroll
            for (u32 v = 0; v < 8; v++)
                acc[g][v][0] += part[g][v][0], acc[g][v][1] += part[g][v][1];
    }
    for (u32 g = 0; g < RR; g++) {
        u32 r = wr + 8 * g + (lane >> 2);
        if (r >= nr) return;
        float bv = bias ? bias[(u64)(bid ? bid[z] : 0) * rows + r0 + r] : 0.0f;
        for (u32 v = 0; v < 8; v++)
            for (u32 e = 0; e < 2; e++) {
                u32 u = 8 * v + 2 * (lane & 3) + e;
                if (u < nt) y[(u64)(t0 + u) * rows + r0 + r] = acc[g][v][e] + bv;
            }
    }
}

#define MMQ_T(name, TY)                                                                            \
    extern "C" __global__ void __launch_bounds__(256)                                              \
        name##_t(const u8 *W, const u64 *wtab, const u32 *off, const signed char *xq,              \
                 const float *xd, const int *xs, const u32 *idx, float *y, const float *bias,      \
                 const u32 *bid, u32 rows, u32 cols, u32 row_bytes, u32 ntok) {                    \
        mmq_tile<TY>(W, wtab, off, xq, xd, xs, idx, y, bias, bid, rows, cols, row_bytes, ntok);   \
    }
MMQ_T(mmq_q8_0, T_Q8_0)

// ---------- BF16 weights on tensor cores in half precision ----------
// Half holds BF16's 8 bits, so the weights are exact once each 16 of a row are
// scaled by a power of two into half's normal range; the activations, 16 of a
// user at a time, round to half's 11 bits. Products are summed in float.

__device__ __forceinline__ void mma16(u32 a0, u32 a1, u32 b, float *c) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, "
                 "{%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(b));
}

// The power of two that brings `m`, the largest of some values, to 2^14, and
// its inverse in `inv`.
__device__ __forceinline__ float half_scale(float m, float &inv) {
    int k = m > 0.0f ? min(127 + 14 - ((__float_as_int(m) >> 23) - 127), 253) : 127;
    inv = __int_as_float((254 - k) << 23);
    return __int_as_float(k << 23);
}

__device__ __forceinline__ u32 pack2(float a, float b) {
    u32 u;
    asm("{ .reg .b16 l, h; cvt.rn.f16.f32 l, %1; cvt.rn.f16.f32 h, %2; mov.b32 %0, {l, h}; }"
        : "=r"(u)
        : "f"(a), "f"(b));
    return u;
}

// mmq_tile's shape: 128 rows x 64 users a block, a warp 16 rows of them; four
// chunks of 16 columns at a time through shared memory. Arguments as mm_body;
// grid (users / 64, rows / 128, matrices); 256 threads. cols a multiple of 16.
extern "C" __global__ void __launch_bounds__(256)
    mm_bf16_h(const u8 *W, const u64 *wtab, const u32 *off, const float *x, const u32 *idx,
              float *y, const float *bias, const u32 *bid, u32 rows, u32 cols, u32 row_bytes,
              u32 ntok) {
    __shared__ u32 ws[4][128][8], xw[4][64][8];
    __shared__ float wi[4][128], xi[4][64];
    u32 z = blockIdx.z;
    if (wtab) W = (const u8 *)wtab[z];
    u32 u0 = off ? off[z] : 0, u1 = off ? off[z + 1] : ntok;
    u32 t0 = u0 + blockIdx.x * 64, r0 = blockIdx.y * 128;
    if (t0 >= u1) return;
    u32 nt = min(64u, u1 - t0), nr = min(128u, rows - r0), nc = cols / 16;
    u32 t = threadIdx.x, lane = t & 31, wr = (t >> 5) * 16;
    // A thread loads half of the 16 values of a row, and 4 of a user's.
    u32 row = t >> 1, user = t >> 2;
    u32 ux = t0 + min(user, nt - 1);
    const float *xr = x + (u64)(idx ? idx[ux] : ux) * cols;
    const u8 *wr8 = W + (u64)(r0 + min(row, nr - 1)) * row_bytes + 16 * (t & 1);
    float acc[8][4] = {};
    for (u32 s0 = 0; s0 < nc; s0 += 4) {
        __syncthreads();
#pragma unroll
        for (u32 q = 0; q < 4; q++) {
            if (s0 + q >= nc) break;
            uint4 p = *(const uint4 *)(wr8 + 32 * (s0 + q));
            u32 in[4] = {p.x, p.y, p.z, p.w};
            float v[8], m = 0.0f;
#pragma unroll
            for (u32 j = 0; j < 4; j++) {
                v[2 * j] = __uint_as_float(in[j] << 16);
                v[2 * j + 1] = __uint_as_float(in[j] & 0xffff0000u);
                m = fmaxf(m, fmaxf(fabsf(v[2 * j]), fabsf(v[2 * j + 1])));
            }
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
            float inv, sc = half_scale(m, inv);
#pragma unroll
            for (u32 j = 0; j < 4; j++)
                ws[q][row][4 * (t & 1) + j] = pack2(v[2 * j] * sc, v[2 * j + 1] * sc);
            wi[q][row] = inv;
            float4 a = ((const float4 *)(xr + 16 * (s0 + q)))[t & 3];
            float mx = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w)));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            float xinv, xsc = half_scale(mx, xinv);
            xw[q][user][2 * (t & 3)] = pack2(a.x * xsc, a.y * xsc);
            xw[q][user][2 * (t & 3) + 1] = pack2(a.z * xsc, a.w * xsc);
            xi[q][user] = xinv;
        }
        __syncthreads();
        u32 g = lane >> 2, c4 = lane & 3;
        // Summed apart per round, as in mm_tile.
        float part[8][4] = {};
#pragma unroll
        for (u32 q = 0; q < 4; q++) {
            if (s0 + q >= nc) break;
            u32 ra = wr + g, rb = wr + 8 + g;
            u32 a0 = ws[q][ra][c4], a1 = ws[q][rb][c4];
            u32 b0 = ws[q][ra][4 + c4], b1 = ws[q][rb][4 + c4];
            float ia = wi[q][ra], ib = wi[q][rb];
#pragma unroll
            for (u32 v = 0; v < 8; v++) {
                float c[4] = {};
                mma16(a0, a1, xw[q][8 * v + g][c4], c);
                mma16(b0, b1, xw[q][8 * v + g][4 + c4], c);
                u32 u = 8 * v + 2 * c4;
                float p0 = xi[q][u], p1 = xi[q][u + 1];
                part[v][0] += c[0] * (ia * p0), part[v][1] += c[1] * (ia * p1);
                part[v][2] += c[2] * (ib * p0), part[v][3] += c[3] * (ib * p1);
            }
        }
#pragma unroll
        for (u32 v = 0; v < 8; v++)
#pragma unroll
            for (u32 e = 0; e < 4; e++) acc[v][e] += part[v][e];
    }
#pragma unroll
    for (u32 h = 0; h < 2; h++) {
        u32 r = wr + 8 * h + (lane >> 2);
        if (r >= nr) continue;
        float bv = bias ? bias[(u64)(bid ? bid[z] : 0) * rows + r0 + r] : 0.0f;
        for (u32 v = 0; v < 8; v++)
            for (u32 e = 0; e < 2; e++) {
                u32 u = 8 * v + 2 * (lane & 3) + e;
                if (u < nt) y[(u64)(t0 + u) * rows + r0 + r] = acc[v][2 * h + e] + bv;
            }
    }
}

// ---------- prompt Q8_0 and BF16 on tensor cores in half precision ----------

// The activations in half: each user's row scaled by a power of two into
// half's range, `inv` its inverse. Grid users; 256 threads; cols a multiple
// of 2.
extern "C" __global__ void __launch_bounds__(256)
to_half(const float *x, u32 *h, float *inv, u32 cols) {
    __shared__ float mx[8];
    u32 u = blockIdx.x, t = threadIdx.x;
    const float *xr = x + (u64)u * cols;
    float m = 0.0f;
    for (u32 i = t; i < cols; i += 256) m = fmaxf(m, fabsf(xr[i]));
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((t & 31) == 0) mx[t / 32] = m;
    __syncthreads();
    for (int i = 0; i < 8; i++) m = fmaxf(m, mx[i]);
    float iv, sc = half_scale(m, iv);
    for (u32 i = 2 * t; i < cols; i += 512)
        h[((u64)u * cols + i) / 2] = pack2(xr[i] * sc, xr[i + 1] * sc);
    if (t == 0) inv[u] = iv;
}

// A block a SM: 256 rows x 128 users, 8 warps of 64 rows x 64 users each. A
// warp does 32 m16n8k8 for 8 columns on 4 row and 8 user fragments. Columns go
// through shared memory in stages of 32 (one Q8_0 block), loaded into
// registers a stage ahead. Weights in half without a scale (q * d, or BF16 as
// it is) with one power of two per matrix (`weight_scale`), and one
// scale per user (`to_half`), so the f32 registers sum the whole row.
// Grid (users / 128, rows / 256), so blocks that run together share weights;
// 256 threads; cols a multiple of 64 for Q8_0.

// Word `w` of a row's 16 in shared memory: no bank conflicts in a fragment.
__device__ __forceinline__ u32 swz(u32 row, u32 w) { return row * 16 + (w ^ ((row >> 1 & 3) << 2)); }

// Block `s` of thread's row, raw in the row's 16 words, to 16 halves q * d.
__device__ __forceinline__ void q8_row(u32 *row, u32 s, float sc) {
    u32 o = 34 * s & 2, rw[9], qn[9];
    for (int i = 0; i < 9; i++) rw[i] = row[i];
    for (int i = 0; i < 8; i++) qn[i] = o ? rw[i] >> 16 | rw[i + 1] << 16 : rw[i];
    qn[8] = o ? rw[8] >> 16 : rw[8];
    unsigned short dh = (unsigned short)qn[0];
    float d = h2f((const u8 *)&dh) * sc;
    u32 half[16];
    for (int i = 0; i < 16; i++) {
        u32 v = qn[(i + 1) >> 1] >> ((i + 1) & 1 ? 16 : 0);
        half[i] = pack2(d * (float)(signed char)v, d * (float)(signed char)(v >> 8));
    }
    u32 t = threadIdx.x;
    for (int i = 0; i < 16; i++) row[swz(t, i) - 16 * t] = half[i];
}

// The largest magnitude among the 16-bit floats that start each `step` bytes
// (BF16 and f16 order like their sizes, below the sign), into `mx`, zero before.
extern "C" __global__ void max16(const u8 *p, u32 *mx, u32 n, u32 step) {
    u32 m = 0;
    for (u32 i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        m = max(m, *(const unsigned short *)(p + (u64)i * step) & 0x7fffu);
    atomicMax(mx, m);
}

// The power of two that brings the largest weight (`max16`'s bits: BF16, or a
// Q8_0 block scale, times 128) near 2^14 in half's range: none overflows, and
// small ones keep half's 11 bits.
template <int TY> __device__ __forceinline__ float weight_scale(u32 h) {
    unsigned short s = (unsigned short)h;
    float m = TY == T_BF16 ? __uint_as_float(h << 16) : h2f((const u8 *)&s) * 128.0f;
    int e = (__float_as_int(m) >> 23) & 255;
    if (!(m > 0.0f) || e == 255) return 1.0f;
    return __int_as_float((127 + min(max(14 - (e - 127), -100), 100)) << 23);
}

template <int TY>
__device__ __forceinline__ void mm_big(const u8 *W, const u32 *x, const float *xinv, float *y,
                                       const float *bias, u32 rows, u32 cols, u32 row_bytes,
                                       u32 ntok, float sc) {
    float isc = 1.0f / sc;
    __shared__ u32 A[2][256 * 16], B[2][128 * 16];
    u32 r0 = blockIdx.y * 256, t0 = blockIdx.x * 128;
    u32 t = threadIdx.x, lane = t & 31, warp = t >> 5;
    u32 nr = min(256u, rows - r0), nt = min(128u, ntok - t0), ns = cols / 32;
    const u8 *wrow = W + (u64)(r0 + min(t, nr - 1)) * row_bytes;
    u32 user = t >> 1, hf = t & 1;
    const u32 *xr = x + (u64)(t0 + min(user, nt - 1)) * (cols / 2) + 8 * hf;
    u32 g = lane >> 2, c4 = lane & 3;
    u32 wr = 64 * (warp >> 1), wu = 64 * (warp & 1);
    float acc[4][8][4] = {};
    uint4 wn[4], xn, xm;
    u32 qn[9];
#define LOAD(s)                                                                 \
    {                                                                           \
        if (TY == T_BF16) {                                                     \
            /* 8 rows x 64 bytes an instruction: half the transactions */           \
            for (int i = 0; i < 4; i++)                                             \
                wn[i] = *(const uint4 *)(W + (u64)(r0 + min(32 * warp + 8 * i + (lane >> 2), nr - 1)) *\
                                                 row_bytes + 64 * (s) + 16 * (lane & 3));\
        } else {                                                                \
            u32 at = 34 * (s) - (34 * (s) & 2);                                         \
            for (int i = 0; i < 9; i++) {                                               \
                u32 n = 32 * i + lane, row = min(32 * warp + n / 9, nr - 1);            \
                qn[i] = *(const u32 *)(W + (u64)(r0 + row) * row_bytes + at + 4 * (n % 9));\
            }                                                                           \
        }                                                                       \
        for (int i = 0; i < 2; i++)                                                 \
            (i ? xm : xn) = *(const uint4 *)(x + (u64)(t0 + min(16 * warp + 8 * i + (lane >> 2), nt - 1)) *\
                                                     (cols / 2) + 16 * (s) + 4 * (lane & 3));\
    }
#define STORE(b)                                                                \
    {                                                                           \
        if (TY == T_BF16) {                                                     \
            for (int i = 0; i < 4; i++) {                                       \
                u32 v[4] = {wn[i].x, wn[i].y, wn[i].z, wn[i].w};                \
                for (int j = 0; j < 4; j++)                                     \
                    A[b][swz(32 * warp + 8 * i + (lane >> 2), 4 * (lane & 3) + j)] = pack2(__uint_as_float(v[j] << 16) * sc, \
                                                    __uint_as_float(v[j] & 0xffff0000u) * sc); \
            }                                                                   \
        } else {                                                                \
            for (int i = 0; i < 9; i++) {                                               \
                u32 n = 32 * i + lane;                                                  \
                A[b][(32 * warp + n / 9) * 16 + n % 9] = qn[i];                         \
            }                                                                           \
        }                                                                       \
        u32 xv[8] = {xn.x, xn.y, xn.z, xn.w, xm.x, xm.y, xm.z, xm.w};          \
        for (int i = 0; i < 8; i++) B[b][swz(16 * warp + 8 * (i >> 2) + (lane >> 2), 4 * (lane & 3) + (i & 3))] = xv[i];        \
    }
    LOAD(0);
    STORE(0);
    __syncthreads();
    if (TY != T_BF16) {
        q8_row(A[0] + 16 * t, 0, sc);
        __syncthreads();
    }
    for (u32 s = 0; s < ns; s++) {
        bool more = s + 1 < ns;
        if (more) LOAD(s + 1);
        const u32 *a = A[s & 1], *b = B[s & 1];
#pragma unroll
        for (u32 k = 0; k < 4; k++) {
            u32 w = 4 * k + c4;
            u32 a0[4], a1[4], bb[8];
#pragma unroll
            for (u32 m = 0; m < 4; m++)
                a0[m] = a[swz(wr + 16 * m + g, w)], a1[m] = a[swz(wr + 16 * m + 8 + g, w)];
#pragma unroll
            for (u32 n = 0; n < 8; n++) bb[n] = b[swz(wu + 8 * n + g, w)];
#pragma unroll
            for (u32 m = 0; m < 4; m++)
#pragma unroll
                for (u32 n = 0; n < 8; n++) mma16(a0[m], a1[m], bb[n], acc[m][n]);
        }
        if (more) STORE((s + 1) & 1);
        __syncthreads();
        if (TY != T_BF16) {
            if (more) q8_row(A[(s + 1) & 1] + 16 * t, s + 1, sc);
            __syncthreads();
        }
    }
#pragma unroll
    for (u32 m = 0; m < 4; m++)
#pragma unroll
        for (u32 h = 0; h < 2; h++) {
            u32 r = wr + 16 * m + 8 * h + g;
            if (r >= nr) continue;
            float bv = bias ? bias[r0 + r] : 0.0f;
#pragma unroll
            for (u32 n = 0; n < 8; n++)
#pragma unroll
                for (u32 e = 0; e < 2; e++) {
                    u32 u = wu + 8 * n + 2 * c4 + e;
                    if (u < nt)
                        y[(u64)(t0 + u) * rows + r0 + r] = acc[m][n][2 * h + e] * (xinv[t0 + u] * isc) + bv;
                }
        }
#undef LOAD
#undef STORE
}

#define MM_B(name, TY)                                                                        \
    extern "C" __global__ void __launch_bounds__(256, 1)                                      \
    name(const u8 *W, const u64 *wtab, const u32 *off, const u32 *x, const float *xinv,       \
         const u32 *idx, float *y, const float *bias, const u32 *bid, u32 rows, u32 cols,     \
         u32 row_bytes, u32 ntok, const u32 *mx) {                                                 \
        mm_big<TY>(W, x, xinv, y, bias, rows, cols, row_bytes, ntok, weight_scale<TY>(*mx));  \
    }
MM_B(mm_bf16_b, T_BF16)
MM_B(mm_q8_0_b, T_Q8_0)

// ---------- prompt attention on tensor cores in half precision ----------

// The keys chosen for each token, one bit a key. Grid (tokens).
extern "C" __global__ void __launch_bounds__(256)
sel_mask(const u32 *sel, const u32 *off, u32 *mask, u32 words) {
    u32 t = blockIdx.x;
    u32 *m = mask + (u64)t * words;
    for (u32 i = threadIdx.x; i < words; i += 256) m[i] = 0;
    __syncthreads();
    for (u32 i = off[t] + threadIdx.x; i < off[t + 1]; i += 256)
        atomicOr(m + (sel[i] >> 5), 1u << (sel[i] & 31));
}

// `attention` for a prompt: a block is one KV head, its 8 query heads (a warp
// each) and 16 tokens, so K and V are read once for 128 queries. Keys go 32 at
// a time through shared memory, K by key and V by dimension. K and V are
// stored in f16, so they go to the tensor cores as they are; each f32 query row
// is scaled by a power of two into half's range. q.k and p.V run
// on tensor cores with float sums; the softmax is online. A tile's scores
// come out of q.k in the lanes that p.V wants them in, and the output rows of
// a lane are its score rows, so neither moves. `mask` (sel_mask) is null for
// plain causal attention. Grid (nkv, tokens / 16); 256 threads; hd at most
// 256 and a multiple of 32; nh = 8 nkv. With OSS (gpt-oss), as `attn`: no
// gate; `sinks` (nh, or null) are one more logit a head with no value; when
// window > 0 a token sees only its last `window` keys.
// In shared memory, word `w` of a row of `ks` or `vs` sits at w ^ this: lanes
// of 8 rows read the same words, which would otherwise be in the same banks.
__device__ __forceinline__ u32 bank_swz(u32 row) { return (row >> 1 & 3) << 2; }

template <u32 STEPS, bool OSS = false>
__device__ __forceinline__ void attention_body(const float *q, const u16 *K, const u16 *V, const float *gate, float *out,
            const u32 *mask, u32 words, u32 hd, u32 nh, u32 nkv, u32 pos0, u32 ntok,
            float scale, u32 (*ks)[128], u32 (*vs)[16],
            const float *sinks = nullptr, u32 window = 0) {
    u32 kvh = blockIdx.x, tb = blockIdx.y * 16, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    u32 g = lane >> 2, c4 = lane & 3, head = kvh * 8 + w;
    // Known at compile time, the loops over it unroll and `q16` and `acc` stay
    // in registers; indexed by a loop variable they sit in local memory.
    const u32 steps = STEPS ? STEPS : hd / 8;
    u32 tok[2] = {min(tb + g, ntok - 1), min(tb + 8 + g, ntok - 1)};
    u32 q16[2][32];
    float iq[2];
#pragma unroll
    for (u32 h = 0; h < 2; h++) {
        const float *qr = q + ((u64)tok[h] * nh + head) * hd + 2 * c4;
        float m = 0.0f;
#pragma unroll
        for (u32 s = 0; s < steps; s++) m = fmaxf(m, fmaxf(fabsf(qr[8 * s]), fabsf(qr[8 * s + 1])));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
        float sc = half_scale(m, iq[h]);
#pragma unroll
        for (u32 s = 0; s < steps; s++) q16[h][s] = pack2(qr[8 * s] * sc, qr[8 * s + 1] * sc);
    }
    float acc[32][4] = {};
    float top[2] = {NEG_INF, NEG_INF}, sum[2] = {0.0f, 0.0f};
    u32 n = pos0 + min(tb + 16, ntok);
    // The chunk of the first key that the tile's first token sees.
    u32 from = 0;
    if (OSS && window > 0 && pos0 + tb + 1 > window) from = (pos0 + tb + 1 - window) & ~31u;
    if (OSS && sinks) {
        // A sink is in logit units already: `scale` does not apply.
        top[0] = top[1] = sinks[head];
        sum[0] = sum[1] = 1.0f;
    }
    for (u32 k0 = from; k0 < n; k0 += 32) {
        // The keys of this chunk that each of the lane's two tokens sees.
        u32 see[2];
#pragma unroll
        for (u32 h = 0; h < 2; h++) {
            u32 last = pos0 + tok[h];
            if (mask)
                see[h] = mask[(u64)tok[h] * words + k0 / 32];
            else
                see[h] = last < k0 ? 0u : last - k0 >= 31 ? ~0u : (2u << (last - k0)) - 1;
            if (OSS && window > 0 && last + 1 > window) {
                u32 lo = last + 1 - window;
                if (lo > k0) see[h] &= lo - k0 >= 32 ? 0u : ~0u << (lo - k0);
            }
        }
        // All warps hold the same 16 tokens, so all skip together.
        u32 any = see[0] | see[1];
        for (int o = 16; o > 0; o >>= 1) any |= __shfl_xor_sync(0xffffffffu, any, o);
        if (!any) continue;
        __syncthreads();
        {
            // K: 8 threads a key, 32 values (16 words) each.
            u32 key = min(k0 + (tid >> 3), n - 1);
            const uint4 *kr =
                (const uint4 *)(K + ((u64)key * nkv + kvh) * hd + (tid & 7) * 32);
#pragma unroll
            for (u32 i = 0; i < 4; i++)
                if ((tid & 7) * 32 + 8 * i < hd) {
                    uint4 x = kr[i];
                    u32 *to = ks[tid >> 3] + (((tid & 7) * 16 + 4 * i) ^ bank_swz(tid >> 3));
                    to[0] = x.x, to[1] = x.y, to[2] = x.z, to[3] = x.w;
                }
            // V: a thread takes 4 values of two keys, which make 4 words of
            // the transposed tile. Unit u: key pair u % 16, values 4 (u / 16).
#pragma unroll
            for (u32 i = 0; i < 4; i++) {
                u32 u = tid + 256 * i, pair = u & 15, at = 4 * (u >> 4);
                if (at >= hd) continue;
                u32 a = min(k0 + 2 * pair, n - 1), b = min(k0 + 2 * pair + 1, n - 1);
                uint2 x = *(const uint2 *)(V + ((u64)a * nkv + kvh) * hd + at);
                uint2 y = *(const uint2 *)(V + ((u64)b * nkv + kvh) * hd + at);
                vs[at][pair ^ bank_swz(at)] = (x.x & 0xffff) | (y.x << 16);
                vs[at + 1][pair ^ bank_swz(at + 1)] = (x.x >> 16) | (y.x & 0xffff0000u);
                vs[at + 2][pair ^ bank_swz(at + 2)] = (x.y & 0xffff) | (y.y << 16);
                vs[at + 3][pair ^ bank_swz(at + 3)] = (x.y >> 16) | (y.y & 0xffff0000u);
            }
        }
        __syncthreads();
        float c[4][4] = {};
#pragma unroll
        for (u32 s = 0; s < steps; s++) {
            u32 a0 = q16[0][s], a1 = q16[1][s];
#pragma unroll
            for (u32 v = 0; v < 4; v++) mma16(a0, a1, ks[8 * v + g][(4 * s + c4) ^ bank_swz(g)], c[v]);
        }
        // The softmax of each of the lane's rows, a chunk at a time.
        float grow[2];
#pragma unroll
        for (u32 h = 0; h < 2; h++) {
            float to = scale * iq[h], m = NEG_INF;
#pragma unroll
            for (u32 v = 0; v < 4; v++)
#pragma unroll
                for (u32 e = 0; e < 2; e++) {
                    bool on = see[h] >> (8 * v + 2 * c4 + e) & 1;
                    c[v][2 * h + e] = on ? c[v][2 * h + e] * to : NEG_INF;
                    m = fmaxf(m, c[v][2 * h + e]);
                }
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
            float mn = fmaxf(top[h], m);
            float r = top[h] == NEG_INF ? 0.0f : expf(top[h] - mn);
            float ps = 0.0f;
#pragma unroll
            for (u32 v = 0; v < 4; v++)
#pragma unroll
                for (u32 e = 0; e < 2; e++) {
                    float s = c[v][2 * h + e];
                    float pj = s == NEG_INF ? 0.0f : expf(s - mn);
                    c[v][2 * h + e] = pj;
                    ps += pj;
                }
            ps += __shfl_xor_sync(0xffffffffu, ps, 1);
            ps += __shfl_xor_sync(0xffffffffu, ps, 2);
            sum[h] = sum[h] * r + ps;
            top[h] = mn;
            grow[h] = r;
        }
        u32 p0[4], p1[4];
#pragma unroll
        for (u32 v = 0; v < 4; v++)
            p0[v] = pack2(c[v][0], c[v][1]), p1[v] = pack2(c[v][2], c[v][3]);
#pragma unroll
        for (u32 d = 0; d < steps; d++) {
            float *a = acc[d];
            a[0] *= grow[0], a[1] *= grow[0], a[2] *= grow[1], a[3] *= grow[1];
#pragma unroll
            for (u32 v = 0; v < 4; v++) mma16(p0[v], p1[v], vs[8 * d + g][(4 * v + c4) ^ bank_swz(g)], a);
        }
    }
#pragma unroll
    for (u32 h = 0; h < 2; h++) {
        u32 t = tb + 8 * h + g;
        if (t >= ntok) continue;
        const float *gr = OSS ? nullptr : gate + (u64)t * nh * 2 * hd + head * 2 * hd + hd + 2 * c4;
        float *to = out + ((u64)t * nh + head) * hd + 2 * c4;
        float k = 1.0f / sum[h];
#pragma unroll
        for (u32 d = 0; d < steps; d++)
#pragma unroll
            for (u32 e = 0; e < 2; e++)
                if (OSS)
                    to[8 * d + e] = acc[d][2 * h + e] * k;
                else
                    to[8 * d + e] = acc[d][2 * h + e] * k / (1.0f + expf(-gr[8 * d + e])); // sigm
    }
}

// One block an SM. A head dimension of 256 has its own entry: beside the other
// loop in one kernel, the compiler made it over twice as slow.
#define ATTENTION_H(name, STEPS)                                                                   \
    extern "C" __global__ void __launch_bounds__(256, 1)                                           \
    name(const float *q, const u16 *K, const u16 *V, const float *gate, float *out,                \
         const u32 *mask, u32 words, u32 hd, u32 nh, u32 nkv, u32 pos0, u32 ntok, float scale) {  \
        __shared__ u32 ks[32][128], vs[256][16];                                                   \
        attention_body<STEPS>(q, K, V, gate, out, mask, words, hd, nh, nkv, pos0, ntok, scale, ks, \
                              vs);                                                                 \
    }
ATTENTION_H(attention_h, 0)
ATTENTION_H(attention_h32, 32)

// gpt-oss prompts; its head dimension of 64 has its own entry, as above.
#define ATTENTION_OSS(name, STEPS)                                                                 \
    extern "C" __global__ void __launch_bounds__(256, 1)                                           \
    name(const float *q, const u16 *K, const u16 *V, float *out, const float *sinks, u32 hd,       \
         u32 nh, u32 nkv, u32 pos0, u32 ntok, u32 window, float scale) {                           \
        __shared__ u32 ks[32][128], vs[256][16];                                                   \
        attention_body<STEPS, true>(q, K, V, nullptr, out, nullptr, 0, hd, nh, nkv, pos0, ntok,    \
                                    scale, ks, vs, sinks, window);                                 \
    }
ATTENTION_OSS(attention_oss, 0)
ATTENTION_OSS(attention_oss8, 8)
// 128 rows a block: the activations are read half as often, and each one
// read from shared memory serves twice the rows. Grid (users / 64, rows /
// 128, matrices).
extern "C" __global__ void __launch_bounds__(256)
    mmq_q8_0_t2(const u8 *W, const u64 *wtab, const u32 *off, const signed char *xq,
                const float *xd, const int *xs, const u32 *idx, float *y, const float *bias,
                const u32 *bid, u32 rows, u32 cols, u32 row_bytes, u32 ntok) {
    mmq_tile<T_Q8_0, 2>(W, wtab, off, xq, xd, xs, idx, y, bias, bid, rows, cols, row_bytes, ntok);
}
MMQ_T(mmq_q4_0, T_Q4_0)
MMQ_T(mmq_q5_0, T_Q5_0)
MMQ_T(mmq_iq4_nl, T_IQ4NL)
MMQ_T(mmq_mxfp4, T_MXFP4)
MMQ_T(mmq_q4_1, T_Q4_1)
MMQ_T(mmq_q5_1, T_Q5_1)
MMQ_T(mmq_iq4_xs, T_IQ4XS)
MMQ_T(mmq_q5_k, T_Q5K)

// Four MXFP4 nibbles, one a byte, as KV_MXFP4's values: a magnitude of 0-7 is
// 0, 1, 2, 3, 4, 6, 8, 12. No table: a warp's lookups cost more than the sums.
__device__ __forceinline__ u32 mxfp4_bytes(u32 w) {
    const u32 one = 0x01010101;
    u32 b1 = w >> 1, b2 = w >> 2;
    u32 p = w & b2 & one, r = b1 & b2 & one;
    u32 v = (w & 0x07070707) + p + 2 * r + 2 * (p & r);
    // Negate the bytes with a sign, but not a zero: it would carry.
    u32 neg = (w >> 3) & (w | b1 | b2) & one;
    return (v ^ (neg * 255)) + neg;
}

// mmq_tile<T_MXFP4> for 128 users a block, with the same float operations. The
// rows' 17-byte subs go to shared memory as they are, in words, and each thread
// unpacks its own 8 weights of a sub for all the users.
extern "C" __global__ void __launch_bounds__(256, 2) mmq_mxfp4_t128(Q4K_ARGS) {
    constexpr u32 U = 128;
    __shared__ u32 raw[64][18], xw[4][U][8];
    __shared__ float xd1[4][U];
    u32 z = blockIdx.z;
    if (wtab) W = (const u8 *)wtab[z];
    u32 u0 = off ? off[z] : 0, u1 = off ? off[z + 1] : ntok;
    u32 t0 = u0 + blockIdx.y * U, r0 = blockIdx.x * 64;
    if (t0 >= u1) return;
    u32 nt = min(U, u1 - t0), nr = min(64u, rows - r0), nsub = cols / 32, nv = (nt + 7) / 8;
    u32 t = threadIdx.x, lane = t & 31, i = lane >> 2, k = lane & 3, r = (t >> 5) * 8 + i;
    // A thread loads for user t / 4 of each 64, and the scales of user t % 64.
    u64 x_at[2], s_at[2];
    for (u32 n = 0; n < 2; n++) {
        u32 ux = t0 + min(64 * n + (t >> 2), nt - 1), us = t0 + min(64 * n + (t & 63), nt - 1);
        x_at[n] = (u64)(idx ? idx[ux] : ux) * cols, s_at[n] = (u64)(idx ? idx[us] : us) * nsub;
    }
    // Four subs are 68 bytes: a row starts as far into a word in every round.
    u32 skew = (u32)((u64)W + (u64)(r0 + min(r, nr - 1)) * row_bytes) & 3;
    float acc[U / 8][2] = {};
    for (u32 s0 = 0; s0 < nsub; s0 += 4) {
        __syncthreads();
        u32 subs = min(4u, nsub - s0);
        for (u32 n = t; n < 64 * 18; n += 256) {
            u32 row = n / 18, w = n % 18;
            u64 b = (u64)W + (u64)(r0 + min(row, nr - 1)) * row_bytes + 17 * s0;
            // Not past the round's last byte.
            if (4 * w < (u32)(b & 3) + 17 * subs) raw[row][w] = ((const u32 *)(b & ~3ull))[w];
        }
#pragma unroll
        for (u32 q = 0; q < 4; q++) {
            if (q >= subs) continue;
#pragma unroll
            for (u32 n = 0; n < 2; n++) {
                const u32 *px = (const u32 *)(xq + x_at[n] + 32 * (s0 + q)) + 2 * (t & 3);
                u32 to = 64 * n + (t >> 2);
                xw[q][to][2 * (t & 3)] = px[0], xw[q][to][2 * (t & 3) + 1] = px[1];
                if (t < 64) xd1[q][64 * n + t] = xd[s_at[n] + s0 + q];
            }
        }
        __syncthreads();
        float part[U / 8][2] = {};
        for (u32 q = 0; q < subs; q++) {
            const u32 *p = raw[r];
            u32 at = skew + 17 * q, to = at + 1 + 4 * k;
            float a = e8m0_half((p[at >> 2] >> (8 * (at & 3))) & 255);
            u32 w = __funnelshift_r(p[to >> 2], p[(to >> 2) + 1], 8 * (to & 3));
            u32 w0 = mxfp4_bytes(w & 0x0F0F0F0F), w1 = mxfp4_bytes((w >> 4) & 0x0F0F0F0F);
#pragma unroll
            for (u32 v = 0; v < U / 8; v++) {
                if (v >= nv) continue;
                u32 u = 8 * v + 2 * k;
                int c0 = 0, c1 = 0;
                mma8(w0, xw[q][8 * v + i][k], c0, c1);
                mma8(w1, xw[q][8 * v + i][4 + k], c0, c1);
                part[v][0] = fmaf(xd1[q][u], a * (float)c0, part[v][0]);
                part[v][1] = fmaf(xd1[q][u + 1], a * (float)c1, part[v][1]);
            }
        }
#pragma unroll
        for (u32 v = 0; v < U / 8; v++) acc[v][0] += part[v][0], acc[v][1] += part[v][1];
    }
    if (r >= nr) return;
    float bv = bias ? bias[(u64)(bid ? bid[z] : 0) * rows + r0 + r] : 0.0f;
    for (u32 v = 0; v < nv; v++)
        for (u32 e = 0; e < 2; e++) {
            u32 u = 8 * v + 2 * k + e;
            if (u < nt) y[(u64)(t0 + u) * rows + r0 + r] = acc[v][e] + bv;
        }
}
#endif

#define MMQ_N(name, TY, N)                                                                      \
    extern "C" __global__ void __launch_bounds__(256)                                           \
        name(const u8 *W, const u64 *wtab, const u32 *off, const signed char *xq,               \
             const float *xd, const int *xs, const u32 *idx, float *y, const float *bias,       \
             const u32 *bid, u32 rows, u32 cols, u32 row_bytes, u32 ntok) {                     \
        mmq_body<TY, N>(W, wtab, off, xq, xd, xs, idx, y, bias, bid, rows, cols, row_bytes,     \
                        ntok);                                                                  \
    }
#define MMQ(name, TY) MMQ_N(name, TY, NT) MMQ_N(name##_4, TY, 4) MMQ_N(name##_1, TY, 1)

MMQ(mmq_q8_0, T_Q8_0)
MMQ(mmq_q4_0, T_Q4_0)
MMQ(mmq_q5_0, T_Q5_0)
MMQ(mmq_iq4_nl, T_IQ4NL)
MMQ(mmq_mxfp4, T_MXFP4)
MMQ(mmq_q6_k, T_Q6K)
MMQ(mmq_q4_1, T_Q4_1)
MMQ(mmq_q5_1, T_Q5_1)
MMQ(mmq_iq4_xs, T_IQ4XS)
MMQ(mmq_q5_k, T_Q5K)

// ---------- Q4_K integer kernels ----------
// x has one scale per 256 values (quant_q8, coarse), so over a super-block of 8
// subs a product is integers to its end: d * sum(ls * dot) - dmin *
// sum(lm * bsum). Both kernels add the super-blocks in order with the same
// float operations, so an expert's result does not depend on which ran.

struct Q4Sub {
    int w[8], ls, lm;
    float d, dmin;
};
// Sub `s` of a row: its 32 nibbles, 6-bit scale and minimum, and the
// super-block's two scales. 16-byte loads: all are aligned.
__device__ __forceinline__ void q4k_sub(const u8 *row, u32 s, Q4Sub &o) {
    const u8 *b = row + 144 * (s / 8);
    u32 i = s % 8, j = 8 * (i & 3);
    uint4 h = *(const uint4 *)b;
    u32 h0 = h.x;
    o.d = h2f((const u8 *)&h0), o.dmin = h2f((const u8 *)&h0 + 2);
    // The scale bytes q[i & 3], q[(i & 3) + 4] and q[(i & 3) + 8].
    u32 a = (h.y >> j) & 255, c = (h.z >> j) & 255, e = (h.w >> j) & 255;
    if (i < 4) {
        o.ls = a & 63, o.lm = c & 63;
    } else {
        o.ls = (e & 0xF) | ((a >> 6) << 4), o.lm = (e >> 4) | ((c >> 6) << 4);
    }
    const uint4 *p = (const uint4 *)(b + 16 + 32 * (i / 2));
    uint4 l = p[0], r = p[1];
    u32 n = 4 * (i & 1), m = 0x0F0F0F0F;
    o.w[0] = (l.x >> n) & m, o.w[1] = (l.y >> n) & m, o.w[2] = (l.z >> n) & m;
    o.w[3] = (l.w >> n) & m, o.w[4] = (r.x >> n) & m, o.w[5] = (r.y >> n) & m;
    o.w[6] = (r.z >> n) & m, o.w[7] = (r.w >> n) & m;
}

// As mmq_body: a warp takes QR rows; its lanes are 8 subs of 4 super-blocks.
template <int N>
__device__ __forceinline__ void q4k_body(const u8 *W, const u64 *wtab, const u32 *off,
                                         const signed char *xq, const float *xd, const int *xs,
                                         const u32 *idx, float *y, const float *bias,
                                         const u32 *bid, u32 rows, u32 cols, u32 row_bytes,
                                         u32 ntok) {
    constexpr u32 QR = N == 4 ? 4 : 2; // rows per warp
    u32 z = blockIdx.z;
    if (wtab) W = (const u8 *)wtab[z];
    u32 u0 = off ? off[z] : 0, u1 = off ? off[z + 1] : ntok;
    u32 t0 = u0 + blockIdx.y * N;
    if (t0 >= u1) return;
    u32 nt = min((u32)N, u1 - t0);
    u32 lane = threadIdx.x & 31, r0 = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * QR;
    if (r0 >= rows) return;
    u32 nsub = cols / 32, nsb = nsub / 8;
    u32 xr[N];
#pragma unroll
    for (u32 k = 0; k < N; k++) {
        u32 u = t0 + min(k, nt - 1);
        xr[k] = idx ? idx[u] : u;
    }
    float acc[QR][N];
#pragma unroll
    for (u32 r = 0; r < QR; r++)
#pragma unroll
        for (u32 k = 0; k < N; k++) acc[r][k] = 0.0f;
    for (u32 sb0 = 0; sb0 < nsb; sb0 += 4) {
        u32 sb = sb0 + lane / 8, s = 8 * sb + (lane & 7);
        bool on = sb < nsb;
        int4 xa[N], xb[N];
        float xsc[N];
        int bs[N];
#pragma unroll
        for (u32 k = 0; k < N; k++) {
            xsc[k] = 0.0f, bs[k] = 0;
            if (on && k < nt) {
                const int4 *p = (const int4 *)(xq + (u64)xr[k] * cols + 32 * s);
                xa[k] = p[0];
                xb[k] = p[1];
                xsc[k] = xd[(u64)xr[k] * nsub + s];
                bs[k] = xs[(u64)xr[k] * nsub + s];
            }
        }
#pragma unroll
        for (u32 r = 0; r < QR; r++) {
            Q4Sub w;
            bool row = on && r0 + r < rows;
            if (row) q4k_sub(W + (u64)(r0 + r) * row_bytes, s, w);
#pragma unroll
            for (u32 k = 0; k < N; k++) {
                int i1 = 0, i2 = 0;
                if (row && k < nt) {
                    int c = __dp4a(w.w[0], xa[k].x, 0);
                    c = __dp4a(w.w[1], xa[k].y, c);
                    c = __dp4a(w.w[2], xa[k].z, c);
                    c = __dp4a(w.w[3], xa[k].w, c);
                    c = __dp4a(w.w[4], xb[k].x, c);
                    c = __dp4a(w.w[5], xb[k].y, c);
                    c = __dp4a(w.w[6], xb[k].z, c);
                    c = __dp4a(w.w[7], xb[k].w, c);
                    i1 = w.ls * c, i2 = w.lm * bs[k];
                }
#pragma unroll
                for (u32 o2 = 4; o2 > 0; o2 >>= 1) {
                    i1 += __shfl_xor_sync(0xffffffffu, i1, o2);
                    i2 += __shfl_xor_sync(0xffffffffu, i2, o2);
                }
                float t = row ? fmaf(w.d, (float)i1, -(w.dmin * (float)i2)) : 0.0f;
#pragma unroll
                for (u32 j = 0; j < 4; j++) {
                    float a = __shfl_sync(0xffffffffu, xsc[k], 8 * j);
                    float v = __shfl_sync(0xffffffffu, t, 8 * j);
                    if (sb0 + j < nsb) acc[r][k] = fmaf(a, v, acc[r][k]);
                }
            }
        }
    }
    if (lane == 0)
        for (u32 r = 0; r < QR && r0 + r < rows; r++) {
            float b = bias ? bias[(u64)(bid ? bid[z] : 0) * rows + r0 + r] : 0.0f;
            for (u32 k = 0; k < nt; k++) y[(u64)(t0 + k) * rows + r0 + r] = acc[r][k] + b;
        }
}

#define Q4K_N(name, N)                                                                          \
    extern "C" __global__ void __launch_bounds__(256) name(Q4K_ARGS) {                          \
        q4k_body<N>(W, wtab, off, xq, xd, xs, idx, y, bias, bid, rows, cols, row_bytes, ntok);  \
    }
Q4K_N(mmq_q4_k, NT)
Q4K_N(mmq_q4_k_4, 4)
Q4K_N(mmq_q4_k_1, 1)

#if __CUDA_ARCH__ >= 750
// As mmq_tile. User groups past the last user are skipped.
// U users a block, 64 or 128: the weights are unpacked once for all of them.
template <int U> __device__ __forceinline__ void q4k_tile(Q4K_ARGS) {
    // A round's words of each row's super-block: 4 of the header, then 16 of
    // nibbles, loaded across rows so that a warp's reads are contiguous.
    __shared__ u32 raw[64][20], xw[4][U][8];
    __shared__ int bs[4][U];
    __shared__ float xsc[U];
    u32 z = blockIdx.z;
    if (wtab) W = (const u8 *)wtab[z];
    u32 u0 = off ? off[z] : 0, u1 = off ? off[z + 1] : ntok;
    u32 t0 = u0 + blockIdx.y * U, r0 = blockIdx.x * 64;
    if (t0 >= u1) return;
    u32 nt = min((u32)U, u1 - t0), nr = min(64u, rows - r0), nsub = cols / 32, nv = (nt + 7) / 8;
    u32 t = threadIdx.x, lane = t & 31, wr = (t >> 5) * 8;
    // A thread loads for user t / 4 of each 64, and the scales of user t % 64.
    u64 x_at[U / 64], s_at[U / 64];
    for (u32 n = 0; n < U / 64; n++) {
        u32 ux = t0 + min(64 * n + (t >> 2), nt - 1), us = t0 + min(64 * n + (t & 63), nt - 1);
        x_at[n] = (u64)(idx ? idx[ux] : ux) * cols, s_at[n] = (u64)(idx ? idx[us] : us) * nsub;
    }
    u32 i = lane >> 2, k = lane & 3, r = wr + i;
    float acc[U / 8][2] = {};
    for (u32 s0 = 0; s0 < nsub; s0 += 8) {
        int i1[U / 8][2] = {}, i2[U / 8][2] = {};
        for (u32 h = s0; h < s0 + 8; h += 4) {
            __syncthreads();
            u32 hb = h & 7;
            for (u32 n = t; n < 64 * 20; n += 256) {
                u32 row = n / 20, w = n % 20;
                const u8 *b = W + (u64)(r0 + min(row, nr - 1)) * row_bytes + 144 * (h / 8);
                // Subs 4-7 take the second 16 words of nibbles.
                raw[row][w] = *(const u32 *)(b + 4 * (w < 4 ? w : w + 4 * hb));
            }
#pragma unroll
            for (u32 q = 0; q < 4; q++) {
#pragma unroll
                for (u32 n = 0; n < U / 64; n++) {
                    const u32 *px = (const u32 *)(xq + x_at[n] + 32 * (h + q)) + 2 * (t & 3);
                    u32 to = 64 * n + (t >> 2);
                    xw[q][to][2 * (t & 3)] = px[0], xw[q][to][2 * (t & 3) + 1] = px[1];
                    if (t < 64) bs[q][64 * n + t] = xs[s_at[n] + h + q];
                }
            }
            if (t < 64 && h == s0)
                for (u32 n = 0; n < U / 64; n++) xsc[64 * n + t] = xd[s_at[n] + s0];
            __syncthreads();
            for (u32 q = 0; q < 4; q++) {
                // As q4k_sub, for sub hb + q.
                u32 h1 = raw[r][1], h2 = raw[r][2], h3 = raw[r][3], sh = 8 * q;
                u32 a = (h1 >> sh) & 255, c = (h2 >> sh) & 255, e = (h3 >> sh) & 255;
                int la = hb ? (e & 0xF) | ((a >> 6) << 4) : a & 63;
                int ma = hb ? (e >> 4) | ((c >> 6) << 4) : c & 63;
                u32 at = 4 + 8 * (q / 2) + k, nib = 4 * (q & 1);
                u32 w0 = (raw[r][at] >> nib) & 0x0F0F0F0F;
                u32 w1 = (raw[r][at + 4] >> nib) & 0x0F0F0F0F;
#pragma unroll
                for (u32 v = 0; v < U / 8; v++) {
                    if (v >= nv) continue;
                    int c0 = 0, c1 = 0;
                    mma8(w0, xw[q][8 * v + i][k], c0, c1);
                    mma8(w1, xw[q][8 * v + i][4 + k], c0, c1);
                    u32 u = 8 * v + 2 * k;
                    i1[v][0] += la * c0, i1[v][1] += la * c1;
                    i2[v][0] += ma * bs[q][u], i2[v][1] += ma * bs[q][u + 1];
                }
            }
        }
        u32 h0 = raw[r][0];
        float d = h2f((const u8 *)&h0), dmin = h2f((const u8 *)&h0 + 2);
#pragma unroll
        for (u32 v = 0; v < U / 8; v++)
#pragma unroll
            for (u32 e = 0; e < 2; e++) {
                float term = fmaf(d, (float)i1[v][e], -(dmin * (float)i2[v][e]));
                acc[v][e] = fmaf(xsc[8 * v + 2 * k + e], term, acc[v][e]);
            }
    }
    if ((lane >> 2) + wr >= nr) return;
    float bv = bias ? bias[(u64)(bid ? bid[z] : 0) * rows + r0 + r] : 0.0f;
    for (u32 v = 0; v < U / 8; v++)
        for (u32 e = 0; e < 2; e++) {
            u32 u = 8 * v + 2 * (lane & 3) + e;
            if (u < nt) y[(u64)(t0 + u) * rows + r0 + r] = acc[v][e] + bv;
        }
}
extern "C" __global__ void __launch_bounds__(256) mmq_q4_k_t(Q4K_ARGS) {
    q4k_tile<64>(W, wtab, off, xq, xd, xs, idx, y, bias, bid, rows, cols, row_bytes, ntok);
}
extern "C" __global__ void __launch_bounds__(256, 2) mmq_q4_k_t128(Q4K_ARGS) {
    q4k_tile<128>(W, wtab, off, xq, xd, xs, idx, y, bias, bid, rows, cols, row_bytes, ntok);
}
#endif

// ---------- shared ops (model-independent; see src/model/ops.rs) ----------
// One thread per value unless said otherwise; 1-D kernels use 256 threads.

// Sum over the block (a multiple of 32 threads, up to 1024); every thread gets it.
__device__ __forceinline__ float block_sum(float v, float *tmp) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    u32 nw = (blockDim.x + 31) / 32;
    __syncthreads();
    if ((threadIdx.x & 31) == 0) tmp[threadIdx.x / 32] = v;
    __syncthreads();
    float s = 0.0f;
    for (u32 i = 0; i < nw; i++) s += tmp[i];
    return s;
}

// 1 + e^-x, `e` as a fixed polynomial with every fma written out: the CPU
// computes it the same, bit for bit (split.rs, `silu_den`).
__device__ __forceinline__ float silu_den(float x) {
    x = fminf(fmaxf(-x, -87.0f), 88.0f);
    float k = floorf(fmaf(x, 1.4426950408889634f, 0.5f));
    float r = fmaf(k, -0.6933594f, x);
    r = fmaf(k, 2.1219444e-4f, r);
    float p = fmaf(r, 1.0f / 720.0f, 1.0f / 120.0f);
    p = fmaf(p, r, 1.0f / 24.0f);
    p = fmaf(p, r, 1.0f / 6.0f);
    p = fmaf(p, r, 0.5f);
    p = fmaf(p, r, 1.0f);
    p = fmaf(p, r, 1.0f);
    return fmaf(p, __uint_as_float((u32)((int)k + 127) << 23), 1.0f);
}

// g[i] = silu(g[i]) * u[i]
extern "C" __global__ void swiglu(float *g, const float *u, u32 n) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = g[i];
    g[i] = x / silu_den(x) * u[i];
}

// gpt-oss SwiGLU: g = min(g, lim); u = clamp(u, -lim, lim);
// g[i] = g * sigmoid(alpha * g) * (u + 1).
extern "C" __global__ void swiglu_oai(float *g, const float *u, u32 n, float alpha, float lim) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = fminf(g[i], lim);
    g[i] = x / (1.0f + expf(-alpha * x)) * (fminf(fmaxf(u[i], -lim), lim) + 1.0f);
}

// RMSNorm of groups: group g of token t is x[t*xs + g*xg ..][0..n), written to
// y[t*ys + g*yg ..], times w[(g*n + i) % wl]. Grid (groups, tokens).
extern "C" __global__ void rms_norm(const float *x, float *y, const float *w, u32 n, u32 xs,
                                    u32 xg, u32 ys, u32 yg, u32 wl, float eps) {
    __shared__ float tmp[32];
    const float *xr = x + (u64)blockIdx.y * xs + blockIdx.x * xg;
    float *yr = y + (u64)blockIdx.y * ys + blockIdx.x * yg;
    float s = 0.0f;
    for (u32 i = threadIdx.x; i < n; i += blockDim.x) s += xr[i] * xr[i];
    s = block_sum(s, tmp);
    float k = 1.0f / sqrtf(s / n + eps);
    for (u32 i = threadIdx.x; i < n; i += blockDim.x) yr[i] = xr[i] * k * w[(blockIdx.x * n + i) % wl];
}

// y[t][i] += x[sel[t] * xs + i] (sel: identity unless use_sel); xs = 0
// broadcasts one row (a bias). Grid (n / 256, T).
extern "C" __global__ void add_rows(float *y, const float *x, const u32 *sel, u32 n, u32 xs,
                                    u32 use_sel) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    u32 r = use_sel ? sel[blockIdx.y] : blockIdx.y;
    y[(u64)blockIdx.y * n + i] += x[(u64)r * xs + i];
}

// The MTP block's `eh_proj` inputs, a row per token and stream: the token's
// normed embedding `e`, then the stream's part of `h`. Grid (2 d / block, rows).
extern "C" __global__ void mtp_cat(const float *e, const float *h, float *y, u32 d, u32 hc) {
    u32 r = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2 * d) return;
    y[(u64)r * 2 * d + i] = i < d ? e[(u64)(r / hc) * d + i] : h[(u64)r * d + i - d];
}

// Concatenate rows: y[t] = [a[t] (ra), b[t] (rb)]. Grid ((ra + rb) / 256, T).
extern "C" __global__ void cat_rows(const float *a, const float *b, float *y, u32 ra, u32 rb) {
    u32 r = ra + rb, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= r) return;
    y[(u64)blockIdx.y * r + i] =
        i < ra ? a[(u64)blockIdx.y * ra + i] : b[(u64)blockIdx.y * rb + (i - ra)];
}

// NEOX RoPE in place on the first `dims` features of each head, at position
// pos0 + t; with YaRN when factor > 0 (as ggml's rope_yarn, ext_factor 1).
// Head h of token t starts at x[t*xs + h*hd]. Grid (1, heads, T); dims / 2 threads.
extern "C" __global__ void rope(float *x, u32 hd, u32 xs, u32 dims, float base, u32 pos0,
                                float factor, float orig_ctx, float beta_fast,
                                float beta_slow) {
    u32 half_ = dims / 2, i = threadIdx.x;
    if (i >= half_) return;
    float pos = (float)(pos0 + blockIdx.z);
    float ext = pos * powf(base, -(2.0f * i) / (float)dims);
    float theta = ext, msc = 1.0f;
    if (factor > 0.0f) {
        float fs = 1.0f / factor;
        float lo = fmaxf(0.0f, floorf((float)dims * logf(orig_ctx / (beta_fast * 2.0f * PI_F)) /
                                      (2.0f * logf(base))));
        float hi = fminf((float)dims - 1.0f,
                         ceilf((float)dims * logf(orig_ctx / (beta_slow * 2.0f * PI_F)) /
                               (2.0f * logf(base))));
        float ramp = 1.0f - fminf(fmaxf(((float)i - lo) / fmaxf(hi - lo, 0.001f), 0.0f), 1.0f);
        theta = fs * ext * (1.0f - ramp) + ext * ramp;
        msc = 1.0f + 0.1f * logf(1.0f / fs);
    }
    float s, c;
    sincosf(theta, &s, &c);
    s *= msc;
    c *= msc;
    float *h = x + (u64)blockIdx.z * xs + blockIdx.y * hd;
    float a = h[i], b = h[i + half_];
    h[i] = a * c - b * s;
    h[i + half_] = a * s + b * c;
}

// The indexer's scores for token t and SCORES blocks of keys from
// blockIdx.y * SCORES on: per head max(0, dot) with the block's pooled key.
// Grid (T, ceil(blocks / SCORES)); a warp to each block of keys.
constexpr u32 SCORES = 32;
extern "C" __global__ void index_score(const float *q, const float *B, const u32 *plan,
                                       float *score, u32 nh, u32 hd, u32 most) {
    __shared__ float qs[1024];
    u32 t = blockIdx.x, tid = threadIdx.x, nt = blockDim.x, lane = tid & 31;
    u32 n = plan[3 * t + 1], j = blockIdx.y * SCORES + tid / 32;
    for (u32 i = tid; i < nh * hd; i += nt) qs[i] = q[(u64)t * nh * hd + i];
    __syncthreads();
    if (j >= n) return;
    // The lanes side by side along the key (hd <= 128, a multiple of 4), so
    // that the loads coalesce.
    float4 v = {0.0f, 0.0f, 0.0f, 0.0f};
    if (4 * lane < hd) v = *(const float4 *)(B + (u64)j * hd + 4 * lane);
    float sum = 0.0f;
    for (u32 h = 0; h < nh; h++) {
        float a = 0.0f;
        if (4 * lane < hd) {
            const float *qh = qs + h * hd + 4 * lane;
            a = qh[0] * v.x + qh[1] * v.y + qh[2] * v.z + qh[3] * v.w;
        }
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
        sum += fmaxf(a, 0.0f);
    }
    if (lane == 0) score[(u64)t * most + j] = sum / sqrtf((float)hd);
}

// The indexer's choice for token t: keep the k best of the complete blocks of
// r keys (index_score) and list their positions,
// then those past the last block. plan[3t] = (where the list begins, blocks,
// k). Grid (ceil(most / 32), T), 32 threads.
extern "C" __global__ void index_select(const u32 *plan, const float *score, u32 *sel, u32 r,
                                        u32 pos0, u32 most) {
    u32 t = blockIdx.y, lane = threadIdx.x, j = 32 * blockIdx.x + lane;
    u32 off = plan[3 * t], n = plan[3 * t + 1], k = plan[3 * t + 2];
    const float *s = score + (u64)t * most;
    u32 fours = n & ~3u;
    // ponytail: rank by comparing all pairs, blocks^2 work spread over the SMs
    // (a warp for 32 blocks; its lanes load the same scores); a sort if
    // contexts get long enough for that to show.
    if (j < n) {
        float v = s[j];
        u32 rank = 0;
        for (u32 i = 0; i < fours; i += 4) {
            float4 x = *(const float4 *)(s + i);
            rank += (x.x > v || (x.x == v && i < j)) + (x.y > v || (x.y == v && i + 1 < j)) +
                    (x.z > v || (x.z == v && i + 2 < j)) + (x.w > v || (x.w == v && i + 3 < j));
        }
        for (u32 i = fours; i < n; i++) rank += s[i] > v || (s[i] == v && i < j);
        // The kept blocks are listed best first: a block's rank is its place.
        if (rank < k)
            for (u32 e = 0; e < r; e++) sel[off + rank * r + e] = j * r + e;
    }
    if (blockIdx.x == 0)
        for (u32 e = lane; n * r + e < pos0 + t + 1; e += 32) sel[off + k * r + e] = n * r + e;
}

// Causal attention for one (head h, token t), keys lo ..= pos0 + t with
// lo = pos0 + t + 1 - window when window > 0; online softmax in blocks. With
// use_sink, sinks[h] is one more logit with no value. q, out: [t][nh*hd];
// K, V: [pos][nkv*hd]. Grid (nh, T); max(hd, 32) threads rounded to 32, hd <= 256.
extern "C" __global__ void attn(const float *q, const u16 *K, const u16 *V, float *out,
                                const float *sinks, u32 hd, u32 nh, u32 nkv, u32 pos0,
                                u32 window, u32 use_sink, float scale) {
    __shared__ float qs[256];
    __shared__ float sc[1024];
    __shared__ float tmp[32];
    u32 tid = threadIdx.x, ntg = blockDim.x, nw = (ntg + 31) / 32;
    u32 h = blockIdx.x, t = blockIdx.y, g = h / (nh / nkv);
    for (u32 i = tid; i < hd; i += ntg) qs[i] = q[((u64)t * nh + h) * hd + i];
    u32 end = pos0 + t + 1;
    u32 lo = (window > 0 && end > window) ? end - window : 0;
    float m = use_sink ? sinks[h] : NEG_INF;
    float sum = use_sink ? 1.0f : 0.0f, acc = 0.0f;
    for (u32 b = lo; b < end; b += ntg) {
        __syncthreads();
        u32 j = b + tid;
        float s = NEG_INF;
        if (j < end) {
            const u16 *kr = K + ((u64)j * nkv + g) * hd;
            float a = 0.0f;
            for (u32 i = 0; i < hd; i++) a += qs[i] * half_f32(kr[i]);
            s = a * scale;
        }
        float bm = s;
        for (int o = 16; o > 0; o >>= 1) bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, o));
        if ((tid & 31) == 0) tmp[tid / 32] = bm;
        __syncthreads();
        bm = NEG_INF;
        for (u32 i = 0; i < nw; i++) bm = fmaxf(bm, tmp[i]);
        float mn = fmaxf(m, bm);
        float pj = j < end ? expf(s - mn) : 0.0f;
        sc[tid] = pj;
        float ps = block_sum(pj, tmp);
        float r = expf(m - mn);
        sum = sum * r + ps;
        acc *= r;
        m = mn;
        u32 nb = min(ntg, end - b);
        if (tid < hd)
            for (u32 jj = 0; jj < nb; jj++) acc += sc[jj] * half_f32(V[((u64)(b + jj) * nkv + g) * hd + tid]);
    }
    if (tid < hd) out[((u64)t * nh + h) * hd + tid] = acc / sum;
}

// h[t][i] += sum_k wt[t*topk+k] * E[row[t*topk+k]][i]. Grid (d / 256, T).
extern "C" __global__ void moe_sum(float *h, const float *E, const u32 *row, const float *wt,
                                   u32 d, u32 topk) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= d) return;
    float y = 0.0f;
    for (u32 k = 0; k < topk; k++) {
        u32 j = blockIdx.y * topk + k;
        y += E[(u64)row[j] * d + i] * wt[j];
    }
    h[(u64)blockIdx.y * d + i] += y;
}

// ---------- DeltaNet (Qwen4 linear attention), as the Metal kernels ----------

__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// The PLE layer, per token t and stream s (grid (hc, T); hd = d is a multiple
// of the block): gate the token's n-gram value by sigmoid of the signed root of
// its query-key product, both RMS-normed; leave it in gated, and RMS-normed in
// rows (the conv's input).
extern "C" __global__ void ple_gate(const float *h, const float *keys, const float *values,
                                    const float *nk, const float *nq, const float *nc,
                                    float *gated, float *rows, u32 d, u32 hc, float eps) {
    __shared__ float tmp[32];
    u32 s = blockIdx.x, t = blockIdx.y, nt = blockDim.x, tid = threadIdx.x;
    u64 at = ((u64)t * hc + s) * d;
    float kk = 0.0f, qq = 0.0f, kq = 0.0f;
    for (u32 i = tid; i < d; i += nt) {
        float k = keys[at + i], q = h[at + i];
        kk += k * k;
        qq += q * q;
        kq += (k * nk[s * d + i]) * (q * nq[s * d + i]);
    }
    kk = block_sum(kk, tmp);
    qq = block_sum(qq, tmp);
    kq = block_sum(kq, tmp);
    float g = kq / (sqrtf(kk / (float)d + eps) * sqrtf(qq / (float)d + eps)) / sqrtf((float)d);
    g = sigm(copysignf(sqrtf(fmaxf(fabsf(g), 1e-6f)), g));
    float gg = 0.0f;
    for (u32 i = tid; i < d; i += nt) {
        float v = g * values[(u64)t * d + i];  // one value for all streams
        gated[at + i] = v;
        gg += v * v;
    }
    gg = block_sum(gg, tmp);
    float r = 1.0f / sqrtf(gg / (float)d + eps);
    for (u32 i = tid; i < d; i += nt) rows[at + i] = gated[at + i] * r * nc[s * d + i];
}

// h[t][c] += gated[t][c] + silu(sum_k w[c, k] * rows[t + k*n][c]): rows holds
// (K-1)*n earlier rows, then the batch's. Grid over t * C.
extern "C" __global__ void ple_conv(float *h, const float *gated, const float *rows,
                                    const float *w, u32 C, u32 n, u32 K, u32 total) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    u32 t = i / C, c = i % C;
    float s = 0.0f;
    for (u32 k = 0; k < K; k++) s += w[c * K + k] * rows[(u64)(t + k * n) * C + c];
    h[i] += gated[i] + s / (1.0f + expf(-s));
}

// dn_conv for a long chunk, T >= K: one thread per value of co, and the state
// is left for the caller to take from the last rows of x. Grid (C * T / 256).
extern "C" __global__ void dn_conv_long(const float *x, float *co, const float *state,
                                        const float *w, u32 C, u32 xs, u32 K, u32 T) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= C * T) return;
    u32 t = i / C, ch = i % C;
    float s = 0.0f;
    for (u32 j = 0; j < K; j++) {
        float v = t + j + 1 >= K ? x[(u64)(t + j + 1 - K) * xs + ch] : state[(t + j) * C + ch];
        s += w[ch * K + j] * v;
    }
    co[(u64)t * C + ch] = s * sigm(s);
}

// Causal depthwise conv over [state (K-1 rows), x], silu; one thread per
// channel, sequential in the T tokens. x rows are xs apart. state is updated.
extern "C" __global__ void dn_conv(const float *x, float *co, float *state, const float *w, u32 C,
                                   u32 xs, u32 K, u32 T) {
    u32 ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= C) return;
    float st[8];
    for (u32 j = 0; j + 1 < K; j++) st[j] = state[j * C + ch];
    for (u32 t = 0; t < T; t++) {
        float xv = x[(u64)t * xs + ch];
        float s = w[ch * K + K - 1] * xv;
        for (u32 j = 0; j + 1 < K; j++) s += w[ch * K + j] * st[j];
        co[(u64)t * C + ch] = s * sigm(s);
        for (u32 j = 0; j + 2 < K; j++) st[j] = st[j + 1];
        st[K - 2] = xv;
    }
    for (u32 j = 0; j + 1 < K; j++) state[j * C + ch] = st[j];
}

// L2-normalise each q and k head of every token (grid (2 nk, T)); q heads also
// take qscale.
extern "C" __global__ void dn_l2(float *co, u32 nk, u32 dk, u32 C, float qscale, float eps) {
    __shared__ float tmp[32];
    float *v = co + (u64)blockIdx.y * C + blockIdx.x * dk;
    float s = 0.0f;
    for (u32 i = threadIdx.x; i < dk; i += blockDim.x) s += v[i] * v[i];
    s = block_sum(s, tmp);
    float k = rsqrtf(s + eps) * (blockIdx.x < nk ? qscale : 1.0f);
    for (u32 i = threadIdx.x; i < dk; i += blockDim.x) v[i] *= k;
}

// The gated delta rule: one warp per state row (hv, i), each lane dk/32
// values of it; sequential in the T tokens. o is [T][nv][dv].
extern "C" __global__ void dn_rec(const float *co, const float *ba, float *ssm, float *o,
                                  const float *ssm_a, const float *dt_bias, u32 nk, u32 nv, u32 dk,
                                  u32 dv, u32 C, u32 T, float *hist) {
    u32 r = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (r >= nv * dv) return;
    u32 hv = r / dv, i = r % dv, kh = hv % nk, key_dim = nk * dk;
    u32 per = dk / 32;
    float row[8];
    float *srow = ssm + (u64)hv * dv * dk + i * dk + lane * per;
    for (u32 j = 0; j < per; j++) row[j] = srow[j];
    for (u32 t = 0; t < T; t++) {
        const float *c = co + (u64)t * C;
        const float *q = c + kh * dk + lane * per;
        const float *k = c + key_dim + kh * dk + lane * per;
        float v = c[2 * key_dim + hv * dv + i];
        float b = ba[t * 2 * nv + hv], a = ba[t * 2 * nv + nv + hv];
        float x = a + dt_bias[hv];
        float sp = x > 20.0f ? x : logf(1.0f + expf(x));
        float g = expf(ssm_a[hv] * sp), beta = sigm(b);
        float kd = 0.0f;
        for (u32 j = 0; j < per; j++) {
            row[j] *= g;
            kd += row[j] * k[j];
        }
        float delta = (v - warp_sum(kd)) * beta;
        float qd = 0.0f;
        for (u32 j = 0; j < per; j++) {
            row[j] += k[j] * delta;
            qd += row[j] * q[j];
        }
        qd = warp_sum(qd);
        if (lane == 0) o[(u64)t * nv * dv + hv * dv + i] = qd;
        // The state after each token but the last, to undo a batch.
        if (hist && t + 1 < T)
            for (u32 j = 0; j < per; j++)
                hist[((u64)t * nv * dv + r) * dk + lane * per + j] = row[j];
    }
    for (u32 j = 0; j < per; j++) srow[j] = row[j];
}

// Per token and value head, the recurrence's decay at gb[t * nv + hv] and its
// gate nv * T further. Grid (nv * T / 256).
extern "C" __global__ void dn_gates(const float *ba, const float *ssm_a, const float *dt_bias,
                                    float *gb, u32 nv, u32 T) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nv * T) return;
    u32 t = i / nv, hv = i % nv;
    const float *p = ba + (u64)t * 2 * nv;
    float x = p[nv + hv] + dt_bias[hv];
    float sp = x > 20.0f ? x : logf(1.0f + expf(x));
    gb[i] = expf(ssm_a[hv] * sp);
    gb[(u64)nv * T + i] = sigm(p[hv]);
}

// dn_rec for a long chunk, with dk = 128 and dv a multiple of 64. A row that
// loads its q, k, v and gates each token waits on those loads, so a block takes
// 64 rows of one head and stages TILE tokens of them in shared memory: the rows
// then run from there. A row's 128 states are 8 each in 16 lanes; a thread holds
// 4 rows. Grid (nv * dv / 64), 256 threads.
extern "C" __global__ void dn_rec_tile(const float *co, const float *gb, float *ssm, float *o,
                                       u32 nk, u32 nv, u32 dv, u32 C, u32 T) {
    constexpr u32 TILE = 16, DK = 128, PER = 8, M = 4;
    __shared__ __align__(16) float qk[TILE][2 * DK];
    __shared__ float vs[TILE][64], gs[TILE], bs[TILE];
    u32 tid = threadIdx.x, lane = tid & 15, g4 = (tid >> 4) * M;
    u32 per_head = dv / 64, hv = blockIdx.x / per_head, i0 = (blockIdx.x % per_head) * 64;
    u32 kh = hv % nk, key_dim = nk * DK;
    float row[M][PER];
    float *srow = ssm + ((u64)hv * dv + i0 + g4) * DK + lane * PER;
#pragma unroll
    for (u32 m = 0; m < M; m++)
#pragma unroll
        for (u32 j = 0; j < PER; j++) row[m][j] = srow[m * DK + j];
    for (u32 t0 = 0; t0 < T; t0 += TILE) {
        u32 n = min(TILE, T - t0);
        __syncthreads();
        const float *q = co + (u64)t0 * C + kh * DK + (tid & (DK - 1)) + (tid / DK) * key_dim;
#pragma unroll
        for (u32 s = 0; s < TILE; s++)
            if (s < n) qk[s][tid] = q[(u64)s * C];
        if (tid < 64) {
            const float *v = co + (u64)t0 * C + 2 * key_dim + hv * dv + i0 + tid;
#pragma unroll
            for (u32 s = 0; s < TILE; s++)
                if (s < n) vs[s][tid] = v[(u64)s * C];
        }
        if (tid < n) {
            u64 at = (u64)(t0 + tid) * nv + hv;
            gs[tid] = gb[at];
            bs[tid] = gb[(u64)nv * T + at];
        }
        __syncthreads();
        for (u32 s = 0; s < n; s++) {
            float g = gs[s], beta = bs[s], qv[PER], kv[PER], kd[M], qd[M];
#pragma unroll
            for (u32 j = 0; j < PER; j += 4) {
                float4 a = *(const float4 *)&qk[s][lane * PER + j];
                float4 b = *(const float4 *)&qk[s][DK + lane * PER + j];
                qv[j] = a.x, qv[j + 1] = a.y, qv[j + 2] = a.z, qv[j + 3] = a.w;
                kv[j] = b.x, kv[j + 1] = b.y, kv[j + 2] = b.z, kv[j + 3] = b.w;
            }
#pragma unroll
            for (u32 m = 0; m < M; m++) {
                float a = 0.0f;
#pragma unroll
                for (u32 j = 0; j < PER; j++) {
                    row[m][j] *= g;
                    a += row[m][j] * kv[j];
                }
                kd[m] = a;
            }
#pragma unroll
            for (u32 o2 = 8; o2 > 0; o2 >>= 1)
#pragma unroll
                for (u32 m = 0; m < M; m++) kd[m] += __shfl_xor_sync(0xffffffffu, kd[m], o2);
#pragma unroll
            for (u32 m = 0; m < M; m++) {
                float delta = (vs[s][g4 + m] - kd[m]) * beta, a = 0.0f;
#pragma unroll
                for (u32 j = 0; j < PER; j++) {
                    row[m][j] += kv[j] * delta;
                    a += row[m][j] * qv[j];
                }
                qd[m] = a;
            }
#pragma unroll
            for (u32 o2 = 8; o2 > 0; o2 >>= 1)
#pragma unroll
                for (u32 m = 0; m < M; m++) qd[m] += __shfl_xor_sync(0xffffffffu, qd[m], o2);
            if (lane == 0) {
                float *to = o + (u64)(t0 + s) * nv * dv + hv * dv + i0 + g4;
#pragma unroll
                for (u32 m = 0; m < M; m++) to[m] = qd[m];
            }
        }
    }
#pragma unroll
    for (u32 m = 0; m < M; m++)
#pragma unroll
        for (u32 j = 0; j < PER; j++) srow[m * DK + j] = row[m][j];
}

// RMS norm of each value head (grid (nv, T)), times w and sigmoid(z).
extern "C" __global__ void dn_out(float *o, const float *z, const float *w, u32 dv, u32 nv, u32 zs,
                                  float eps) {
    __shared__ float tmp[32];
    float *v = o + ((u64)blockIdx.y * nv + blockIdx.x) * dv;
    const float *zr = z + (u64)blockIdx.y * zs + blockIdx.x * dv;
    float s = 0.0f;
    for (u32 i = threadIdx.x; i < dv; i += blockDim.x) s += v[i] * v[i];
    s = block_sum(s, tmp);
    float k = rsqrtf(s / dv + eps);
    for (u32 i = threadIdx.x; i < dv; i += blockDim.x) v[i] = v[i] * k * w[i] * sigm(zr[i]);
}

// ---------- hyper-connections (Qwen4), as the Metal kernels ----------

// y[t][x] = silu(dn[t][x] / hc) for x < lr; grid (lr / 256, T).
extern "C" __global__ void hyper_silu(const float *dn, float *y, u32 lr, u32 dns, float hc) {
    u32 x = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (x >= lr) return;
    float v = dn[(u64)t * dns + x] / hc;
    y[(u64)t * lr + x] = v * sigm(v);
}

// y[t][x] = mean over streams s of sigmoid(w[t][s][x]) nrm[t][s][x]; grid (d / 256, T).
extern "C" __global__ void hyper_mix(const float *w, const float *nrm, float *y, u32 d, u32 hc) {
    u32 x = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (x >= d) return;
    u64 r = (u64)t * hc * d;
    float m = 0.0f;
    for (u32 s = 0; s < hc; s++) m += sigm(w[r + s * d + x]) * nrm[r + s * d + x] / (float)hc;
    y[(u64)t * d + x] = m;
}

// h[t][s*d+i] += y[t][i] * 2 sigmoid(dn[t][lr+s] / hc). Grid (d / 256, T).
extern "C" __global__ void inject(float *h, const float *y, const float *dn, u32 d, u32 hc, u32 lr,
                                  u32 dns) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (i >= d) return;
    float v = y[(u64)t * d + i];
    for (u32 s = 0; s < hc; s++) {
        float w = 2.0f * sigm(dn[(u64)t * dns + lr + s] / (float)hc);
        h[((u64)t * hc + s) * d + i] += v * w;
    }
}

// MoE output into the streams: y = sum_k wt[t][k] E[row[t][k]] + sigmoid(sg[t]) sh[t],
// then h[t][s*d+i] += y * 2 sigmoid(dn[t][lr+s] / hc). Grid (d / 256, T).
extern "C" __global__ void moe_inject(float *h, const float *E, const u32 *row, const float *wt,
                                      const float *sg, const float *sh, const float *dn, u32 d,
                                      u32 hc, u32 lr, u32 dns, u32 topk) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (i >= d) return;
    float y = 0.0f;
    for (u32 k = 0; k < topk; k++) {
        u32 j = t * topk + k;
        y += E[(u64)row[j] * d + i] * wt[j];
    }
    y += sigm(sg[t]) * sh[(u64)t * d + i];
    for (u32 s = 0; s < hc; s++) {
        float w = 2.0f * sigm(dn[(u64)t * dns + lr + s] / (float)hc);
        h[((u64)t * hc + s) * d + i] += y * w;
    }
}

// `inject` or `moe_inject` (y into the streams h) fused with the next RMSNorm
// of each stream: one block per (stream s, token t). moe = 0: y = Y[t];
// moe = 1: y = sum_k wt E[row] + sigmoid(sg[t]) sh[t]. Grid (hc, T).
extern "C" __global__ void inject_norm(float *h, const float *Y, const float *dn, u32 d, u32 hc,
                                       u32 lr, u32 dns, const float *nw, float *normed, float eps,
                                       u32 moe, const u32 *row, const float *wt, const float *sg,
                                       const float *sh, u32 topk) {
    __shared__ float tmp[32];
    u32 s = blockIdx.x, t = blockIdx.y;
    float w = 2.0f * sigm(dn[(u64)t * dns + lr + s] / (float)hc);
    float *hr = h + ((u64)t * hc + s) * d;
    float ss = 0.0f;
    for (u32 i = threadIdx.x; i < d; i += blockDim.x) {
        float y;
        if (moe) {
            y = 0.0f;
            for (u32 k = 0; k < topk; k++) {
                u32 j = t * topk + k;
                y += Y[(u64)row[j] * d + i] * wt[j];
            }
            y += sigm(sg[t]) * sh[(u64)t * d + i];
        } else {
            y = Y[(u64)t * d + i];
        }
        float v = hr[i] + y * w;
        hr[i] = v;
        ss += v * v;
    }
    ss = block_sum(ss, tmp);
    float k = 1.0f / sqrtf(ss / (float)d + eps);
    float *nr = normed + ((u64)t * hc + s) * d;
    for (u32 i = threadIdx.x; i < d; i += blockDim.x) nr[i] = hr[i] * k * nw[(u64)s * d + i];
}

// y[t] = dot(x[t], w), n wide. Grid (1, T); blockDim.x a multiple of 32.
extern "C" __global__ void row_dot(const float *x, const float *w, float *y, u32 n) {
    __shared__ float tmp[32];
    const float *xr = x + (u64)blockIdx.y * n;
    float s = 0.0f;
    for (u32 i = threadIdx.x; i < n; i += blockDim.x) s += xr[i] * w[i];
    s = block_sum(s, tmp);
    if (threadIdx.x == 0) y[blockIdx.y] = s;
}

// ---------- Qwen4 attention, as the Metal kernels ----------

// RMSNorm per head times w, then RoPE (non-interleaved, first rd features) at
// position pos0 + t. Head h of token t: x[t*xs + h*xh ..][0..hd) -> y[t*ys + h*yh ..].
// Grid (heads, T); blockDim.x a multiple of 32, hd <= 1024.
extern "C" __global__ void norm_rope(const float *x, float *y, const float *w, u32 hd, u32 xs,
                                     u32 xh, u32 ys, u32 yh, u32 rd, float theta, u32 pos0,
                                     float eps) {
    __shared__ float tmp[32];
    __shared__ float nv[1024];
    const float *xr = x + (u64)blockIdx.y * xs + blockIdx.x * xh;
    float *yr = y + (u64)blockIdx.y * ys + blockIdx.x * yh;
    float s = 0.0f;
    for (u32 i = threadIdx.x; i < hd; i += blockDim.x) s += xr[i] * xr[i];
    s = block_sum(s, tmp);
    float k = 1.0f / sqrtf(s / (float)hd + eps);
    for (u32 i = threadIdx.x; i < hd; i += blockDim.x) nv[i] = xr[i] * k * w[i];
    __syncthreads();
    u32 half_ = rd / 2;
    float pos = (float)(pos0 + blockIdx.y);
    for (u32 i = threadIdx.x; i < hd; i += blockDim.x) {
        float v = nv[i];
        if (i < rd) {
            u32 f = i % half_;
            float freq = powf(theta, -(2.0f * (float)f) / (float)rd);
            float sn, cs;
            sincosf(pos * freq, &sn, &cs);
            v = i < half_ ? nv[i] * cs - nv[i + half_] * sn : nv[i - half_] * sn + nv[i] * cs;
        }
        yr[i] = v;
    }
}

// Causal attention for G query heads of one KV head (heads G*b .. G*b+G-1) and
// token t, online softmax over the keys in blocks of blockDim.x. The keys and
// values are read once for all G: past a couple of thousand keys, reading them
// per head is what takes the time. Keys: 0 ..= pos0 + t, or
// sel[off[t] .. off[t+1]) when use_sel. out[t][h*hd + i] = attn *
// sigmoid(gate[t*nh*2*hd + h*2*hd + hd + i]). Grid (nh / G, T); max(hd, 32)
// threads rounded to 32, twice over; hd <= 256.
// With PART, the block takes the keys [blockIdx.z * chunk, + chunk) only and
// leaves in out, for attention_join: [t][h][chunk] the unnormalised value
// (hd), then the largest score and the sum of exp(score - largest).
// With OSS (gpt-oss), hd is at most 128, there is no gate, and when window > 0 a
// token sees only its last `window` keys: the chunks count from the first of them.
template <u32 G, u32 S, bool PART, bool OSS = false>
__device__ void attend(const float *q, const u16 *K, const u16 *V, const float *gate,
                       float *out, const u32 *sel, const u32 *off, u32 hd, u32 nh, u32 nkv,
                       u32 pos0, u32 use_sel, float scale, u32 chunk, u32 window = 0) {
    __shared__ float qs[G][OSS ? 128 : 256];
    __shared__ float sc[G][OSS ? 256 : 512];
    __shared__ float part[G][OSS ? 256 : 512];
    __shared__ float tmp[32];
    u32 tid = threadIdx.x, ntg = blockDim.x, nw = (ntg + 31) / 32;
    u32 h0 = blockIdx.x * G, t = blockIdx.y, g = h0 / (nh / nkv);
    // S threads to an output value, each summing every S-th key: a thread
    // waits on its loads, so fewer keys a thread is what makes this faster.
    u32 wide = ntg / S, o = tid % wide, q4 = tid / wide;
#pragma unroll
    for (u32 c = 0; c < G; c++)
        for (u32 i = tid; i < hd; i += ntg) qs[c][i] = q[((u64)t * nh + h0 + c) * hd + i];
    u32 n = use_sel ? off[t + 1] - off[t] : pos0 + t + 1;
    const u32 *ks = use_sel ? sel + off[t] : 0;
    float m[G], sum[G], acc[G];
#pragma unroll
    for (u32 c = 0; c < G; c++) m[c] = NEG_INF, sum[c] = 0.0f, acc[c] = 0.0f;
    u32 lo = PART ? blockIdx.z * chunk : 0;
    if (OSS && window > 0 && n > window) lo += n - window;
    u32 hi = PART ? min(n, lo + chunk) : n;
    for (u32 b = lo; b < hi; b += ntg) {
        __syncthreads();
        u32 j = b + tid;
        float a[G];
#pragma unroll
        for (u32 c = 0; c < G; c++) a[c] = 0.0f;
        if (j < hi) {
            u32 key = use_sel ? ks[j] : j;
            const u16 *kr = K + ((u64)key * nkv + g) * hd;
            // Four values a load: the threads read different keys, so single
            // ones do not coalesce. hd is a multiple of 4. Four loads in
            // flight: one at a time waits out each.
            for (u32 i0 = 0; i0 < hd; i0 += 16) {
                uint2 w[4];
#pragma unroll
                for (u32 u = 0; u < 4; u++)
                    if (i0 + 4 * u < hd) w[u] = *(const uint2 *)(kr + i0 + 4 * u);
#pragma unroll
                for (u32 u = 0; u < 4; u++) {
                    u32 i = i0 + 4 * u;
                    if (i >= hd) break;
                    float4 v = half_f32x4(w[u]);
                    // In this order, one by one: the rounding of float loads.
#pragma unroll
                    for (u32 c = 0; c < G; c++) {
                        a[c] += qs[c][i] * v.x;
                        a[c] += qs[c][i + 1] * v.y;
                        a[c] += qs[c][i + 2] * v.z;
                        a[c] += qs[c][i + 3] * v.w;
                    }
                }
            }
        }
#pragma unroll
        for (u32 c = 0; c < G; c++) {
            float s = j < hi ? a[c] * scale : NEG_INF;
            float bm = s;
            for (int o = 16; o > 0; o >>= 1) bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, o));
            __syncthreads();
            if ((tid & 31) == 0) tmp[tid / 32] = bm;
            __syncthreads();
            bm = NEG_INF;
            for (u32 i = 0; i < nw; i++) bm = fmaxf(bm, tmp[i]);
            float mn = fmaxf(m[c], bm);
            float pj = j < hi ? expf(s - mn) : 0.0f;
            sc[c][tid] = pj;
            float ps = block_sum(pj, tmp);
            float r = m[c] == NEG_INF ? 0.0f : expf(m[c] - mn);
            sum[c] = sum[c] * r + ps;
            acc[c] *= r;
            m[c] = mn;
        }
        u32 nb = min(ntg, hi - b);
        if (o < hd)
            for (u32 j0 = q4; j0 < nb; j0 += S * 8) {
                float w[8];
#pragma unroll
                for (u32 u = 0; u < 8; u++)
                    if (j0 + S * u < nb) {
                        u32 key = use_sel ? ks[b + j0 + S * u] : b + j0 + S * u;
                        w[u] = half_f32(V[((u64)key * nkv + g) * hd + o]);
                    }
#pragma unroll
                for (u32 u = 0; u < 8; u++) {
                    if (j0 + S * u >= nb) break;
#pragma unroll
                    for (u32 c = 0; c < G; c++) acc[c] += sc[c][j0 + S * u] * w[u];
                }
            }
    }
#pragma unroll
    for (u32 c = 0; c < G; c++) part[c][tid] = acc[c];
    __syncthreads();
    if (PART) {
        u32 parts = gridDim.z;
#pragma unroll
        for (u32 c = 0; c < G; c++) {
            float *to = out + (((u64)t * nh + h0 + c) * parts + blockIdx.z) * (hd + 2);
            if (tid < hd) to[tid] = part[c][tid] + part[c][tid + wide];
            if (tid == 0) to[hd] = m[c], to[hd + 1] = sum[c];
        }
    } else if (tid < hd)
#pragma unroll
        for (u32 c = 0; c < G; c++) {
            u32 h = h0 + c;
            float gt = gate[(u64)t * nh * 2 * hd + h * 2 * hd + hd + tid];
            out[((u64)t * nh + h) * hd + tid] =
                (part[c][tid] + part[c][tid + wide]) / sum[c] * sigm(gt);
        }
}

#define ATTENTION(NAME, G)                                                                        \
    extern "C" __global__ void NAME(const float *q, const u16 *K, const u16 *V,                   \
                                    const float *gate, float *out, const u32 *sel,                \
                                    const u32 *off, u32 hd, u32 nh, u32 nkv, u32 pos0,            \
                                    u32 use_sel, float scale) {                                   \
        attend<G, 2, false>(q, K, V, gate, out, sel, off, hd, nh, nkv, pos0, use_sel, scale, 0);               \
    }
ATTENTION(attention, 1)
ATTENTION(attention4, 4)

// Two heads of a KV head over one chunk of the keys (see attend). Grid (nh / 2,
// T, chunks): for a few tokens, where one block for all the keys would wait out
// its loads one batch after another on an otherwise idle GPU.
extern "C" __global__ void attention_part(const float *q, const u16 *K, const u16 *V,
                                          const float *gate, float *out, const u32 *sel,
                                          const u32 *off, u32 hd, u32 nh, u32 nkv, u32 pos0,
                                          u32 use_sel, float scale, u32 chunk) {
    attend<2, 2, true>(q, K, V, gate, out, sel, off, hd, nh, nkv, pos0, use_sel, scale, chunk);
}

// `attention_part` for a few gpt-oss tokens: the 8 heads of a KV head. Grid
// (nh / 8, T, chunks).
extern "C" __global__ void attention_oss_part(const float *q, const u16 *K, const u16 *V,
                                              float *out, u32 hd, u32 nh, u32 nkv, u32 pos0,
                                              u32 window, float scale, u32 chunk) {
    attend<8, 2, true, true>(q, K, V, nullptr, out, nullptr, nullptr, hd, nh, nkv, pos0, 0, scale,
                             chunk, window);
}

// The softmax of the chunks as one, then the gate. With OSS no gate, and
// `sinks` (nh, or null) are one more logit a head with no value.
template <bool OSS>
__device__ void join_parts(const float *part, const float *gate, const float *sinks, float *out,
                           u32 hd, u32 nh, u32 parts) {
    u32 tid = threadIdx.x, h = blockIdx.x, t = blockIdx.y;
    if (tid >= hd) return;
    const float *p = part + ((u64)t * nh + h) * parts * (hd + 2);
    float sink = OSS && sinks ? sinks[h] : NEG_INF;
    float top = sink, acc = 0.0f;
    for (u32 c = 0; c < parts; c++) top = fmaxf(top, p[c * (hd + 2) + hd]);
    float sum = sink == NEG_INF ? 0.0f : expf(sink - top);
    for (u32 c = 0; c < parts; c++) {
        const float *x = p + c * (hd + 2);
        if (x[hd] == NEG_INF) continue;
        float r = expf(x[hd] - top);
        sum += x[hd + 1] * r;
        acc += x[tid] * r;
    }
    float gt = OSS ? 1.0f : sigm(gate[(u64)t * nh * 2 * hd + h * 2 * hd + hd + tid]);
    out[((u64)t * nh + h) * hd + tid] = acc / sum * gt;
}

// Grid (nh, T); at least hd threads.
extern "C" __global__ void attention_join(const float *part, const float *gate, float *out,
                                          u32 hd, u32 nh, u32 parts) {
    join_parts<false>(part, gate, nullptr, out, hd, nh, parts);
}
extern "C" __global__ void attention_oss_join(const float *part, const float *sinks, float *out,
                                              u32 hd, u32 nh, u32 parts) {
    join_parts<true>(part, nullptr, sinks, out, hd, nh, parts);
}
