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
        const float *p = (const float *)row + 32 * s;
        for (int i = 0; i < 32; i++) w[i] = p[i];
    } else if (TY == T_F16) {
        const u8 *p = row + 64 * s;
        for (int i = 0; i < 32; i++) w[i] = h2f(p + 2 * i);
    } else if (TY == T_BF16) {
        const u16 *p = (const u16 *)row + 32 * s;
        for (int i = 0; i < 32; i++) w[i] = __uint_as_float((u32)p[i] << 16);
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
#define NT 8

// y[u][r] = W[r] . x[idx[u] or u] + bias[bid or 0][r], one warp per row, at
// most NT users per block. With `wtab`, matrix z = blockIdx.z is at wtab[z]
// and serves users off[z] .. off[z+1]. Grid (rows / 8, users / NT, matrices);
// 256 threads.
template <int TY>
__device__ __forceinline__ void mm_body(const u8 *W, const u64 *wtab, const u32 *off,
                                        const float *x, const u32 *idx, float *y,
                                        const float *bias, const u32 *bid, u32 rows, u32 cols,
                                        u32 row_bytes, u32 ntok) {
    u32 z = blockIdx.z;
    if (wtab) W = (const u8 *)wtab[z];
    u32 u0 = off ? off[z] : 0, u1 = off ? off[z + 1] : ntok;
    u32 t0 = u0 + blockIdx.y * NT;
    if (t0 >= u1) return;
    u32 nt = min((u32)NT, u1 - t0);
    u32 lane = threadIdx.x & 31, r = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (r >= rows) return;
    const u8 *row = W + (u64)r * row_bytes;
    const float *xr[NT];
#pragma unroll
    for (u32 k = 0; k < NT; k++) {
        u32 u = t0 + min(k, nt - 1);
        xr[k] = x + (u64)(idx ? idx[u] : u) * cols;
    }
    float acc[NT];
#pragma unroll
    for (u32 k = 0; k < NT; k++) acc[k] = 0.0f;
    float w[32];
    for (u32 s = lane; s < cols / 32; s += 32) {
        load32<TY>(row, s, w);
#pragma unroll
        for (u32 k = 0; k < NT; k++) {
            if (k < nt) {
                const float4 *xp = (const float4 *)(xr[k] + 32 * s);
                float a = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    float4 v = xp[i];
                    a += w[4 * i] * v.x + w[4 * i + 1] * v.y + w[4 * i + 2] * v.z + w[4 * i + 3] * v.w;
                }
                acc[k] += a;
            }
        }
    }
#pragma unroll
    for (u32 k = 0; k < NT; k++) {
        float v = acc[k];
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        acc[k] = v;
    }
    if (lane == 0) {
        float b = bias ? bias[(u64)(bid ? bid[z] : 0) * rows + r] : 0.0f;
        for (u32 k = 0; k < nt; k++) y[(u64)(t0 + k) * rows + r] = acc[k] + b;
    }
}

#define MM(name, TY)                                                                         \
    extern "C" __global__ void __launch_bounds__(256)                                        \
        name(const u8 *W, const u64 *wtab, const u32 *off, const float *x, const u32 *idx,   \
             float *y, const float *bias, const u32 *bid, u32 rows, u32 cols, u32 row_bytes, \
             u32 ntok) {                                                                     \
        mm_body<TY>(W, wtab, off, x, idx, y, bias, bid, rows, cols, row_bytes, ntok);        \
    }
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

// ---------- integer path: activations as int8 per 32 values ----------
// As the CPU path (quant.rs, `Q8`): d = max|x| / 127, q = round(x / d), and
// the block sum of q. Weights become int8 and meet x in __dp4a.

// One warp per 32-value block of x; n blocks in all. 256 threads.
extern "C" __global__ void quant_q8(const float *x, signed char *q, float *d, int *s, u32 n) {
    u32 b = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (b >= n) return;
    float v = x[(u64)b * 32 + lane], a = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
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
        o.a = o.a2 = h2f(b);
        for (int i = 0; i < 8; i++) o.w[i] = ld2(b + 2 + 4 * i);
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
    } else if (TY == T_Q4K) {
        const u8 *b = row + 144 * (s / 8);
        u32 i = s % 8;
        float d = h2f(b), dmin = h2f(b + 2), sc, m;
        scale_min_k4(i, b + 4, sc, m);
        o.a = o.a2 = d * sc;
        o.b = dmin * m;
        const u8 *q = b + 16 + 32 * (i / 2);
        for (int k = 0; k < 8; k++) {
            u32 w = ld4(q + 4 * k);
            o.w[k] = (i & 1) ? (w >> 4) & 0x0F0F0F0F : w & 0x0F0F0F0F;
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
#define QR 2

// As mm_body, with x as int8 blocks (xq, xd, xs from quant_q8). Grid
// (rows / (8 * QR), users / NT, matrices); 256 threads.
template <int TY, int N>
__device__ __forceinline__ void mmq_body(const u8 *W, const u64 *wtab, const u32 *off,
                                         const signed char *xq, const float *xd, const int *xs,
                                         const u32 *idx, float *y, const float *bias,
                                         const u32 *bid, u32 rows, u32 cols, u32 row_bytes,
                                         u32 ntok) {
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

#define MMQ(name, TY)                                                                           \
    extern "C" __global__ void __launch_bounds__(256)                                           \
        name(const u8 *W, const u64 *wtab, const u32 *off, const signed char *xq,              \
             const float *xd, const int *xs, const u32 *idx, float *y, const float *bias,       \
             const u32 *bid, u32 rows, u32 cols, u32 row_bytes, u32 ntok) {                     \
        mmq_body<TY, NT>(W, wtab, off, xq, xd, xs, idx, y, bias, bid, rows, cols, row_bytes, ntok); \
    }                                                                                           \
    extern "C" __global__ void __launch_bounds__(256)                                           \
        name##_1(const u8 *W, const u64 *wtab, const u32 *off, const signed char *xq,          \
                 const float *xd, const int *xs, const u32 *idx, float *y, const float *bias,   \
                 const u32 *bid, u32 rows, u32 cols, u32 row_bytes, u32 ntok) {                 \
        mmq_body<TY, 1>(W, wtab, off, xq, xd, xs, idx, y, bias, bid, rows, cols, row_bytes, ntok); \
    }
MMQ(mmq_q8_0, T_Q8_0)
MMQ(mmq_q4_0, T_Q4_0)
MMQ(mmq_q5_0, T_Q5_0)
MMQ(mmq_iq4_nl, T_IQ4NL)
MMQ(mmq_mxfp4, T_MXFP4)
MMQ(mmq_q4_k, T_Q4K)
MMQ(mmq_q6_k, T_Q6K)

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

// g[i] = silu(g[i]) * u[i]
extern "C" __global__ void swiglu(float *g, const float *u, u32 n) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = g[i];
    g[i] = x / (1.0f + expf(-x)) * u[i];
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

// Causal attention for one (head h, token t), keys lo ..= pos0 + t with
// lo = pos0 + t + 1 - window when window > 0; online softmax in blocks. With
// use_sink, sinks[h] is one more logit with no value. q, out: [t][nh*hd];
// K, V: [pos][nkv*hd]. Grid (nh, T); max(hd, 32) threads rounded to 32, hd <= 256.
extern "C" __global__ void attn(const float *q, const float *K, const float *V, float *out,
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
            const float *kr = K + ((u64)j * nkv + g) * hd;
            float a = 0.0f;
            for (u32 i = 0; i < hd; i++) a += qs[i] * kr[i];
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
            for (u32 jj = 0; jj < nb; jj++) acc += sc[jj] * V[((u64)(b + jj) * nkv + g) * hd + tid];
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
                                  u32 dv, u32 C, u32 T) {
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
    }
    for (u32 j = 0; j < per; j++) srow[j] = row[j];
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

// Causal attention for one (head h, token t), online softmax over keys in
// blocks of blockDim.x. Keys: 0 ..= pos0 + t, or sel[off[t] .. off[t+1]) when
// use_sel. out[t][h*hd + i] = attn * sigmoid(gate[t*nh*2*hd + h*2*hd + hd + i]).
// Grid (nh, T); max(hd, 32) threads rounded to 32, hd <= 256.
extern "C" __global__ void attention(const float *q, const float *K, const float *V,
                                     const float *gate, float *out, const u32 *sel, const u32 *off,
                                     u32 hd, u32 nh, u32 nkv, u32 pos0, u32 use_sel, float scale) {
    __shared__ float qs[256];
    __shared__ float sc[1024];
    __shared__ float tmp[32];
    u32 tid = threadIdx.x, ntg = blockDim.x, nw = (ntg + 31) / 32;
    u32 h = blockIdx.x, t = blockIdx.y, g = h / (nh / nkv);
    for (u32 i = tid; i < hd; i += ntg) qs[i] = q[((u64)t * nh + h) * hd + i];
    u32 n = use_sel ? off[t + 1] - off[t] : pos0 + t + 1;
    const u32 *ks = use_sel ? sel + off[t] : 0;
    float m = NEG_INF, sum = 0.0f, acc = 0.0f;
    for (u32 b = 0; b < n; b += ntg) {
        __syncthreads();
        u32 j = b + tid;
        float s = NEG_INF;
        if (j < n) {
            u32 key = use_sel ? ks[j] : j;
            const float *kr = K + ((u64)key * nkv + g) * hd;
            float a = 0.0f;
            for (u32 i = 0; i < hd; i++) a += qs[i] * kr[i];
            s = a * scale;
        }
        float bm = s;
        for (int o = 16; o > 0; o >>= 1) bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, o));
        if ((tid & 31) == 0) tmp[tid / 32] = bm;
        __syncthreads();
        bm = NEG_INF;
        for (u32 i = 0; i < nw; i++) bm = fmaxf(bm, tmp[i]);
        float mn = fmaxf(m, bm);
        float pj = j < n ? expf(s - mn) : 0.0f;
        sc[tid] = pj;
        float ps = block_sum(pj, tmp);
        float r = m == NEG_INF ? 0.0f : expf(m - mn);
        sum = sum * r + ps;
        acc *= r;
        m = mn;
        u32 nb = min(ntg, n - b);
        if (tid < hd)
            for (u32 jj = 0; jj < nb; jj++) {
                u32 key = use_sel ? ks[b + jj] : b + jj;
                acc += sc[jj] * V[((u64)key * nkv + g) * hd + tid];
            }
    }
    if (tid < hd) {
        float gt = gate[(u64)t * nh * 2 * hd + h * 2 * hd + hd + tid];
        out[((u64)t * nh + h) * hd + tid] = acc / sum * sigm(gt);
    }
}
