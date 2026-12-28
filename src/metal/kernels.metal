// Metal kernels for ThetaSpool. Compiled at startup from this source.
//
// Matrix kernels read GGML blocks as stored in the GGUF file (no repacking)
// and keep activations in f32. A row is cut into 32-value pieces ("subs"):
// a Q8_0 or IQ4_NL block, one eighth of a Q4_K super-block, or 32 floats.

#include <metal_stdlib>
using namespace metal;

// Rows per lane group in `mv`/`mvid` (independent loads in flight); more for
// MXFP4, whose byte loads leave memory idle; one for the streamed types
// (TY <= 3 in `dot_sub`), which keep fewer sums live. Keep in step with `mv_r`
// in mod.rs.
#define MV_R (TY == 6 ? 4 : TY <= 3 ? 1 : 2)
// Values per piece a lane takes in `mv`/`mvid`: Q4_K takes a pair of subs,
// which share their 32 bytes of nibbles. Keep in step with `piece` in mod.rs.
#define PIECE (TY == 4 ? 64 : 32)

struct MmArgs {
    uint rows;
    uint cols;
    uint row_bytes;
    uint ntok;
    uint x_stride; // floats between token rows of X
    uint use_idx;  // X row of token t is idx[t] instead of t
    uint has_bias; // Y[t][r] += bias[r] (mvid: bias row bid[matrix])
    // mv/mvid only. glu: Y = act(W.X + bias, W2.X + bias2) with act 1 =
    // SwiGLU, 2 = gpt-oss SwiGLU (alpha, limit), 3 = gelu(g) * u.
    uint glu;
    float alpha;
    float limit;
    // mv only: also Y2[t][r] = silu(Y[t][r] * silu_scale) for r < silu_rows.
    uint silu_rows;
    float silu_scale;
    // mv only: `split` simdgroups (1, 2, 4 or 8; lpr 32 when above 1) share
    // each row, taking every split-th run of pieces.
    uint split;
};

static inline float silu1(float x) { return x / (1.0f + exp(-x)); }

// GELU by its tanh approximation, as ggml's and `ops::gelu`. The clamp:
// `tanh` under fast math gives NaN for a large argument, and is 1 from 10.
static inline float gelu1(float x) {
    float s = M_2_SQRTPI_F * M_SQRT1_2_F;
    float a = clamp(s * x * (1.0f + 0.044715f * x * x), -20.0f, 20.0f);
    return 0.5f * x * (1.0f + tanh(a));
}

static inline float glu_act(uint kind, float g, float u, float alpha, float lim) {
    if (kind == 1) return g / (1.0f + exp(-g)) * u;
    if (kind == 3) return gelu1(g) * u;
    float x = min(g, lim);
    return x / (1.0f + exp(-alpha * x)) * (clamp(u, -lim, lim) + 1.0f);
}

constant float KV_IQ4NL[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                               1,    13,   25,  38,  53,  69,  89,  113};

static inline float h2f(device const uchar *p) { return float(*(device const half *)p); }

// The 32 weights of sub `s` of a row.
template <int TY> void load32(device const uchar *row, uint s, thread float *w);

// F32
template <> void load32<0>(device const uchar *row, uint s, thread float *w) {
    device const float4 *p = (device const float4 *)row + 8 * s;
    for (int i = 0; i < 8; i++) {
        float4 v = p[i];
        w[4 * i] = v.x; w[4 * i + 1] = v.y; w[4 * i + 2] = v.z; w[4 * i + 3] = v.w;
    }
}
// F16
template <> void load32<1>(device const uchar *row, uint s, thread float *w) {
    device const half4 *p = (device const half4 *)row + 8 * s;
    for (int i = 0; i < 8; i++) {
        float4 v = float4(p[i]);
        w[4 * i] = v.x; w[4 * i + 1] = v.y; w[4 * i + 2] = v.z; w[4 * i + 3] = v.w;
    }
}
// BF16
template <> void load32<2>(device const uchar *row, uint s, thread float *w) {
    device const uint4 *p = (device const uint4 *)row + 4 * s;
    for (int i = 0; i < 4; i++) {
        uint4 v = p[i];
        for (int k = 0; k < 4; k++) {
            w[8 * i + 2 * k] = as_type<float>(v[k] << 16);
            w[8 * i + 2 * k + 1] = as_type<float>(v[k] & 0xFFFF0000u);
        }
    }
}
// Q8_0: d (f16), 32 x int8; blocks are 2-byte aligned
template <> void load32<3>(device const uchar *row, uint s, thread float *w) {
    device const ushort *b = (device const ushort *)(row + 34 * s);
    float d = float(as_type<half>(b[0]));
    for (int i = 0; i < 16; i++) {
        ushort v = b[1 + i];
        w[2 * i] = d * float(char(v & 0xFF));
        w[2 * i + 1] = d * float(char(v >> 8));
    }
}
// Q4_K: d, dmin (f16), 12 bytes of 6-bit scales and mins, 128 bytes of nibbles
template <> void load32<4>(device const uchar *row, uint s, thread float *w) {
    device const uchar *b = row + 144 * (s / 8);
    uint j = s % 8;
    float d = h2f(b), dmin = h2f(b + 2);
    device const uchar *sc = b + 4;
    float scale, mn;
    if (j < 4) {
        scale = float(sc[j] & 63);
        mn = float(sc[j + 4] & 63);
    } else {
        scale = float((sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4));
        mn = float((sc[j + 4] >> 4) | ((sc[j] >> 6) << 4));
    }
    float a = d * scale, m = dmin * mn;
    device const uint4 *q = (device const uint4 *)(b + 16 + 32 * (j / 2));
    uint shift = (j % 2) * 4;
    for (int h = 0; h < 2; h++) {
        uint4 v = q[h];
        for (int k = 0; k < 4; k++) {
            uint x = v[k] >> shift;
            for (int n = 0; n < 4; n++) w[16 * h + 4 * k + n] = a * float((x >> (8 * n)) & 0xF) - m;
        }
    }
}
// IQ4_NL: d (f16), 16 bytes of nibbles indexing a fixed table
template <> void load32<5>(device const uchar *row, uint s, thread float *w) {
    device const uchar *b = row + 18 * s;
    float d = h2f(b);
    for (int i = 0; i < 16; i++) {
        uchar q = b[2 + i];
        w[i] = d * KV_IQ4NL[q & 0xF];
        w[i + 16] = d * KV_IQ4NL[q >> 4];
    }
}
// MXFP4: E8M0 scale, 16 bytes of FP4 (E2M1) nibbles; values doubled, scale halved
constant float KV_MXFP4[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
template <> void load32<6>(device const uchar *row, uint s, thread float *w) {
    device const uchar *b = row + 17 * s;
    uint e = b[0];
    float d = as_type<float>(e < 2 ? 0x00200000u << e : (e - 1) << 23);
    for (int i = 0; i < 16; i++) {
        uchar q = b[1 + i];
        w[i] = d * KV_MXFP4[q & 0xF];
        w[i + 16] = d * KV_MXFP4[q >> 4];
    }
}
// Q4_0: d (f16), 16 bytes of nibbles, offset 8
template <> void load32<7>(device const uchar *row, uint s, thread float *w) {
    device const uchar *b = row + 18 * s;
    float d = h2f(b);
    for (int i = 0; i < 16; i++) {
        uchar q = b[2 + i];
        w[i] = d * (float(q & 0xF) - 8);
        w[i + 16] = d * (float(q >> 4) - 8);
    }
}
// Q5_0: d (f16), 32 high bits, 16 bytes of low nibbles, offset 16
template <> void load32<8>(device const uchar *row, uint s, thread float *w) {
    device const uchar *b = row + 22 * s;
    float d = h2f(b);
    uint qh = uint(b[2]) | uint(b[3]) << 8 | uint(b[4]) << 16 | uint(b[5]) << 24;
    for (int i = 0; i < 16; i++) {
        uchar q = b[6 + i];
        w[i] = d * (float((q & 0xF) | ((qh >> i) & 1) << 4) - 16);
        w[i + 16] = d * (float((q >> 4) | ((qh >> (i + 16)) & 1) << 4) - 16);
    }
}
// Q6_K: 128 bytes low nibbles, 64 bytes high 2 bits, 16 int8 scales, d (f16)
template <> void load32<9>(device const uchar *row, uint s, thread float *w) {
    device const uchar *b = row + 210 * (s / 8);
    uint j = s % 8, n = j / 4, q = j % 4;
    device const uchar *ql = b + 64 * n + (q % 2) * 32;
    device const uchar *qh = b + 128 + 32 * n;
    device const char *sc = (device const char *)(b + 192) + 8 * n + 2 * q;
    float d = h2f(b + 208);
    uint lsh = (q / 2) * 4, hsh = 2 * q;
    for (int l = 0; l < 32; l++) {
        int v = int(((ql[l] >> lsh) & 0xF) | ((qh[l] >> hsh) & 3) << 4) - 32;
        w[l] = d * float(sc[l / 16]) * float(v);
    }
}
// Q5_K: d, dmin (f16), 12 bytes of 6-bit scales and mins, 32 bytes high bits, 128 bytes low nibbles
template <> void load32<10>(device const uchar *row, uint s, thread float *w) {
    device const uchar *b = row + 176 * (s / 8);
    uint j = s % 8;
    float d = h2f(b), dmin = h2f(b + 2);
    device const uchar *sc = b + 4;
    float scale, mn;
    if (j < 4) {
        scale = float(sc[j] & 63);
        mn = float(sc[j + 4] & 63);
    } else {
        scale = float((sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4));
        mn = float((sc[j + 4] >> 4) | ((sc[j] >> 6) << 4));
    }
    float a = d * scale, m = dmin * mn;
    device const uchar *qh = b + 16;
    device const uchar *qs = b + 48 + 32 * (j / 2);
    uint lsh = (j % 2) * 4;
    for (int l = 0; l < 32; l++) {
        uint v = ((uint(qs[l]) >> lsh) & 0xF) | (((uint(qh[l]) >> j) & 1) << 4);
        w[l] = a * float(v) - m;
    }
}


// Values 16 h .. 16 h + 15 of sub `s` of a row.
template <int TY> void load16(device const uchar *row, uint s, uint h, thread float *w) {
    float t[32];
    load32<TY>(row, s, t);
    for (int i = 0; i < 16; i++) w[i] = t[16 * h + i];
}
template <> void load16<3>(device const uchar *row, uint s, uint h, thread float *w) {
    device const ushort *b = (device const ushort *)(row + 34 * s);
    float d = float(as_type<half>(b[0]));
    for (int i = 0; i < 8; i++) {
        ushort v = b[1 + 8 * h + i];
        w[2 * i] = d * float(char(v & 0xFF));
        w[2 * i + 1] = d * float(char(v >> 8));
    }
}
template <> void load16<4>(device const uchar *row, uint s, uint h, thread float *w) {
    device const uchar *b = row + 144 * (s / 8);
    uint j = s % 8;
    float d = h2f(b), dmin = h2f(b + 2);
    device const uchar *sc = b + 4;
    float scale, mn;
    if (j < 4) {
        scale = float(sc[j] & 63);
        mn = float(sc[j + 4] & 63);
    } else {
        scale = float((sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4));
        mn = float((sc[j + 4] >> 4) | ((sc[j] >> 6) << 4));
    }
    float a = d * scale, m = dmin * mn;
    uint4 v = ((device const uint4 *)(b + 16 + 32 * (j / 2)))[h];
    uint shift = (j % 2) * 4;
    for (int k = 0; k < 4; k++) {
        uint x = v[k] >> shift;
        for (int n = 0; n < 4; n++) w[4 * k + n] = a * float((x >> (8 * n)) & 0xF) - m;
    }
}
template <> void load16<6>(device const uchar *row, uint s, uint h, thread float *w) {
    device const uchar *b = row + 17 * s;
    uint e = b[0];
    float d = as_type<float>(e < 2 ? 0x00200000u << e : (e - 1) << 23);
    uint sh = 4 * h;
    device const packed_uchar4 *q = (device const packed_uchar4 *)(b + 1);
    for (int i = 0; i < 4; i++) {
        uchar4 c = uchar4(q[i]) >> uchar(sh);
        for (int k = 0; k < 4; k++) w[4 * i + k] = d * KV_MXFP4[c[k] & 0xF];
    }
}
template <> void load16<9>(device const uchar *row, uint s, uint h, thread float *w) {
    device const uchar *b = row + 210 * (s / 8);
    uint j = s % 8, n = j / 4, q = j % 4;
    device const uchar *ql = b + 64 * n + (q % 2) * 32 + 16 * h;
    device const uchar *qh = b + 128 + 32 * n + 16 * h;
    float d = h2f(b + 208) * float(((device const char *)(b + 192))[8 * n + 2 * q + h]);
    uint lsh = (q / 2) * 4, hsh = 2 * q;
    for (int l = 0; l < 16; l++) {
        int v = int(((ql[l] >> lsh) & 0xF) | ((qh[l] >> hsh) & 3) << 4) - 32;
        w[l] = d * float(v);
    }
}

// Weights 4i .. 4i+3 of sub `s` of a row, before the block scale (F32, F16,
// BF16, Q8_0).
template <int TY> static inline float4 load4(device const uchar *row, uint s, uint i) {
    if (TY == 0) return ((device const float4 *)row)[8 * s + i];
    if (TY == 1) return float4(((device const half4 *)row)[8 * s + i]);
    if (TY == 2) {
        uint2 v = ((device const uint2 *)row)[8 * s + i];
        return as_type<float4>(uint4(v.x << 16, v.x & 0xFFFF0000u, v.y << 16, v.y & 0xFFFF0000u));
    }
    return float4(((device const packed_char4 *)(row + 34 * s + 2))[i]);
}

// acc[t] += sub `s` of a row . the same 32 values of token t.
template <int TY, int N>
static inline void dot_sub(device const uchar *row, uint s, thread device const float **xr, thread float *acc) {
    if (TY <= 3) {
        // Stream the weights: a 32-value staging array spills for N >= 2.
        float4 sum[N];
        for (int t = 0; t < N; t++) sum[t] = 0;
        for (int i = 0; i < 8; i++) {
            float4 w = load4<TY>(row, s, i);
            for (int t = 0; t < N; t++) sum[t] += w * ((device const float4 *)(xr[t] + 32 * s))[i];
        }
        float d = TY == 3 ? h2f(row + 34 * s) : 1.0f;
        for (int t = 0; t < N; t++) acc[t] += d * (sum[t].x + sum[t].y + sum[t].z + sum[t].w);
        return;
    }
    float w[32];
    load32<TY>(row, s, w);
    for (int t = 0; t < N; t++) {
        device const float4 *x = (device const float4 *)(xr[t] + 32 * s);
        float4 sum = 0;
        for (int i = 0; i < 8; i++)
            sum += x[i] * float4(w[4 * i], w[4 * i + 1], w[4 * i + 2], w[4 * i + 3]);
        acc[t] += sum.x + sum.y + sum.z + sum.w;
    }
}

// 4-bit codes into a 16-entry table (MXFP4, IQ4_NL): no 32-value staging array.
template <int N>
static inline void dot_sub_lut(device const uchar *q, float d, constant float *lut, uint s,
                               thread device const float **xr, thread float *acc) {
    float4 lo[4], hi[4];
    for (int i = 0; i < 4; i++) {
        uchar4 c = uchar4(q[4 * i], q[4 * i + 1], q[4 * i + 2], q[4 * i + 3]);
        lo[i] = float4(lut[c.x & 15], lut[c.y & 15], lut[c.z & 15], lut[c.w & 15]);
        hi[i] = float4(lut[c.x >> 4], lut[c.y >> 4], lut[c.z >> 4], lut[c.w >> 4]);
    }
    for (int t = 0; t < N; t++) {
        device const float4 *x = (device const float4 *)(xr[t] + 32 * s);
        float4 sum = 0;
        for (int i = 0; i < 4; i++) sum += lo[i] * x[i] + hi[i] * x[4 + i];
        acc[t] += d * (sum.x + sum.y + sum.z + sum.w);
    }
}
template <> inline void dot_sub<6, 1>(device const uchar *row, uint s, thread device const float **xr, thread float *acc) {
    device const uchar *b = row + 17 * s;
    uint e = b[0];
    dot_sub_lut<1>(b + 1, as_type<float>(e < 2 ? 0x00200000u << e : (e - 1) << 23), KV_MXFP4, s, xr, acc);
}

// acc[t] += piece `s` (PIECE values) of a row . X[t]: one sub, or for Q4_K
// subs 2i and 2i+1 of a super-block (low and high nibbles of the same bytes).
template <int TY, int N> struct Piece {
    static inline void dot(device const uchar *row, uint s, thread device const float **xr, thread float *acc) {
        dot_sub<TY, N>(row, s, xr, acc);
    }
};
template <int N> struct Piece<4, N> {
    static inline void dot(device const uchar *row, uint s, thread device const float **xr, thread float *acc) {
        device const uchar *b = row + 144 * (s / 4);
        uint i = s % 4, j0 = 2 * i, j1 = j0 + 1;
        float d = h2f(b), dmin = h2f(b + 2);
        device const uchar *sc = b + 4;
        float s0, m0, s1, m1;
        if (i < 2) {
            s0 = sc[j0] & 63; m0 = sc[j0 + 4] & 63;
            s1 = sc[j1] & 63; m1 = sc[j1 + 4] & 63;
        } else {
            s0 = (sc[j0 + 4] & 0xF) | ((sc[j0 - 4] >> 6) << 4);
            m0 = (sc[j0 + 4] >> 4) | ((sc[j0] >> 6) << 4);
            s1 = (sc[j1 + 4] & 0xF) | ((sc[j1 - 4] >> 6) << 4);
            m1 = (sc[j1 + 4] >> 4) | ((sc[j1] >> 6) << 4);
        }
        device const uint4 *q = (device const uint4 *)(b + 16 + 32 * i);
        float a0 = d * s0, a1 = d * s1, b0 = dmin * m0, b1 = dmin * m1;
        float4 sum[N];
        for (int t = 0; t < N; t++) sum[t] = 0;
        for (int h = 0; h < 2; h++) {
            uint4 v = q[h];
            for (int k = 0; k < 4; k++) {
                uint w = v[k];
                float4 u = a0 * float4(w & 0xF, (w >> 8) & 0xF, (w >> 16) & 0xF, (w >> 24) & 0xF) - b0;
                float4 z = a1 * float4((w >> 4) & 0xF, (w >> 12) & 0xF, (w >> 20) & 0xF, w >> 28) - b1;
                for (int t = 0; t < N; t++) {
                    device const float4 *x = (device const float4 *)(xr[t] + 64 * s);
                    sum[t] += u * x[4 * h + k] + z * x[8 + 4 * h + k];
                }
            }
        }
        for (int t = 0; t < N; t++) acc[t] += sum[t].x + sum[t].y + sum[t].z + sum[t].w;
    }
};

// Y[t][r] = W[r] . X[t] for a few tokens (N per threadgroup column). `lpr`
// lanes share a row (a power of two up to 32), so short rows still fill the
// simdgroup; 8 simdgroups per threadgroup.
template <int TY, int N>
kernel void mv(device const uchar *W [[buffer(0)]], device const float *X [[buffer(1)]],
               device float *Y [[buffer(2)]], device const uint *idx [[buffer(3)]],
               constant MmArgs &a [[buffer(4)]], constant uint &lpr [[buffer(5)]],
               device const float *bias [[buffer(7)]],
               device const uchar *W2 [[buffer(9)]], device const float *bias2 [[buffer(10)]],
               device float *Y2 [[buffer(11)]],
               uint2 tg [[threadgroup_position_in_grid]],
               uint sg [[simdgroup_index_in_threadgroup]],
               uint lane [[thread_index_in_simdgroup]]) {
    uint rps = 32 / lpr, sp = max(a.split, 1u);
    uint r0 = ((tg.x * (8 / sp) + sg / sp) * rps + lane / lpr) * MV_R;
    uint l = lane % lpr, l0 = l + (sg % sp) * lpr, step = lpr * sp;
    uint t0 = tg.y * N;
    device const float *xr[N];
    for (int t = 0; t < N; t++) {
        uint tt = min(t0 + t, a.ntok - 1);
        xr[t] = X + (ulong)(a.use_idx ? idx[tt] : tt) * a.x_stride;
    }
    float acc[MV_R][N], acc2[MV_R][N];
    device const uchar *rows[MV_R], *rows2[MV_R];
    for (int k = 0; k < MV_R; k++) {
        ulong o = (ulong)min(r0 + k, a.rows - 1) * a.row_bytes;
        rows[k] = W + o;
        rows2[k] = W2 + o;
        for (int t = 0; t < N; t++) acc[k][t] = acc2[k][t] = 0;
    }
    if (a.glu) {
        for (uint s = l0; s < a.cols / PIECE; s += step)
            for (int k = 0; k < MV_R; k++) {
                Piece<TY, N>::dot(rows[k], s, xr, acc[k]);
                Piece<TY, N>::dot(rows2[k], s, xr, acc2[k]);
            }
    } else {
        for (uint s = l0; s < a.cols / PIECE; s += step)
            for (int k = 0; k < MV_R; k++) Piece<TY, N>::dot(rows[k], s, xr, acc[k]);
    }
    for (int k = 0; k < MV_R; k++)
        for (int t = 0; t < N; t++)
            for (uint off = lpr / 2; off > 0; off /= 2) {
                acc[k][t] += simd_shuffle_down(acc[k][t], off);
                acc2[k][t] += simd_shuffle_down(acc2[k][t], off);
            }
    if (sp > 1) {
        // Sum the split simdgroups' parts through threadgroup memory.
        threadgroup float red[8][MV_R * N], red2[8][MV_R * N];
        if (lane == 0)
            for (int k = 0; k < MV_R; k++)
                for (int t = 0; t < N; t++) {
                    red[sg][k * N + t] = acc[k][t];
                    red2[sg][k * N + t] = acc2[k][t];
                }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg % sp) return;
        for (uint j = 1; j < sp; j++)
            for (int k = 0; k < MV_R; k++)
                for (int t = 0; t < N; t++) {
                    acc[k][t] += red[sg + j][k * N + t];
                    acc2[k][t] += red2[sg + j][k * N + t];
                }
    }
    for (int k = 0; k < MV_R; k++)
        for (int t = 0; t < N; t++) {
            float v = acc[k][t], v2 = acc2[k][t];
            uint r = r0 + k;
            if (l == 0 && r < a.rows && t0 + t < a.ntok) {
                v += a.has_bias ? bias[r] : 0.0f;
                if (a.glu) v = glu_act(a.glu, v, v2 + (a.has_bias ? bias2[r] : 0.0f), a.alpha, a.limit);
                Y[(ulong)(t0 + t) * a.rows + r] = v;
                if (r < a.silu_rows) Y2[(ulong)(t0 + t) * a.silu_rows + r] = silu1(v * a.silu_scale);
            }
        }
}

#define MV(name, ty, n)                                                                  \
    template [[host_name(name)]] kernel void mv<ty, n>(device const uchar *, device const float *, \
        device float *, device const uint *, constant MmArgs &, constant uint &, device const float *, \
        device const uchar *, device const float *, device float *, uint2, uint, uint);
#define MVS(name, ty) MV(name "_1", ty, 1) MV(name "_2", ty, 2) MV(name "_3", ty, 3) MV(name "_4", ty, 4) MV(name "_8", ty, 8)
MVS("mv_f32", 0)
MVS("mv_f16", 1)
MVS("mv_bf16", 2)
MVS("mv_q8_0", 3)
MVS("mv_q4_k", 4)
MVS("mv_iq4_nl", 5)
MVS("mv_mxfp4", 6)
MVS("mv_q4_0", 7)
MVS("mv_q5_0", 8)
MVS("mv_q6_k", 9)
MVS("mv_q5_k", 10)

// `mv` for several matrices at once (the routed experts of a layer): matrix
// e = threadgroup z reads its bytes at address wtab[e] and serves users
// off[e] .. off[e+1]. User u reads X row idx[u] (or u) and writes Y row u.
template <int TY, int N>
kernel void mvid(device const ulong *wtab [[buffer(0)]], device const float *X [[buffer(1)]],
                 device float *Y [[buffer(2)]], device const uint *idx [[buffer(3)]],
                 constant MmArgs &a [[buffer(4)]], constant uint &lpr [[buffer(5)]],
                 device const uint *off [[buffer(6)]], device const float *bias [[buffer(7)]],
                 device const uint *bid [[buffer(8)]], device const ulong *wtab2 [[buffer(9)]],
                 device const float *bias2 [[buffer(10)]],
                 uint3 tg [[threadgroup_position_in_grid]],
                 uint sg [[simdgroup_index_in_threadgroup]],
                 uint lane [[thread_index_in_simdgroup]]) {
    uint base = off[tg.z], n = off[tg.z + 1] - base;
    uint t0 = tg.y * N;
    if (t0 >= n) return;
    device const uchar *W = (device const uchar *)wtab[tg.z];
    uint rps = 32 / lpr;
    uint r0 = ((tg.x * 8 + sg) * rps + lane / lpr) * MV_R;
    uint l = lane % lpr;
    device const float *xr[N];
    for (int t = 0; t < N; t++) {
        uint u = base + min(t0 + t, n - 1);
        xr[t] = X + (ulong)(a.use_idx ? idx[u] : u) * a.x_stride;
    }
    device const uchar *W2 = a.glu ? (device const uchar *)wtab2[tg.z] : W;
    float acc[MV_R][N], acc2[MV_R][N];
    device const uchar *rows[MV_R], *rows2[MV_R];
    for (int k = 0; k < MV_R; k++) {
        ulong o = (ulong)min(r0 + k, a.rows - 1) * a.row_bytes;
        rows[k] = W + o;
        rows2[k] = W2 + o;
        for (int t = 0; t < N; t++) acc[k][t] = acc2[k][t] = 0;
    }
    if (a.glu) {
        for (uint s = l; s < a.cols / PIECE; s += lpr)
            for (int k = 0; k < MV_R; k++) {
                Piece<TY, N>::dot(rows[k], s, xr, acc[k]);
                Piece<TY, N>::dot(rows2[k], s, xr, acc2[k]);
            }
    } else {
        for (uint s = l; s < a.cols / PIECE; s += lpr)
            for (int k = 0; k < MV_R; k++) Piece<TY, N>::dot(rows[k], s, xr, acc[k]);
    }
    for (int k = 0; k < MV_R; k++)
        for (int t = 0; t < N; t++) {
            float v = acc[k][t], v2 = acc2[k][t];
            for (uint o = lpr / 2; o > 0; o /= 2) {
                v += simd_shuffle_down(v, o);
                v2 += simd_shuffle_down(v2, o);
            }
            uint r = r0 + k;
            if (l == 0 && r < a.rows && t0 + t < n) {
                ulong bo = (ulong)bid[tg.z] * a.rows + r;
                v += a.has_bias ? bias[bo] : 0.0f;
                if (a.glu) v = glu_act(a.glu, v, v2 + (a.has_bias ? bias2[bo] : 0.0f), a.alpha, a.limit);
                Y[(ulong)(base + t0 + t) * a.rows + r] = v;
            }
        }
}

#define MVID(name, ty, n)                                                                  \
    template [[host_name(name)]] kernel void mvid<ty, n>(device const ulong *, device const float *, \
        device float *, device const uint *, constant MmArgs &, constant uint &, device const uint *, \
        device const float *, device const uint *, device const ulong *, device const float *, uint3, uint, uint);
#define MVIDS(name, ty) MVID(name "_1", ty, 1) MVID(name "_2", ty, 2) MVID(name "_3", ty, 3) MVID(name "_4", ty, 4) MVID(name "_8", ty, 8)
MVIDS("mvid_f32", 0)
MVIDS("mvid_f16", 1)
MVIDS("mvid_bf16", 2)
MVIDS("mvid_q8_0", 3)
MVIDS("mvid_q4_k", 4)
MVIDS("mvid_iq4_nl", 5)
MVIDS("mvid_mxfp4", 6)
MVIDS("mvid_q4_0", 7)
MVIDS("mvid_q5_0", 8)
MVIDS("mvid_q6_k", 9)
MVIDS("mvid_q5_k", 10)

// Tiled Y = X W^T for batches. A threadgroup of 128 threads (4 simdgroups)
// takes R = 32 RB rows by T = 8 TB tokens: 64 x 32 (RB 2, TB 4) or, for
// experts with few users each, 128 x 16 (RB 4, TB 2). Each simdgroup owns
// RB 8-row blocks by all TB 8-token blocks. K advances one 32-value sub per
// step. Tokens t0 .. of `n` read X row idx[base + t] (or base + t) and write
// Y row base + t.
//
// Threadgroup tiles are stored as 8x8 blocks of 64 consecutive values, so
// each simdgroup_load reads one contiguous block (no bank conflicts):
// weight (row r, k) at 64 (R/8 (k / 8) + r / 8) + 8 (r % 8) + k % 8,
// token (t, k) at 64 (TB (k / 8) + t / 8) + 8 (t % 8) + k % 8.
template <int TY, int RB, int TB>
static inline void mmt_tile(device const uchar *W, device const float *X, device float *Y,
                            device const uint *idx, constant MmArgs &a, device const float *bias,
                            uint base, uint n, uint r0, uint t0, uint tid, uint sg,
                            threadgroup float *sa, threadgroup float *sb) {
    constexpr int R = 32 * RB, T = 8 * TB;
    // Threads per weight row (2 or 1) and values each; threads per token
    // (4 or 8) and values each (8 or 4).
    constexpr int TPR = 128 / R, NV = 32 / TPR, TPT = 128 / T, XV = 32 / TPT;
    simdgroup_float8x8 acc[RB][TB];
    for (int i = 0; i < RB; i++)
        for (int j = 0; j < TB; j++) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0);
    uint wr = tid / TPR, h = tid % TPR, r = r0 + wr;
    device const uchar *row = W + (ulong)min(r, a.rows - 1) * a.row_bytes;
    uint tj = tid / TPT, q = tid % TPT;
    bool tok_ok = t0 + tj < n;
    device const float4 *xr = (device const float4 *)X;
    if (tok_ok) {
        uint u = base + t0 + tj;
        xr = (device const float4 *)(X + (ulong)(a.use_idx ? idx[u] : u) * a.x_stride + XV * q);
    }
    // This thread's first value is k = NV h; later k blocks are R/8 row
    // blocks (8 R floats, 2 R float4s) further on.
    threadgroup float4 *wdst = (threadgroup float4 *)(sa + 64 * ((R / 8) * (NV / 8) * h + wr / 8) + 8 * (wr % 8));
    uint xk = XV * q;
    threadgroup float4 *xdst = (threadgroup float4 *)(sb + 64 * (TB * (xk / 8) + tj / 8) + 8 * (tj % 8) + xk % 8);
    float w[NV];
    for (uint s = 0; s < a.cols / 32; s++) {
        // Read this step's values before the barrier, so the reads overlap
        // other simdgroups' products of the last step.
        if (r < a.rows) {
            if (NV == 16) load16<TY>(row, s, h, w);
            else load32<TY>(row, s, w);
        } else {
            for (int i = 0; i < NV; i++) w[i] = 0;
        }
        float4 xv[XV / 4];
        for (int i = 0; i < XV / 4; i++) xv[i] = tok_ok ? xr[8 * s + i] : float4(0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int k = 0; k < NV / 8; k++) {
            wdst[2 * R * k] = float4(w[8 * k], w[8 * k + 1], w[8 * k + 2], w[8 * k + 3]);
            wdst[2 * R * k + 1] = float4(w[8 * k + 4], w[8 * k + 5], w[8 * k + 6], w[8 * k + 7]);
        }
        for (int i = 0; i < XV / 4; i++) xdst[i] = xv[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int kb = 0; kb < 4; kb++) {
            simdgroup_float8x8 ma[RB], mb[TB];
            for (int i = 0; i < RB; i++) simdgroup_load(ma[i], sa + 64 * ((R / 8) * kb + RB * sg + i), 8);
            for (int j = 0; j < TB; j++) simdgroup_load(mb[j], sb + 64 * (TB * kb + j), 8, 0, true);
            for (int i = 0; i < RB; i++)
                for (int j = 0; j < TB; j++) simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
        }
    }
    // acc[i][j] is rows (8 (RB sg + i) ..) by tokens (8 j ..). Stage as [token][row].
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = 0; i < RB; i++)
        for (int j = 0; j < TB; j++)
            simdgroup_store(acc[i][j], sa + 8 * j * R + 8 * (RB * sg + i), R, 0, true);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < R * T; e += 128) {
        uint t = e / R, rr = e % R;
        if (t0 + t < n && r0 + rr < a.rows)
            Y[(ulong)(base + t0 + t) * a.rows + r0 + rr] = sa[e] + (a.has_bias ? bias[r0 + rr] : 0.0f);
    }
}

template <int TY>
kernel void mmt(device const uchar *W [[buffer(0)]], device const float *X [[buffer(1)]],
                device float *Y [[buffer(2)]], device const uint *idx [[buffer(3)]],
                constant MmArgs &a [[buffer(4)]], device const float *bias [[buffer(7)]],
                uint2 tg [[threadgroup_position_in_grid]],
                uint tid [[thread_index_in_threadgroup]],
                uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sa[64 * 32];
    threadgroup float sb[32 * 32];
    mmt_tile<TY, 2, 4>(W, X, Y, idx, a, bias, 0, a.ntok, tg.x * 64, tg.y * 32, tid, sg, sa, sb);
}

#define MMT(name, ty)                                                                       \
    template [[host_name(name)]] kernel void mmt<ty>(device const uchar *, device const float *, \
        device float *, device const uint *, constant MmArgs &, device const float *, uint2, uint, uint);
MMT("mmt_f32", 0)
MMT("mmt_f16", 1)
MMT("mmt_bf16", 2)
MMT("mmt_q8_0", 3)
MMT("mmt_q4_k", 4)
MMT("mmt_iq4_nl", 5)
MMT("mmt_mxfp4", 6)
MMT("mmt_q4_0", 7)
MMT("mmt_q5_0", 8)
MMT("mmt_q6_k", 9)
MMT("mmt_q5_k", 10)

// `mmt` for several matrices at once (the routed experts of a layer), laid
// out as in `mvid`: matrix e reads its bytes at wtab[e] and serves users
// off[e] .. off[e+1], adding bias row bid[e]. Threadgroup row y takes the
// tile tiles[y] = (e, first user - off[e]) of 32 users, or 16 when SMALL.
template <int TY, bool SMALL>
kernel void mmtid(device const ulong *wtab [[buffer(0)]], device const float *X [[buffer(1)]],
                  device float *Y [[buffer(2)]], device const uint *idx [[buffer(3)]],
                  constant MmArgs &a [[buffer(4)]], device const uint2 *tiles [[buffer(5)]],
                  device const uint *off [[buffer(6)]],
                  device const float *bias [[buffer(7)]], device const uint *bid [[buffer(8)]],
                  uint2 tg [[threadgroup_position_in_grid]],
                  uint tid [[thread_index_in_threadgroup]],
                  uint sg [[simdgroup_index_in_threadgroup]]) {
    uint2 tl = tiles[tg.y];
    if (tl.x == 0xffffffffu) return;
    uint base = off[tl.x], n = off[tl.x + 1] - base;
    device const uchar *W = (device const uchar *)wtab[tl.x];
    device const float *b = a.has_bias ? bias + (ulong)bid[tl.x] * a.rows : bias;
    if (SMALL) {
        threadgroup float sa[128 * 32];
        threadgroup float sb[16 * 32];
        mmt_tile<TY, 4, 2>(W, X, Y, idx, a, b, base, n, tg.x * 128, tl.y, tid, sg, sa, sb);
    } else {
        threadgroup float sa[64 * 32];
        threadgroup float sb[32 * 32];
        mmt_tile<TY, 2, 4>(W, X, Y, idx, a, b, base, n, tg.x * 64, tl.y, tid, sg, sa, sb);
    }
}

#define MMTID1(name, ty, small)                                                             \
    template [[host_name(name)]] kernel void mmtid<ty, small>(device const ulong *, device const float *, \
        device float *, device const uint *, constant MmArgs &, device const uint2 *, device const uint *, \
        device const float *, device const uint *, uint2, uint, uint);
#define MMTID(name, ty) MMTID1(name "_32", ty, false) MMTID1(name "_16", ty, true)
MMTID("mmtid_f32", 0)
MMTID("mmtid_f16", 1)
MMTID("mmtid_bf16", 2)
MMTID("mmtid_q8_0", 3)
MMTID("mmtid_q4_k", 4)
MMTID("mmtid_iq4_nl", 5)
MMTID("mmtid_mxfp4", 6)
MMTID("mmtid_q4_0", 7)
MMTID("mmtid_q5_0", 8)
MMTID("mmtid_q6_k", 9)
MMTID("mmtid_q5_k", 10)



// g[i] = silu(g[i]) * u[i]
kernel void swiglu(device float *g [[buffer(0)]], device const float *u [[buffer(1)]],
                   constant uint &n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    float x = g[i];
    g[i] = x / (1.0f + exp(-x)) * u[i];
}

// g[i] = gelu(g[i]) * u[i]
kernel void gelu_glu(device float *g [[buffer(0)]], device const float *u [[buffer(1)]],
                     constant uint &n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    g[i] = gelu1(g[i]) * u[i];
}

// x[t][i] *= s, i < n. Grid (n, T).
kernel void scale_rows(device float *x [[buffer(0)]], constant float &s [[buffer(1)]],
                       constant uint &n [[buffer(2)]], uint2 p [[thread_position_in_grid]]) {
    if (p.x >= n) return;
    x[(ulong)p.y * n + p.x] *= s;
}

// wt[i] *= s[id[i]], i < n: each routed expert's factor on its weight.
kernel void scale_weights(device float *wt [[buffer(0)]], device const float *s [[buffer(1)]],
                          device const uint *id [[buffer(2)]], constant uint &n [[buffer(3)]],
                          uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    wt[i] *= s[id[i]];
}

// RoPE (NEOX order) on each hd-wide head by the (sin, cos) of row t's pairs,
// made on the CPU: sc[t][i], i < hd / 2. Grid (hd / 2, heads, T).
kernel void rotate_rows(device float *x [[buffer(0)]], device const float2 *sc [[buffer(1)]],
                        constant uint &hd [[buffer(2)]], constant uint &xs [[buffer(3)]],
                        uint3 p [[thread_position_in_grid]]) {
    uint half_ = hd / 2, i = p.x;
    if (i >= half_) return;
    float2 a = sc[(ulong)p.z * half_ + i];
    device float *h = x + (ulong)p.z * xs + p.y * hd;
    float u = h[i], v = h[i + half_];
    h[i] = u * a.y - v * a.x;
    h[i + half_] = u * a.x + v * a.y;
}

// ---------- layer kernels ----------
// Scalars come one per buffer index (`constant` refs), set by `Batch::call`.

static inline float sigm(float x) { return 1.0f / (1.0f + exp(-x)); }

// Sum of v over the threadgroup (up to 1024 threads); every thread gets it.
static inline float tg_sum(float v, threadgroup float *tmp, uint tid, uint ntg) {
    v = simd_sum(v);
    uint nsg = (ntg + 31) / 32;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid % 32 == 0) tmp[tid / 32] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s = 0;
    for (uint i = 0; i < nsg; i++) s += tmp[i];
    return s;
}

// RMSNorm of groups: group g of token t is x[t*xs + g*xg ..][0..n), written to
// y[t*ys + g*yg ..], times w[(g*n + i) % wl]. Grid (groups, tokens).
kernel void rms_norm(device const float *x [[buffer(0)]], device float *y [[buffer(1)]],
                     device const float *w [[buffer(2)]], constant uint &n [[buffer(3)]],
                     constant uint &xs [[buffer(4)]], constant uint &xg [[buffer(5)]],
                     constant uint &ys [[buffer(6)]], constant uint &yg [[buffer(7)]],
                     constant uint &wl [[buffer(8)]], constant float &eps [[buffer(9)]],
                     uint2 gp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                     uint2 ntg2 [[threads_per_threadgroup]]) {
    uint ntg = ntg2.x;
    threadgroup float tmp[32];
    device const float *xr = x + (ulong)gp.y * xs + gp.x * xg;
    device float *yr = y + (ulong)gp.y * ys + gp.x * yg;
    float s = 0;
    for (uint i = tid; i < n; i += ntg) s += xr[i] * xr[i];
    s = tg_sum(s, tmp, tid, ntg);
    float k = 1.0f / sqrt(s / n + eps);
    for (uint i = tid; i < n; i += ntg) yr[i] = xr[i] * k * w[(gp.x * n + i) % wl];
}

// Hyper-connection gate input: y[t][j] = silu(dn[t][j] / hc), j < lr. Grid (lr, T).
kernel void hyper_silu(device const float *dn [[buffer(0)]], device float *y [[buffer(1)]],
                       constant uint &lr [[buffer(2)]], constant uint &dns [[buffer(3)]],
                       constant float &hc [[buffer(4)]], uint2 p [[thread_position_in_grid]]) {
    if (p.x >= lr) return;
    y[p.y * lr + p.x] = silu1(dn[(ulong)p.y * dns + p.x] / hc);
}

// mixed[t][i] = sum_s sigmoid(w[t][s*d+i]) * normed[t][s*d+i] / hc. Grid (d, T).
kernel void hyper_mix(device const float *w [[buffer(0)]], device const float *nrm [[buffer(1)]],
                      device float *y [[buffer(2)]], constant uint &d [[buffer(3)]],
                      constant uint &hc [[buffer(4)]], uint2 p [[thread_position_in_grid]]) {
    if (p.x >= d) return;
    ulong r = (ulong)p.y * hc * d;
    float m = 0;
    for (uint s = 0; s < hc; s++) m += sigm(w[r + s * d + p.x]) * nrm[r + s * d + p.x] / float(hc);
    y[(ulong)p.y * d + p.x] = m;
}

// h[t][s*d+i] += y[t][i] * 2 sigmoid(dn[t][lr+s] / hc). Grid (d, T).
kernel void inject(device float *h [[buffer(0)]], device const float *y [[buffer(1)]],
                   device const float *dn [[buffer(2)]], constant uint &d [[buffer(3)]],
                   constant uint &hc [[buffer(4)]], constant uint &lr [[buffer(5)]],
                   constant uint &dns [[buffer(6)]], uint2 p [[thread_position_in_grid]]) {
    if (p.x >= d) return;
    float v = y[(ulong)p.y * d + p.x];
    for (uint s = 0; s < hc; s++) {
        float w = 2.0f * sigm(dn[(ulong)p.y * dns + lr + s] / float(hc));
        h[((ulong)p.y * hc + s) * d + p.x] += v * w;
    }
}

// MoE output into the streams: y = sum_k wt[t][k] E[row[t][k]] + sigmoid(sg[t]) shared[t],
// then h[t][s*d+i] += y * 2 sigmoid(dn[t][lr+s] / hc). Grid (d, T).
kernel void moe_inject(device float *h [[buffer(0)]], device const float *E [[buffer(1)]],
                       device const uint *row [[buffer(2)]], device const float *wt [[buffer(3)]],
                       device const float *sg [[buffer(4)]], device const float *sh [[buffer(5)]],
                       device const float *dn [[buffer(6)]], constant uint &d [[buffer(7)]],
                       constant uint &hc [[buffer(8)]], constant uint &lr [[buffer(9)]],
                       constant uint &dns [[buffer(10)]], constant uint &topk [[buffer(11)]],
                       uint2 p [[thread_position_in_grid]]) {
    if (p.x >= d) return;
    float y = 0;
    for (uint k = 0; k < topk; k++) {
        uint j = p.y * topk + k;
        y += E[(ulong)row[j] * d + p.x] * wt[j];
    }
    y += sigm(sg[p.y]) * sh[(ulong)p.y * d + p.x];
    for (uint s = 0; s < hc; s++) {
        float w = 2.0f * sigm(dn[(ulong)p.y * dns + lr + s] / float(hc));
        h[((ulong)p.y * hc + s) * d + p.x] += y * w;
    }
}

// DeltaNet depthwise causal conv, one thread per channel, tokens in order.
// state: K-1 rows of C (oldest first). hist (if want_hist): rows after each token.
kernel void dn_conv(device const float *x [[buffer(0)]], device float *co [[buffer(1)]],
                    device float *state [[buffer(2)]], device const float *w [[buffer(3)]],
                    device float *hist [[buffer(4)]], constant uint &C [[buffer(5)]],
                    constant uint &xs [[buffer(6)]], constant uint &K [[buffer(7)]],
                    constant uint &T [[buffer(8)]], constant uint &want_hist [[buffer(9)]],
                    uint ch [[thread_position_in_grid]]) {
    if (ch >= C) return;
    float st[8];
    for (uint j = 0; j + 1 < K; j++) st[j] = state[j * C + ch];
    for (uint t = 0; t < T; t++) {
        float xv = x[(ulong)t * xs + ch];
        float s = w[ch * K + K - 1] * xv;
        for (uint j = 0; j + 1 < K; j++) s += w[ch * K + j] * st[j];
        co[(ulong)t * C + ch] = silu1(s);
        for (uint j = 0; j + 2 < K; j++) st[j] = st[j + 1];
        st[K - 2] = xv;
        if (want_hist)
            for (uint j = 0; j + 1 < K; j++) hist[((ulong)t * (K - 1) + j) * C + ch] = st[j];
    }
    for (uint j = 0; j + 1 < K; j++) state[j * C + ch] = st[j];
}

// L2-normalise the q heads (then times qscale) and k heads of the conv output.
// Grid (2 * nk, T); threadgroup of dk threads.
kernel void dn_l2(device float *co [[buffer(0)]], constant uint &nk [[buffer(1)]],
                  constant uint &dk [[buffer(2)]], constant uint &C [[buffer(3)]],
                  constant float &qscale [[buffer(4)]], constant float &eps [[buffer(5)]],
                  uint2 gp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                  uint2 ntg2 [[threads_per_threadgroup]]) {
    uint ntg = ntg2.x;
    threadgroup float tmp[32];
    device float *v = co + (ulong)gp.y * C + gp.x * dk; // q heads, then k heads
    float s = 0;
    for (uint i = tid; i < dk; i += ntg) s += v[i] * v[i];
    s = tg_sum(s, tmp, tid, ntg);
    float k = 1.0f / sqrt(s + eps) * (gp.x < nk ? qscale : 1.0f);
    for (uint i = tid; i < dk; i += ntg) v[i] *= k;
}

// Gated delta rule, tokens in order. A simdgroup owns DN_R state rows (value
// head hv, rows i ..) so the GPU holds every row at once and the rows'
// independent updates overlap; each lane holds dk/32 columns of each.
// Output o[t][hv*dv + i]. hist (if keep > 0): state after each of the first
// `keep` tokens, [hv][t][dv*dk].
#define DN_R 4
template <uint PER>
kernel void dn_rec(device const float *co [[buffer(0)]], device const float *ba [[buffer(1)]],
                   device float *ssm [[buffer(2)]], device float *o [[buffer(3)]],
                   device const float *ssm_a [[buffer(4)]], device const float *dt_bias [[buffer(5)]],
                   device float *hist [[buffer(6)]], constant uint &nk [[buffer(7)]],
                   constant uint &nv [[buffer(8)]], constant uint &dk [[buffer(9)]],
                   constant uint &dv [[buffer(10)]], constant uint &C [[buffer(11)]],
                   constant uint &T [[buffer(12)]], constant uint &keep [[buffer(13)]],
                   uint gid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                   uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint r0 = (gid * nsg + sg) * DN_R; // hv * dv + i of the first row
    if (r0 >= nv * dv) return;
    uint hv = r0 / dv, i0 = r0 % dv, kh = hv % nk, key_dim = nk * dk;
    constexpr uint per = PER; // dk / 32
    float row[DN_R][PER];
    device float *srow = ssm + (ulong)hv * dv * dk + i0 * dk + lane * per;
    for (int r = 0; r < DN_R; r++)
        for (uint j = 0; j < per; j++) row[r][j] = srow[r * dk + j];
    float sa = ssm_a[hv], db = dt_bias[hv];
    for (uint t = 0; t < T; t++) {
        float b = ba[t * 2 * nv + hv], x = ba[t * 2 * nv + nv + hv] + db;
        float sp = x > 20.0f ? x : log(1.0f + exp(x));
        float g = exp(sa * sp), beta = sigm(b);
        device const float *c = co + (ulong)t * C;
        device const float *q = c + kh * dk + lane * per;
        device const float *k = c + key_dim + kh * dk + lane * per;
        device const float *v = c + 2 * key_dim + hv * dv + i0;
        float kv[PER], qv[PER];
        for (uint j = 0; j < per; j++) {
            kv[j] = k[j];
            qv[j] = q[j];
        }
        float kd[DN_R];
        for (int r = 0; r < DN_R; r++) {
            kd[r] = 0;
            for (uint j = 0; j < per; j++) {
                row[r][j] *= g;
                kd[r] += row[r][j] * kv[j];
            }
        }
        float qd[DN_R];
        for (int r = 0; r < DN_R; r++) {
            float delta = (v[r] - simd_sum(kd[r])) * beta;
            qd[r] = 0;
            for (uint j = 0; j < per; j++) {
                row[r][j] += kv[j] * delta;
                qd[r] += row[r][j] * qv[j];
            }
        }
        for (int r = 0; r < DN_R; r++) {
            float s = simd_sum(qd[r]);
            if (lane == 0) o[(ulong)t * nv * dv + hv * dv + i0 + r] = s;
        }
        if (t < keep) {
            device float *h = hist + ((ulong)hv * keep + t) * dv * dk + i0 * dk + lane * per;
            for (int r = 0; r < DN_R; r++)
                for (uint j = 0; j < per; j++) h[r * dk + j] = row[r][j];
        }
    }
    for (int r = 0; r < DN_R; r++)
        for (uint j = 0; j < per; j++) srow[r * dk + j] = row[r][j];
}
#define DN_REC(p)                                                                            \
    template [[host_name("dn_rec_" #p)]] kernel void dn_rec<p>(device const float *, device const float *, \
        device float *, device float *, device const float *, device const float *, device float *,      \
        constant uint &, constant uint &, constant uint &, constant uint &, constant uint &,             \
        constant uint &, constant uint &, uint, uint, uint, uint);
DN_REC(1)
DN_REC(2)
DN_REC(4)
DN_REC(8)

// DeltaNet output: o = rms(o over dv) * w[i] * sigmoid(z). Grid (nv, T); dv threads.
kernel void dn_out(device float *o [[buffer(0)]], device const float *z [[buffer(1)]],
                   device const float *w [[buffer(2)]], constant uint &dv [[buffer(3)]],
                   constant uint &nv [[buffer(4)]], constant uint &zs [[buffer(5)]],
                   constant float &eps [[buffer(6)]], uint2 gp [[threadgroup_position_in_grid]],
                   uint tid [[thread_index_in_threadgroup]], uint2 ntg2 [[threads_per_threadgroup]]) {
    uint ntg = ntg2.x;
    threadgroup float tmp[32];
    device float *v = o + ((ulong)gp.y * nv + gp.x) * dv;
    device const float *zr = z + (ulong)gp.y * zs + gp.x * dv;
    float s = 0;
    for (uint i = tid; i < dv; i += ntg) s += v[i] * v[i];
    s = tg_sum(s, tmp, tid, ntg);
    float k = 1.0f / sqrt(s / dv + eps);
    for (uint i = tid; i < dv; i += ntg) v[i] = v[i] * k * w[i] * sigm(zr[i]);
}

// RMSNorm per head times w, then RoPE (non-interleaved, first rd features) at
// position pos0 + t. Head h of token t: x[t*xs + h*xh ..][0..hd) -> y[t*ys + h*yh ..].
// Grid (heads, T); hd threads.
kernel void norm_rope(device const float *x [[buffer(0)]], device float *y [[buffer(1)]],
                      device const float *w [[buffer(2)]], constant uint &hd [[buffer(3)]],
                      constant uint &xs [[buffer(4)]], constant uint &xh [[buffer(5)]],
                      constant uint &ys [[buffer(6)]], constant uint &yh [[buffer(7)]],
                      constant uint &rd [[buffer(8)]], constant float &theta [[buffer(9)]],
                      constant uint &pos0 [[buffer(10)]], constant float &eps [[buffer(11)]],
                      uint2 gp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                      uint2 ntg2 [[threads_per_threadgroup]]) {
    uint ntg = ntg2.x;
    threadgroup float tmp[32];
    threadgroup float nv[1024];
    device const float *xr = x + (ulong)gp.y * xs + gp.x * xh;
    device float *yr = y + (ulong)gp.y * ys + gp.x * yh;
    float s = 0;
    for (uint i = tid; i < hd; i += ntg) s += xr[i] * xr[i];
    s = tg_sum(s, tmp, tid, ntg);
    float k = 1.0f / sqrt(s / hd + eps);
    for (uint i = tid; i < hd; i += ntg) nv[i] = xr[i] * k * w[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint half_ = rd / 2;
    float pos = float(pos0 + gp.y);
    for (uint i = tid; i < hd; i += ntg) {
        float v = nv[i];
        if (i < rd) {
            uint f = i % half_;
            float freq = precise::pow(theta, -(2.0f * f) / float(rd));
            float sn, cs;
            sn = precise::sincos(pos * freq, cs);
            v = i < half_ ? nv[i] * cs - nv[i + half_] * sn : nv[i - half_] * sn + nv[i] * cs;
        }
        yr[i] = v;
    }
}

// Causal attention for one (head h, token t), online softmax over keys in
// blocks of hd. Keys: 0 ..= pos0 + t, or sel[off[t] .. off[t+1]) when use_sel.
// out[t][h*hd + i] = attn * sigmoid(gate[t*gs + h*2hd + hd + i]). Grid (nh, T); hd threads.
kernel void attention(device const float *q [[buffer(0)]], device const half *K [[buffer(1)]],
                      device const half *V [[buffer(2)]], device const float *gate [[buffer(3)]],
                      device float *out [[buffer(4)]], device const uint *sel [[buffer(5)]],
                      device const uint *off [[buffer(6)]], constant uint &hd [[buffer(7)]],
                      constant uint &nh [[buffer(8)]], constant uint &nkv [[buffer(9)]],
                      constant uint &pos0 [[buffer(10)]], constant uint &use_sel [[buffer(11)]],
                      constant float &scale [[buffer(12)]],
                      uint2 gp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                      uint2 ntg2 [[threads_per_threadgroup]]) {
    uint ntg = ntg2.x;
    threadgroup float qs[512];
    threadgroup float sc[256];
    threadgroup float tmp[32];
    uint h = gp.x, t = gp.y, g = h / (nh / nkv);
    for (uint i = tid; i < hd; i += ntg) qs[i] = q[((ulong)t * nh + h) * hd + i];
    uint n = use_sel ? off[t + 1] - off[t] : pos0 + t + 1;
    device const uint *ks = sel + (use_sel ? off[t] : 0);
    float m = -INFINITY, sum = 0, acc = 0; // acc: this thread's output dim (tid < hd)
    for (uint b = 0; b < n; b += ntg) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint j = b + tid;
        float s = -INFINITY;
        if (j < n) {
            uint key = use_sel ? ks[j] : j;
            device const half4 *kr = (device const half4 *)(K + ((ulong)key * nkv + g) * hd);
            threadgroup const float4 *q4 = (threadgroup const float4 *)qs;
            float4 a = 0;
            for (uint i = 0; i < hd / 4; i++) a += float4(kr[i]) * q4[i];
            s = (a.x + a.y + a.z + a.w) * scale;
        }
        // block max
        float bm = simd_max(s);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid % 32 == 0) tmp[tid / 32] = bm;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        bm = -INFINITY;
        for (uint i = 0; i < (ntg + 31) / 32; i++) bm = max(bm, tmp[i]);
        float mn = max(m, bm);
        float p = j < n ? exp(s - mn) : 0.0f;
        sc[tid] = p;
        float ps = tg_sum(p, tmp, tid, ntg);
        float r = exp(m - mn);
        sum = sum * r + ps;
        acc *= r;
        m = mn;
        uint nb = min(ntg, n - b);
        if (tid < hd)
            for (uint jj = 0; jj < nb; jj++) {
                uint key = use_sel ? ks[b + jj] : b + jj;
                acc += sc[jj] * V[((ulong)key * nkv + g) * hd + tid];
            }
    }
    if (tid < hd) {
        float gt = gate[(ulong)t * nh * 2 * hd + h * 2 * hd + hd + tid];
        out[((ulong)t * nh + h) * hd + tid] = acc / sum * sigm(gt);
    }
}

// `attention` for a few tokens (nh = 8 nkv): the 8 heads of a kv group share
// each key and value load. One threadgroup per (kv group, token, chunk of the
// keys), with HD / 64 simdgroups holding 64 dims each, walking its keys 8 at a
// time as `fattn`. It leaves O = sum exp(s - m) V, unnormalised, in
// part[t][h][c] and (m, sum) in ml[t][h][c]; `attn_join` merges the C chunks.
template <uint HD>
kernel void attn_few(device const float *q [[buffer(0)]], device const half *K [[buffer(1)]],
                     device const half *V [[buffer(2)]], device float *part [[buffer(3)]],
                     device float2 *ml [[buffer(4)]], device const uint *sel [[buffer(5)]],
                     device const uint *off [[buffer(6)]], constant uint &nh [[buffer(7)]],
                     constant uint &nkv [[buffer(8)]], constant float &scale [[buffer(9)]],
                     constant uint &pos0 [[buffer(10)]], constant uint &use_sel [[buffer(11)]],
                     constant uint &C [[buffer(12)]], constant uint &window [[buffer(13)]],
                     uint3 gp [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint ln [[thread_index_in_simdgroup]]) {
    constexpr uint NS = HD / 64, NT = 32 * NS;
    threadgroup float kt[8 * HD], vt[8 * HD];
    threadgroup float sp[NS * 64], ss[64], dg[64];
    threadgroup uint kj[8];
    uint g = gp.x, t = gp.y, c = gp.z, h0 = 8 * g, kstride = nkv * HD, d0 = 64 * sg;
    for (uint e = tid; e < 64; e += NT) dg[e] = 0;
    simdgroup_float8x8 qm[8], o[8];
    device const float *qt = q + ((ulong)t * nh + h0) * HD + d0;
    for (uint d = 0; d < 8; d++) {
        simdgroup_load(qm[d], qt + 8 * d, HD);
        o[d] = make_filled_simdgroup_matrix<float, 8, 8>(0);
    }
    uint past = pos0 + t + 1;
    uint lo = window && past > window ? past - window : 0;
    uint n = use_sel ? off[t + 1] - off[t] : past - lo;
    device const uint *ks = sel + (use_sel ? off[t] : 0);
    uint per = ((n + C - 1) / C + 7) & ~7u, end = min(n, (c + 1) * per);
    float m = -INFINITY, l = 0.0f; // simdgroup 0, lanes 0..7: head ln's max and sum
    for (uint j0 = c * per; j0 < end; j0 += 8) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 8) kj[tid] = j0 + tid < end ? (use_sel ? ks[j0 + tid] : lo + j0 + tid) : 0xffffffffu;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = tid; e < 8 * HD; e += NT) {
            uint key = kj[e / HD];
            ulong a = (ulong)key * kstride + g * HD + e % HD;
            kt[e] = key != 0xffffffffu ? K[a] : 0.0f;
            vt[e] = key != 0xffffffffu ? V[a] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 s = make_filled_simdgroup_matrix<float, 8, 8>(0);
        for (uint d = 0; d < 8; d++) {
            simdgroup_float8x8 km;
            simdgroup_load(km, kt + d0 + 8 * d, HD, 0, true);
            simdgroup_multiply_accumulate(s, qm[d], km, s);
        }
        simdgroup_store(s, sp + 64 * sg, 8);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0 && ln < 8) {
            float sv[8], bm = -INFINITY;
            for (uint jj = 0; jj < 8; jj++) {
                float v = 0;
                for (uint k = 0; k < NS; k++) v += sp[64 * k + ln * 8 + jj];
                sv[jj] = kj[jj] != 0xffffffffu ? v * scale : -INFINITY;
                bm = max(bm, sv[jj]);
            }
            float mn = max(m, bm);
            float r = exp(m - mn), ps = 0;
            for (uint jj = 0; jj < 8; jj++) {
                float p = sv[jj] == -INFINITY ? 0.0f : exp(sv[jj] - mn);
                ss[ln * 8 + jj] = p;
                ps += p;
            }
            l = l * r + ps;
            m = mn;
            dg[ln * 9] = r;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 pm, rm;
        simdgroup_load(pm, ss, 8);
        simdgroup_load(rm, dg, 8);
        for (uint d = 0; d < 8; d++) {
            simdgroup_float8x8 vm;
            simdgroup_load(vm, vt + d0 + 8 * d, HD);
            simdgroup_multiply(o[d], rm, o[d]);
            simdgroup_multiply_accumulate(o[d], pm, vm, o[d]);
        }
    }
    device float *pt = part + (((ulong)t * nh + h0) * C + c) * HD + d0;
    for (uint d = 0; d < 8; d++) simdgroup_store(o[d], pt + 8 * d, C * HD);
    if (sg == 0 && ln < 8) ml[((ulong)t * nh + h0 + ln) * C + c] = float2(m, l);
}
#define ATTN_FEW(d)                                                                             \
    template [[host_name("attn_few_" #d)]] kernel void attn_few<d>(device const float *,        \
        device const half *, device const half *, device float *, device float2 *,           \
        device const uint *, device const uint *, constant uint &, constant uint &,              \
        constant float &, constant uint &, constant uint &, constant uint &, constant uint &, uint3, uint, uint, uint);
ATTN_FEW(64)
ATTN_FEW(128)
ATTN_FEW(256)

// Merge the C chunks. Qwen applies an output gate. For gpt-oss add the
// learned sink once per head to the denominator, with no value vector.
// Grid (nh, T); threads over hd.
kernel void attn_join(device const float *part [[buffer(0)]], device const float2 *ml [[buffer(1)]],
                      device const float *aux [[buffer(2)]], device float *out [[buffer(3)]],
                      constant uint &hd [[buffer(4)]], constant uint &nh [[buffer(5)]],
                      constant uint &C [[buffer(6)]], constant uint &use_sink [[buffer(7)]],
                      uint2 gp [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]], uint2 ntg2 [[threads_per_threadgroup]]) {
    ulong row = (ulong)gp.y * nh + gp.x;
    float m = use_sink ? aux[gp.x] : -INFINITY;
    for (uint c = 0; c < C; c++) m = max(m, ml[row * C + c].x);
    for (uint i = tid; i < hd; i += ntg2.x) {
        float acc = 0, sum = use_sink ? exp(aux[gp.x] - m) : 0;
        for (uint c = 0; c < C; c++) {
            float2 v = ml[row * C + c];
            if (v.y == 0) continue;
            float w = exp(v.x - m);
            acc += part[(row * C + c) * hd + i] * w;
            sum += v.y * w;
        }
        float y = acc / sum;
        if (!use_sink) y *= sigm(aux[(ulong)gp.y * nh * 2 * hd + gp.x * 2 * hd + hd + i]);
        out[row * hd + i] = y;
    }
}

// ---------- shared ops (model-independent; see src/model/ops.rs) ----------

// y[i] = x[i] as f16, for the key and value caches: nearest, ties to even,
// and out of range stops at 65504, as `Half::new`. The test is on the bits,
// which fast math leaves alone, so a NaN stays one.
kernel void narrow(device const float *x [[buffer(0)]], device half *y [[buffer(1)]],
                   constant uint &n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    uint b = as_type<uint>(x[i]), a = b & 0x7fffffffu;
    if (a > 0x477fe000u && a <= 0x7f800000u) b = (b & 0x80000000u) | 0x477fe000u;
    y[i] = half(as_type<float>(b));
}

// y[t][i] += x[sel[t] * xs + i] (sel: identity unless use_sel); xs = 0 broadcasts
// one row (a bias). Grid (n, T).
kernel void add_rows(device float *y [[buffer(0)]], device const float *x [[buffer(1)]],
                     device const uint *sel [[buffer(2)]], constant uint &n [[buffer(3)]],
                     constant uint &xs [[buffer(4)]], constant uint &use_sel [[buffer(5)]],
                     uint2 p [[thread_position_in_grid]]) {
    if (p.x >= n) return;
    uint r = use_sel ? sel[p.y] : p.y;
    y[(ulong)p.y * n + p.x] += x[(ulong)r * xs + p.x];
}

// Concatenate rows: y[t] = [a[t] (ra), b[t] (rb)]. Grid (ra + rb, T).
kernel void cat_rows(device const float *a [[buffer(0)]], device const float *b [[buffer(1)]],
                     device float *y [[buffer(2)]], constant uint &ra [[buffer(3)]],
                     constant uint &rb [[buffer(4)]], uint2 p [[thread_position_in_grid]]) {
    uint r = ra + rb;
    if (p.x >= r) return;
    y[(ulong)p.y * r + p.x] = p.x < ra ? a[(ulong)p.y * ra + p.x] : b[(ulong)p.y * rb + (p.x - ra)];
}

// NEOX RoPE in place on the first `dims` features of each head, at position
// pos0 + t; with YaRN when factor > 0 (as ggml's rope_yarn, ext_factor 1).
// Head h of token t starts at x[t*xs + h*hd]. Grid (dims / 2, heads, T).
kernel void rope(device float *x [[buffer(0)]], constant uint &hd [[buffer(1)]],
                 constant uint &xs [[buffer(2)]], constant uint &dims [[buffer(3)]],
                 constant float &base [[buffer(4)]], constant uint &pos0 [[buffer(5)]],
                 constant float &factor [[buffer(6)]], constant float &orig_ctx [[buffer(7)]],
                 constant float &beta_fast [[buffer(8)]], constant float &beta_slow [[buffer(9)]],
                 uint3 p [[thread_position_in_grid]]) {
    uint half_ = dims / 2, i = p.x;
    if (i >= half_) return;
    float pos = float(pos0 + p.z);
    float ext = pos * precise::pow(base, -(2.0f * i) / float(dims));
    float theta = ext, msc = 1.0f;
    if (factor > 0) {
        float fs = 1.0f / factor;
        float lo = max(0.0f, floor(float(dims) * precise::log(orig_ctx / (beta_fast * 2.0f * M_PI_F)) /
                                   (2.0f * precise::log(base))));
        float hi = min(float(dims) - 1.0f,
                       ceil(float(dims) * precise::log(orig_ctx / (beta_slow * 2.0f * M_PI_F)) /
                            (2.0f * precise::log(base))));
        float ramp = 1.0f - clamp((float(i) - lo) / max(hi - lo, 0.001f), 0.0f, 1.0f);
        theta = fs * ext * (1.0f - ramp) + ext * ramp;
        msc = 1.0f + 0.1f * precise::log(1.0f / fs);
    }
    float c, s = precise::sincos(theta, c);
    s *= msc;
    c *= msc;
    device float *h = x + (ulong)p.z * xs + p.y * hd;
    float a = h[i], b = h[i + half_];
    h[i] = a * c - b * s;
    h[i + half_] = a * s + b * c;
}

// Causal attention for one (head h, token t), keys lo ..= pos0 + t with
// lo = pos0 + t + 1 - window when window > 0; online softmax in blocks. With
// use_sink, sinks[h] is one more logit with no value. q, out: [t][nh*hd];
// K, V: [pos][nkv*hd]. Grid (nh, T); threadgroup of max(hd, 32) threads.
kernel void attn(device const float *q [[buffer(0)]], device const half *K [[buffer(1)]],
                 device const half *V [[buffer(2)]], device float *out [[buffer(3)]],
                 device const float *sinks [[buffer(4)]], constant uint &hd [[buffer(5)]],
                 constant uint &nh [[buffer(6)]], constant uint &nkv [[buffer(7)]],
                 constant uint &pos0 [[buffer(8)]], constant uint &window [[buffer(9)]],
                 constant uint &use_sink [[buffer(10)]], constant float &scale [[buffer(11)]],
                 uint2 gp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                 uint2 ntg2 [[threads_per_threadgroup]]) {
    uint ntg = ntg2.x;
    threadgroup float qs[512];
    threadgroup float sc[1024];
    threadgroup float tmp[32];
    uint h = gp.x, t = gp.y, g = h / (nh / nkv);
    for (uint i = tid; i < hd; i += ntg) qs[i] = q[((ulong)t * nh + h) * hd + i];
    uint end = pos0 + t + 1;
    uint lo = (window > 0 && end > window) ? end - window : 0;
    float m = use_sink ? sinks[h] : -INFINITY;
    float sum = use_sink ? 1.0f : 0.0f, acc = 0;
    for (uint b = lo; b < end; b += ntg) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint j = b + tid;
        float s = -INFINITY;
        if (j < end) {
            device const half4 *kr = (device const half4 *)(K + ((ulong)j * nkv + g) * hd);
            threadgroup const float4 *q4 = (threadgroup const float4 *)qs;
            float4 a = 0;
            for (uint i = 0; i < hd / 4; i++) a += float4(kr[i]) * q4[i];
            s = (a.x + a.y + a.z + a.w) * scale;
        }
        float bm = simd_max(s);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid % 32 == 0) tmp[tid / 32] = bm;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        bm = -INFINITY;
        for (uint i = 0; i < (ntg + 31) / 32; i++) bm = max(bm, tmp[i]);
        float mn = max(m, bm);
        float pj = j < end ? exp(s - mn) : 0.0f;
        sc[tid] = pj;
        float ps = tg_sum(pj, tmp, tid, ntg);
        float r = exp(m - mn);
        sum = sum * r + ps;
        acc *= r;
        m = mn;
        uint nb = min(ntg, end - b);
        if (tid < hd)
            for (uint jj = 0; jj < nb; jj++) acc += sc[jj] * V[((ulong)(b + jj) * nkv + g) * hd + tid];
    }
    if (tid < hd) out[((ulong)t * nh + h) * hd + tid] = acc / sum;
}

// gpt-oss SwiGLU: g = min(g, lim); u = clamp(u, -lim, lim);
// g[i] = g * sigmoid(alpha * g) * (u + 1).
kernel void swiglu_oai(device float *g [[buffer(0)]], device const float *u [[buffer(1)]],
                       constant uint &n [[buffer(2)]], constant float &alpha [[buffer(3)]],
                       constant float &lim [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    float x = min(g[i], lim);
    g[i] = x / (1.0f + exp(-alpha * x)) * (clamp(u[i], -lim, lim) + 1.0f);
}

// h[t][i] += sum_k wt[t*topk+k] * E[row[t*topk+k]][i]. Grid (d, T).
kernel void moe_sum(device float *h [[buffer(0)]], device const float *E [[buffer(1)]],
                    device const uint *row [[buffer(2)]], device const float *wt [[buffer(3)]],
                    constant uint &d [[buffer(4)]], constant uint &topk [[buffer(5)]],
                    uint2 p [[thread_position_in_grid]]) {
    if (p.x >= d) return;
    float y = 0;
    for (uint k = 0; k < topk; k++) {
        uint j = p.y * topk + k;
        y += E[(ulong)row[j] * d + p.x] * wt[j];
    }
    h[(ulong)p.y * d + p.x] += y;
}

// Top-k routing on the GPU, one simdgroup (32 threads) per token: the k
// largest of E router logits (ties to the lower index), weights softmax over
// the chosen ones. For user z = t*k + s it fills the expert address tables
// (tab0..2 index all E experts), the bias row bid, the input row idx (= t),
// the user offsets off (z, and k*T at the end) and wt.
kernel void route_topk(device const float *lg [[buffer(0)]], constant uint &E [[buffer(1)]],
                       constant uint &k [[buffer(2)]], constant uint &T [[buffer(3)]],
                       device const ulong *tab0 [[buffer(4)]], device const ulong *tab1 [[buffer(5)]],
                       device const ulong *tab2 [[buffer(6)]], device ulong *w0 [[buffer(7)]],
                       device ulong *w1 [[buffer(8)]], device ulong *w2 [[buffer(9)]],
                       device uint *bid [[buffer(10)]], device uint *idx [[buffer(11)]],
                       device uint *off [[buffer(12)]], device float *wt [[buffer(13)]],
                       uint t [[threadgroup_position_in_grid]], uint ln [[thread_index_in_simdgroup]]) {
    device const float *l = lg + (ulong)t * E;
    // Each lane holds experts ln, ln+32, ... (E <= 512).
    float v[16];
    uint ne = (E + 31) / 32;
    for (uint j = 0; j < ne; j++) v[j] = ln + 32 * j < E ? l[ln + 32 * j] : -INFINITY;
    float top[16];
    for (uint s = 0; s < k; s++) {
        float best = -INFINITY;
        uint bi = 0xffffffffu;
        for (uint j = 0; j < ne; j++)
            if (v[j] > best) { best = v[j]; bi = ln + 32 * j; }
        float m = simd_max(best);
        uint e = simd_min(best == m ? bi : 0xffffffffu);
        if (e % 32 == ln) v[e / 32] = -INFINITY;
        top[s] = m;
        if (ln == 0) {
            uint z = t * k + s;
            w0[z] = tab0[e];
            w1[z] = tab1[e];
            w2[z] = tab2[e];
            bid[z] = e;
            idx[z] = t;
            off[z] = z;
        }
    }
    if (ln == 0) {
        float sum = 0;
        for (uint s = 0; s < k; s++) sum += exp(top[s] - top[0]);
        for (uint s = 0; s < k; s++) wt[t * k + s] = exp(top[s] - top[0]) / sum;
        if (t == 0) off[T * k] = T * k;
    }
}

// y[t] = dot(x[t], w), n wide. Grid groups (1, T).
kernel void row_dot(device const float *x [[buffer(0)]], device const float *w [[buffer(1)]],
                    device float *y [[buffer(2)]], constant uint &n [[buffer(3)]],
                    uint2 gp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                    uint2 ntg2 [[threads_per_threadgroup]]) {
    threadgroup float tmp[32];
    device const float *xr = x + (ulong)gp.y * n;
    float s = 0;
    for (uint i = tid; i < n; i += ntg2.x) s += xr[i] * w[i];
    s = tg_sum(s, tmp, tid, ntg2.x);
    if (tid == 0) y[gp.y] = s;
}

// `inject` or `moe_inject` (y into the streams h) fused with the next RMSNorm
// of each stream: one threadgroup per (stream s, token t). moe = 0: y = Y[t];
// moe = 1: y = sum_k wt E[row] + sigmoid(sg[t]) sh[t]. Then h[t][s] += y * 2
// sigmoid(dn[t][lr+s] / hc) and normed[t][s] = rmsnorm(h[t][s]) * nw[s*d ..].
kernel void inject_norm(device float *h [[buffer(0)]], device const float *Y [[buffer(1)]],
                        device const float *dn [[buffer(2)]], constant uint &d [[buffer(3)]],
                        constant uint &hc [[buffer(4)]], constant uint &lr [[buffer(5)]],
                        constant uint &dns [[buffer(6)]], device const float *nw [[buffer(7)]],
                        device float *normed [[buffer(8)]], constant float &eps [[buffer(9)]],
                        constant uint &moe [[buffer(10)]], device const uint *row [[buffer(11)]],
                        device const float *wt [[buffer(12)]], device const float *sg [[buffer(13)]],
                        device const float *sh [[buffer(14)]], constant uint &topk [[buffer(15)]],
                        uint2 gp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                        uint2 ntg2 [[threads_per_threadgroup]]) {
    uint s = gp.x, t = gp.y, ntg = ntg2.x;
    threadgroup float tmp[32];
    float w = 2.0f * sigm(dn[(ulong)t * dns + lr + s] / float(hc));
    device float *hr = h + ((ulong)t * hc + s) * d;
    float ss = 0;
    for (uint i = tid; i < d; i += ntg) {
        float y;
        if (moe) {
            y = 0;
            for (uint k = 0; k < topk; k++) {
                uint j = t * topk + k;
                y += Y[(ulong)row[j] * d + i] * wt[j];
            }
            y += sigm(sg[t]) * sh[(ulong)t * d + i];
        } else {
            y = Y[(ulong)t * d + i];
        }
        float v = hr[i] + y * w;
        hr[i] = v;
        ss += v * v;
    }
    ss = tg_sum(ss, tmp, tid, ntg);
    float k = 1.0f / sqrt(ss / d + eps);
    device float *nr = normed + ((ulong)t * hc + s) * d;
    for (uint i = tid; i < d; i += ntg) nr[i] = hr[i] * k * nw[s * d + i];
}

// `inject_norm` with one threadgroup per token for all its hc (<= 8)
// streams, so the MoE sum is read once rather than once per stream. Same
// sums as `inject_norm`. Grid (1, T).
kernel void inject_norm_tok(device float *h [[buffer(0)]], device const float *Y [[buffer(1)]],
                            device const float *dn [[buffer(2)]], constant uint &d [[buffer(3)]],
                            constant uint &hc [[buffer(4)]], constant uint &lr [[buffer(5)]],
                            constant uint &dns [[buffer(6)]], device const float *nw [[buffer(7)]],
                            device float *normed [[buffer(8)]], constant float &eps [[buffer(9)]],
                            constant uint &moe [[buffer(10)]], device const uint *row [[buffer(11)]],
                            device const float *wt [[buffer(12)]], device const float *sg [[buffer(13)]],
                            device const float *sh [[buffer(14)]], constant uint &topk [[buffer(15)]],
                            uint2 gp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                            uint2 ntg2 [[threads_per_threadgroup]]) {
    uint t = gp.y, ntg = ntg2.x;
    threadgroup float tmp[32];
    float w[8], ss[8];
    for (uint s = 0; s < hc; s++) {
        w[s] = 2.0f * sigm(dn[(ulong)t * dns + lr + s] / float(hc));
        ss[s] = 0;
    }
    device float *ht = h + (ulong)t * hc * d;
    for (uint i = tid; i < d; i += ntg) {
        float y;
        if (moe) {
            y = 0;
            for (uint k = 0; k < topk; k++) {
                uint j = t * topk + k;
                y += Y[(ulong)row[j] * d + i] * wt[j];
            }
            y += sigm(sg[t]) * sh[(ulong)t * d + i];
        } else {
            y = Y[(ulong)t * d + i];
        }
        for (uint s = 0; s < hc; s++) {
            float v = ht[s * d + i] + y * w[s];
            ht[s * d + i] = v;
            ss[s] += v * v;
        }
    }
    for (uint s = 0; s < hc; s++) {
        float k = 1.0f / sqrt(tg_sum(ss[s], tmp, tid, ntg) / d + eps);
        device float *nr = normed + ((ulong)t * hc + s) * d;
        for (uint i = tid; i < d; i += ntg) nr[i] = ht[s * d + i] * k * nw[s * d + i];
    }
}

// Routing for a batch, grouped by expert (every expert resident). Per token
// (one simdgroup each): top-k of E router logits as in `route_topk`; writes
// slot z = t k + s's expert eid[z] and weight wt[z], and counts users per
// expert in cnt (zeroed before).
kernel void route_group(device const float *lg [[buffer(0)]], constant uint &E [[buffer(1)]],
                        constant uint &k [[buffer(2)]], device uint *eid [[buffer(3)]],
                        device float *wt [[buffer(4)]], device atomic_uint *cnt [[buffer(5)]],
                        uint t [[threadgroup_position_in_grid]], uint ln [[thread_index_in_simdgroup]]) {
    device const float *l = lg + (ulong)t * E;
    float v[16];
    uint ne = (E + 31) / 32;
    for (uint j = 0; j < ne; j++) v[j] = ln + 32 * j < E ? l[ln + 32 * j] : -INFINITY;
    float top[16];
    for (uint s = 0; s < k; s++) {
        float best = -INFINITY;
        uint bi = 0xffffffffu;
        for (uint j = 0; j < ne; j++)
            if (v[j] > best) { best = v[j]; bi = ln + 32 * j; }
        float m = simd_max(best);
        uint e = simd_min(best == m ? bi : 0xffffffffu);
        if (e % 32 == ln) v[e / 32] = -INFINITY;
        top[s] = m;
        if (ln == 0) {
            eid[t * k + s] = e;
            atomic_fetch_add_explicit(&cnt[e], 1, memory_order_relaxed);
        }
    }
    if (ln == 0) {
        float sum = 0;
        for (uint s = 0; s < k; s++) sum += exp(top[s] - top[0]);
        for (uint s = 0; s < k; s++) wt[t * k + s] = exp(top[s] - top[0]) / sum;
    }
}

// One thread: user offsets off (E + 1) from the counts, a copy in cur for
// `route_scatter`, and the tiles of each expert's users for `mmtid`: tiles
// of nt users, except that with nt 32 a last part of at most 16 users goes
// to tiles16 instead. Both lists are padded with skipped rows, to `bound`
// and E entries.
kernel void route_scan(device const uint *cnt [[buffer(0)]], constant uint &E [[buffer(1)]],
                       constant uint &nt [[buffer(2)]], constant uint &bound [[buffer(3)]],
                       device uint *off [[buffer(4)]], device uint *cur [[buffer(5)]],
                       device uint2 *tiles [[buffer(6)]], device uint2 *tiles16 [[buffer(7)]]) {
    uint o = 0, n = 0, n16 = 0;
    for (uint e = 0; e < E; e++) {
        off[e] = cur[e] = o;
        uint c = cnt[e], t = 0;
        for (; t + nt <= c || (t < c && (nt == 16 || c - t > 16)); t += nt) tiles[n++] = uint2(e, t);
        if (t < c) tiles16[n16++] = uint2(e, t);
        o += c;
    }
    off[E] = o;
    for (; n < bound; n++) tiles[n] = uint2(0xffffffffu, 0);
    for (; n16 < E; n16++) tiles16[n16] = uint2(0xffffffffu, 0);
}

// Per slot z: a place among its expert's users. idx[place] = token, and
// row[z] = place (where the expert output of slot z lands).
kernel void route_scatter(device const uint *eid [[buffer(0)]], constant uint &k [[buffer(1)]],
                          constant uint &n [[buffer(2)]], device atomic_uint *cur [[buffer(3)]],
                          device uint *idx [[buffer(4)]], device uint *row [[buffer(5)]],
                          uint z [[thread_position_in_grid]]) {
    if (z >= n) return;
    uint p = atomic_fetch_add_explicit(&cur[eid[z]], 1, memory_order_relaxed);
    idx[p] = z / k;
    row[z] = p;
}

// Causal attention for a batch of queries (flash attention): a threadgroup
// takes 8 query tokens t0 .. of head h and walks the keys 8 at a time with
// 8x8 matrix products: S = Q K^T, online softmax per query, O = diag(r) O + P V.
// It has HD / 64 simdgroups, each owning 64 of the HD dims (its share of S is
// summed through threadgroup memory).
// Keys of query t: pos0 + t + 1 of them, the last `window` only when window > 0.
// With use_sink, sinks[h] joins each softmax (gpt-oss). With use_gate, the
// output is scaled by sigmoid(gate[t][h][hd + i]) (gate rows 2 hd per head).
// q: [t][nh][HD], K and V: [key][nkv][HD], out: [t][nh][HD].
template <uint HD>
kernel void fattn(device const float *q [[buffer(0)]], device const half *K [[buffer(1)]],
                  device const half *V [[buffer(2)]], device float *out [[buffer(3)]],
                  device const float *sinks [[buffer(4)]], device const float *gate [[buffer(5)]],
                  constant uint &nh [[buffer(6)]], constant uint &nkv [[buffer(7)]],
                  constant uint &pos0 [[buffer(8)]], constant uint &T [[buffer(9)]],
                  constant uint &window [[buffer(10)]], constant uint &use_sink [[buffer(11)]],
                  constant uint &use_gate [[buffer(12)]], constant float &scale [[buffer(13)]],
                  uint2 gp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                  uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint NSG = HD / 64, NT = 32 * NSG;
    // One staging tile: queries at the start, then each step's keys and
    // values in turn, the output at the end.
    threadgroup float kv[8 * HD];
    threadgroup float sp[NSG * 64], ss[64], dg[64];
    uint h = gp.x, t0 = gp.y * 8, g = h / (nh / nkv), kstride = nkv * HD, d0 = 64 * sg;
    for (uint e = tid; e < 8 * HD; e += NT) {
        uint i = e / HD, t = min(t0 + i, T - 1);
        kv[e] = q[((ulong)t * nh + h) * HD + e % HD] * scale;
    }
    for (uint e = tid; e < 64; e += NT) dg[e] = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 qm[8], o[8];
    for (uint d = 0; d < 8; d++) {
        simdgroup_load(qm[d], kv + d0 + 8 * d, HD);
        o[d] = make_filled_simdgroup_matrix<float, 8, 8>(0);
    }
    // Threads 0..7 keep query tid's running max and sum.
    uint tq = t0 + tid, endq = pos0 + min(tq, T - 1) + 1;
    uint loq = window > 0 && endq > window ? endq - window : 0;
    float m = use_sink ? sinks[h] : -INFINITY, l = use_sink ? 1.0f : 0.0f;
    uint end = pos0 + min(t0 + 8, T);
    uint first = pos0 + t0 + 1, lo = window > 0 && first > window ? first - window : 0;
    for (uint j0 = lo & ~7u; j0 < end; j0 += 8) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = tid; e < 8 * HD; e += NT) {
            uint j = j0 + e / HD;
            bool ok = j < end;
            ulong a = ((ulong)j * kstride) + g * HD + e % HD;
            kv[e] = ok ? K[a] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 s = make_filled_simdgroup_matrix<float, 8, 8>(0);
        for (uint d = 0; d < 8; d++) {
            simdgroup_float8x8 km;
            simdgroup_load(km, kv + d0 + 8 * d, HD, 0, true);
            simdgroup_multiply_accumulate(s, qm[d], km, s);
        }
        simdgroup_store(s, sp + 64 * sg, 8);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = tid; e < 8 * HD; e += NT) {
            uint j = j0 + e / HD;
            kv[e] = j < end ? V[((ulong)j * kstride) + g * HD + e % HD] : 0.0f;
        }
        if (tid < 8) {
            float sv[8], bm = -INFINITY;
            for (uint jj = 0; jj < 8; jj++) {
                float v = 0;
                for (uint k = 0; k < NSG; k++) v += sp[64 * k + tid * 8 + jj];
                uint j = j0 + jj;
                sv[jj] = j >= loq && j < endq ? v : -INFINITY;
                bm = max(bm, sv[jj]);
            }
            float mn = max(m, bm);
            float r = mn == -INFINITY ? 1.0f : exp(m - mn), ps = 0;
            for (uint jj = 0; jj < 8; jj++) {
                float p = sv[jj] == -INFINITY ? 0.0f : exp(sv[jj] - mn);
                ss[tid * 8 + jj] = p;
                ps += p;
            }
            l = l * r + ps;
            m = mn;
            dg[tid * 9] = r;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 pm, rm;
        simdgroup_load(pm, ss, 8);
        simdgroup_load(rm, dg, 8);
        for (uint d = 0; d < 8; d++) {
            simdgroup_float8x8 vm;
            simdgroup_load(vm, kv + d0 + 8 * d, HD);
            simdgroup_multiply(o[d], rm, o[d]);
            simdgroup_multiply_accumulate(o[d], pm, vm, o[d]);
        }
    }
    // O / l per query, staged through qs.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint d = 0; d < 8; d++) simdgroup_store(o[d], kv + d0 + 8 * d, HD);
    if (tid < 8) ss[tid] = l;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < 8 * HD; e += NT) {
        uint i = e / HD, t = t0 + i, c = e % HD;
        if (t >= T) continue;
        float v = kv[e] / ss[i];
        if (use_gate) v *= sigm(gate[(ulong)t * nh * 2 * HD + h * 2 * HD + HD + c]);
        out[((ulong)t * nh + h) * HD + c] = v;
    }
}
#define FATTN(d)                                                                             \
    template [[host_name("fattn_" #d)]] kernel void fattn<d>(device const float *, device const half *, \
        device const half *, device float *, device const float *, device const float *,       \
        constant uint &, constant uint &, constant uint &, constant uint &, constant uint &,     \
        constant uint &, constant uint &, constant float &, uint2, uint, uint);
FATTN(64)
FATTN(128)
FATTN(256)
FATTN(512)


// QSA attention for 8 tokens at once over the union of their key lists. One
// threadgroup per (8 tokens, kv group); token 8 * gp.y + i gets HD / 64
// simdgroups, each holding 64 dims of the group's 8 heads. `sel` holds each
// run's union, key | mask << 24, where mask bit i says token i chose the key;
// `off` gives each run's range. With pos0 != ~0 there are no lists: the keys
// are 0 .. the run's last position, each token taking those up to its own.
// The 8 tokens share every key and value load.
template <uint HD>
kernel void fattn_union(device const float *q [[buffer(0)]], device const half *K [[buffer(1)]],
                        device const half *V [[buffer(2)]], device const float *gate [[buffer(3)]],
                        device float *out [[buffer(4)]], device const uint *sel [[buffer(5)]],
                        device const uint *off [[buffer(6)]], constant uint &nh [[buffer(7)]],
                        constant uint &nkv [[buffer(8)]], constant float &scale [[buffer(9)]],
                        constant uint &T [[buffer(10)]], constant uint &pos0 [[buffer(11)]],
                        uint2 gp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
    constexpr uint NS = HD / 64, NT = 256 * NS;
    threadgroup float kt[8 * HD], vt[8 * HD];
    threadgroup float sp[8 * NS * 64], ss[8 * 64], dg[8 * 64];
    threadgroup uint kj[8];
    uint tok = sg / NS, d0 = 64 * (sg % NS), lead = sg % NS == 0;
    uint g = gp.x, t = min(8 * gp.y + tok, T - 1), h0 = 8 * g, kstride = nkv * HD;
    threadgroup float *myss = ss + 64 * tok, *mydg = dg + 64 * tok;
    for (uint e = tid; e < 8 * 64; e += NT) dg[e] = 0;
    simdgroup_float8x8 qm[8], o[8];
    device const float *qt = q + ((ulong)t * nh + h0) * HD + d0;
    for (uint d = 0; d < 8; d++) {
        simdgroup_load(qm[d], qt + 8 * d, HD);
        o[d] = make_filled_simdgroup_matrix<float, 8, 8>(0);
    }
    bool causal = pos0 != 0xffffffffu;
    uint b0 = causal ? 0 : off[gp.y];
    uint n = causal ? pos0 + min(8 * gp.y + 8, T) : off[gp.y + 1] - b0;
    float m = -INFINITY, l = 0.0f; // lead lanes 0..7: head ln's running max and sum
    for (uint j0 = 0; j0 < n; j0 += 8) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 8) {
            uint j = j0 + tid;
            uint mask = j >= n ? 0 : (0xffu << min(j > pos0 + 8 * gp.y ? j - pos0 - 8 * gp.y : 0u, 8u)) & 0xffu;
            kj[tid] = j >= n ? 0 : causal ? j | mask << 24 : sel[b0 + j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = tid; e < 8 * HD; e += NT) {
            uint w = kj[e / HD];
            ulong a = (ulong)(w & 0xffffffu) * kstride + g * HD + e % HD;
            bool ok = (w >> 24) != 0;
            kt[e] = ok ? K[a] : 0.0f;
            vt[e] = ok ? V[a] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 s = make_filled_simdgroup_matrix<float, 8, 8>(0);
        for (uint d = 0; d < 8; d++) {
            simdgroup_float8x8 km;
            simdgroup_load(km, kt + d0 + 8 * d, HD, 0, true);
            simdgroup_multiply_accumulate(s, qm[d], km, s);
        }
        simdgroup_store(s, sp + 64 * sg, 8);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lead && ln < 8) {
            float sv[8], bm = -INFINITY;
            for (uint jj = 0; jj < 8; jj++) {
                float v = 0;
                for (uint k = 0; k < NS; k++) v += sp[64 * (sg + k) + ln * 8 + jj];
                bool mine = (kj[jj] >> (24 + tok)) & 1;
                sv[jj] = mine ? v * scale : -INFINITY;
                bm = max(bm, sv[jj]);
            }
            float mn = max(m, bm);
            float r = mn == -INFINITY ? 1.0f : exp(m - mn), ps = 0;
            for (uint jj = 0; jj < 8; jj++) {
                float p = sv[jj] == -INFINITY ? 0.0f : exp(sv[jj] - mn);
                myss[ln * 8 + jj] = p;
                ps += p;
            }
            l = l * r + ps;
            m = mn;
            mydg[ln * 9] = r;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 pm, rm;
        simdgroup_load(pm, myss, 8);
        simdgroup_load(rm, mydg, 8);
        for (uint d = 0; d < 8; d++) {
            simdgroup_float8x8 vm;
            simdgroup_load(vm, vt + d0 + 8 * d, HD);
            simdgroup_multiply(o[d], rm, o[d]);
            simdgroup_multiply_accumulate(o[d], pm, vm, o[d]);
        }
    }
    // o /= l per head, then the output gate.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lead && ln < 8) mydg[ln * 9] = 1.0f / l;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (8 * gp.y + tok >= T) return;
    simdgroup_float8x8 rm;
    simdgroup_load(rm, mydg, 8);
    device float *ot = out + ((ulong)t * nh + h0) * HD + d0;
    device const float *gt = gate + (ulong)t * nh * 2 * HD + h0 * 2 * HD + HD + d0;
    for (uint d = 0; d < 8; d++) {
        simdgroup_multiply(o[d], rm, o[d]);
        simdgroup_store(o[d], ot + 8 * d, HD);
    }
    simdgroup_barrier(mem_flags::mem_device);
    for (uint e = ln; e < 8 * 64; e += 32) {
        uint i = e / 64, c = e % 64;
        ot[i * HD + c] *= sigm(gt[i * 2 * HD + c]);
    }
}
#define FATTN_UNION(d)                                                                          \
    template [[host_name("fattn_union_" #d)]] kernel void fattn_union<d>(device const float *, \
        device const half *, device const half *, device const float *, device float *,         \
        device const uint *, device const uint *, constant uint &, constant uint &,                \
        constant float &, constant uint &, constant uint &, uint2, uint, uint, uint);
FATTN_UNION(64)
FATTN_UNION(128)
FATTN_UNION(256)
