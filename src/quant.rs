//! GGML block formats: dequantisation and row-times-vector products.
//!
//! Block layouts follow ggml's `ggml-quants.c`. `dequant_block` writes one
//! block of f32. `QMatrix::matvec` and `matmul` quantise the input to 8 bits
//! and take integer dot products with the weights (NEON dot product or int8
//! matrix multiply on ARM64, AVX2 on x86-64, chosen at run time); float
//! weights dot in f32.

use crate::gguf::GgmlType;
use crate::model::dot8x4;
use crate::team;
mod split;
use rayon::prelude::*;
pub use split::SplitHead;

#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    // One instruction on ARM64 (half-precision conversion is baseline there).
    #[cfg(target_arch = "aarch64")]
    {
        let out: f32;
        // SAFETY: register-only conversion.
        unsafe {
            std::arch::asm!("fcvt {0:s}, {1:h}", out(vreg) out, in(vreg) h,
                options(pure, nomem, nostack, preserves_flags));
        }
        out
    }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("f16c") {
        // SAFETY: `f16c` detected above.
        return unsafe { f16_to_f32_f16c(h) };
    }
    #[cfg(not(target_arch = "aarch64"))]
    f16_to_f32_soft(h)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "f16c")]
unsafe fn f16_to_f32_f16c(h: u16) -> f32 {
    use std::arch::x86_64::*;
    _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h as i32)))
}

#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
fn f16_to_f32_soft(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1f) as u32;
    let man = (h & 0x3ff) as u32;
    let bits = match (exp, man) {
        (0, 0) => sign,
        (0, m) => {
            // subnormal: normalise
            let shift = m.leading_zeros() - 21; // bring the top set bit to bit 10
            sign | ((113 - shift) << 23) | (((m << shift) & 0x3ff) << 13)
        }
        (0x1f, m) => sign | 0x7f80_0000 | (m << 13),
        (e, m) => sign | ((e + 112) << 23) | (m << 13),
    };
    f32::from_bits(bits)
}

#[inline]
fn f16(b: &[u8], i: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([b[i], b[i + 1]]))
}

/// FP4 (E2M1) values times 2; the E8M0 block scale is halved to match (as ggml does).
const KVALUES_MXFP4: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

/// E8M0 exponent to f32, halved.
#[inline]
fn e8m0_half(e: u8) -> f32 {
    let bits = if e < 2 {
        0x0020_0000u32 << e
    } else {
        (e as u32 - 1) << 23
    };
    f32::from_bits(bits)
}

/// Whether the x86-64 kernels may use 512-bit registers: the CPU has
/// AVX-512 (F, BW and VL) and `THETASPOOL_SIMD` is not `avx2`, which keeps
/// the 256-bit code to compare the two on one machine (ADR 46). Kernels that
/// need more, such as VNNI, check for it too.
#[cfg(target_arch = "x86_64")]
pub(crate) fn wide() -> bool {
    static WIDE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *WIDE.get_or_init(|| {
        std::env::var_os("THETASPOOL_SIMD").is_none_or(|v| v != "avx2")
            && std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vl")
    })
}

/// Types with an integer dot path (weights times 8-bit quantised activations).
pub fn int_path(ty: GgmlType) -> bool {
    use GgmlType::*;
    matches!(
        ty,
        Q8_0 | Q4_0 | Q4_1 | Q5_0 | Q5_1 | IQ4NL | MXFP4 | IQ4XS | Q4K | Q5K | Q6K
    )
}

/// The types whose integer weights are not negative and have a minimum to
/// subtract per unit of activation sum.
#[inline(always)]
fn has_min(ty: GgmlType) -> bool {
    matches!(ty, GgmlType::Q4_1 | GgmlType::Q5_1) || k_super(ty).is_some()
}

/// The K types laid out in super-blocks of 256 weights: a super-block's bytes
/// and where its low 4 bits start. Q5_K has the fifth bits before them.
#[inline(always)]
fn k_super(ty: GgmlType) -> Option<(usize, usize)> {
    match ty {
        GgmlType::Q4K => Some((144, 16)),
        GgmlType::Q5K => Some((176, 48)),
        _ => None,
    }
}

/// Set the fifth bit of the 64 weights of Q5_K group `k` (of 4): bit `2k` of
/// `qh[l]` for `lo[l]`, bit `2k + 1` for `hi[l]`.
#[inline(always)]
fn fifth_bits(qh: &[u8], k: usize, lo: &mut [i8; 32], hi: &mut [i8; 32]) {
    for ((lo, hi), &q) in lo.iter_mut().zip(hi.iter_mut()).zip(&qh[..32]) {
        *lo |= (((q >> (2 * k)) & 1) << 4) as i8;
        *hi |= (((q >> (2 * k + 1)) & 1) << 4) as i8;
    }
}

/// The 32 signed weights of a 32-element block of a small block type.
#[inline(always)]
fn unpack32(ty: GgmlType, blk: &[u8], w: &mut [i8; 32]) {
    // NEON: 16 nibbles at once through a table lookup (codebook types) or a
    // subtract (Q4_0).
    #[cfg(target_arch = "aarch64")]
    if ty == GgmlType::Q5_0 {
        // SAFETY: NEON is baseline.
        return unsafe { unpack_q5_0_neon(blk, w) };
    }
    #[cfg(target_arch = "aarch64")]
    if let Some((tab, o)) = match ty {
        GgmlType::IQ4NL => Some((Some(&KVALUES_IQ4NL), 2)),
        GgmlType::MXFP4 => Some((Some(&KVALUES_MXFP4), 1)),
        GgmlType::Q4_0 => Some((None, 2)),
        _ => None,
    } {
        use std::arch::aarch64::*;
        // SAFETY: blk holds 16 bytes from `o`; w is 32 bytes; NEON is baseline.
        unsafe {
            let q = vld1q_u8(blk[o..o + 16].as_ptr());
            let lo = vandq_u8(q, vdupq_n_u8(0xF));
            let hi = vshrq_n_u8(q, 4);
            let (a, b) = match tab {
                Some(t) => {
                    let t = vld1q_s8(t.as_ptr());
                    (vqtbl1q_s8(t, lo), vqtbl1q_s8(t, hi))
                }
                None => {
                    let e = vdupq_n_s8(8);
                    (
                        vsubq_s8(vreinterpretq_s8_u8(lo), e),
                        vsubq_s8(vreinterpretq_s8_u8(hi), e),
                    )
                }
            };
            vst1q_s8(w.as_mut_ptr(), a);
            vst1q_s8(w.as_mut_ptr().add(16), b);
        }
        return;
    }
    match ty {
        GgmlType::IQ4NL => {
            for (j, &q) in blk[2..18].iter().enumerate() {
                w[j] = KVALUES_IQ4NL[(q & 0xF) as usize];
                w[j + 16] = KVALUES_IQ4NL[(q >> 4) as usize];
            }
        }
        GgmlType::MXFP4 => {
            for (j, &q) in blk[1..17].iter().enumerate() {
                w[j] = KVALUES_MXFP4[(q & 0xF) as usize];
                w[j + 16] = KVALUES_MXFP4[(q >> 4) as usize];
            }
        }
        GgmlType::Q4_0 => {
            for (j, &q) in blk[2..18].iter().enumerate() {
                w[j] = (q & 0xF) as i8 - 8;
                w[j + 16] = (q >> 4) as i8 - 8;
            }
        }
        GgmlType::Q5_0 => {
            let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
            for (j, &q) in blk[6..22].iter().enumerate() {
                let h0 = (((qh >> j) << 4) & 0x10) as u8;
                let h1 = ((qh >> (j + 12)) & 0x10) as u8;
                w[j] = ((q & 0xF) | h0) as i8 - 16;
                w[j + 16] = ((q >> 4) | h1) as i8 - 16;
            }
        }
        t => unreachable!("{t:?}"),
    }
}

/// [`unpack32`] of Q5_0, whose fifth bits are one `u32` ahead of the low four.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn unpack_q5_0_neon(blk: &[u8], w: &mut [i8; 32]) {
    use std::arch::aarch64::*;
    // Byte `i` keeps bit `i % 8` of the byte of `qh` that `FROM` names.
    const BITS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    const FROM: [u8; 16] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1];
    let blk = &blk[..22];
    let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
    // SAFETY: the 16 bytes from 6 are inside `blk`; `w` is 32 bytes.
    unsafe {
        let q = vld1q_u8(blk.as_ptr().add(6));
        let qh = vreinterpretq_u8_u32(vdupq_n_u32(qh));
        let (bits, from) = (vld1q_u8(BITS.as_ptr()), vld1q_u8(FROM.as_ptr()));
        let halves = [
            (vandq_u8(q, vdupq_n_u8(0xF)), from),
            (vshrq_n_u8(q, 4), vaddq_u8(from, vdupq_n_u8(2))),
        ];
        for (i, (low, from)) in halves.into_iter().enumerate() {
            let high = vtstq_u8(vqtbl1q_u8(qh, from), bits);
            let v = vorrq_u8(low, vandq_u8(high, vdupq_n_u8(16)));
            let v = vsubq_s8(vreinterpretq_s8_u8(v), vdupq_n_s8(16));
            vst1q_s8(w.as_mut_ptr().add(16 * i), v);
        }
    }
}

/// Block scale of a small block type.
#[inline(always)]
fn scale32(ty: GgmlType, blk: &[u8]) -> f32 {
    if ty == GgmlType::MXFP4 {
        e8m0_half(blk[0])
    } else {
        f16(blk, 0)
    }
}

const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

fn scale_min_k4(j: usize, q: &[u8]) -> (f32, f32) {
    if j < 4 {
        ((q[j] & 63) as f32, (q[j + 4] & 63) as f32)
    } else {
        (
            ((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4)) as f32,
            ((q[j + 4] >> 4) | ((q[j] >> 6) << 4)) as f32,
        )
    }
}

/// Dequantise one block of `ty` from `b` into `y` (block-element count long).
pub fn dequant_block(ty: GgmlType, b: &[u8], y: &mut [f32]) {
    use GgmlType::*;
    match ty {
        F32 => y[0] = f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
        F16 => y[0] = f16(b, 0),
        BF16 => y[0] = f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16),
        Q8_0 => {
            let d = f16(b, 0);
            for (y, &q) in y.iter_mut().zip(&b[2..34]) {
                *y = d * q as i8 as f32;
            }
        }
        IQ4NL | MXFP4 | Q4_0 | Q5_0 => {
            let mut w = [0i8; 32];
            unpack32(ty, b, &mut w);
            let d = scale32(ty, b);
            for (y, w) in y.iter_mut().zip(w) {
                *y = d * w as f32;
            }
        }
        Q4_1 => {
            let (d, m) = (f16(b, 0), f16(b, 2));
            for (j, &q) in b[4..20].iter().enumerate() {
                y[j] = d * (q & 0xF) as f32 + m;
                y[j + 16] = d * (q >> 4) as f32 + m;
            }
        }
        Q5_1 => {
            let (d, m) = (f16(b, 0), f16(b, 2));
            let qh = u32::from_le_bytes([b[4], b[5], b[6], b[7]]);
            for (j, &q) in b[8..24].iter().enumerate() {
                let h0 = (((qh >> j) << 4) & 0x10) as u8;
                let h1 = ((qh >> (j + 12)) & 0x10) as u8;
                y[j] = d * ((q & 0xF) | h0) as f32 + m;
                y[j + 16] = d * ((q >> 4) | h1) as f32 + m;
            }
        }
        IQ4XS => {
            let d = f16(b, 0);
            let sh = u16::from_le_bytes([b[2], b[3]]);
            let sl = &b[4..8];
            for ib in 0..8 {
                let ls = ((sl[ib / 2] >> (4 * (ib % 2))) & 0xF) as i32
                    | ((((sh >> (2 * ib)) & 3) as i32) << 4);
                let dl = d * (ls - 32) as f32;
                let qs = &b[8 + 16 * ib..8 + 16 * (ib + 1)];
                let yb = &mut y[32 * ib..32 * (ib + 1)];
                for (j, &q) in qs.iter().enumerate() {
                    yb[j] = dl * KVALUES_IQ4NL[(q & 0xF) as usize] as f32;
                    yb[j + 16] = dl * KVALUES_IQ4NL[(q >> 4) as usize] as f32;
                }
            }
        }
        Q4K => {
            let (d, dmin) = (f16(b, 0), f16(b, 2));
            let sc = &b[4..16];
            let qs = &b[16..144];
            for k in 0..4 {
                let (s1, m1) = scale_min_k4(2 * k, sc);
                let (s2, m2) = scale_min_k4(2 * k + 1, sc);
                let q = &qs[32 * k..32 * (k + 1)];
                for l in 0..32 {
                    y[64 * k + l] = d * s1 * (q[l] & 0xF) as f32 - dmin * m1;
                    y[64 * k + 32 + l] = d * s2 * (q[l] >> 4) as f32 - dmin * m2;
                }
            }
        }
        Q5K => {
            let (d, dmin) = (f16(b, 0), f16(b, 2));
            let sc = &b[4..16];
            let qh = &b[16..48];
            let qs = &b[48..176];
            for k in 0..4 {
                let (s1, m1) = scale_min_k4(2 * k, sc);
                let (s2, m2) = scale_min_k4(2 * k + 1, sc);
                let (u1, u2) = (1u8 << (2 * k), 2u8 << (2 * k));
                let q = &qs[32 * k..32 * (k + 1)];
                for l in 0..32 {
                    let h1 = if qh[l] & u1 != 0 { 16 } else { 0 };
                    let h2 = if qh[l] & u2 != 0 { 16 } else { 0 };
                    y[64 * k + l] = d * s1 * ((q[l] & 0xF) + h1) as f32 - dmin * m1;
                    y[64 * k + 32 + l] = d * s2 * ((q[l] >> 4) + h2) as f32 - dmin * m2;
                }
            }
        }
        Q6K => {
            let d = f16(b, 208);
            for n in 0..2 {
                let ql = &b[64 * n..64 * (n + 1)];
                let qh = &b[128 + 32 * n..128 + 32 * (n + 1)];
                let sc = &b[192 + 8 * n..192 + 8 * (n + 1)];
                let yb = &mut y[128 * n..128 * (n + 1)];
                for l in 0..32 {
                    let is = l / 16;
                    let q1 = ((ql[l] & 0xF) | ((qh[l] & 3) << 4)) as i32 - 32;
                    let q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
                    let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
                    let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
                    yb[l] = d * (sc[is] as i8 as f32) * q1 as f32;
                    yb[l + 32] = d * (sc[is + 2] as i8 as f32) * q2 as f32;
                    yb[l + 64] = d * (sc[is + 4] as i8 as f32) * q3 as f32;
                    yb[l + 96] = d * (sc[is + 6] as i8 as f32) * q4 as f32;
                }
            }
        }
        t => panic!("dequantisation of {t:?} is not implemented"),
    }
}

/// Borrowed view of a `[rows, cols]` GGML matrix (rows contiguous, as ggml stores them).
#[derive(Clone, Copy)]
pub struct QMatrix<'a> {
    pub ty: GgmlType,
    pub rows: usize,
    pub cols: usize,
    pub data: &'a [u8],
    block: (usize, usize),
}

impl<'a> QMatrix<'a> {
    pub fn new(ty: GgmlType, rows: usize, cols: usize, data: &'a [u8]) -> Self {
        let block = ty
            .block()
            .unwrap_or_else(|| panic!("unsupported type {ty:?}"));
        assert_eq!(
            cols % block.0,
            0,
            "{ty:?}: cols {cols} not a multiple of {}",
            block.0
        );
        assert_eq!(
            data.len(),
            rows * cols / block.0 * block.1,
            "{ty:?}: data size"
        );
        Self {
            ty,
            rows,
            cols,
            data,
            block,
        }
    }

    pub fn row_bytes(&self) -> usize {
        self.cols / self.block.0 * self.block.1
    }

    /// The first `n` rows (all, when there are fewer): the same bytes, no copy.
    pub fn head_rows(&self, n: usize) -> Self {
        let rows = self.rows.min(n);
        Self::new(
            self.ty,
            rows,
            self.cols,
            &self.data[..rows * self.row_bytes()],
        )
    }

    /// Dequantise row `r` into `out`.
    pub fn row_into(&self, r: usize, out: &mut [f32]) {
        let rb = self.row_bytes();
        widen(self.ty, self.block, &self.data[r * rb..(r + 1) * rb], out);
    }

    pub fn row(&self, r: usize) -> Vec<f32> {
        let mut out = vec![0.0; self.cols];
        self.row_into(r, &mut out);
        out
    }

    /// Dot of row `r` with `x`, widening 256 weights at a time. Same sums,
    /// in the same order, as `fdot` over the whole widened row.
    fn row_dot(&self, r: usize, x: &[f32]) -> f32 {
        let (be, bb) = self.block;
        let per = (256 / be).max(1); // blocks per chunk
        let rb = self.row_bytes();
        let (mut acc, mut rest) = ([0.0f32; 8], 0.0);
        let row = &self.data[r * rb..(r + 1) * rb];
        let mut tmp = [0.0f32; 256];
        for (blks, xs) in row.chunks(bb * per).zip(x.chunks(be * per)) {
            widen(self.ty, self.block, blks, &mut tmp[..xs.len()]);
            rest += fdot_lanes(&mut acc, &tmp[..xs.len()], xs);
        }
        acc.iter().sum::<f32>() + rest
    }

    /// `y = W x`, parallel over rows.
    pub fn matvec(&self, x: &[f32], y: &mut [f32]) {
        assert_eq!(x.len(), self.cols);
        assert_eq!(y.len(), self.rows);
        // Aim for ~4 chunks per thread so small-row matrices still balance across threads,
        // keeping the chunk a multiple of 4 for the 4-row SIMD kernels.
        let chunk = if self.rows >= 32 * 4 * rayon::current_num_threads() {
            32
        } else {
            self.rows
                .div_ceil(4 * rayon::current_num_threads())
                .next_multiple_of(4)
                .clamp(4, 32)
        };
        if int_path(self.ty) {
            let xq = Q8::new(x);
            let rows = simd::rows_q8();
            let part =
                |i: usize, ys: &mut [f32]| rows(self, i * chunk, std::slice::from_ref(&xq), ys);
            if team::engaged() {
                team::for_each_chunk_mut(y, chunk, part);
            } else {
                y.par_chunks_mut(chunk)
                    .enumerate()
                    .for_each(|(i, ys)| part(i, ys));
            }
        } else {
            let part = |i: usize, ys: &mut [f32]| self.rows_dot(i * chunk, x, ys);
            if team::engaged() {
                team::for_each_chunk_mut(y, chunk, part);
            } else {
                y.par_chunks_mut(chunk)
                    .enumerate()
                    .for_each(|(i, ys)| part(i, ys));
            }
        }
    }

    /// `W x` for each `(W, x)` in one parallel pass, matching [`Self::matvec`]
    /// bit for bit. Small matrices then share one fork-join instead of each
    /// waking the pool, and an `x` used by several is quantised once.
    pub fn matvecs(jobs: &[(QMatrix<'_>, &[f32])]) -> Vec<Vec<f32>> {
        let jobs: Vec<(QMatrix, &[&[f32]])> = jobs
            .iter()
            .map(|(m, x)| (m.copy(), std::slice::from_ref(x)))
            .collect();
        Self::matmuls(&jobs)
            .into_iter()
            .map(|mut ys| ys.remove(0))
            .collect()
    }

    /// [`Self::matvecs`] with several tokens per matrix: `out[j][t]` is job
    /// `j`'s `W xs[t]`. Each job's weights are read once for all its tokens.
    pub fn matmuls(jobs: &[(QMatrix<'_>, &[&[f32]])]) -> Vec<Vec<Vec<f32>>> {
        const CHUNK: usize = 32;
        // The distinct inputs, and the distinct lists of them that jobs ask
        // for: the kernel takes a job's tokens side by side.
        let mut inputs: Vec<&[f32]> = vec![];
        let mut lists: Vec<Vec<usize>> = vec![];
        let quantised: Vec<Option<usize>> = jobs
            .iter()
            .map(|(m, xs)| {
                assert!(xs.iter().all(|x| x.len() == m.cols));
                int_path(m.ty).then(|| {
                    let list: Vec<usize> = xs
                        .iter()
                        .map(|&x| {
                            let same = |s: &&[f32]| std::ptr::eq(*s, x);
                            inputs.iter().position(same).unwrap_or_else(|| {
                                inputs.push(x);
                                inputs.len() - 1
                            })
                        })
                        .collect();
                    lists.iter().position(|l| *l == list).unwrap_or_else(|| {
                        lists.push(list);
                        lists.len() - 1
                    })
                })
            })
            .collect();
        let quantise = |i: usize| Q8::new(inputs[i]);
        let q: Vec<Q8> = if inputs.len() > 1 && team::engaged() {
            team::map(inputs.len(), quantise)
        } else {
            (0..inputs.len()).map(quantise).collect()
        };
        // One list per input in order, as with one token each: no copies.
        let straight = lists.iter().all(|l| l.len() == 1);
        let seen: Vec<Vec<Q8>> = if straight {
            vec![]
        } else {
            lists
                .iter()
                .map(|l| l.iter().map(|&i| q[i].clone()).collect())
                .collect()
        };
        let rows = simd::rows_q8();
        let prepared: Vec<_> = if straight {
            vec![]
        } else {
            seen.iter().map(|xs| simd::Prepared::new(xs)).collect()
        };
        // Per job, its rows' values: each chunk of rows token by token.
        let mut flat: Vec<Vec<f32>> = jobs
            .iter()
            .map(|(m, xs)| vec![0.0; m.rows * xs.len()])
            .collect();
        let mut chunks: Vec<(usize, usize, &mut [f32])> = flat
            .iter_mut()
            .zip(jobs)
            .enumerate()
            .flat_map(|(j, (y, (_, xs)))| {
                y.chunks_mut(CHUNK * xs.len().max(1))
                    .enumerate()
                    .map(move |(i, c)| (j, i * CHUNK, c))
            })
            .collect();
        let part = |j: usize, r0: usize, out: &mut [f32]| {
            let (m, xs) = &jobs[j];
            match quantised[j] {
                Some(l) if straight => rows(m, r0, std::slice::from_ref(&q[lists[l][0]]), out),
                Some(l) => match &prepared[l] {
                    Some(p) => p.rows(m, r0, out),
                    None => rows(m, r0, &seen[l], out),
                },
                None => m.rows_dot_many(r0, xs, out),
            }
        };
        if team::engaged() {
            team::for_each_chunk_mut(&mut chunks, 1, |_, c| {
                let (j, r0, out) = &mut c[0];
                part(*j, *r0, out);
            });
        } else {
            chunks
                .into_par_iter()
                .for_each(|(j, r0, out)| part(j, r0, out));
        }
        flat.into_iter()
            .zip(jobs)
            .map(|(flat, (m, xs))| match xs.len() {
                0 => vec![],
                1 => vec![flat],
                t => {
                    let mut ys = vec![Vec::with_capacity(m.rows); t];
                    for chunk in flat.chunks(CHUNK * t) {
                        for (y, o) in ys.iter_mut().zip(chunk.chunks(chunk.len() / t)) {
                            y.extend_from_slice(o);
                        }
                    }
                    ys
                }
            })
            .collect()
    }

    /// The same view again.
    fn copy(&self) -> Self {
        Self::new(self.ty, self.rows, self.cols, self.data)
    }

    /// `y = W x` on the caller's thread (used inside outer `experts.par_iter()`
    /// so compute threads do not nest fork-join barriers behind I/O waits).
    pub fn matvec_serial(&self, x: &[f32], y: &mut [f32]) {
        assert_eq!(x.len(), self.cols);
        assert_eq!(y.len(), self.rows);
        if int_path(self.ty) {
            let xq = Q8::new(x);
            simd::rows_q8()(self, 0, std::slice::from_ref(&xq), y);
        } else {
            self.rows_dot(0, x, y);
        }
    }

    /// `ys[t] = W xs[t]` on the caller's thread, matching [`Self::matmul`] bit for bit.
    pub fn matmul_serial(&self, xs: &[impl AsRef<[f32]>]) -> Vec<Vec<f32>> {
        let t = xs.len();
        if t > 512 {
            return xs.chunks(512).flat_map(|c| self.matmul_serial(c)).collect();
        }
        if t == 1 {
            let mut y = vec![0.0; self.rows];
            self.matvec_serial(xs[0].as_ref(), &mut y);
            return vec![y];
        }
        const TILE: usize = 32;
        let q8 = int_path(self.ty);
        let xq: Vec<Q8> = if q8 {
            xs.iter().map(|x| Q8::new(x.as_ref())).collect()
        } else {
            vec![]
        };
        let rows = simd::rows_q8();
        let prepared = simd::Prepared::new(&xq);
        let mut ys = vec![vec![0.0; self.rows]; t];
        let mut buf = vec![0.0; TILE * t];
        for i in 0..self.rows.div_ceil(TILE) {
            let r0 = i * TILE;
            let n = TILE.min(self.rows - r0);
            let out = &mut buf[..n * t];
            out.fill(0.0);
            if let Some(p) = &prepared {
                p.rows(self, r0, out);
            } else if q8 {
                rows(self, r0, &xq, out);
            } else {
                self.rows_dot_many(r0, xs, out);
            }
            for (y, o) in ys.iter_mut().zip(out.chunks(n)) {
                y[r0..r0 + n].copy_from_slice(o);
            }
        }
        ys
    }

    /// `out[k] = row_dot(r0 + k, x)`. BF16 (ARM64 and AVX2 x86-64) and F32
    /// (AVX2 x86-64) run 4 rows at once: the same 8-lane sums in the same order.
    fn rows_dot(&self, r0: usize, x: &[f32], out: &mut [f32]) {
        if self.block_rows(r0, &[x], out) {
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if matches!(self.ty, GgmlType::BF16 | GgmlType::F32)
            && x.len().is_multiple_of(8)
            && std::arch::is_x86_feature_detected!("avx2")
        {
            // Eight rows at a time at 512 bits, then four.
            let mut k = 0;
            if wide() {
                // SAFETY: `wide` detected `avx512f`; `x.len()` is a multiple
                // of 8.
                k = unsafe {
                    if self.ty == GgmlType::BF16 {
                        float_rows_avx512::<true>(self, r0, x, out)
                    } else {
                        float_rows_avx512::<false>(self, r0, x, out)
                    }
                };
            }
            // SAFETY: `avx2` detected above; `x.len()` is a multiple of 8.
            k += unsafe {
                if self.ty == GgmlType::BF16 {
                    float_rows_avx2::<true>(self, r0 + k, x, &mut out[k..])
                } else {
                    float_rows_avx2::<false>(self, r0 + k, x, &mut out[k..])
                }
            };
            for (j, o) in out.iter_mut().enumerate().skip(k) {
                *o = self.row_dot(r0 + j, x);
            }
            return;
        }
        #[cfg_attr(not(target_arch = "aarch64"), allow(unused_mut))]
        let mut k = 0;
        #[cfg(target_arch = "aarch64")]
        if matches!(self.ty, GgmlType::BF16 | GgmlType::F32) && x.len().is_multiple_of(8) {
            while k + 4 <= out.len() {
                let [y] = self.float4(r0 + k, [x]);
                out[k..k + 4].copy_from_slice(&y);
                k += 4;
            }
        }
        for (j, o) in out.iter_mut().enumerate().skip(k) {
            *o = self.row_dot(r0 + j, x);
        }
    }

    /// [`float_dot4`] of rows `r..r + 4` of a BF16 or F32 matrix.
    #[cfg(target_arch = "aarch64")]
    fn float4<const N: usize>(&self, r: usize, xs: [&[f32]; N]) -> [[f32; 4]; N] {
        let rb = self.row_bytes();
        let w = std::array::from_fn(|j| &self.data[(r + j) * rb..(r + j + 1) * rb]);
        if self.ty == GgmlType::BF16 {
            float_dot4::<true, N>(w, xs)
        } else {
            float_dot4::<false, N>(w, xs)
        }
    }

    /// [`Self::rows_dot`] for every token of `xs`, into `out` token by token.
    fn rows_dot_many(&self, r0: usize, xs: &[impl AsRef<[f32]>], out: &mut [f32]) {
        if self.block_rows(r0, xs, out) {
            return;
        }
        let n = out.len() / xs.len();
        #[cfg_attr(not(target_arch = "aarch64"), allow(unused_mut))]
        let mut done = 0;
        // Two tokens share each load of the weights.
        #[cfg(target_arch = "aarch64")]
        if matches!(self.ty, GgmlType::BF16 | GgmlType::F32) && self.cols.is_multiple_of(8) {
            for (o, x) in out.chunks_exact_mut(2 * n).zip(xs.chunks_exact(2)) {
                let x = [x[0].as_ref(), x[1].as_ref()];
                for k in (0..n / 4 * 4).step_by(4) {
                    let [a, b] = self.float4(r0 + k, x);
                    o[k..k + 4].copy_from_slice(&a);
                    o[n + k..n + k + 4].copy_from_slice(&b);
                }
                for (j, x) in x.into_iter().enumerate() {
                    for k in n / 4 * 4..n {
                        o[j * n + k] = self.row_dot(r0 + k, x);
                    }
                }
                done += 2;
            }
        }
        for (o, x) in out.chunks_mut(n).zip(xs).skip(done) {
            self.rows_dot(r0, x.as_ref(), o);
        }
    }

    /// F16, which has no kernel of its own: dequantise each row once for all
    /// of `xs` and take 4 rows together, with the sums of
    /// [`Self::row_dot`]. False, and nothing done, for other matrices.
    fn block_rows(&self, r0: usize, xs: &[impl AsRef<[f32]>], out: &mut [f32]) -> bool {
        let cols = self.cols;
        if self.ty != GgmlType::F16 || !cols.is_multiple_of(8) {
            return false;
        }
        let n = out.len() / xs.len();
        let mut wide = vec![0.0; 4 * cols];
        for k in (0..n).step_by(4) {
            let take = (n - k).min(4);
            for (j, w) in wide.chunks_mut(cols).take(take).enumerate() {
                self.row_into(r0 + k + j, w);
            }
            let w: [&[f32]; 4] = std::array::from_fn(|j| &wide[j * cols..][..cols]);
            for (t, x) in xs.iter().enumerate() {
                let y = dot8x4(x.as_ref(), w);
                out[t * n + k..][..take].copy_from_slice(&y[..take]);
            }
        }
        true
    }

    /// `ys[t] = W xs[t]` for a batch: each tile of rows is read once for all
    /// of `xs` while it sits in cache. Same per-row arithmetic as `matvec`.
    pub fn matmul(&self, xs: &[impl AsRef<[f32]> + Sync]) -> Vec<Vec<f32>> {
        let t = xs.len();
        // One chunk's activations stay in cache across all weight tiles.
        if t > 512 {
            return xs.chunks(512).flat_map(|c| self.matmul(c)).collect();
        }
        let q8 = int_path(self.ty);
        if t == 1 {
            let mut y = vec![0.0; self.rows];
            self.matvec(xs[0].as_ref(), &mut y);
            return vec![y];
        }
        // Tiles of rows: at least 4 a thread when the matrix has the rows for
        // it, or few-row matrices leave threads (and the slow cores) idle.
        let tile_rows = (self.rows / (4 * rayon::current_num_threads()))
            .next_multiple_of(4)
            .clamp(4, 32);
        let engaged = team::engaged();
        let quantise = |i: usize| Q8::new(xs[i].as_ref());
        let xq: Vec<Q8> = if q8 && engaged {
            team::map(t, quantise)
        } else if q8 {
            xs.par_iter().map(|x| Q8::new(x.as_ref())).collect()
        } else {
            vec![]
        };
        let rows = simd::rows_q8();
        let prepared = simd::Prepared::new(&xq);
        let tile = |i: usize| {
            let r0 = i * tile_rows;
            let n = tile_rows.min(self.rows - r0);
            let mut buf = vec![0.0; n * t];
            if let Some(p) = &prepared {
                p.rows(self, r0, &mut buf);
            } else if q8 {
                rows(self, r0, &xq, &mut buf);
            } else {
                // Float weights: the same dots as `matvec`, the tile's
                // rows read from cache for every token after the first.
                self.rows_dot_many(r0, xs, &mut buf);
            }
            buf
        };
        let count = self.rows.div_ceil(tile_rows);
        let tiles: Vec<Vec<f32>> = if engaged {
            team::map(count, tile)
        } else {
            (0..count).into_par_iter().map(tile).collect()
        };
        // Each token's row from the tiles. A big output is tens of MB, so
        // the threads share the copy and the page faults; below 1 MB the
        // fork-join costs more than the copy (measured on an M3 Pro).
        let gather = |j: usize| {
            let mut y = Vec::with_capacity(self.rows);
            for buf in &tiles {
                let n = buf.len() / t;
                y.extend_from_slice(&buf[j * n..(j + 1) * n]);
            }
            y
        };
        if self.rows * t < 1 << 18 {
            (0..t).map(gather).collect()
        } else if engaged {
            team::map(t, gather)
        } else {
            (0..t).into_par_iter().map(gather).collect()
        }
    }

    /// Reference path: dequantise to f32 and dot (no activation quantisation).
    pub fn matvec_f32(&self, x: &[f32], y: &mut [f32]) {
        for (r, yv) in y.iter_mut().enumerate() {
            *yv = self.row_dot(r, x);
        }
    }
}

/// Dequantise whole blocks `b` into `out`, with inline paths for float types.
fn widen(ty: GgmlType, (be, bb): (usize, usize), b: &[u8], out: &mut [f32]) {
    match ty {
        GgmlType::BF16 => {
            for (o, b) in out.iter_mut().zip(b.chunks_exact(2)) {
                *o = f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16);
            }
        }
        GgmlType::F32 => {
            for (o, b) in out.iter_mut().zip(b.chunks_exact(4)) {
                *o = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            }
        }
        GgmlType::F16 => {
            for (o, b) in out.iter_mut().zip(b.chunks_exact(2)) {
                *o = f16(b, 0);
            }
        }
        _ => {
            for (blk, o) in b.chunks_exact(bb).zip(out.chunks_exact_mut(be)) {
                dequant_block(ty, blk, o);
            }
        }
    }
}

/// `row_dot` of 4 bf16 or f32 rows (little-endian bytes) with each of `N`
/// tokens, all `len % 8 == 0` long: per row and token, 8 lane sums of
/// products, added in order, as `fdot_lanes` does. `[token][row]`. More
/// tokens share each load of the weights.
#[cfg(target_arch = "aarch64")]
fn float_dot4<const BF16: bool, const N: usize>(w: [&[u8]; 4], xs: [&[f32]; N]) -> [[f32; 4]; N] {
    use std::arch::aarch64::*;
    let len = xs[0].len();
    let elem = if BF16 { 2 } else { 4 };
    for w in w {
        assert!(w.len() >= elem * len);
    }
    assert!(len.is_multiple_of(8) && xs.iter().all(|x| x.len() == len));
    // SAFETY: each row holds `elem * len` bytes and each token `len` values;
    // reads stay below that.
    unsafe {
        // A bf16 is the high half of an f32: interleave zeros below it.
        let z = vdupq_n_u16(0);
        let mut acc = [[[vdupq_n_f32(0.0); 2]; 4]; N];
        for i in (0..len).step_by(8) {
            for (r, w) in w.iter().enumerate() {
                let (lo, hi) = if BF16 {
                    let v = vld1q_u16(w.as_ptr().add(2 * i).cast());
                    (
                        vreinterpretq_f32_u16(vzip1q_u16(z, v)),
                        vreinterpretq_f32_u16(vzip2q_u16(z, v)),
                    )
                } else {
                    (
                        vld1q_f32(w.as_ptr().add(4 * i).cast()),
                        vld1q_f32(w.as_ptr().add(4 * i + 16).cast()),
                    )
                };
                for (a, x) in acc.iter_mut().zip(xs) {
                    // Multiply, then add (not fused), as the portable code rounds.
                    let x = x.as_ptr().add(i);
                    a[r][0] = vaddq_f32(a[r][0], vmulq_f32(lo, vld1q_f32(x)));
                    a[r][1] = vaddq_f32(a[r][1], vmulq_f32(hi, vld1q_f32(x.add(4))));
                }
            }
        }
        acc.map(|a| {
            a.map(|[a, b]| {
                let mut l = [0.0f32; 8];
                vst1q_f32(l.as_mut_ptr(), a);
                vst1q_f32(l.as_mut_ptr().add(4), b);
                l.iter().sum::<f32>()
            })
        })
    }
}

/// Sets x86-64 `MXCSR` `FTZ | DAZ` (`0x8040`) for the guard's lifetime so
/// subnormal `BF16` / `F32` weights or `silu` products do not trigger ~140-cycle
/// denormal microcode assists during `vmulps` / `vaddps`.
#[cfg(target_arch = "x86_64")]
struct Ftzdaz(u32);

#[cfg(target_arch = "x86_64")]
impl Ftzdaz {
    #[inline]
    fn new() -> Self {
        let mut old = 0u32;
        // SAFETY: reads and sets only FTZ/DAZ bits in this thread's MXCSR, restored on drop.
        unsafe {
            std::arch::asm!("stmxcsr [{p}]", p = in(reg) &mut old, options(nostack, preserves_flags));
            let ftz = old | 0x8040;
            std::arch::asm!("ldmxcsr [{p}]", p = in(reg) &ftz, options(nostack, preserves_flags));
        }
        Self(old)
    }
}

#[cfg(target_arch = "x86_64")]
impl Drop for Ftzdaz {
    #[inline]
    fn drop(&mut self) {
        // SAFETY: restores the exact MXCSR saved in `Ftzdaz::new`.
        unsafe {
            std::arch::asm!("ldmxcsr [{p}]", p = in(reg) &self.0, options(nostack, preserves_flags));
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn float_rows_avx2<const BF16: bool>(
    m: &QMatrix,
    r0: usize,
    x: &[f32],
    out: &mut [f32],
) -> usize {
    use std::arch::x86_64::*;
    let _ftz = Ftzdaz::new();
    let elem = if BF16 { 2 } else { 4 };
    let rb = m.row_bytes();
    assert!(rb >= elem * x.len());
    let mut k = 0;
    while k + 4 <= out.len() {
        let p0 = m.data[(r0 + k) * rb..(r0 + k + 1) * rb].as_ptr();
        let p1 = m.data[(r0 + k + 1) * rb..(r0 + k + 2) * rb].as_ptr();
        let p2 = m.data[(r0 + k + 2) * rb..(r0 + k + 3) * rb].as_ptr();
        let p3 = m.data[(r0 + k + 3) * rb..(r0 + k + 4) * rb].as_ptr();
        let xp = x.as_ptr();
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();
        for i in (0..x.len()).step_by(8) {
            // SAFETY: `i + 8 <= x.len()` and each row slice holds at least `elem * x.len()` bytes.
            unsafe {
                let xv = _mm256_loadu_ps(xp.add(i));
                let off = elem * i;
                let (w0, w1, w2, w3) = if BF16 {
                    // A bf16 is the high half of an f32: zero-extend u16 -> u32 and shift left 16.
                    (
                        _mm256_castsi256_ps(_mm256_slli_epi32(
                            _mm256_cvtepu16_epi32(_mm_loadu_si128(p0.add(off) as *const __m128i)),
                            16,
                        )),
                        _mm256_castsi256_ps(_mm256_slli_epi32(
                            _mm256_cvtepu16_epi32(_mm_loadu_si128(p1.add(off) as *const __m128i)),
                            16,
                        )),
                        _mm256_castsi256_ps(_mm256_slli_epi32(
                            _mm256_cvtepu16_epi32(_mm_loadu_si128(p2.add(off) as *const __m128i)),
                            16,
                        )),
                        _mm256_castsi256_ps(_mm256_slli_epi32(
                            _mm256_cvtepu16_epi32(_mm_loadu_si128(p3.add(off) as *const __m128i)),
                            16,
                        )),
                    )
                } else {
                    (
                        _mm256_loadu_ps(p0.add(off) as *const f32),
                        _mm256_loadu_ps(p1.add(off) as *const f32),
                        _mm256_loadu_ps(p2.add(off) as *const f32),
                        _mm256_loadu_ps(p3.add(off) as *const f32),
                    )
                };
                // Multiply, then add (not fused), matching `fdot_lanes` bit for bit.
                a0 = _mm256_add_ps(a0, _mm256_mul_ps(w0, xv));
                a1 = _mm256_add_ps(a1, _mm256_mul_ps(w1, xv));
                a2 = _mm256_add_ps(a2, _mm256_mul_ps(w2, xv));
                a3 = _mm256_add_ps(a3, _mm256_mul_ps(w3, xv));
            }
        }
        for (j, a) in [a0, a1, a2, a3].into_iter().enumerate() {
            let mut l = [0.0f32; 8];
            // SAFETY: `l` holds 8 f32s.
            unsafe { _mm256_storeu_ps(l.as_mut_ptr(), a) };
            out[k + j] = 0.0 + l[0] + l[1] + l[2] + l[3] + l[4] + l[5] + l[6] + l[7];
        }
        k += 4;
    }
    k
}

/// [`float_rows_avx2`] of 8 rows at a time: two rows' 8 lane sums side by
/// side in a register, each in the same order. Four registers as there, or
/// the adds would wait on each other. Returns the rows done.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx2")]
unsafe fn float_rows_avx512<const BF16: bool>(
    m: &QMatrix,
    r0: usize,
    x: &[f32],
    out: &mut [f32],
) -> usize {
    use std::arch::x86_64::*;
    let _ftz = Ftzdaz::new();
    let elem = if BF16 { 2 } else { 4 };
    let rb = m.row_bytes();
    assert!(rb >= elem * x.len() && x.len().is_multiple_of(8));
    let mut k = 0;
    while k + 8 <= out.len() {
        let rows = &m.data[(r0 + k) * rb..(r0 + k + 8) * rb];
        let p: [*const u8; 8] = std::array::from_fn(|j| rows[j * rb..].as_ptr());
        let mut a = [_mm512_setzero_ps(); 4];
        for i in (0..x.len()).step_by(8) {
            // SAFETY: `i + 8 <= x.len()` and each row holds at least
            // `elem * x.len()` bytes.
            unsafe {
                let xv = _mm256_loadu_si256(x.as_ptr().add(i).cast());
                let xv = _mm512_castsi512_ps(_mm512_broadcast_i64x4(xv));
                let off = elem * i;
                for (j, a) in a.iter_mut().enumerate() {
                    let (lo, hi) = (p[2 * j].add(off), p[2 * j + 1].add(off));
                    let w = if BF16 {
                        let v = _mm256_inserti128_si256::<1>(
                            _mm256_castsi128_si256(_mm_loadu_si128(lo.cast())),
                            _mm_loadu_si128(hi.cast()),
                        );
                        _mm512_slli_epi32(_mm512_cvtepu16_epi32(v), 16)
                    } else {
                        _mm512_inserti64x4(
                            _mm512_castsi256_si512(_mm256_loadu_si256(lo.cast())),
                            _mm256_loadu_si256(hi.cast()),
                            1,
                        )
                    };
                    // Multiply, then add (not fused), as `fdot_lanes`.
                    *a = _mm512_add_ps(*a, _mm512_mul_ps(_mm512_castsi512_ps(w), xv));
                }
            }
        }
        for (j, a) in a.into_iter().enumerate() {
            let mut l = [0.0f32; 16];
            // SAFETY: `l` holds 16 f32s.
            unsafe { _mm512_storeu_ps(l.as_mut_ptr(), a) };
            for (o, l) in out[k + 2 * j..][..2].iter_mut().zip(l.chunks(8)) {
                *o = 0.0 + l[0] + l[1] + l[2] + l[3] + l[4] + l[5] + l[6] + l[7];
            }
        }
        k += 8;
    }
    k
}

/// Add `a.b` into 8 lane sums; returns the dot of the tail past a multiple of 8.
/// The order of these sums decides near-ties in MoE routing (f32 router
/// weights), so changing it changes which experts some tokens pick.
#[inline(always)]
fn fdot_lanes(acc: &mut [f32; 8], a: &[f32], b: &[f32]) -> f32 {
    for (x, y) in a.chunks_exact(8).zip(b.chunks_exact(8)) {
        for i in 0..8 {
            acc[i] += x[i] * y[i];
        }
    }
    let tail = a.len() / 8 * 8;
    a[tail..].iter().zip(&b[tail..]).map(|(x, y)| x * y).sum()
}

/// Block `b` (32 weights) of a row of an integer-path type: unpacks the
/// weights into `w` and returns their scale, the integer scale of each half
/// (Q6K; otherwise 1) and the minimum to subtract per unit of activation
/// sum (see [`has_min`]; otherwise 0). The block's dot with `x` is
/// `d * (h0 * w[..16].x[..16] + h1 * w[16..].x[16..]) - min * sum(x)`.
#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
#[inline(always)]
fn block32(ty: GgmlType, row: &[u8], b: usize, w: &mut [i8; 32]) -> (f32, [i32; 2], f32) {
    block32_k::<simd::Scalar>(ty, row, b, w)
}

#[inline(always)]
fn block32_k<K: Kern>(
    ty: GgmlType,
    row: &[u8],
    b: usize,
    w: &mut [i8; 32],
) -> (f32, [i32; 2], f32) {
    match ty {
        GgmlType::Q8_0 => {
            let blk = &row[34 * b..34 * b + 34];
            w.copy_from_slice(i8s(blk[2..34].try_into().unwrap()));
            (K::f16(blk, 0), [1, 1], 0.0)
        }
        GgmlType::Q4K | GgmlType::Q5K => {
            let (bytes, at) = k_super(ty).expect("a K type");
            let blk = &row[bytes * (b / 8)..bytes * (b / 8 + 1)];
            let (k, half) = ((b % 8) / 2, b % 2);
            let q: &[u8; 32] = blk[at + 32 * k..at + 32 * (k + 1)].try_into().unwrap();
            for (o, &v) in w.iter_mut().zip(q) {
                *o = ((v >> (4 * half)) & 0xF) as i8;
            }
            if ty == GgmlType::Q5K {
                for (o, &h) in w.iter_mut().zip(&blk[16..48]) {
                    *o |= (((h >> (2 * k + half)) & 1) << 4) as i8;
                }
            }
            let (s, mn) = scale_min_k4(b % 8, &blk[4..16]);
            (K::f16(blk, 0) * s, [1, 1], K::f16(blk, 2) * mn)
        }
        GgmlType::Q6K => {
            let blk = &row[210 * (b / 8)..210 * (b / 8 + 1)];
            // Block k of the super-block: half n, quarter j of that half.
            let k = b % 8;
            let (n, j) = (k / 4, k % 4);
            let ql = &blk[64 * n + 32 * (j % 2)..64 * n + 32 * (j % 2) + 32];
            let qh = &blk[128 + 32 * n..128 + 32 * n + 32];
            let shift = 4 * (j / 2);
            for l in 0..32 {
                let lo = (ql[l] >> shift) & 0xF;
                let hi = (qh[l] >> (2 * j)) & 3;
                w[l] = (lo | (hi << 4)) as i8 - 32;
            }
            let sc = &blk[192..208];
            (
                K::f16(blk, 208),
                [sc[2 * k] as i8 as i32, sc[2 * k + 1] as i8 as i32],
                0.0,
            )
        }
        // As Q4_0 and Q5_0 after their minimum, with the codes not centred.
        GgmlType::Q4_1 | GgmlType::Q5_1 => {
            let (bytes, plain, centre) = match ty {
                GgmlType::Q4_1 => (20, GgmlType::Q4_0, 8),
                _ => (24, GgmlType::Q5_0, 16),
            };
            let blk = &row[bytes * b..bytes * (b + 1)];
            K::unpack32(plain, &blk[2..], w);
            w.iter_mut().for_each(|v| *v += centre);
            (K::f16(blk, 0), [1, 1], -K::f16(blk, 2))
        }
        // IQ4_NL codes in a super-block of 8 blocks, a 6-bit scale each.
        GgmlType::IQ4XS => {
            let blk = &row[136 * (b / 8)..136 * (b / 8 + 1)];
            let i = b % 8;
            let high = u16::from_le_bytes([blk[2], blk[3]]) >> (2 * i);
            let ls = ((blk[4 + i / 2] >> (4 * (i % 2))) & 0xF) as i32 | ((high & 3) as i32) << 4;
            // `unpack32` skips 2 bytes before the codes.
            K::unpack32(GgmlType::IQ4NL, &blk[6 + 16 * i..][..18], w);
            (K::f16(blk, 0) * (ls - 32) as f32, [1, 1], 0.0)
        }
        t => {
            let bb = t.block().unwrap().1;
            let blk = &row[bb * b..bb * (b + 1)];
            K::unpack32(t, blk, w);
            let d = if t == GgmlType::MXFP4 {
                e8m0_half(blk[0])
            } else {
                K::f16(blk, 0)
            };
            (d, [1, 1], 0.0)
        }
    }
}

/// 8-bit dot-product primitives, one implementation per instruction set.
/// `I` holds one row-block's partial integer sums, `F` four f32 sums, one per
/// row. Every implementation does, per row r, token t and 32-block b:
/// `acc[b % 2] += f32(dot) * (d_r * d_t)` (fused), `mins += min_r * (d_t * s_t)`,
/// and finally `acc[0] + acc[1] - mins`. The ARM ones (dot product and int8
/// matrix multiply) and x86-64 ones (AVX2 and AVX-VNNI) round identically, so
/// a token gives the same result alone (decoding) as inside a batch.
trait Kern: Copy {
    type I: Copy;
    type F: Copy;
    fn zero() -> Self::F;
    /// Dot of 32 weights with 32 activations.
    fn dot(w: &[i8; 32], x: &[i8; 32]) -> Self::I;
    /// Dot of 32 non-negative weights (`0..=127`, such as Q4K nibbles) with 32 activations.
    #[inline(always)]
    fn dot_u8(w: &[i8; 32], x: &[i8; 32]) -> Self::I {
        Self::dot(w, x)
    }
    /// `h0` times the dot of the first 16 elements plus `h1` times the last 16.
    fn dot_halves(w: &[i8; 32], x: &[i8; 32], h0: i32, h1: i32) -> Self::I;
    /// [`Self::dot`] of four rows with the same activations.
    #[inline(always)]
    fn dot4(w: &[[i8; 32]; 4], x: &[i8; 32]) -> [Self::I; 4] {
        [
            Self::dot(&w[0], x),
            Self::dot(&w[1], x),
            Self::dot(&w[2], x),
            Self::dot(&w[3], x),
        ]
    }
    /// [`Self::dot_u8`] of four rows.
    #[inline(always)]
    fn dot4_u8(w: &[[i8; 32]; 4], x: &[i8; 32]) -> [Self::I; 4] {
        [
            Self::dot_u8(&w[0], x),
            Self::dot_u8(&w[1], x),
            Self::dot_u8(&w[2], x),
            Self::dot_u8(&w[3], x),
        ]
    }
    /// [`Self::dot_halves`] of four rows.
    #[inline(always)]
    fn dot4_halves(w: &[[i8; 32]; 4], x: &[i8; 32], h: &[[i32; 2]; 4]) -> [Self::I; 4] {
        [
            Self::dot_halves(&w[0], x, h[0][0], h[0][1]),
            Self::dot_halves(&w[1], x, h[1][0], h[1][1]),
            Self::dot_halves(&w[2], x, h[2][0], h[2][1]),
            Self::dot_halves(&w[3], x, h[3][0], h[3][1]),
        ]
    }
    /// `acc + f32(sum of i[r]) * (dw[r] * dx)` for each row r.
    fn fma(acc: Self::F, i: [Self::I; 4], dw: &[f32; 4], dx: f32) -> Self::F;
    /// `acc + mw[r] * sx` for each row r.
    fn fma_min(acc: Self::F, mw: &[f32; 4], sx: f32) -> Self::F;
    /// `a0 + a1 - mins`.
    fn finish(a0: Self::F, a1: Self::F, mins: Self::F) -> [f32; 4];
    #[inline(always)]
    fn f16(b: &[u8], i: usize) -> f32 {
        f16(b, i)
    }
    #[inline(always)]
    fn unpack32(ty: GgmlType, blk: &[u8], w: &mut [i8; 32]) {
        unpack32(ty, blk, w)
    }
    #[inline(always)]
    fn unpack_q4k_64(q: &[u8], lo: &mut [i8; 32], hi: &mut [i8; 32]) {
        for (l, &v) in q[..32].iter().enumerate() {
            lo[l] = (v & 0xF) as i8;
            hi[l] = (v >> 4) as i8;
        }
    }
}

#[inline(always)]
fn xb(x: &Q8, b: usize) -> &[i8; 32] {
    // SAFETY: callers check b < x.d.len() and x.q.len() >= 32 * x.d.len().
    unsafe { &*(x.q.as_ptr().add(32 * b) as *const [i8; 32]) }
}

/// Rows `rows` against `N` tokens: `[token][row]`. Each weight block is
/// unpacked once for all N tokens. Written without closures so all helpers
/// inherit the caller's `#[target_feature]` and inline cleanly.
#[inline(always)]
fn rows4<K: Kern, const N: usize>(
    m: &QMatrix,
    ty: GgmlType,
    rows: [usize; 4],
    xs: [&Q8; N],
) -> [[f32; 4]; N] {
    let rb = m.row_bytes();
    let nb = m.cols / 32;
    for x in xs {
        assert!(x.q.len() >= 32 * nb && x.d.len() >= nb && x.s.len() >= nb);
    }
    let w_rows = [
        &m.data[rows[0] * rb..(rows[0] + 1) * rb],
        &m.data[rows[1] * rb..(rows[1] + 1) * rb],
        &m.data[rows[2] * rb..(rows[2] + 1) * rb],
        &m.data[rows[3] * rb..(rows[3] + 1) * rb],
    ];
    #[inline(always)]
    fn finish_all<K: Kern, const N: usize>(
        a0: &[K::F; N],
        a1: &[K::F; N],
        mins: &[K::F; N],
    ) -> [[f32; 4]; N] {
        let mut out = [[0.0; 4]; N];
        for t in 0..N {
            out[t] = K::finish(a0[t], a1[t], mins[t]);
        }
        out
    }
    /// Add block `b` of the 4 rows, unpacked into `w` with scales `dw`, half
    /// scales `h` (Q6K) and minimums `mw` ([`has_min`]), into `acc` and `mins`.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn add<K: Kern, const N: usize>(
        ty: GgmlType,
        xs: [&Q8; N],
        b: usize,
        (w, dw, h, mw): Unpacked4,
        acc: &mut [K::F; N],
        mins: &mut [K::F; N],
    ) {
        for (a, x) in acc.iter_mut().zip(xs) {
            let xq = xb(x, b);
            let i = if ty == GgmlType::Q6K {
                K::dot4_halves(w, xq, h)
            } else if has_min(ty) {
                K::dot4_u8(w, xq)
            } else {
                K::dot4(w, xq)
            };
            // SAFETY: b < nb, checked by the caller.
            *a = K::fma(*a, i, dw, unsafe { *x.d.get_unchecked(b) });
        }
        if has_min(ty) {
            for (mn, x) in mins.iter_mut().zip(xs) {
                // SAFETY: as above.
                let sx = unsafe { *x.d.get_unchecked(b) * *x.s.get_unchecked(b) as f32 };
                *mn = K::fma_min(*mn, mw, sx);
            }
        }
    }
    /// Block `b` of the 4 rows into `acc`.
    #[inline(always)]
    fn block<K: Kern, const N: usize>(
        ty: GgmlType,
        w_rows: &[&[u8]; 4],
        xs: [&Q8; N],
        b: usize,
        acc: &mut [K::F; N],
        mins: &mut [K::F; N],
    ) {
        let mut w = [[0i8; 32]; 4];
        let (mut dw, mut h, mut mw) = ([0.0f32; 4], [[1i32; 2]; 4], [0.0f32; 4]);
        for i in 0..4 {
            (dw[i], h[i], mw[i]) = block32_k::<K>(ty, w_rows[i], b, &mut w[i]);
        }
        add::<K, N>(ty, xs, b, (&w, &dw, &h, &mw), acc, mins);
    }
    let mut mins = [K::zero(); N];
    // Even and odd blocks add into separate sums, so consecutive blocks do
    // not wait on each other's adds.
    let (mut a0, mut a1) = ([K::zero(); N], [K::zero(); N]);
    if let Some((bytes, at)) = k_super(ty) {
        // Scales decoded once per super-block, as `block32` computes them.
        let h = [[1; 2]; 4];
        for sb in 0..nb / 8 {
            let blks: [&[u8]; 4] =
                std::array::from_fn(|i| &w_rows[i][bytes * sb..bytes * (sb + 1)]);
            let (mut dw, mut mw) = ([[0.0f32; 4]; 8], [[0.0f32; 4]; 8]);
            for i in 0..4 {
                let (d, dmin) = (K::f16(blks[i], 0), K::f16(blks[i], 2));
                for j in 0..8 {
                    let (s, mn) = scale_min_k4(j, &blks[i][4..16]);
                    (dw[j][i], mw[j][i]) = (d * s, dmin * mn);
                }
            }
            for k in 0..4 {
                let (mut lo, mut hi) = ([[0i8; 32]; 4], [[0i8; 32]; 4]);
                for i in 0..4 {
                    K::unpack_q4k_64(
                        &blks[i][at + 32 * k..at + 32 * (k + 1)],
                        &mut lo[i],
                        &mut hi[i],
                    );
                    if ty == GgmlType::Q5K {
                        fifth_bits(&blks[i][16..48], k, &mut lo[i], &mut hi[i]);
                    }
                }
                let b = sb * 8 + 2 * k;
                add::<K, N>(
                    ty,
                    xs,
                    b,
                    (&lo, &dw[2 * k], &h, &mw[2 * k]),
                    &mut a0,
                    &mut mins,
                );
                add::<K, N>(
                    ty,
                    xs,
                    b + 1,
                    (&hi, &dw[2 * k + 1], &h, &mw[2 * k + 1]),
                    &mut a1,
                    &mut mins,
                );
            }
        }
        return finish_all::<K, N>(&a0, &a1, &mins);
    }
    if ty == GgmlType::Q6K {
        // A super-block of the 4 rows unpacked at once, as `block32` does.
        let (dw0, mw) = ([0.0f32; 4], [0.0f32; 4]);
        for sb in 0..nb / 8 {
            let blks = [
                &w_rows[0][210 * sb..210 * (sb + 1)],
                &w_rows[1][210 * sb..210 * (sb + 1)],
                &w_rows[2][210 * sb..210 * (sb + 1)],
                &w_rows[3][210 * sb..210 * (sb + 1)],
            ];
            let mut deq = [[[0i8; 32]; 4]; 8];
            let mut dw = dw0;
            for i in 0..4 {
                let blk = blks[i];
                dw[i] = K::f16(blk, 208);
                for n in 0..2 {
                    let ql = &blk[64 * n..64 * (n + 1)];
                    let qh = &blk[128 + 32 * n..128 + 32 * (n + 1)];
                    for l in 0..32 {
                        deq[4 * n][i][l] = ((ql[l] & 0xF) | ((qh[l] & 3) << 4)) as i8 - 32;
                        deq[4 * n + 1][i][l] =
                            ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) as i8 - 32;
                        deq[4 * n + 2][i][l] =
                            ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i8 - 32;
                        deq[4 * n + 3][i][l] =
                            ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i8 - 32;
                    }
                }
            }
            for k in (0..8).step_by(2) {
                let mut hk0 = [[0i32; 2]; 4];
                let mut hk1 = [[0i32; 2]; 4];
                for i in 0..4 {
                    let sc = &blks[i][192..208];
                    hk0[i] = [sc[2 * k] as i8 as i32, sc[2 * k + 1] as i8 as i32];
                    hk1[i] = [sc[2 * k + 2] as i8 as i32, sc[2 * k + 3] as i8 as i32];
                }
                let b = sb * 8 + k;
                add::<K, N>(ty, xs, b, (&deq[k], &dw, &hk0, &mw), &mut a0, &mut mins);
                add::<K, N>(
                    ty,
                    xs,
                    b + 1,
                    (&deq[k + 1], &dw, &hk1, &mw),
                    &mut a1,
                    &mut mins,
                );
            }
        }
        return finish_all::<K, N>(&a0, &a1, &mins);
    }
    // Written as 2i and 2i + 1 so the block's parity is known at compile time.
    for i in 0..nb / 2 {
        block::<K, N>(ty, &w_rows, xs, 2 * i, &mut a0, &mut mins);
        block::<K, N>(ty, &w_rows, xs, 2 * i + 1, &mut a1, &mut mins);
    }
    if nb % 2 == 1 {
        block::<K, N>(ty, &w_rows, xs, nb - 1, &mut a0, &mut mins);
    }
    finish_all::<K, N>(&a0, &a1, &mins)
}

/// Four rows' unpacked block: weights, scales, Q6K half scales, minimums.
type Unpacked4<'a> = (
    &'a [[i8; 32]; 4],
    &'a [f32; 4],
    &'a [[i32; 2]; 4],
    &'a [f32; 4],
);

#[inline(always)]
fn i8s(b: &[u8; 32]) -> &[i8; 32] {
    // SAFETY: same size and alignment.
    unsafe { &*(b as *const [u8; 32] as *const [i8; 32]) }
}

/// Rows `r0..r0 + n` against every token in `xs`; `out` is token-major
/// (`out[t * n + k]`). Rows go 4 at a time (the last group padded by
/// repeating its last row), tokens 4 at a time.
#[inline(always)]
fn rows_q8_body<K: Kern>(m: &QMatrix, ty: GgmlType, r0: usize, xs: &[Q8], out: &mut [f32]) {
    let n = out.len() / xs.len();
    for k in (0..n).step_by(4) {
        let rows = [
            r0 + k.min(n - 1),
            r0 + (k + 1).min(n - 1),
            r0 + (k + 2).min(n - 1),
            r0 + (k + 3).min(n - 1),
        ];
        let take = (n - k).min(4);
        let mut t = 0;
        while t + 4 <= xs.len() {
            let y = rows4::<K, 4>(m, ty, rows, [&xs[t], &xs[t + 1], &xs[t + 2], &xs[t + 3]]);
            for (j, v) in y.into_iter().enumerate() {
                let off = (t + j) * n + k;
                out[off..off + take].copy_from_slice(&v[..take]);
            }
            t += 4;
        }
        for (t, x) in xs.iter().enumerate().skip(t) {
            let v = rows4::<K, 1>(m, ty, rows, [x])[0];
            let off = t * n + k;
            out[off..off + take].copy_from_slice(&v[..take]);
        }
    }
}

/// `rows_q8_body` with one arm per type, so each loop is compiled for a
/// fixed block decoder.
#[inline(always)]
fn rows_q8_typed<K: Kern>(m: &QMatrix, r0: usize, xs: &[Q8], out: &mut [f32]) {
    use GgmlType::*;
    match m.ty {
        Q8_0 => rows_q8_body::<K>(m, Q8_0, r0, xs, out),
        Q4K => rows_q8_body::<K>(m, Q4K, r0, xs, out),
        Q6K => rows_q8_body::<K>(m, Q6K, r0, xs, out),
        IQ4NL => rows_q8_body::<K>(m, IQ4NL, r0, xs, out),
        MXFP4 => rows_q8_body::<K>(m, MXFP4, r0, xs, out),
        Q4_0 => rows_q8_body::<K>(m, Q4_0, r0, xs, out),
        Q5_0 => rows_q8_body::<K>(m, Q5_0, r0, xs, out),
        Q4_1 => rows_q8_body::<K>(m, Q4_1, r0, xs, out),
        Q5_1 => rows_q8_body::<K>(m, Q5_1, r0, xs, out),
        IQ4XS => rows_q8_body::<K>(m, IQ4XS, r0, xs, out),
        Q5K => rows_q8_body::<K>(m, Q5K, r0, xs, out),
        t => unreachable!("{t:?}"),
    }
}

/// Runtime-selected SIMD for the 8-bit dot products. One codebase: NEON dot
/// product and int8 matrix multiply on ARM64, AVX2 on x86-64, portable
/// scalar code elsewhere.
mod simd {
    use super::{Kern, Q8, QMatrix, rows_q8_typed};

    /// Rows `r0..` against tokens `xs`; output token-major, see `rows_q8_body`.
    pub type Rows = fn(&QMatrix, usize, &[Q8], &mut [f32]);

    #[derive(Clone, Copy)]
    pub(super) struct Scalar;
    impl Kern for Scalar {
        type I = i32;
        type F = [f32; 4];
        fn zero() -> [f32; 4] {
            [0.0; 4]
        }
        #[inline(always)]
        fn dot(a: &[i8; 32], b: &[i8; 32]) -> i32 {
            a.iter().zip(b).map(|(&a, &b)| a as i32 * b as i32).sum()
        }
        #[inline(always)]
        fn dot_halves(a: &[i8; 32], b: &[i8; 32], h0: i32, h1: i32) -> i32 {
            let d = |r: std::ops::Range<usize>| -> i32 {
                a[r.clone()]
                    .iter()
                    .zip(&b[r])
                    .map(|(&a, &b)| a as i32 * b as i32)
                    .sum()
            };
            h0 * d(0..16) + h1 * d(16..32)
        }
        #[inline(always)]
        fn fma(acc: [f32; 4], i: [i32; 4], dw: &[f32; 4], dx: f32) -> [f32; 4] {
            std::array::from_fn(|r| acc[r] + i[r] as f32 * (dw[r] * dx))
        }
        #[inline(always)]
        fn fma_min(acc: [f32; 4], mw: &[f32; 4], sx: f32) -> [f32; 4] {
            std::array::from_fn(|r| acc[r] + mw[r] * sx)
        }
        #[inline(always)]
        fn finish(a0: [f32; 4], a1: [f32; 4], mins: [f32; 4]) -> [f32; 4] {
            std::array::from_fn(|r| a0[r] + a1[r] - mins[r])
        }
    }

    fn rows_scalar(m: &QMatrix, r0: usize, xs: &[Q8], y: &mut [f32]) {
        rows_q8_typed::<Scalar>(m, r0, xs, y)
    }

    #[cfg(target_arch = "aarch64")]
    mod neon {
        use super::super::{KVALUES_MXFP4, Q8, QMatrix, f16, scale_min_k4};
        use super::Kern;
        use std::arch::aarch64::*;

        #[derive(Clone, Copy)]
        pub struct Dotprod;
        // SAFETY (all methods): inlined only into functions compiled with
        // `dotprod`, which `rows_q8` enables after detecting it.
        impl Kern for Dotprod {
            type I = int32x4_t;
            type F = float32x4_t;
            #[inline(always)]
            fn zero() -> float32x4_t {
                unsafe { vdupq_n_f32(0.0) }
            }
            #[inline(always)]
            fn dot(a: &[i8; 32], b: &[i8; 32]) -> int32x4_t {
                unsafe {
                    let acc = vdotq_s32(vdupq_n_s32(0), vld1q_s8(a.as_ptr()), vld1q_s8(b.as_ptr()));
                    vdotq_s32(
                        acc,
                        vld1q_s8(a.as_ptr().add(16)),
                        vld1q_s8(b.as_ptr().add(16)),
                    )
                }
            }
            #[inline(always)]
            fn dot_halves(a: &[i8; 32], b: &[i8; 32], h0: i32, h1: i32) -> int32x4_t {
                unsafe {
                    let z = vdupq_n_s32(0);
                    let lo = vdotq_s32(z, vld1q_s8(a.as_ptr()), vld1q_s8(b.as_ptr()));
                    let hi = vdotq_s32(
                        z,
                        vld1q_s8(a.as_ptr().add(16)),
                        vld1q_s8(b.as_ptr().add(16)),
                    );
                    vmlaq_n_s32(vmulq_n_s32(lo, h0), hi, h1)
                }
            }
            #[inline(always)]
            fn fma(acc: float32x4_t, i: [int32x4_t; 4], dw: &[f32; 4], dx: f32) -> float32x4_t {
                unsafe {
                    // Exact per-row sums: [sum i0, sum i1, sum i2, sum i3].
                    let s = vpaddq_s32(vpaddq_s32(i[0], i[1]), vpaddq_s32(i[2], i[3]));
                    let d = vmulq_f32(vld1q_f32(dw.as_ptr()), vdupq_n_f32(dx));
                    vfmaq_f32(acc, vcvtq_f32_s32(s), d)
                }
            }
            #[inline(always)]
            fn fma_min(acc: float32x4_t, mw: &[f32; 4], sx: f32) -> float32x4_t {
                unsafe { vfmaq_f32(acc, vld1q_f32(mw.as_ptr()), vdupq_n_f32(sx)) }
            }
            #[inline(always)]
            fn finish(a0: float32x4_t, a1: float32x4_t, mins: float32x4_t) -> [f32; 4] {
                let mut o = [0.0f32; 4];
                unsafe { vst1q_f32(o.as_mut_ptr(), vsubq_f32(vaddq_f32(a0, a1), mins)) };
                o
            }
        }

        /// Four IEEE 754 binary16 scales to f32 (`fcvtl`, baseline ARM64 NEON,
        /// matching `f16_to_f32` bit for bit; `vcvt_f32_f16` is unstable).
        #[inline(always)]
        fn f16x4_to_f32(h: uint16x4_t) -> float32x4_t {
            let out: float32x4_t;
            // SAFETY: register-only baseline NEON conversion.
            unsafe {
                std::arch::asm!("fcvtl {0:v}.4s, {1:v}.4h", out(vreg) out, in(vreg) h,
                    options(pure, nomem, nostack, preserves_flags));
            }
            out
        }

        /// Four MXFP4 rows against one token, keeping unpack, scales and dot
        /// products in NEON registers. Matches `rows4::<Dotprod, 1>` bit for bit.
        #[inline(always)]
        pub fn rows4_n1_mxfp4(m: &QMatrix, rows: [usize; 4], x: &Q8) -> [f32; 4] {
            let nb = m.cols / 32;
            let rb = m.row_bytes();
            assert_eq!(rb, nb * 17);
            assert!(x.q.len() >= 32 * nb && x.d.len() >= nb);
            let w_rows = [0, 1, 2, 3].map(|i| &m.data[rows[i] * rb..(rows[i] + 1) * rb]);
            let p = w_rows.map(|r| r.as_ptr());
            let xq = x.q.as_ptr();
            let xd = x.d.as_ptr();

            #[inline(always)]
            unsafe fn dot_row(
                p: *const u8,
                lut: int8x16_t,
                mask: uint8x16_t,
                z0: int32x4_t,
                x_lo: int8x16_t,
                x_hi: int8x16_t,
            ) -> int32x4_t {
                // SAFETY: caller guarantees `p` has 17 readable bytes and `dotprod` is enabled.
                unsafe {
                    let q = vld1q_u8(p.add(1));
                    let w_lo = vqtbl1q_s8(lut, vandq_u8(q, mask));
                    let w_hi = vqtbl1q_s8(lut, vshrq_n_u8(q, 4));
                    vdotq_s32(vdotq_s32(z0, w_lo, x_lo), w_hi, x_hi)
                }
            }

            #[allow(clippy::too_many_arguments)]
            #[inline(always)]
            unsafe fn step(
                p: [*const u8; 4],
                xq: *const i8,
                xd: *const f32,
                b: usize,
                lut: int8x16_t,
                mask: uint8x16_t,
                z0: int32x4_t,
                acc: float32x4_t,
            ) -> float32x4_t {
                // SAFETY: caller guarantees `b < nb` and `neon,dotprod` are enabled.
                unsafe {
                    let off = 17 * b;
                    let (b0, b1, b2, b3) =
                        (p[0].add(off), p[1].add(off), p[2].add(off), p[3].add(off));
                    let x_lo = vld1q_s8(xq.add(32 * b));
                    let x_hi = vld1q_s8(xq.add(32 * b + 16));
                    let i0 = dot_row(b0, lut, mask, z0, x_lo, x_hi);
                    let i1 = dot_row(b1, lut, mask, z0, x_lo, x_hi);
                    let i2 = dot_row(b2, lut, mask, z0, x_lo, x_hi);
                    let i3 = dot_row(b3, lut, mask, z0, x_lo, x_hi);

                    let ev = vdupq_n_u32(*b0 as u32);
                    let ev = vsetq_lane_u32(*b1 as u32, ev, 1);
                    let ev = vsetq_lane_u32(*b2 as u32, ev, 2);
                    let ev = vsetq_lane_u32(*b3 as u32, ev, 3);
                    let sub = vshlq_u32(vdupq_n_u32(0x0020_0000), vreinterpretq_s32_u32(ev));
                    let norm = vshlq_n_u32(vsubq_u32(ev, vdupq_n_u32(1)), 23);
                    let dw =
                        vreinterpretq_f32_u32(vbslq_u32(vcltq_u32(ev, vdupq_n_u32(2)), sub, norm));

                    let s = vpaddq_s32(vpaddq_s32(i0, i1), vpaddq_s32(i2, i3));
                    let d = vmulq_f32(dw, vdupq_n_f32(*xd.add(b)));
                    vfmaq_f32(acc, vcvtq_f32_s32(s), d)
                }
            }

            // SAFETY: `p` rows hold `nb * 17` bytes, `xq` holds `nb * 32` bytes,
            // `xd` holds `nb` f32s; inlined only into `rows_dotprod`.
            unsafe {
                let lut = vld1q_s8(KVALUES_MXFP4.as_ptr());
                let mask = vdupq_n_u8(0x0f);
                let z0 = vdupq_n_s32(0);
                let (mut a0, mut a1) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
                for i in 0..nb / 2 {
                    a0 = step(p, xq, xd, 2 * i, lut, mask, z0, a0);
                    a1 = step(p, xq, xd, 2 * i + 1, lut, mask, z0, a1);
                }
                if nb % 2 == 1 {
                    a0 = step(p, xq, xd, nb - 1, lut, mask, z0, a0);
                }
                let mut out = [0.0f32; 4];
                vst1q_f32(out.as_mut_ptr(), vaddq_f32(a0, a1));
                out
            }
        }

        /// Four Q8_0 rows against one token, keeping loads, f16 scales and dot
        /// products in NEON registers. Matches `rows4::<Dotprod, 1>` bit for bit.
        #[inline(always)]
        pub fn rows4_n1_q8_0(m: &QMatrix, rows: [usize; 4], x: &Q8) -> [f32; 4] {
            let nb = m.cols / 32;
            let rb = m.row_bytes();
            assert_eq!(rb, nb * 34);
            assert!(x.q.len() >= 32 * nb && x.d.len() >= nb);
            let w_rows = [0, 1, 2, 3].map(|i| &m.data[rows[i] * rb..(rows[i] + 1) * rb]);
            let p = w_rows.map(|r| r.as_ptr());
            let xq = x.q.as_ptr();
            let xd = x.d.as_ptr();

            #[inline(always)]
            unsafe fn dot_row(
                p: *const u8,
                z0: int32x4_t,
                x_lo: int8x16_t,
                x_hi: int8x16_t,
            ) -> int32x4_t {
                // SAFETY: caller guarantees `p` has 34 readable bytes and `dotprod` is enabled.
                unsafe {
                    let w_lo = vld1q_s8(p.add(2) as *const i8);
                    let w_hi = vld1q_s8(p.add(18) as *const i8);
                    vdotq_s32(vdotq_s32(z0, w_lo, x_lo), w_hi, x_hi)
                }
            }

            #[inline(always)]
            unsafe fn load_f16(p: *const u8) -> u16 {
                // SAFETY: caller guarantees `p` has 2 readable bytes.
                unsafe { u16::from_le((p as *const u16).read_unaligned()) }
            }

            #[inline(always)]
            unsafe fn step(
                p: [*const u8; 4],
                xq: *const i8,
                xd: *const f32,
                b: usize,
                z0: int32x4_t,
                acc: float32x4_t,
            ) -> float32x4_t {
                // SAFETY: caller guarantees `b < nb` and `neon,dotprod` are enabled.
                unsafe {
                    let off = 34 * b;
                    let (b0, b1, b2, b3) =
                        (p[0].add(off), p[1].add(off), p[2].add(off), p[3].add(off));
                    let x_lo = vld1q_s8(xq.add(32 * b));
                    let x_hi = vld1q_s8(xq.add(32 * b + 16));
                    let i0 = dot_row(b0, z0, x_lo, x_hi);
                    let i1 = dot_row(b1, z0, x_lo, x_hi);
                    let i2 = dot_row(b2, z0, x_lo, x_hi);
                    let i3 = dot_row(b3, z0, x_lo, x_hi);

                    let h = vdup_n_u16(load_f16(b0));
                    let h = vset_lane_u16(load_f16(b1), h, 1);
                    let h = vset_lane_u16(load_f16(b2), h, 2);
                    let h = vset_lane_u16(load_f16(b3), h, 3);
                    let dw = f16x4_to_f32(h);

                    let s = vpaddq_s32(vpaddq_s32(i0, i1), vpaddq_s32(i2, i3));
                    let d = vmulq_f32(dw, vdupq_n_f32(*xd.add(b)));
                    vfmaq_f32(acc, vcvtq_f32_s32(s), d)
                }
            }

            // SAFETY: `p` rows hold `nb * 34` bytes, `xq` holds `nb * 32` bytes,
            // `xd` holds `nb` f32s; inlined only into `rows_dotprod`.
            unsafe {
                let z0 = vdupq_n_s32(0);
                let (mut a0, mut a1) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
                for i in 0..nb / 2 {
                    a0 = step(p, xq, xd, 2 * i, z0, a0);
                    a1 = step(p, xq, xd, 2 * i + 1, z0, a1);
                }
                if nb % 2 == 1 {
                    a0 = step(p, xq, xd, nb - 1, z0, a0);
                }
                let mut out = [0.0f32; 4];
                vst1q_f32(out.as_mut_ptr(), vaddq_f32(a0, a1));
                out
            }
        }

        /// Four Q4K or (`FIVE`) Q5_K rows against one token, keeping unpack and dot products in
        /// NEON registers. Matches `rows4::<Dotprod, 1>` bit for bit.
        #[inline(always)]
        pub fn rows4_n1_k<const FIVE: bool>(m: &QMatrix, rows: [usize; 4], x: &Q8) -> [f32; 4] {
            let nb = m.cols / 32;
            let nsb = m.cols / 256;
            let rb = m.row_bytes();
            let (bytes, at) = if FIVE { (176, 48) } else { (144, 16) };
            assert_eq!(nb, nsb * 8);
            assert_eq!(rb, nsb * bytes);
            assert!(x.q.len() >= 32 * nb && x.d.len() >= nb && x.s.len() >= nb);
            let w_rows = [0, 1, 2, 3].map(|i| &m.data[rows[i] * rb..(rows[i] + 1) * rb]);
            let xq = x.q.as_ptr();
            let xd = x.d.as_ptr();
            let xs = x.s.as_ptr();

            #[inline(always)]
            unsafe fn dot_row(
                q: *const u8,
                mask: uint8x16_t,
                z0: int32x4_t,
                x0: (int8x16_t, int8x16_t),
                x1: (int8x16_t, int8x16_t),
                // Q5_K: the fifth bits of these weights, and which bit is
                // the low nibbles'.
                qh: Option<(*const u8, usize)>,
            ) -> (int32x4_t, int32x4_t) {
                // SAFETY: caller guarantees `q` has 32 readable bytes and `dotprod` is enabled.
                unsafe {
                    let q0 = vld1q_u8(q);
                    let q1 = vld1q_u8(q.add(16));
                    let (mut lo0, mut lo1) = (vandq_u8(q0, mask), vandq_u8(q1, mask));
                    let (mut hi0, mut hi1) = (vshrq_n_u8(q0, 4), vshrq_n_u8(q1, 4));
                    if let Some((qh, bit)) = qh {
                        let (h0, h1) = (vld1q_u8(qh), vld1q_u8(qh.add(16)));
                        let fifth = |h: uint8x16_t, bit: usize| {
                            vandq_u8(vtstq_u8(h, vdupq_n_u8(1 << bit)), vdupq_n_u8(16))
                        };
                        (lo0, lo1) = (vorrq_u8(lo0, fifth(h0, bit)), vorrq_u8(lo1, fifth(h1, bit)));
                        (hi0, hi1) = (
                            vorrq_u8(hi0, fifth(h0, bit + 1)),
                            vorrq_u8(hi1, fifth(h1, bit + 1)),
                        );
                    }
                    let (lo0, lo1) = (vreinterpretq_s8_u8(lo0), vreinterpretq_s8_u8(lo1));
                    let (hi0, hi1) = (vreinterpretq_s8_u8(hi0), vreinterpretq_s8_u8(hi1));
                    let d0 = vdotq_s32(vdotq_s32(z0, lo0, x0.0), lo1, x0.1);
                    let d1 = vdotq_s32(vdotq_s32(z0, hi0, x1.0), hi1, x1.1);
                    (d0, d1)
                }
            }

            // SAFETY: `w_rows` hold `nsb * bytes` each, `xq` holds `nb * 32`
            // bytes, `xd` and `xs` hold `nb` entries; inlined only into `rows_dotprod`.
            unsafe {
                let mask = vdupq_n_u8(0x0f);
                let z0 = vdupq_n_s32(0);
                let (mut a0, mut a1, mut mins) =
                    (vdupq_n_f32(0.0), vdupq_n_f32(0.0), vdupq_n_f32(0.0));
                for sb in 0..nsb {
                    let blk = |i: usize| &w_rows[i][bytes * sb..bytes * (sb + 1)];
                    let (mut dw, mut mw) = ([[0.0f32; 4]; 8], [[0.0f32; 4]; 8]);
                    for i in 0..4 {
                        let row = blk(i);
                        let (d, dmin) = (f16(row, 0), f16(row, 2));
                        let sc = &row[4..16];
                        for j in 0..8 {
                            let (s, mn) = scale_min_k4(j, sc);
                            (dw[j][i], mw[j][i]) = (d * s, dmin * mn);
                        }
                    }
                    let qs = [
                        blk(0).as_ptr().add(at),
                        blk(1).as_ptr().add(at),
                        blk(2).as_ptr().add(at),
                        blk(3).as_ptr().add(at),
                    ];
                    for k in 0..4 {
                        let b = 8 * sb + 2 * k;
                        let x0 = (vld1q_s8(xq.add(32 * b)), vld1q_s8(xq.add(32 * b + 16)));
                        let x1 = (
                            vld1q_s8(xq.add(32 * (b + 1))),
                            vld1q_s8(xq.add(32 * (b + 1) + 16)),
                        );
                        let q_off = 32 * k;
                        let qh = |i: usize| FIVE.then(|| (blk(i)[16..48].as_ptr(), 2 * k));
                        let (i0, j0) = dot_row(qs[0].add(q_off), mask, z0, x0, x1, qh(0));
                        let (i1, j1) = dot_row(qs[1].add(q_off), mask, z0, x0, x1, qh(1));
                        let (i2, j2) = dot_row(qs[2].add(q_off), mask, z0, x0, x1, qh(2));
                        let (i3, j3) = dot_row(qs[3].add(q_off), mask, z0, x0, x1, qh(3));

                        let s0 = vpaddq_s32(vpaddq_s32(i0, i1), vpaddq_s32(i2, i3));
                        let dx0 = *xd.add(b);
                        let d0 = vmulq_f32(vld1q_f32(dw[2 * k].as_ptr()), vdupq_n_f32(dx0));
                        a0 = vfmaq_f32(a0, vcvtq_f32_s32(s0), d0);

                        let s1 = vpaddq_s32(vpaddq_s32(j0, j1), vpaddq_s32(j2, j3));
                        let dx1 = *xd.add(b + 1);
                        let d1 = vmulq_f32(vld1q_f32(dw[2 * k + 1].as_ptr()), vdupq_n_f32(dx1));
                        a1 = vfmaq_f32(a1, vcvtq_f32_s32(s1), d1);

                        let sx0 = dx0 * *xs.add(b) as f32;
                        mins = vfmaq_f32(mins, vld1q_f32(mw[2 * k].as_ptr()), vdupq_n_f32(sx0));
                        let sx1 = dx1 * *xs.add(b + 1) as f32;
                        mins = vfmaq_f32(mins, vld1q_f32(mw[2 * k + 1].as_ptr()), vdupq_n_f32(sx1));
                    }
                }
                let mut out = [0.0f32; 4];
                vst1q_f32(out.as_mut_ptr(), vsubq_f32(vaddq_f32(a0, a1), mins));
                out
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "neon,dotprod")]
    pub(super) unsafe fn rows_dotprod(m: &QMatrix, r0: usize, xs: &[Q8], y: &mut [f32]) {
        use super::GgmlType;
        use GgmlType::{MXFP4, Q4K, Q5K, Q8_0};
        if xs.len() == 1 && matches!(m.ty, MXFP4 | Q8_0 | Q4K | Q5K) {
            let n = y.len();
            let x = &xs[0];
            match m.ty {
                GgmlType::MXFP4 => {
                    for k in (0..n).step_by(4) {
                        let rows = std::array::from_fn(|i| r0 + (k + i).min(n - 1));
                        let v = neon::rows4_n1_mxfp4(m, rows, x);
                        for (i, v) in v.into_iter().enumerate().take(n - k) {
                            y[k + i] = v;
                        }
                    }
                }
                GgmlType::Q8_0 => {
                    for k in (0..n).step_by(4) {
                        let rows = std::array::from_fn(|i| r0 + (k + i).min(n - 1));
                        let v = neon::rows4_n1_q8_0(m, rows, x);
                        for (i, v) in v.into_iter().enumerate().take(n - k) {
                            y[k + i] = v;
                        }
                    }
                }
                GgmlType::Q4K => {
                    for k in (0..n).step_by(4) {
                        let rows = std::array::from_fn(|i| r0 + (k + i).min(n - 1));
                        let v = neon::rows4_n1_k::<false>(m, rows, x);
                        for (i, v) in v.into_iter().enumerate().take(n - k) {
                            y[k + i] = v;
                        }
                    }
                }
                GgmlType::Q5K => {
                    for k in (0..n).step_by(4) {
                        let rows = std::array::from_fn(|i| r0 + (k + i).min(n - 1));
                        let v = neon::rows4_n1_k::<true>(m, rows, x);
                        for (i, v) in v.into_iter().enumerate().take(n - k) {
                            y[k + i] = v;
                        }
                    }
                }
                _ => unreachable!(),
            }
            return;
        }
        rows_q8_typed::<neon::Dotprod>(m, r0, xs, y)
    }

    /// Generic `Dotprod` kernel, for tests comparing against `rows_dotprod`'s
    /// dedicated single-token paths.
    #[cfg(all(test, target_arch = "aarch64"))]
    #[target_feature(enable = "neon,dotprod")]
    pub(super) unsafe fn rows_dotprod_generic(m: &QMatrix, r0: usize, xs: &[Q8], y: &mut [f32]) {
        rows_q8_typed::<neon::Dotprod>(m, r0, xs, y)
    }

    #[cfg(target_arch = "x86_64")]
    mod avx2 {
        use super::super::{GgmlType, KVALUES_IQ4NL, KVALUES_MXFP4, Q8, QMatrix};
        use super::{Kern, rows_q8_typed};
        use std::arch::x86_64::*;
        use std::marker::PhantomData;

        // SAFETY (this module): all functions are `#[inline(always)]` without
        // their own `#[target_feature]` and are called only from `rows_avx2`
        // (`avx2,fma,f16c`), `rows_vnni` (and `avxvnni`) or `rows_vnni512` (and
        // `avx512f,avx512vl,avx512vnni`).
        pub trait Dot: Copy {
            /// Whether the caller's features allow the kernels of [`wide`].
            const WIDE: bool = false;
            unsafe fn dot_u8(u: __m256i, s: __m256i) -> __m256i;
            #[inline(always)]
            unsafe fn dot_i8(a: __m256i, b: __m256i) -> __m256i {
                // maddubs / vpdpbusd take unsigned x signed: move `a`'s sign onto `b`
                // (`|b| <= 127` in `Q8`, so `-b` never overflows i8, and `sign(-128, -128)`
                // wraps to `0x80 = 128u8`).
                unsafe { Self::dot_u8(_mm256_sign_epi8(a, a), _mm256_sign_epi8(b, a)) }
            }
        }

        #[derive(Clone, Copy)]
        pub struct Avx2Dot;
        impl Dot for Avx2Dot {
            #[inline(always)]
            unsafe fn dot_u8(u: __m256i, s: __m256i) -> __m256i {
                unsafe { _mm256_madd_epi16(_mm256_maddubs_epi16(u, s), _mm256_set1_epi16(1)) }
            }
        }

        #[derive(Clone, Copy)]
        pub struct VnniDot;
        impl Dot for VnniDot {
            #[inline(always)]
            unsafe fn dot_u8(u: __m256i, s: __m256i) -> __m256i {
                // `_mm256_dpbusd_avx_epi32` is the VEX-encoded `avxvnni` instruction
                // (`_mm256_dpbusd_epi32` is EVEX `avx512vnni,avx512vl`).
                unsafe { _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), u, s) }
            }
        }

        /// The same instruction on CPUs that have it only as a part of AVX-512
        /// (Cascade Lake, Ice Lake, Zen 4).
        #[derive(Clone, Copy)]
        pub struct Vnni512Dot;
        impl Dot for Vnni512Dot {
            #[inline(always)]
            unsafe fn dot_u8(u: __m256i, s: __m256i) -> __m256i {
                unsafe { _mm256_dpbusd_epi32(_mm256_setzero_si256(), u, s) }
            }
        }

        /// 512-bit registers (`avx512f,avx512bw,avx512vl,avx512vnni`): the
        /// kernels of [`wide`]; a lone 256-bit dot is [`Vnni512Dot`]'s.
        #[derive(Clone, Copy)]
        pub struct WideDot;
        impl Dot for WideDot {
            const WIDE: bool = true;
            #[inline(always)]
            unsafe fn dot_u8(u: __m256i, s: __m256i) -> __m256i {
                unsafe { _mm256_dpbusd_epi32(_mm256_setzero_si256(), u, s) }
            }
        }

        #[inline(always)]
        unsafe fn load_u16(p: *const u8) -> u16 {
            unsafe { u16::from_le((p as *const u16).read_unaligned()) }
        }

        #[inline(always)]
        fn f16_1(b: &[u8], i: usize) -> f32 {
            let h = u16::from_le_bytes([b[i], b[i + 1]]);
            unsafe { _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h as i32))) }
        }

        #[inline(always)]
        unsafe fn f16x4(h0: u16, h1: u16, h2: u16, h3: u16) -> __m128 {
            unsafe {
                _mm_cvtph_ps(_mm_setr_epi16(
                    h0 as i16, h1 as i16, h2 as i16, h3 as i16, 0, 0, 0, 0,
                ))
            }
        }

        #[inline(always)]
        unsafe fn e8m0x4_half(e0: u8, e1: u8, e2: u8, e3: u8) -> __m128 {
            unsafe {
                let ev = _mm_setr_epi32(e0 as i32, e1 as i32, e2 as i32, e3 as i32);
                let sub = _mm_sllv_epi32(_mm_set1_epi32(0x0020_0000), ev);
                let norm = _mm_slli_epi32(_mm_sub_epi32(ev, _mm_set1_epi32(1)), 23);
                let lt2 = _mm_cmplt_epi32(ev, _mm_set1_epi32(2));
                _mm_blendv_ps(
                    _mm_castsi128_ps(norm),
                    _mm_castsi128_ps(sub),
                    _mm_castsi128_ps(lt2),
                )
            }
        }

        #[inline(always)]
        unsafe fn unpack_nibs(p: *const u8, mask: __m128i) -> __m256i {
            unsafe {
                let q = _mm_loadu_si128(p as *const __m128i);
                let lo = _mm_and_si128(q, mask);
                let hi = _mm_and_si128(_mm_srli_epi16(q, 4), mask);
                _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo), hi)
            }
        }

        #[inline(always)]
        unsafe fn fma_dw(acc: __m128, i: [__m256i; 4], dw: __m128, dx: f32) -> __m128 {
            unsafe {
                // Per 128-bit half: [i0, i1, i2, i3] partial sums; then add the halves.
                let h =
                    _mm256_hadd_epi32(_mm256_hadd_epi32(i[0], i[1]), _mm256_hadd_epi32(i[2], i[3]));
                let s = _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1));
                fma_sums(acc, s, dw, dx)
            }
        }

        /// `acc + f32(s) * (dw * dx)`, a row per lane.
        #[inline(always)]
        unsafe fn fma_sums(acc: __m128, s: __m128i, dw: __m128, dx: f32) -> __m128 {
            unsafe {
                let d = _mm_mul_ps(dw, _mm_set1_ps(dx));
                _mm_fmadd_ps(_mm_cvtepi32_ps(s), d, acc)
            }
        }

        /// Prefetch the cache line `dist` bytes after `p`. The address may lie past
        /// the end of the matrix: `wrapping_add` keeps that defined, and a prefetch
        /// of such an address does not fault.
        #[inline(always)]
        unsafe fn prefetch(p: *const u8, dist: usize) {
            unsafe { _mm_prefetch::<_MM_HINT_T0>(p.wrapping_add(dist) as *const i8) };
        }

        #[derive(Clone, Copy)]
        pub struct X86<D>(pub PhantomData<D>);

        impl<D: Dot> Kern for X86<D> {
            type I = __m256i;
            type F = __m128;
            #[inline(always)]
            fn zero() -> __m128 {
                unsafe { _mm_setzero_ps() }
            }
            #[inline(always)]
            fn dot(a: &[i8; 32], b: &[i8; 32]) -> __m256i {
                unsafe {
                    let va = _mm256_loadu_si256(a.as_ptr() as *const __m256i);
                    let vb = _mm256_loadu_si256(b.as_ptr() as *const __m256i);
                    D::dot_i8(va, vb)
                }
            }
            #[inline(always)]
            fn dot_u8(a: &[i8; 32], b: &[i8; 32]) -> __m256i {
                unsafe {
                    let va = _mm256_loadu_si256(a.as_ptr() as *const __m256i);
                    let vb = _mm256_loadu_si256(b.as_ptr() as *const __m256i);
                    D::dot_u8(va, vb)
                }
            }
            #[inline(always)]
            fn dot_halves(a: &[i8; 32], b: &[i8; 32], h0: i32, h1: i32) -> __m256i {
                unsafe {
                    let h = _mm256_setr_epi32(h0, h0, h0, h0, h1, h1, h1, h1);
                    _mm256_mullo_epi32(Self::dot(a, b), h)
                }
            }
            #[inline(always)]
            fn dot4(w: &[[i8; 32]; 4], x: &[i8; 32]) -> [__m256i; 4] {
                if D::WIDE {
                    // SAFETY: `WIDE` kernels run with the features.
                    unsafe { wide::dot4_i8(w, x) }
                } else {
                    [
                        Self::dot(&w[0], x),
                        Self::dot(&w[1], x),
                        Self::dot(&w[2], x),
                        Self::dot(&w[3], x),
                    ]
                }
            }
            #[inline(always)]
            fn dot4_u8(w: &[[i8; 32]; 4], x: &[i8; 32]) -> [__m256i; 4] {
                if D::WIDE {
                    // SAFETY: `WIDE` kernels run with the features.
                    unsafe { wide::dot4_u8(w, x) }
                } else {
                    [
                        Self::dot_u8(&w[0], x),
                        Self::dot_u8(&w[1], x),
                        Self::dot_u8(&w[2], x),
                        Self::dot_u8(&w[3], x),
                    ]
                }
            }
            #[inline(always)]
            fn dot4_halves(w: &[[i8; 32]; 4], x: &[i8; 32], h: &[[i32; 2]; 4]) -> [__m256i; 4] {
                let mut i = Self::dot4(w, x);
                for (i, &[h0, h1]) in i.iter_mut().zip(h) {
                    // SAFETY: AVX2 kernels only.
                    unsafe {
                        let h = _mm256_setr_epi32(h0, h0, h0, h0, h1, h1, h1, h1);
                        *i = _mm256_mullo_epi32(*i, h);
                    }
                }
                i
            }
            #[inline(always)]
            fn fma(acc: __m128, i: [__m256i; 4], dw: &[f32; 4], dx: f32) -> __m128 {
                unsafe { fma_dw(acc, i, _mm_loadu_ps(dw.as_ptr()), dx) }
            }
            #[inline(always)]
            fn fma_min(acc: __m128, mw: &[f32; 4], sx: f32) -> __m128 {
                unsafe { _mm_fmadd_ps(_mm_loadu_ps(mw.as_ptr()), _mm_set1_ps(sx), acc) }
            }
            #[inline(always)]
            fn finish(a0: __m128, a1: __m128, mins: __m128) -> [f32; 4] {
                let mut o = [0.0f32; 4];
                unsafe { _mm_storeu_ps(o.as_mut_ptr(), _mm_sub_ps(_mm_add_ps(a0, a1), mins)) };
                o
            }
            #[inline(always)]
            fn f16(b: &[u8], i: usize) -> f32 {
                f16_1(b, i)
            }
            #[inline(always)]
            fn unpack32(ty: GgmlType, blk: &[u8], w: &mut [i8; 32]) {
                unsafe {
                    let mask = _mm_set1_epi8(0x0f);
                    let wv = match ty {
                        GgmlType::IQ4NL => {
                            let lut = _mm256_broadcastsi128_si256(_mm_loadu_si128(
                                KVALUES_IQ4NL.as_ptr() as *const __m128i,
                            ));
                            _mm256_shuffle_epi8(lut, unpack_nibs(blk[2..18].as_ptr(), mask))
                        }
                        GgmlType::MXFP4 => {
                            let lut = _mm256_broadcastsi128_si256(_mm_loadu_si128(
                                KVALUES_MXFP4.as_ptr() as *const __m128i,
                            ));
                            _mm256_shuffle_epi8(lut, unpack_nibs(blk[1..17].as_ptr(), mask))
                        }
                        GgmlType::Q4_0 => _mm256_sub_epi8(
                            unpack_nibs(blk[2..18].as_ptr(), mask),
                            _mm256_set1_epi8(8),
                        ),
                        _ => {
                            super::super::unpack32(ty, blk, w);
                            return;
                        }
                    };
                    _mm256_storeu_si256(w.as_mut_ptr() as *mut __m256i, wv);
                }
            }
            #[inline(always)]
            fn unpack_q4k_64(q: &[u8], lo: &mut [i8; 32], hi: &mut [i8; 32]) {
                unsafe {
                    let v = _mm256_loadu_si256(q[..32].as_ptr() as *const __m256i);
                    let mask = _mm256_set1_epi8(0x0f);
                    _mm256_storeu_si256(lo.as_mut_ptr() as *mut __m256i, _mm256_and_si256(v, mask));
                    _mm256_storeu_si256(
                        hi.as_mut_ptr() as *mut __m256i,
                        _mm256_and_si256(_mm256_srli_epi16(v, 4), mask),
                    );
                }
            }
        }

        /// Four small-block 4-bit rows (`KIND`: 0 = MXFP4, 1 = IQ4NL, 2 = Q4_0)
        /// against `N` tokens, keeping unpack, scales and dot products in registers,
        /// each row's weights read once. Matches `rows4::<X86<D>, N>` bit for bit.
        #[inline(always)]
        fn rows4_small4<D: Dot, const KIND: u8, const N: usize>(
            m: &QMatrix,
            rows: [usize; 4],
            xs: &[Q8; N],
        ) -> [[f32; 4]; N] {
            let nb = m.cols / 32;
            let bb = if KIND == 0 { 17 } else { 18 };
            let qo = if KIND == 0 { 1 } else { 2 };
            let rb = m.row_bytes();
            assert_eq!(rb, nb * bb);
            // MXFP4 only: its rows are about 1.5 KB, so the hardware prefetcher keeps
            // restarting. The next 4 rows are what this thread reads next, so fetch
            // them ahead (0 for the other kinds, where no prefetch is issued).
            let ahead = if KIND == 0 { 4 * rb } else { 0 };
            assert!(xs.iter().all(|x| x.q.len() >= 32 * nb && x.d.len() >= nb));
            let p = [
                m.data[rows[0] * rb..(rows[0] + 1) * rb].as_ptr(),
                m.data[rows[1] * rb..(rows[1] + 1) * rb].as_ptr(),
                m.data[rows[2] * rb..(rows[2] + 1) * rb].as_ptr(),
                m.data[rows[3] * rb..(rows[3] + 1) * rb].as_ptr(),
            ];
            let xq: [*const i8; N] = std::array::from_fn(|t| xs[t].q.as_ptr());
            let xd: [*const f32; N] = std::array::from_fn(|t| xs[t].d.as_ptr());

            #[inline(always)]
            unsafe fn unpack_row<const KIND: u8>(
                p: *const u8,
                qo: usize,
                lut: __m256i,
                mask: __m128i,
                eight: __m256i,
            ) -> __m256i {
                unsafe {
                    let nibs = unpack_nibs(p.add(qo), mask);
                    if KIND == 2 {
                        _mm256_sub_epi8(nibs, eight)
                    } else {
                        _mm256_shuffle_epi8(lut, nibs)
                    }
                }
            }

            #[allow(clippy::too_many_arguments)]
            #[inline(always)]
            unsafe fn step<D: Dot, const KIND: u8, const N: usize>(
                p: [*const u8; 4],
                bb: usize,
                qo: usize,
                xq: [*const i8; N],
                xd: [*const f32; N],
                b: usize,
                lut: __m256i,
                mask: __m128i,
                eight: __m256i,
                mut acc: [__m128; N],
                ahead: usize,
            ) -> [__m128; N] {
                unsafe {
                    let off = bb * b;
                    let (b0, b1, b2, b3) =
                        (p[0].add(off), p[1].add(off), p[2].add(off), p[3].add(off));
                    if KIND == 0 {
                        prefetch(b0, ahead);
                        prefetch(b1, ahead);
                        prefetch(b2, ahead);
                        prefetch(b3, ahead);
                    }
                    let w = [
                        unpack_row::<KIND>(b0, qo, lut, mask, eight),
                        unpack_row::<KIND>(b1, qo, lut, mask, eight),
                        unpack_row::<KIND>(b2, qo, lut, mask, eight),
                        unpack_row::<KIND>(b3, qo, lut, mask, eight),
                    ];
                    let dw = if KIND == 0 {
                        e8m0x4_half(*b0, *b1, *b2, *b3)
                    } else {
                        f16x4(load_u16(b0), load_u16(b1), load_u16(b2), load_u16(b3))
                    };
                    for t in 0..N {
                        let vx = _mm256_loadu_si256(xq[t].add(32 * b) as *const __m256i);
                        let i0 = D::dot_i8(w[0], vx);
                        let i1 = D::dot_i8(w[1], vx);
                        let i2 = D::dot_i8(w[2], vx);
                        let i3 = D::dot_i8(w[3], vx);
                        acc[t] = fma_dw(acc[t], [i0, i1, i2, i3], dw, *xd[t].add(b));
                    }
                    acc
                }
            }

            unsafe {
                let lut = match KIND {
                    0 => _mm256_broadcastsi128_si256(_mm_loadu_si128(
                        KVALUES_MXFP4.as_ptr() as *const __m128i
                    )),
                    1 => _mm256_broadcastsi128_si256(_mm_loadu_si128(
                        KVALUES_IQ4NL.as_ptr() as *const __m128i
                    )),
                    _ => _mm256_setzero_si256(),
                };
                let mask = _mm_set1_epi8(0x0f);
                let eight = _mm256_set1_epi8(8);
                let (mut a0, mut a1) = ([_mm_setzero_ps(); N], [_mm_setzero_ps(); N]);
                for i in 0..nb / 2 {
                    let (even, odd) = (2 * i, 2 * i + 1);
                    a0 = step::<D, KIND, N>(p, bb, qo, xq, xd, even, lut, mask, eight, a0, ahead);
                    a1 = step::<D, KIND, N>(p, bb, qo, xq, xd, odd, lut, mask, eight, a1, ahead);
                }
                if nb % 2 == 1 {
                    let last = nb - 1;
                    a0 = step::<D, KIND, N>(p, bb, qo, xq, xd, last, lut, mask, eight, a0, ahead);
                }
                let mut out = [[0.0f32; 4]; N];
                for t in 0..N {
                    _mm_storeu_ps(out[t].as_mut_ptr(), _mm_add_ps(a0[t], a1[t]));
                }
                out
            }
        }

        /// Four Q8_0 rows against `N` tokens, keeping loads, f16 scales and dot
        /// products in registers. Matches `rows4::<X86<D>, N>` bit for bit.
        #[inline(always)]
        fn rows4_q8_0<D: Dot, const N: usize>(
            m: &QMatrix,
            rows: [usize; 4],
            xs: &[Q8; N],
        ) -> [[f32; 4]; N] {
            let nb = m.cols / 32;
            let rb = m.row_bytes();
            assert_eq!(rb, nb * 34);
            assert!(xs.iter().all(|x| x.q.len() >= 32 * nb && x.d.len() >= nb));
            let p = [
                m.data[rows[0] * rb..(rows[0] + 1) * rb].as_ptr(),
                m.data[rows[1] * rb..(rows[1] + 1) * rb].as_ptr(),
                m.data[rows[2] * rb..(rows[2] + 1) * rb].as_ptr(),
                m.data[rows[3] * rb..(rows[3] + 1) * rb].as_ptr(),
            ];
            let xq: [*const i8; N] = std::array::from_fn(|t| xs[t].q.as_ptr());
            let xd: [*const f32; N] = std::array::from_fn(|t| xs[t].d.as_ptr());

            #[inline(always)]
            unsafe fn step<D: Dot, const N: usize>(
                p: [*const u8; 4],
                xq: [*const i8; N],
                xd: [*const f32; N],
                b: usize,
                mut acc: [__m128; N],
            ) -> [__m128; N] {
                unsafe {
                    let off = 34 * b;
                    let (b0, b1, b2, b3) =
                        (p[0].add(off), p[1].add(off), p[2].add(off), p[3].add(off));
                    let load = |p: *const u8| _mm256_loadu_si256(p.add(2) as *const __m256i);
                    let w = [load(b0), load(b1), load(b2), load(b3)];
                    let dw = f16x4(load_u16(b0), load_u16(b1), load_u16(b2), load_u16(b3));
                    for t in 0..N {
                        let vx = _mm256_loadu_si256(xq[t].add(32 * b) as *const __m256i);
                        let i0 = D::dot_i8(w[0], vx);
                        let i1 = D::dot_i8(w[1], vx);
                        let i2 = D::dot_i8(w[2], vx);
                        let i3 = D::dot_i8(w[3], vx);
                        acc[t] = fma_dw(acc[t], [i0, i1, i2, i3], dw, *xd[t].add(b));
                    }
                    acc
                }
            }

            unsafe {
                let (mut a0, mut a1) = ([_mm_setzero_ps(); N], [_mm_setzero_ps(); N]);
                for i in 0..nb / 2 {
                    a0 = step::<D, N>(p, xq, xd, 2 * i, a0);
                    a1 = step::<D, N>(p, xq, xd, 2 * i + 1, a1);
                }
                if nb % 2 == 1 {
                    a0 = step::<D, N>(p, xq, xd, nb - 1, a0);
                }
                let mut out = [[0.0f32; 4]; N];
                for t in 0..N {
                    _mm_storeu_ps(out[t].as_mut_ptr(), _mm_add_ps(a0[t], a1[t]));
                }
                out
            }
        }

        /// The scales `d * s` and minimums `dmin * m` of the 8 blocks of the
        /// Q4K superblock at `p`, as [`scale_min_k4`] takes them apart.
        #[inline(always)]
        unsafe fn q4k_scales(p: *const u8) -> (__m256, __m256) {
            unsafe {
                let word = |at: usize| u32::from_le((p.add(at) as *const u32).read_unaligned());
                let (a, b, c) = (word(4), word(8), word(12));
                // Blocks 0..4 have their 6 bits in a byte of their own; 4..8
                // take 4 from `c` and 2 from the top of those bytes.
                let eight = |low: u32, high: u32| {
                    let low6 = (low & 0x3f3f_3f3f) as u64;
                    let high6 = (high & 0x0f0f_0f0f) | ((low >> 2) & 0x3030_3030);
                    let bytes = low6 | (high6 as u64) << 32;
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(bytes as i64)))
                };
                let heads = _mm_cvtph_ps(_mm_cvtsi32_si128(word(0) as i32));
                let d = _mm256_broadcastss_ps(heads);
                let dmin = _mm256_broadcastss_ps(_mm_movehdup_ps(heads));
                (
                    _mm256_mul_ps(d, eight(a, c)),
                    _mm256_mul_ps(dmin, eight(b, c >> 4)),
                )
            }
        }

        /// Four rows' 8 values as 8 blocks' 4 rows.
        #[inline(always)]
        unsafe fn by_block(rows: [__m256; 4]) -> [__m128; 8] {
            unsafe {
                let turn = |r: [__m128; 4]| {
                    let (a, b) = (_mm_unpacklo_ps(r[0], r[1]), _mm_unpacklo_ps(r[2], r[3]));
                    let (c, d) = (_mm_unpackhi_ps(r[0], r[1]), _mm_unpackhi_ps(r[2], r[3]));
                    [
                        _mm_movelh_ps(a, b),
                        _mm_movehl_ps(b, a),
                        _mm_movelh_ps(c, d),
                        _mm_movehl_ps(d, c),
                    ]
                };
                let [a, b, c, d] = turn(rows.map(|r| _mm256_castps256_ps128(r)));
                let [e, f, g, h] = turn(rows.map(|r| _mm256_extractf128_ps(r, 1)));
                [a, b, c, d, e, f, g, h]
            }
        }

        /// Four Q4K or (`FIVE`) Q5_K rows against one token, keeping unpack and unsigned-weight
        /// dot products in registers. Matches `rows4::<X86<D>, 1>` bit for bit.
        #[inline(always)]
        fn rows4_n1_k<D: Dot, const FIVE: bool>(m: &QMatrix, rows: [usize; 4], x: &Q8) -> [f32; 4] {
            let nb = m.cols / 32;
            let nsb = m.cols / 256;
            let rb = m.row_bytes();
            assert_eq!(nb, nsb * 8);
            let (bytes, at) = if FIVE { (176, 48) } else { (144, 16) };
            assert_eq!(rb, nsb * bytes);
            assert!(x.q.len() >= 32 * nb && x.d.len() >= nb && x.s.len() >= nb);
            let w_rows = [
                &m.data[rows[0] * rb..(rows[0] + 1) * rb],
                &m.data[rows[1] * rb..(rows[1] + 1) * rb],
                &m.data[rows[2] * rb..(rows[2] + 1) * rb],
                &m.data[rows[3] * rb..(rows[3] + 1) * rb],
            ];
            let xq = x.q.as_ptr();
            let xd = x.d.as_ptr();
            let xs = x.s.as_ptr();

            #[inline(always)]
            unsafe fn dot_row<D: Dot>(
                q: *const u8,
                mask: __m256i,
                vx0: __m256i,
                vx1: __m256i,
                // Q5_K: the fifth bits of these weights, and which bit is
                // the low nibbles'.
                qh: Option<(*const u8, usize)>,
            ) -> (__m256i, __m256i) {
                unsafe {
                    let vq = _mm256_loadu_si256(q as *const __m256i);
                    let mut lo = _mm256_and_si256(vq, mask);
                    let mut hi = _mm256_and_si256(_mm256_srli_epi16(vq, 4), mask);
                    if let Some((qh, bit)) = qh {
                        let h = _mm256_loadu_si256(qh as *const __m256i);
                        let fifth = |bit: usize| {
                            let one = _mm256_set1_epi8((1u8 << bit) as i8);
                            let set = _mm256_cmpeq_epi8(_mm256_and_si256(h, one), one);
                            _mm256_and_si256(set, _mm256_set1_epi8(16))
                        };
                        lo = _mm256_or_si256(lo, fifth(bit));
                        hi = _mm256_or_si256(hi, fifth(bit + 1));
                    }
                    (D::dot_u8(lo, vx0), D::dot_u8(hi, vx1))
                }
            }

            unsafe {
                let mask = _mm256_set1_epi8(0x0f);
                let (mut a0, mut a1, mut mins) =
                    (_mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps());
                // These rows are about 1 KB, so the hardware prefetcher keeps
                // restarting; the next 4 are what this thread reads next.
                let ahead = 4 * rb;
                for sb in 0..nsb {
                    let blks = [
                        &w_rows[0][bytes * sb..bytes * (sb + 1)],
                        &w_rows[1][bytes * sb..bytes * (sb + 1)],
                        &w_rows[2][bytes * sb..bytes * (sb + 1)],
                        &w_rows[3][bytes * sb..bytes * (sb + 1)],
                    ];
                    for row in blks {
                        for line in (0..bytes).step_by(64) {
                            prefetch(row.as_ptr(), ahead + line);
                        }
                    }
                    let scales = [
                        q4k_scales(blks[0].as_ptr()),
                        q4k_scales(blks[1].as_ptr()),
                        q4k_scales(blks[2].as_ptr()),
                        q4k_scales(blks[3].as_ptr()),
                    ];
                    let dw = by_block(scales.map(|s| s.0));
                    let mw = by_block(scales.map(|s| s.1));
                    let qs = [
                        blks[0].as_ptr().add(at),
                        blks[1].as_ptr().add(at),
                        blks[2].as_ptr().add(at),
                        blks[3].as_ptr().add(at),
                    ];
                    for k in 0..4 {
                        let b = 8 * sb + 2 * k;
                        let vx0 = _mm256_loadu_si256(xq.add(32 * b) as *const __m256i);
                        let vx1 = _mm256_loadu_si256(xq.add(32 * (b + 1)) as *const __m256i);
                        let q_off = 32 * k;
                        let qh = |i: usize| FIVE.then(|| (blks[i][16..48].as_ptr(), 2 * k));
                        let (i0, j0) = dot_row::<D>(qs[0].add(q_off), mask, vx0, vx1, qh(0));
                        let (i1, j1) = dot_row::<D>(qs[1].add(q_off), mask, vx0, vx1, qh(1));
                        let (i2, j2) = dot_row::<D>(qs[2].add(q_off), mask, vx0, vx1, qh(2));
                        let (i3, j3) = dot_row::<D>(qs[3].add(q_off), mask, vx0, vx1, qh(3));

                        let dx0 = *xd.add(b);
                        a0 = fma_dw(a0, [i0, i1, i2, i3], dw[2 * k], dx0);

                        let dx1 = *xd.add(b + 1);
                        a1 = fma_dw(a1, [j0, j1, j2, j3], dw[2 * k + 1], dx1);

                        let sx0 = dx0 * *xs.add(b) as f32;
                        mins = _mm_fmadd_ps(mw[2 * k], _mm_set1_ps(sx0), mins);
                        let sx1 = dx1 * *xs.add(b + 1) as f32;
                        mins = _mm_fmadd_ps(mw[2 * k + 1], _mm_set1_ps(sx1), mins);
                    }
                }
                let mut out = [0.0f32; 4];
                _mm_storeu_ps(out.as_mut_ptr(), _mm_sub_ps(_mm_add_ps(a0, a1), mins));
                out
            }
        }

        /// Rows `r0..` against the `N` tokens `xs` with the register kernels,
        /// four rows at a time; `y` as `rows_q8_body` lays it out.
        #[inline(always)]
        fn in_registers<D: Dot, const N: usize>(
            m: &QMatrix,
            r0: usize,
            xs: &[Q8],
            first: usize,
            n: usize,
            y: &mut [f32],
        ) {
            let xs: &[Q8; N] = xs[first..].first_chunk().expect("N tokens");
            for k in (0..n).step_by(4) {
                let rows = [
                    r0 + k.min(n - 1),
                    r0 + (k + 1).min(n - 1),
                    r0 + (k + 2).min(n - 1),
                    r0 + (k + 3).min(n - 1),
                ];
                let v = match m.ty {
                    GgmlType::MXFP4 if D::WIDE => wide::rows4_small::<0, N>(m, rows, xs),
                    GgmlType::IQ4NL if D::WIDE => wide::rows4_small::<1, N>(m, rows, xs),
                    GgmlType::Q4_0 if D::WIDE => wide::rows4_small::<2, N>(m, rows, xs),
                    GgmlType::Q8_0 if D::WIDE => wide::rows4_small::<3, N>(m, rows, xs),
                    GgmlType::Q4K if D::WIDE => wide::rows4_k::<false, N>(m, rows, xs),
                    GgmlType::Q5K if D::WIDE => wide::rows4_k::<true, N>(m, rows, xs),
                    GgmlType::MXFP4 => rows4_small4::<D, 0, N>(m, rows, xs),
                    GgmlType::IQ4NL => rows4_small4::<D, 1, N>(m, rows, xs),
                    GgmlType::Q4_0 => rows4_small4::<D, 2, N>(m, rows, xs),
                    GgmlType::Q8_0 => rows4_q8_0::<D, N>(m, rows, xs),
                    _ => unreachable!(),
                };
                let take = (n - k).min(4);
                for (t, v) in v.iter().enumerate() {
                    y[(first + t) * n + k..][..take].copy_from_slice(&v[..take]);
                }
            }
        }

        /// The 512-bit kernels: two rows' 32 weights in one register, so the
        /// unpacking and the dot products take half the instructions. The
        /// integers are the same as at 256 bits and the f32 operations are
        /// the 128-bit ones above, so the bits are too.
        mod wide {
            use super::*;

            /// `a` in the low half, `b` in the high one.
            #[inline(always)]
            unsafe fn join(a: __m256i, b: __m256i) -> __m512i {
                unsafe { _mm512_inserti64x4(_mm512_castsi256_si512(a), b, 1) }
            }

            #[inline(always)]
            unsafe fn load2(a: *const u8, b: *const u8) -> __m512i {
                unsafe { join(_mm256_loadu_si256(a.cast()), _mm256_loadu_si256(b.cast())) }
            }

            /// 32 activations for each of two rows.
            #[inline(always)]
            unsafe fn both(x: *const i8) -> __m512i {
                unsafe { _mm512_broadcast_i64x4(_mm256_loadu_si256(x.cast())) }
            }

            /// The rows of `d01` and `d23` (8 lanes each) as they are.
            #[inline(always)]
            unsafe fn split(d01: __m512i, d23: __m512i) -> [__m256i; 4] {
                unsafe {
                    [
                        _mm512_castsi512_si256(d01),
                        _mm512_extracti64x4_epi64(d01, 1),
                        _mm512_castsi512_si256(d23),
                        _mm512_extracti64x4_epi64(d23, 1),
                    ]
                }
            }

            /// Each row's sum of its 8 lanes, in one register.
            #[inline(always)]
            unsafe fn sums(d01: __m512i, d23: __m512i) -> __m128i {
                unsafe {
                    // Per 128 bits: [d01, d23, d01, d23], half sums.
                    let a = _mm512_add_epi32(
                        _mm512_unpacklo_epi32(d01, d23),
                        _mm512_unpackhi_epi32(d01, d23),
                    );
                    let a = _mm512_add_epi32(a, _mm512_shuffle_epi32(a, 0x4e));
                    // Low half: parts of rows 0 and 2; high: of 1 and 3.
                    let u = _mm256_unpacklo_epi32(
                        _mm512_castsi512_si256(a),
                        _mm512_extracti64x4_epi64(a, 1),
                    );
                    _mm_add_epi32(_mm256_castsi256_si128(u), _mm256_extracti128_si256(u, 1))
                }
            }

            #[inline(always)]
            pub unsafe fn dot4_u8(w: &[[i8; 32]; 4], x: &[i8; 32]) -> [__m256i; 4] {
                unsafe {
                    let z = _mm512_setzero_si512();
                    let x = both(x.as_ptr());
                    let p = w.as_ptr().cast::<u8>();
                    split(
                        _mm512_dpbusd_epi32(z, _mm512_loadu_si512(p.cast()), x),
                        _mm512_dpbusd_epi32(z, _mm512_loadu_si512(p.add(64).cast()), x),
                    )
                }
            }

            /// Signed weights: their sign moves onto the activations, as
            /// [`Dot::dot_i8`] does (there is no 512-bit `vpsignb`).
            #[inline(always)]
            pub unsafe fn dot4_i8(w: &[[i8; 32]; 4], x: &[i8; 32]) -> [__m256i; 4] {
                unsafe {
                    let z = _mm512_setzero_si512();
                    let x = both(x.as_ptr());
                    let p = w.as_ptr().cast::<u8>();
                    let mut d = [z; 2];
                    for (i, d) in d.iter_mut().enumerate() {
                        let w = _mm512_loadu_si512(p.add(64 * i).cast());
                        let x = _mm512_mask_sub_epi8(x, _mm512_movepi8_mask(w), z, x);
                        *d = _mm512_dpbusd_epi32(z, _mm512_abs_epi8(w), x);
                    }
                    split(d[0], d[1])
                }
            }

            /// Four rows of a type with 32-weight blocks against `N` tokens
            /// (`KIND`: 0 = MXFP4, 1 = IQ4NL, 2 = Q4_0, 3 = Q8_0). The dot
            /// instruction takes unsigned weights: each gets `c` added, and
            /// the sums start at minus `c` times the activations.
            #[inline(always)]
            pub fn rows4_small<const KIND: u8, const N: usize>(
                m: &QMatrix,
                rows: [usize; 4],
                xs: &[Q8; N],
            ) -> [[f32; 4]; N] {
                let nb = m.cols / 32;
                let bb = match KIND {
                    0 => 17,
                    3 => 34,
                    _ => 18,
                };
                let rb = m.row_bytes();
                assert_eq!(rb, nb * bb);
                let ahead = if KIND == 0 { 4 * rb } else { 0 };
                assert!(xs.iter().all(|x| x.q.len() >= 32 * nb && x.d.len() >= nb));
                let p = [
                    m.data[rows[0] * rb..(rows[0] + 1) * rb].as_ptr(),
                    m.data[rows[1] * rb..(rows[1] + 1) * rb].as_ptr(),
                    m.data[rows[2] * rb..(rows[2] + 1) * rb].as_ptr(),
                    m.data[rows[3] * rb..(rows[3] + 1) * rb].as_ptr(),
                ];
                // SAFETY: the rows hold `nb * bb` bytes and each token `nb`
                // blocks; the caller has the features.
                unsafe {
                    // Codebook values plus 128.
                    let lut = if KIND < 2 {
                        let t = if KIND == 0 {
                            &KVALUES_MXFP4
                        } else {
                            &KVALUES_IQ4NL
                        };
                        let t = _mm_loadu_si128(t.as_ptr().cast());
                        _mm512_broadcast_i32x4(_mm_xor_si128(t, _mm_set1_epi8(-128)))
                    } else {
                        _mm512_setzero_si512()
                    };
                    let (mut a0, mut a1) = ([_mm_setzero_ps(); N], [_mm_setzero_ps(); N]);
                    for i in 0..nb / 2 {
                        a0 = step::<KIND, N>(p, bb, xs, 2 * i, lut, a0, ahead);
                        a1 = step::<KIND, N>(p, bb, xs, 2 * i + 1, lut, a1, ahead);
                    }
                    if nb % 2 == 1 {
                        a0 = step::<KIND, N>(p, bb, xs, nb - 1, lut, a0, ahead);
                    }
                    let mut out = [[0.0f32; 4]; N];
                    for t in 0..N {
                        _mm_storeu_ps(out[t].as_mut_ptr(), _mm_add_ps(a0[t], a1[t]));
                    }
                    out
                }
            }

            /// Block `b` of [`rows4_small`].
            #[inline(always)]
            unsafe fn step<const KIND: u8, const N: usize>(
                p: [*const u8; 4],
                bb: usize,
                xs: &[Q8; N],
                b: usize,
                lut: __m512i,
                mut acc: [__m128; N],
                ahead: usize,
            ) -> [__m128; N] {
                // SAFETY: as the caller's.
                unsafe {
                    let off = bb * b;
                    let b4 = [p[0].add(off), p[1].add(off), p[2].add(off), p[3].add(off)];
                    if KIND == 0 {
                        for b in b4 {
                            prefetch(b, ahead);
                        }
                    }
                    let zero = _mm512_setzero_si512();
                    // Two rows' 16 code bytes, each row's twice: then the low
                    // nibbles and the high ones, as the activations lie.
                    let twice = _mm512_set_epi64(3, 2, 3, 2, 1, 0, 1, 0);
                    let high = 0x0004_0004_0004_0004;
                    let shift = _mm512_set_epi64(high, high, 0, 0, high, high, 0, 0);
                    let qo = if KIND == 0 { 1 } else { 2 };
                    let mut w = [zero; 2];
                    for (i, w) in w.iter_mut().enumerate() {
                        let (r, s) = (b4[2 * i].add(qo), b4[2 * i + 1].add(qo));
                        *w = if KIND == 3 {
                            _mm512_xor_si512(load2(r, s), _mm512_set1_epi8(-128))
                        } else {
                            let q = _mm256_inserti128_si256::<1>(
                                _mm256_castsi128_si256(_mm_loadu_si128(r.cast())),
                                _mm_loadu_si128(s.cast()),
                            );
                            let q = _mm512_permutexvar_epi64(twice, _mm512_castsi256_si512(q));
                            let q = _mm512_srlv_epi16(q, shift);
                            let q = _mm512_and_si512(q, _mm512_set1_epi8(0x0f));
                            if KIND == 2 {
                                q
                            } else {
                                _mm512_shuffle_epi8(lut, q)
                            }
                        };
                    }
                    let dw = if KIND == 0 {
                        e8m0x4_half(*b4[0], *b4[1], *b4[2], *b4[3])
                    } else {
                        let [a, b, c, d] = b4;
                        f16x4(load_u16(a), load_u16(b), load_u16(c), load_u16(d))
                    };
                    let c = _mm512_set1_epi8(if KIND == 2 { 8 } else { -128 });
                    for (a, x) in acc.iter_mut().zip(xs) {
                        let vx = both(x.q.as_ptr().add(32 * b));
                        let start = _mm512_sub_epi32(zero, _mm512_dpbusd_epi32(zero, c, vx));
                        let s = sums(
                            _mm512_dpbusd_epi32(start, w[0], vx),
                            _mm512_dpbusd_epi32(start, w[1], vx),
                        );
                        *a = fma_sums(*a, s, dw, *x.d.get_unchecked(b));
                    }
                    acc
                }
            }

            /// Four Q4K or (`FIVE`) Q5_K rows against `N` tokens, as
            /// [`super::rows4_n1_k`].
            #[inline(always)]
            pub fn rows4_k<const FIVE: bool, const N: usize>(
                m: &QMatrix,
                rows: [usize; 4],
                xs: &[Q8; N],
            ) -> [[f32; 4]; N] {
                let nb = m.cols / 32;
                let nsb = m.cols / 256;
                let rb = m.row_bytes();
                assert_eq!(nb, nsb * 8);
                let (bytes, at) = if FIVE { (176, 48) } else { (144, 16) };
                assert_eq!(rb, nsb * bytes);
                assert!(
                    xs.iter()
                        .all(|x| x.q.len() >= 32 * nb && x.d.len() >= nb && x.s.len() >= nb)
                );
                let w_rows = [
                    &m.data[rows[0] * rb..(rows[0] + 1) * rb],
                    &m.data[rows[1] * rb..(rows[1] + 1) * rb],
                    &m.data[rows[2] * rb..(rows[2] + 1) * rb],
                    &m.data[rows[3] * rb..(rows[3] + 1) * rb],
                ];
                // SAFETY: the rows hold `nsb * bytes` and each token `nb`
                // blocks; the caller has the features.
                unsafe {
                    let zero = _mm512_setzero_si512();
                    let mask = _mm512_set1_epi8(0x0f);
                    let sixteen = _mm512_set1_epi8(16);
                    let (mut a0, mut a1, mut mins) = (
                        [_mm_setzero_ps(); N],
                        [_mm_setzero_ps(); N],
                        [_mm_setzero_ps(); N],
                    );
                    let ahead = 4 * rb;
                    for sb in 0..nsb {
                        let blks = [
                            &w_rows[0][bytes * sb..bytes * (sb + 1)],
                            &w_rows[1][bytes * sb..bytes * (sb + 1)],
                            &w_rows[2][bytes * sb..bytes * (sb + 1)],
                            &w_rows[3][bytes * sb..bytes * (sb + 1)],
                        ];
                        for row in blks {
                            for line in (0..bytes).step_by(64) {
                                prefetch(row.as_ptr(), ahead + line);
                            }
                        }
                        let scales = [
                            q4k_scales(blks[0].as_ptr()),
                            q4k_scales(blks[1].as_ptr()),
                            q4k_scales(blks[2].as_ptr()),
                            q4k_scales(blks[3].as_ptr()),
                        ];
                        let dw = by_block(scales.map(|s| s.0));
                        let mw = by_block(scales.map(|s| s.1));
                        let q = blks.map(|b| b.as_ptr().add(at));
                        // Q5_K's fifth bits, two rows a register.
                        let mut qh = [zero; 2];
                        if FIVE {
                            qh = [
                                load2(blks[0].as_ptr().add(16), blks[1].as_ptr().add(16)),
                                load2(blks[2].as_ptr().add(16), blks[3].as_ptr().add(16)),
                            ];
                        }
                        for k in 0..4 {
                            let b = 8 * sb + 2 * k;
                            let (mut lo, mut hi) = ([zero; 2], [zero; 2]);
                            for i in 0..2 {
                                let v = load2(q[2 * i].add(32 * k), q[2 * i + 1].add(32 * k));
                                lo[i] = _mm512_and_si512(v, mask);
                                hi[i] = _mm512_and_si512(_mm512_srli_epi16(v, 4), mask);
                                if FIVE {
                                    let one = _mm512_set1_epi8((1u8 << (2 * k)) as i8);
                                    let two = _mm512_set1_epi8((2u8 << (2 * k)) as i8);
                                    let l = _mm512_test_epi8_mask(qh[i], one);
                                    let h = _mm512_test_epi8_mask(qh[i], two);
                                    lo[i] =
                                        _mm512_or_si512(lo[i], _mm512_maskz_mov_epi8(l, sixteen));
                                    hi[i] =
                                        _mm512_or_si512(hi[i], _mm512_maskz_mov_epi8(h, sixteen));
                                }
                            }
                            for (t, x) in xs.iter().enumerate() {
                                let vx0 = both(x.q.as_ptr().add(32 * b));
                                let vx1 = both(x.q.as_ptr().add(32 * (b + 1)));
                                let i = sums(
                                    _mm512_dpbusd_epi32(zero, lo[0], vx0),
                                    _mm512_dpbusd_epi32(zero, lo[1], vx0),
                                );
                                let j = sums(
                                    _mm512_dpbusd_epi32(zero, hi[0], vx1),
                                    _mm512_dpbusd_epi32(zero, hi[1], vx1),
                                );
                                let dx0 = *x.d.get_unchecked(b);
                                a0[t] = fma_sums(a0[t], i, dw[2 * k], dx0);
                                let dx1 = *x.d.get_unchecked(b + 1);
                                a1[t] = fma_sums(a1[t], j, dw[2 * k + 1], dx1);
                                let sx0 = dx0 * *x.s.get_unchecked(b) as f32;
                                mins[t] = _mm_fmadd_ps(mw[2 * k], _mm_set1_ps(sx0), mins[t]);
                                let sx1 = dx1 * *x.s.get_unchecked(b + 1) as f32;
                                mins[t] = _mm_fmadd_ps(mw[2 * k + 1], _mm_set1_ps(sx1), mins[t]);
                            }
                        }
                    }
                    let mut out = [[0.0f32; 4]; N];
                    for t in 0..N {
                        let sum = _mm_sub_ps(_mm_add_ps(a0[t], a1[t]), mins[t]);
                        _mm_storeu_ps(out[t].as_mut_ptr(), sum);
                    }
                    out
                }
            }
        }

        #[inline(always)]
        pub fn rows<D: Dot>(m: &QMatrix, r0: usize, xs: &[Q8], y: &mut [f32]) {
            // At 512 bits, Q4K and Q5_K take any number of tokens in
            // registers.
            if D::WIDE && matches!(m.ty, GgmlType::Q4K | GgmlType::Q5K) && !xs.is_empty() {
                let n = y.len() / xs.len();
                for first in (0..xs.len()).step_by(4) {
                    match xs.len() - first {
                        1 => in_registers::<D, 1>(m, r0, xs, first, n, y),
                        2 => in_registers::<D, 2>(m, r0, xs, first, n, y),
                        3 => in_registers::<D, 3>(m, r0, xs, first, n, y),
                        _ => in_registers::<D, 4>(m, r0, xs, first, n, y),
                    }
                }
                return;
            }
            if matches!(
                m.ty,
                GgmlType::MXFP4 | GgmlType::IQ4NL | GgmlType::Q4_0 | GgmlType::Q8_0
            ) && !xs.is_empty()
            {
                let n = y.len() / xs.len();
                for first in (0..xs.len()).step_by(4) {
                    match xs.len() - first {
                        1 => in_registers::<D, 1>(m, r0, xs, first, n, y),
                        2 => in_registers::<D, 2>(m, r0, xs, first, n, y),
                        3 => in_registers::<D, 3>(m, r0, xs, first, n, y),
                        _ => in_registers::<D, 4>(m, r0, xs, first, n, y),
                    }
                }
                return;
            }
            if let ([x], GgmlType::Q4K | GgmlType::Q5K) = (xs, m.ty) {
                let n = y.len();
                for k in (0..n).step_by(4) {
                    let rows = [
                        r0 + k.min(n - 1),
                        r0 + (k + 1).min(n - 1),
                        r0 + (k + 2).min(n - 1),
                        r0 + (k + 3).min(n - 1),
                    ];
                    let v = if m.ty == GgmlType::Q5K {
                        rows4_n1_k::<D, true>(m, rows, x)
                    } else {
                        rows4_n1_k::<D, false>(m, rows, x)
                    };
                    let take = (n - k).min(4);
                    y[k..k + take].copy_from_slice(&v[..take]);
                }
                return;
            }
            rows_q8_typed::<X86<D>>(m, r0, xs, y)
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn rows_avx2(m: &QMatrix, r0: usize, xs: &[Q8], y: &mut [f32]) {
        avx2::rows::<avx2::Avx2Dot>(m, r0, xs, y)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma,f16c,avxvnni")]
    pub(super) unsafe fn rows_vnni(m: &QMatrix, r0: usize, xs: &[Q8], y: &mut [f32]) {
        avx2::rows::<avx2::VnniDot>(m, r0, xs, y)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma,f16c,avx512f,avx512vl,avx512vnni")]
    pub(super) unsafe fn rows_vnni512(m: &QMatrix, r0: usize, xs: &[Q8], y: &mut [f32]) {
        avx2::rows::<avx2::Vnni512Dot>(m, r0, xs, y)
    }

    /// The 512-bit kernels.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
    pub(super) unsafe fn rows_wide(m: &QMatrix, r0: usize, xs: &[Q8], y: &mut [f32]) {
        avx2::rows::<avx2::WideDot>(m, r0, xs, y)
    }

    /// Whether this CPU can run `rows_vnni512` (with AVX2, FMA and F16C).
    #[cfg(target_arch = "x86_64")]
    pub(super) fn has_vnni512() -> bool {
        std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("avx512vnni")
    }

    /// Generic `Avx2` kernel, for tests comparing against `rows_avx2`'s
    /// dedicated single-token paths.
    #[cfg(all(test, target_arch = "x86_64"))]
    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn rows_avx2_generic(m: &QMatrix, r0: usize, xs: &[Q8], y: &mut [f32]) {
        rows_q8_typed::<avx2::X86<avx2::Avx2Dot>>(m, r0, xs, y)
    }

    /// ARM int8 matrix multiply (`smmla`): one instruction multiplies 2 rows
    /// by 2 tokens over 8 elements. Rows and tokens go in pairs; a lone row
    /// or token is paired with itself. Rounds as the dot product kernel does
    /// (see `Kern`), so batches and single tokens agree exactly.
    #[cfg(target_arch = "aarch64")]
    mod i8mm {
        use super::super::{
            GgmlType, Q8, QMatrix, block32, f16, fifth_bits, has_min, k_super, scale_min_k4, xb,
        };
        use std::arch::aarch64::*;

        /// `acc + a * b` over 2x8 by 8x2 int8 (`[r0.t0, r0.t1, r1.t0, r1.t1]`).
        #[inline(always)]
        fn smmla(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
            let mut acc = acc;
            // SAFETY: register-only; inlined only into functions with `i8mm`.
            unsafe {
                std::arch::asm!("smmla {0:v}.4s, {1:v}.16b, {2:v}.16b",
                    inout(vreg) acc, in(vreg) a, in(vreg) b,
                    options(pure, nomem, nostack, preserves_flags));
            }
            acc
        }

        /// 32 values of two rows (or tokens), interleaved 8 at a time as
        /// `smmla` takes them.
        #[inline(always)]
        fn pair(a: &[i8; 32], b: &[i8; 32]) -> [int8x16_t; 4] {
            // SAFETY: 32-byte reads from 32-byte arrays.
            unsafe {
                let ld = |p: &[i8; 32], o: usize| vreinterpretq_s64_s8(vld1q_s8(p.as_ptr().add(o)));
                let (a0, a1, b0, b1) = (ld(a, 0), ld(a, 16), ld(b, 0), ld(b, 16));
                [
                    vreinterpretq_s8_s64(vzip1q_s64(a0, b0)),
                    vreinterpretq_s8_s64(vzip2q_s64(a0, b0)),
                    vreinterpretq_s8_s64(vzip1q_s64(a1, b1)),
                    vreinterpretq_s8_s64(vzip2q_s64(a1, b1)),
                ]
            }
        }

        /// A pair of tokens, interleaved for `smmla` once per call.
        struct XPair {
            q: Vec<[int8x16_t; 4]>,
            /// `[d_a, d_b, d_a, d_b]` per block.
            d: Vec<float32x4_t>,
            /// `d * s` per token, same layout (Q4K's minimums).
            ds: Vec<float32x4_t>,
        }

        fn xpair(a: &Q8, b: &Q8, nb: usize) -> XPair {
            let x2 = |va: f32, vb: f32| -> float32x4_t {
                let v = [va, vb, va, vb];
                // SAFETY: 4-float read.
                unsafe { vld1q_f32(v.as_ptr()) }
            };
            assert!(a.q.len() >= 32 * nb && b.q.len() >= 32 * nb);
            let blk = xb;
            XPair {
                q: (0..nb).map(|i| pair(blk(a, i), blk(b, i))).collect(),
                d: (0..nb).map(|i| x2(a.d[i], b.d[i])).collect(),
                ds: (0..nb)
                    .map(|i| x2(a.d[i] * a.s[i] as f32, b.d[i] * b.s[i] as f32))
                    .collect(),
            }
        }

        /// `[d0, d0, d1, d1]`.
        #[inline(always)]
        fn rows2v(d0: f32, d1: f32) -> float32x4_t {
            // SAFETY: register-only.
            unsafe { vcombine_f32(vdup_n_f32(d0), vdup_n_f32(d1)) }
        }

        /// Add block `b` of two rows (`w`, interleaved; scales `dw`, Q6K half
        /// scales `h`, minimums `mw`) against `P` token pairs.
        #[allow(clippy::too_many_arguments)]
        #[inline(always)]
        fn add<const P: usize>(
            ty: GgmlType,
            xs: &[&XPair; P],
            b: usize,
            w: &[int8x16_t; 4],
            (dw, h, mw): (float32x4_t, [[i32; 2]; 2], float32x4_t),
            acc: &mut [float32x4_t; P],
            mins: &mut [float32x4_t; P],
        ) {
            // SAFETY: register work and reads of b < nb from the pairs.
            unsafe {
                let z = vdupq_n_s32(0);
                for (a, x) in acc.iter_mut().zip(xs) {
                    let xq = x.q.get_unchecked(b);
                    let i = if ty == GgmlType::Q6K {
                        // A scale per 16 weights.
                        let lo = smmla(smmla(z, w[0], xq[0]), w[1], xq[1]);
                        let hi = smmla(smmla(z, w[2], xq[2]), w[3], xq[3]);
                        let s = |p: usize| vcombine_s32(vdup_n_s32(h[0][p]), vdup_n_s32(h[1][p]));
                        vmlaq_s32(vmulq_s32(lo, s(0)), hi, s(1))
                    } else {
                        // Two chains: integer sums may be added in any
                        // order, and one chain waits on each `smmla`.
                        let lo = smmla(smmla(z, w[0], xq[0]), w[1], xq[1]);
                        let hi = smmla(smmla(z, w[2], xq[2]), w[3], xq[3]);
                        vaddq_s32(lo, hi)
                    };
                    *a = vfmaq_f32(*a, vcvtq_f32_s32(i), vmulq_f32(dw, *x.d.get_unchecked(b)));
                }
                if has_min(ty) {
                    for (mn, x) in mins.iter_mut().zip(xs) {
                        *mn = vfmaq_f32(*mn, mw, *x.ds.get_unchecked(b));
                    }
                }
            }
        }

        /// Rows `rows` against `P` token pairs; per pair
        /// `[r0.t0, r0.t1, r1.t0, r1.t1]`.
        #[inline(always)]
        fn rows2<const P: usize>(
            m: &QMatrix,
            ty: GgmlType,
            rows: [usize; 2],
            xs: [&XPair; P],
        ) -> [[f32; 4]; P] {
            let rb = m.row_bytes();
            let nb = m.cols / 32;
            for x in xs {
                assert!(x.q.len() >= nb && x.d.len() >= nb && x.ds.len() >= nb);
            }
            let wr = [
                &m.data[rows[0] * rb..(rows[0] + 1) * rb],
                &m.data[rows[1] * rb..(rows[1] + 1) * rb],
            ];
            // SAFETY: register-only.
            let z = unsafe { vdupq_n_f32(0.0) };
            let (mut a0, mut a1, mut mins) = ([z; P], [z; P], [z; P]);
            if let Some((bytes, at)) = k_super(ty) {
                // Scales decoded once per super-block, as `block32` computes them.
                for sb in 0..nb / 8 {
                    let blk = |i: usize| &wr[i][bytes * sb..bytes * (sb + 1)];
                    let (mut dw, mut mw) = ([[0.0f32; 2]; 8], [[0.0f32; 2]; 8]);
                    for i in 0..2 {
                        let (d, dmin) = (f16(blk(i), 0), f16(blk(i), 2));
                        for j in 0..8 {
                            let (s, mn) = scale_min_k4(j, &blk(i)[4..16]);
                            (dw[j][i], mw[j][i]) = (d * s, dmin * mn);
                        }
                    }
                    for k in 0..4 {
                        let (mut lo, mut hi) = ([[0i8; 32]; 2], [[0i8; 32]; 2]);
                        for i in 0..2 {
                            for (l, &v) in blk(i)[at + 32 * k..at + 32 * (k + 1)].iter().enumerate()
                            {
                                lo[i][l] = (v & 0xF) as i8;
                                hi[i][l] = (v >> 4) as i8;
                            }
                            if ty == GgmlType::Q5K {
                                fifth_bits(&blk(i)[16..48], k, &mut lo[i], &mut hi[i]);
                            }
                        }
                        let b = sb * 8 + 2 * k;
                        let sc = |j: usize| {
                            (
                                rows2v(dw[j][0], dw[j][1]),
                                [[1; 2]; 2],
                                rows2v(mw[j][0], mw[j][1]),
                            )
                        };
                        add::<P>(
                            ty,
                            &xs,
                            b,
                            &pair(&lo[0], &lo[1]),
                            sc(2 * k),
                            &mut a0,
                            &mut mins,
                        );
                        add::<P>(
                            ty,
                            &xs,
                            b + 1,
                            &pair(&hi[0], &hi[1]),
                            sc(2 * k + 1),
                            &mut a1,
                            &mut mins,
                        );
                    }
                }
            } else {
                #[inline(always)]
                fn one<const P: usize>(
                    ty: GgmlType,
                    wr: [&[u8]; 2],
                    xs: &[&XPair; P],
                    b: usize,
                    acc: &mut [float32x4_t; P],
                    mins: &mut [float32x4_t; P],
                ) {
                    let (mut w0, mut w1) = ([0i8; 32], [0i8; 32]);
                    let (d0, h0, m0) = block32(ty, wr[0], b, &mut w0);
                    let (d1, h1, m1) = block32(ty, wr[1], b, &mut w1);
                    let sc = (rows2v(d0, d1), [h0, h1], rows2v(m0, m1));
                    add::<P>(ty, xs, b, &pair(&w0, &w1), sc, acc, mins);
                }
                // Written as 2i and 2i + 1 so the block's parity is known at compile time.
                for i in 0..nb / 2 {
                    one::<P>(ty, wr, &xs, 2 * i, &mut a0, &mut mins);
                    one::<P>(ty, wr, &xs, 2 * i + 1, &mut a1, &mut mins);
                }
                if nb % 2 == 1 {
                    one::<P>(ty, wr, &xs, nb - 1, &mut a0, &mut mins);
                }
            }
            let mut out = [[0.0f32; 4]; P];
            for p in 0..P {
                // SAFETY: 4-float store.
                unsafe {
                    vst1q_f32(
                        out[p].as_mut_ptr(),
                        vsubq_f32(vaddq_f32(a0[p], a1[p]), mins[p]),
                    )
                };
            }
            out
        }

        /// Rows `r0..r0 + n` against every token in `xs`, output token-major,
        /// as `rows_q8_body`. Tokens go 4 pairs at a time.
        #[inline(always)]
        fn body(m: &QMatrix, ty: GgmlType, r0: usize, pairs: &Pairs, out: &mut [f32]) {
            let Pairs { pairs, nt } = pairs;
            let nt = *nt;
            let n = out.len() / nt;
            for k in (0..n).step_by(2) {
                let rows = [r0 + k, r0 + (k + 1).min(n - 1)];
                let mut put = |p: usize, v: [f32; 4]| {
                    let t = 2 * p;
                    out[t * n + k] = v[0];
                    if k + 1 < n {
                        out[t * n + k + 1] = v[2];
                    }
                    if t + 1 < nt {
                        out[(t + 1) * n + k] = v[1];
                        if k + 1 < n {
                            out[(t + 1) * n + k + 1] = v[3];
                        }
                    }
                };
                let mut p = 0;
                while p + 4 <= pairs.len() {
                    let y = rows2::<4>(
                        m,
                        ty,
                        rows,
                        [&pairs[p], &pairs[p + 1], &pairs[p + 2], &pairs[p + 3]],
                    );
                    for (j, v) in y.into_iter().enumerate() {
                        put(p + j, v);
                    }
                    p += 4;
                }
                for (p, x) in pairs.iter().enumerate().skip(p) {
                    put(p, rows2::<1>(m, ty, rows, [x])[0]);
                }
            }
        }

        /// Tokens interleaved two by two, as the kernel reads them: built
        /// once for all the tiles of a product.
        pub struct Pairs {
            pairs: Vec<XPair>,
            nt: usize,
        }

        impl Pairs {
            pub fn new(xs: &[Q8]) -> Self {
                let (nt, nb) = (xs.len(), xs[0].d.len());
                let pairs = (0..nt)
                    .step_by(2)
                    .map(|t| xpair(&xs[t], &xs[(t + 1).min(nt - 1)], nb))
                    .collect();
                Self { pairs, nt }
            }
        }

        #[target_feature(enable = "neon,dotprod,i8mm")]
        pub unsafe fn rows(m: &QMatrix, r0: usize, pairs: &Pairs, out: &mut [f32]) {
            // One arm per type, so each loop is compiled for a fixed decoder.
            use GgmlType::*;
            match m.ty {
                Q8_0 => body(m, Q8_0, r0, pairs, out),
                Q4K => body(m, Q4K, r0, pairs, out),
                Q6K => body(m, Q6K, r0, pairs, out),
                IQ4NL => body(m, IQ4NL, r0, pairs, out),
                MXFP4 => body(m, MXFP4, r0, pairs, out),
                Q4_0 => body(m, Q4_0, r0, pairs, out),
                Q5_0 => body(m, Q5_0, r0, pairs, out),
                Q4_1 => body(m, Q4_1, r0, pairs, out),
                Q5_1 => body(m, Q5_1, r0, pairs, out),
                IQ4XS => body(m, IQ4XS, r0, pairs, out),
                Q5K => body(m, Q5K, r0, pairs, out),
                t => unreachable!("{t:?}"),
            }
        }
    }

    /// The best row kernel this CPU supports.
    pub fn rows_q8() -> Rows {
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("i8mm")
            && std::arch::is_aarch64_feature_detected!("dotprod")
        {
            // One token: the dot product kernel, faster when nothing pairs
            // with the token, and rounding as `smmla` does.
            return |m, r0, xs, y| unsafe {
                if xs.len() == 1 {
                    rows_dotprod(m, r0, xs, y)
                } else {
                    i8mm::rows(m, r0, &i8mm::Pairs::new(xs), y)
                }
            };
        }
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return |m, r0, xs, y| unsafe { rows_dotprod(m, r0, xs, y) };
        }
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("f16c")
        {
            if super::wide() && has_vnni512() {
                return |m, r0, xs, y| unsafe { rows_wide(m, r0, xs, y) };
            }
            if std::arch::is_x86_feature_detected!("avxvnni") {
                return |m, r0, xs, y| unsafe { rows_vnni(m, r0, xs, y) };
            }
            if has_vnni512() {
                return |m, r0, xs, y| unsafe { rows_vnni512(m, r0, xs, y) };
            }
            return |m, r0, xs, y| unsafe { rows_avx2(m, r0, xs, y) };
        }
        rows_scalar
    }

    /// What [`rows_q8`] would rebuild on every call from the same tokens,
    /// built once: `None` when its kernel takes the tokens as they are.
    pub struct Prepared {
        #[cfg(target_arch = "aarch64")]
        pairs: i8mm::Pairs,
    }

    impl Prepared {
        pub fn new(xs: &[Q8]) -> Option<Self> {
            #[cfg(target_arch = "aarch64")]
            if xs.len() > 1
                && std::arch::is_aarch64_feature_detected!("i8mm")
                && std::arch::is_aarch64_feature_detected!("dotprod")
            {
                let pairs = i8mm::Pairs::new(xs);
                return Some(Self { pairs });
            }
            let _ = xs;
            None
        }

        /// [`rows_q8`] of rows `r0..` on these tokens.
        pub fn rows(&self, m: &QMatrix, r0: usize, out: &mut [f32]) {
            #[cfg(target_arch = "aarch64")]
            // SAFETY: `new` detected the features.
            unsafe {
                i8mm::rows(m, r0, &self.pairs, out)
            }
            #[cfg(not(target_arch = "aarch64"))]
            {
                let _ = (m, r0, out);
                unreachable!("never built here");
            }
        }
    }

    /// The portable kernel, for tests that compare against the SIMD one.
    #[cfg(test)]
    pub fn rows_portable() -> Rows {
        rows_scalar
    }
}

/// Activations quantised to int8 in blocks of 32: values, scales, block sums.
#[derive(Clone)]
pub struct Q8 {
    q: Vec<i8>,
    d: Vec<f32>,
    s: Vec<i32>,
}

impl Q8 {
    pub fn new(x: &[f32]) -> Self {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            #[target_feature(enable = "avx2")]
            unsafe fn avx2(x: &[f32]) -> Q8 {
                Q8::quantise(x)
            }
            // SAFETY: `avx2` detected above.
            return unsafe { avx2(x) };
        }
        Self::quantise(x)
    }

    #[inline(always)]
    fn quantise(x: &[f32]) -> Self {
        // `f32::round` (half away from zero) is a library call per value on
        // x86-64. Adding the float just below 0.5 and truncating gives the
        // same result here (|v| <= 127) and vectorises.
        const HALF: f32 = 0.5 - 0.25 * f32::EPSILON;
        let n = x.len() / 32;
        let (mut q, mut d, mut s) = (
            vec![0i8; x.len()],
            Vec::with_capacity(n),
            Vec::with_capacity(n),
        );
        for (xs, qs) in x.chunks_exact(32).zip(q.chunks_exact_mut(32)) {
            let amax = xs.iter().fold(0f32, |a, v| a.max(v.abs()));
            let scale = amax / 127.0;
            let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
            let mut sum = 0;
            for (v, o) in xs.iter().zip(qs.iter_mut()) {
                let v = v * inv;
                let r = (v + HALF.copysign(v)) as i32;
                *o = r as i8;
                sum += r;
            }
            d.push(scale);
            s.push(sum);
        }
        Self { q, d, s }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q8_rounds_half_away_from_zero() {
        // 127 as the block's largest value makes the scale exactly 1.
        let edge = |v: f32| [v, v.next_down(), v.next_up()];
        let vals: Vec<f32> = (-126..126)
            .flat_map(|i| edge(i as f32 + 0.5).into_iter().chain(edge(i as f32)))
            .collect();
        for c in vals.chunks(31) {
            let mut x = vec![0.0f32; 32];
            x[0] = 127.0;
            x[1..=c.len()].copy_from_slice(c);
            let q = Q8::new(&x);
            let want: Vec<i8> = x.iter().map(|v| v.round() as i8).collect();
            assert_eq!(q.q, want);
            assert_eq!(q.s[0], want.iter().map(|&v| v as i32).sum::<i32>());
        }
    }

    #[test]
    fn matvecs_matches_matvec() {
        let (cols, bytes) = (256, |ty: GgmlType, rows: usize| {
            let (be, bb) = ty.block().unwrap();
            // Small byte values keep every type's scales finite.
            (0..rows * 256 / be * bb)
                .map(|i| (i * 37 % 59) as u8)
                .collect::<Vec<u8>>()
        });
        let x: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.37).sin()).collect();
        let z: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.11).cos()).collect();
        let shapes = [
            (GgmlType::Q8_0, 70),
            (GgmlType::MXFP4, 33),
            (GgmlType::Q4K, 64),
            (GgmlType::BF16, 5),
        ];
        let data: Vec<Vec<u8>> = shapes.iter().map(|&(t, r)| bytes(t, r)).collect();
        let jobs: Vec<(QMatrix, &[f32])> = shapes
            .iter()
            .zip(&data)
            .flat_map(|(&(t, r), d)| [&x, &z].map(|v| (QMatrix::new(t, r, cols, d), v.as_slice())))
            .collect();
        for ((m, v), got) in jobs.iter().zip(QMatrix::matvecs(&jobs)) {
            let mut want = vec![0.0; m.rows];
            m.matvec(v, &mut want);
            assert!(
                got.iter()
                    .zip(&want)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "{:?}",
                m.ty
            );
        }
    }

    #[test]
    fn matmuls_matches_matvec_for_every_type_and_batch_size() {
        let (cols, rows) = (512, 37);
        let types = TEST_TYPES
            .into_iter()
            .chain([GgmlType::F32, GgmlType::F16, GgmlType::BF16]);
        let xs: Vec<Vec<f32>> = (1..=9)
            .map(|k| {
                (0..cols)
                    .map(|i| (i as f32 * 0.13 * k as f32).sin())
                    .collect()
            })
            .collect();
        for ty in types {
            let (be, bb) = ty.block().unwrap();
            let mut data: Vec<u8> = (0..rows * cols / be * bb)
                .map(|i| (i * 37 % 59) as u8)
                .collect();
            if int_path(ty) {
                data.chunks_mut(bb).for_each(|b| sane(ty, b));
            }
            let m = QMatrix::new(ty, rows, cols, &data);
            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            let want: Vec<Vec<u32>> = xs
                .iter()
                .map(|x| {
                    let mut y = vec![0.0; rows];
                    m.matvec(x, &mut y);
                    bits(&y)
                })
                .collect();
            // The 4-row float kernels against the one-row reference.
            if !int_path(ty) {
                for (x, want) in xs.iter().zip(&want) {
                    let mut y = vec![0.0; rows];
                    m.matvec_f32(x, &mut y);
                    assert_eq!(&bits(&y), want, "{ty:?} scalar");
                }
            }
            for t in 1..=xs.len() {
                for (y, want) in m.matmul_serial(&xs[..t]).iter().zip(&want) {
                    assert_eq!(&bits(y), want, "{ty:?} {t} tokens, serial");
                }
                for on_team in [false, true] {
                    let _team = on_team.then(team::enter);
                    let few: Vec<&[f32]> = xs[..t].iter().map(Vec::as_slice).collect();
                    // Twice the matrix: the second job shares the tokens in
                    // reverse.
                    let back: Vec<&[f32]> = few.iter().rev().copied().collect();
                    let jobs = [(m.copy(), few.as_slice()), (m.copy(), back.as_slice())];
                    let got = QMatrix::matmuls(&jobs);
                    for (i, y) in got[0].iter().enumerate() {
                        assert_eq!(bits(y), want[i], "{ty:?} {t} tokens");
                        assert_eq!(bits(&got[1][t - 1 - i]), want[i], "{ty:?} {t} tokens");
                    }
                    for (y, want) in m.matmul(&few).iter().zip(&want) {
                        assert_eq!(&bits(y), want, "{ty:?} {t} tokens");
                    }
                }
            }
        }
    }

    #[test]
    fn team_matches_rayon() {
        let (cols, rows) = (256, 700);
        let types = [
            GgmlType::Q8_0,
            GgmlType::MXFP4,
            GgmlType::Q4K,
            GgmlType::BF16,
        ];
        let data: Vec<Vec<u8>> = types
            .iter()
            .map(|&ty| {
                let (be, bb) = ty.block().unwrap();
                // Small byte values keep every type's scales finite.
                (0..rows * cols / be * bb)
                    .map(|i| (i * 37 % 59) as u8)
                    .collect()
            })
            .collect();
        let xs: Vec<Vec<f32>> = (1..4)
            .map(|k| {
                (0..cols)
                    .map(|i| (i as f32 * 0.13 * k as f32).sin())
                    .collect()
            })
            .collect();
        let jobs: Vec<(QMatrix, &[f32])> = types
            .iter()
            .zip(&data)
            // Several distinct inputs, each shared between types.
            .flat_map(|(&ty, d)| {
                xs.iter()
                    .map(move |x| (QMatrix::new(ty, rows, cols, d), x.as_slice()))
            })
            .collect();
        let bits =
            |v: &[Vec<f32>]| -> Vec<u32> { v.iter().flatten().map(|x| x.to_bits()).collect() };
        let run = || {
            let one: Vec<Vec<f32>> = jobs
                .iter()
                .map(|(m, x)| {
                    let mut y = vec![0.0; rows];
                    m.matvec(x, &mut y);
                    y
                })
                .collect();
            let batch: Vec<Vec<f32>> = jobs.iter().flat_map(|(m, _)| m.matmul(&xs)).collect();
            [bits(&one), bits(&QMatrix::matvecs(&jobs)), bits(&batch)]
        };
        let want = run();
        let _team = team::enter();
        for _ in 0..3 {
            assert!(run() == want);
        }
    }

    #[test]
    fn head_rows_is_a_prefix_of_the_product() {
        let data: Vec<u8> = (0..6 * 34).map(|i| (i % 61) as u8).collect();
        let m = QMatrix::new(GgmlType::Q8_0, 6, 32, &data);
        let x = vec![vec![0.5; 32]];
        assert_eq!(m.head_rows(4).matmul(&x)[0], m.matmul(&x)[0][..4]);
        // Fewer rows than asked for: all of them.
        assert_eq!(m.head_rows(100).rows, 6);
    }

    const TEST_TYPES: [GgmlType; 11] = [
        GgmlType::Q8_0,
        GgmlType::Q4K,
        GgmlType::Q5K,
        GgmlType::Q4_1,
        GgmlType::Q5_1,
        GgmlType::IQ4XS,
        GgmlType::IQ4NL,
        GgmlType::Q4_0,
        GgmlType::Q5_0,
        GgmlType::MXFP4,
        GgmlType::Q6K,
    ];

    /// Keep random blocks' scales in a sane range (f16 exponent < 15, E8M0 near 1).
    fn sane(ty: GgmlType, b: &mut [u8]) {
        match ty {
            GgmlType::MXFP4 => b[0] = 120 + b[0] % 10,
            GgmlType::Q6K => b[209] &= 0x3b,
            GgmlType::IQ4XS => b[1] &= 0x3b,
            _ => {
                b[1] &= 0x3b;
                b[3] &= 0x3b;
            }
        }
    }

    #[test]
    fn f16_rows_match_row_by_row_dots() {
        let (cols, rows) = (512, 37);
        let data: Vec<u8> = (0..rows * cols)
            .flat_map(|i| [(i * 37 % 251) as u8, 0x3c | (i % 3) as u8])
            .collect();
        let m = QMatrix::new(GgmlType::F16, rows, cols, &data);
        let xs: Vec<Vec<f32>> = (1..=5)
            .map(|k| {
                (0..cols)
                    .map(|i| (i as f32 * 0.13 * k as f32).sin())
                    .collect()
            })
            .collect();
        for (y, x) in m.matmul(&xs).iter().zip(&xs) {
            let mut want = vec![0.0; rows];
            m.matvec_f32(x, &mut want);
            let mut one = vec![0.0; rows];
            m.matvec(x, &mut one);
            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(y), bits(&want));
            assert_eq!(bits(&one), bits(&want));
        }
    }

    #[test]
    fn small_block_decoders_match_known_values() {
        // Q4_0: d = 1.0 (f16 0x3c00); nibble 9 -> 1, nibble 0 -> -8.
        let mut b = [0u8; 18];
        b[1] = 0x3c;
        b[2] = 0x09;
        let mut y = [0.0; 32];
        dequant_block(GgmlType::Q4_0, &b, &mut y);
        assert_eq!((y[0], y[16], y[1]), (1.0, -8.0, -8.0));
        // MXFP4: e = 128 is 2.0, halved to 1.0 against doubled codes: 7 -> 6.0 * 2, 9 -> -0.5 * 2.
        let mut b = [0u8; 17];
        b[0] = 128;
        b[1] = 0x97;
        dequant_block(GgmlType::MXFP4, &b, &mut y);
        assert_eq!((y[0], y[16]), (12.0, -1.0));
    }

    #[test]
    fn q5_0_unpacks_as_it_dequantises() {
        for seed in 0..200u64 {
            let mut b: Vec<u8> = (0..22u64)
                .map(|i| (((i + 1) * (seed + 3) * 2654435761) >> 11) as u8)
                .collect();
            b[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
            let qh = u32::from_le_bytes([b[2], b[3], b[4], b[5]]);
            let want: [i8; 32] = std::array::from_fn(|i| {
                let low = (b[6 + i % 16] >> (4 * (i / 16))) & 0xF;
                (low | (((qh >> i) & 1) << 4) as u8) as i8 - 16
            });
            let mut got = [0i8; 32];
            unpack32(GgmlType::Q5_0, &b, &mut got);
            assert_eq!(got, want, "seed {seed}");
        }
    }

    #[test]
    fn integer_paths_match_float_reference() {
        let (rows, cols) = (8, 512);
        for ty in TEST_TYPES {
            let (be, bb) = ty.block().unwrap();
            let mut data = vec![0u8; rows * cols / be * bb];
            let mut st = 7u32;
            for b in data.iter_mut() {
                st = st.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                *b = (st >> 24) as u8;
            }
            data.chunks_mut(bb).for_each(|b| sane(ty, b));
            let m = QMatrix::new(ty, rows, cols, &data);
            let x: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.37).sin()).collect();
            let (mut a, mut b) = (vec![0.0; rows], vec![0.0; rows]);
            m.matvec(&x, &mut a);
            m.matvec_f32(&x, &mut b);
            let norm = b.iter().map(|v| v * v).sum::<f32>().sqrt();
            let err = a
                .iter()
                .zip(&b)
                .map(|(p, q)| (p - q) * (p - q))
                .sum::<f32>()
                .sqrt();
            assert!(err < 0.01 * norm, "{ty:?}: error {err} vs norm {norm}");
        }
    }

    #[test]
    fn simd_rows_match_portable_rows() {
        let (rows, cols) = (4, 512);
        for ty in TEST_TYPES {
            let (be, bb) = ty.block().unwrap();
            let mut st = 11u32;
            let mut data: Vec<u8> = (0..rows * cols / be * bb)
                .map(|_| {
                    st = st.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (st >> 24) as u8
                })
                .collect();
            data.chunks_mut(bb).for_each(|b| sane(ty, b));
            let m = QMatrix::new(ty, rows, cols, &data);
            let x: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.91).cos()).collect();
            let xq = Q8::new(&x);
            let (mut a, mut b) = (vec![0.0; rows], vec![0.0; rows]);
            simd::rows_q8()(&m, 0, std::slice::from_ref(&xq), &mut a);
            simd::rows_portable()(&m, 0, std::slice::from_ref(&xq), &mut b);
            // Same products; only the order of the f32 sums differs.
            for (p, q) in a.iter().zip(&b) {
                assert!(
                    (p - q).abs() <= 1e-4 * q.abs().max(1.0),
                    "{ty:?}: {p} vs {q}"
                );
            }
            // Several tokens at once give each token's single-token result.
            let xs: Vec<Q8> = (0..5)
                .map(|t| Q8::new(&x.iter().map(|v| v * (t as f32 - 1.5)).collect::<Vec<_>>()))
                .collect();
            let mut many = vec![0.0; rows * 5];
            simd::rows_q8()(&m, 0, &xs, &mut many);
            for (t, xq) in xs.iter().enumerate() {
                simd::rows_q8()(&m, 0, std::slice::from_ref(xq), &mut a);
                assert_eq!(a, many[t * rows..(t + 1) * rows], "{ty:?} token {t}");
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_n1_matches_generic_dotprod() {
        if !std::arch::is_aarch64_feature_detected!("dotprod") {
            return;
        }
        let cases: [(GgmlType, &[usize]); 4] = [
            (GgmlType::MXFP4, &[32, 64, 96, 512, 544]),
            (GgmlType::Q8_0, &[32, 64, 96, 512, 544]),
            (GgmlType::Q4K, &[256, 512, 768]),
            (GgmlType::Q5K, &[256, 512, 768]),
        ];
        for (ty, col_counts) in cases {
            let (be, bb) = ty.block().unwrap();
            for rows in [1, 3, 4, 7, 8] {
                for &cols in col_counts {
                    let mut st = (rows * 97 + cols * 13 + bb) as u32;
                    let mut data: Vec<u8> = (0..rows * cols / be * bb)
                        .map(|_| {
                            st = st.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                            (st >> 24) as u8
                        })
                        .collect();
                    data.chunks_mut(bb).for_each(|b| sane(ty, b));
                    // Exercise e < 2 subnormal E8M0 scales alongside normal ones.
                    if ty == GgmlType::MXFP4 && cols >= 64 {
                        data[0] = 0;
                        data[bb] = 1;
                    }
                    let m = QMatrix::new(ty, rows, cols, &data);
                    let x: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.73).sin()).collect();
                    let xq = Q8::new(&x);
                    let (mut a, mut b) = (vec![0.0; rows], vec![0.0; rows]);
                    // SAFETY: `dotprod` detected above.
                    unsafe {
                        simd::rows_dotprod(&m, 0, std::slice::from_ref(&xq), &mut a);
                        simd::rows_dotprod_generic(&m, 0, std::slice::from_ref(&xq), &mut b);
                    }
                    for (r, (p, q)) in a.iter().zip(&b).enumerate() {
                        assert_eq!(
                            p.to_bits(),
                            q.to_bits(),
                            "{ty:?} rows={rows} cols={cols} row={r}: {p} vs {q}"
                        );
                    }
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn x86_kernels_match_generic_and_bf16() {
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("f16c")
        {
            let vnni = std::arch::is_x86_feature_detected!("avxvnni");
            let cases: [(GgmlType, &[usize]); 6] = [
                (GgmlType::MXFP4, &[32, 64, 96, 512, 544]),
                (GgmlType::IQ4NL, &[32, 64, 96, 512, 544]),
                (GgmlType::Q4_0, &[32, 64, 96, 512, 544]),
                (GgmlType::Q8_0, &[32, 64, 96, 512, 544]),
                (GgmlType::Q4K, &[256, 512, 768]),
                (GgmlType::Q5K, &[256, 512, 768]),
            ];
            for (ty, col_counts) in cases {
                let (be, bb) = ty.block().unwrap();
                for rows in [1, 3, 4, 7, 8] {
                    for &cols in col_counts {
                        let mut st = (rows * 97 + cols * 13 + bb) as u32;
                        let mut data: Vec<u8> = (0..rows * cols / be * bb)
                            .map(|_| {
                                st = st.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                                (st >> 24) as u8
                            })
                            .collect();
                        data.chunks_mut(bb).for_each(|b| sane(ty, b));
                        if ty == GgmlType::MXFP4 && cols >= 64 {
                            data[0] = 0;
                            data[bb] = 1;
                        }
                        let m = QMatrix::new(ty, rows, cols, &data);
                        let x: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.73).sin()).collect();
                        let xq = Q8::new(&x);
                        let (mut a, mut b) = (vec![0.0; rows], vec![0.0; rows]);
                        // SAFETY: `avx2,fma,f16c` detected above.
                        unsafe {
                            simd::rows_avx2(&m, 0, std::slice::from_ref(&xq), &mut a);
                            simd::rows_avx2_generic(&m, 0, std::slice::from_ref(&xq), &mut b);
                        }
                        for (r, (p, q)) in a.iter().zip(&b).enumerate() {
                            assert_eq!(
                                p.to_bits(),
                                q.to_bits(),
                                "{ty:?} rows={rows} cols={cols} row={r}: {p} vs {q}"
                            );
                        }
                        type Kernel = unsafe fn(&QMatrix, usize, &[Q8], &mut [f32]);
                        let kernels: [(bool, &str, Kernel); 2] = [
                            (vnni, "vnni", simd::rows_vnni),
                            (simd::has_vnni512(), "vnni512", simd::rows_vnni512),
                        ];
                        for (_, name, kernel) in kernels.iter().filter(|k| k.0) {
                            let mut c = vec![0.0; rows];
                            // SAFETY: the kernel's features were detected.
                            unsafe { kernel(&m, 0, std::slice::from_ref(&xq), &mut c) };
                            for (r, (p, q)) in c.iter().zip(&a).enumerate() {
                                assert_eq!(
                                    p.to_bits(),
                                    q.to_bits(),
                                    "{name} {ty:?} rows={rows} cols={cols} row={r}: {p} vs {q}"
                                );
                            }
                        }
                    }
                }
            }
        }
        // BF16 and F32 AVX2 4-row paths match `matvec_f32` (`row_dot`) bit for bit on normal floats.
        for ty in [GgmlType::BF16, GgmlType::F32] {
            let bb = ty.block().unwrap().1;
            for rows in [1, 3, 4, 7, 8] {
                for cols in [8, 16, 24, 512, 520] {
                    let mut st = (rows * 53 + cols * 19 + bb) as u32;
                    let mut data: Vec<u8> = (0..rows * cols * bb)
                        .map(|_| {
                            st = st.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                            (st >> 24) as u8
                        })
                        .collect();
                    for blk in data.chunks_exact_mut(bb) {
                        // Keep exponents in normal range [2^-15, 2^1] so FTZ/DAZ does not flush test inputs.
                        blk[bb - 1] = (blk[bb - 1] & 0x87) | 0x38;
                    }
                    let m = QMatrix::new(ty, rows, cols, &data);
                    let x: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.41).cos()).collect();
                    let (mut a, mut b) = (vec![0.0; rows], vec![0.0; rows]);
                    m.matvec(&x, &mut a);
                    m.matvec_f32(&x, &mut b);
                    for (r, (p, q)) in a.iter().zip(&b).enumerate() {
                        assert_eq!(
                            p.to_bits(),
                            q.to_bits(),
                            "{ty:?} rows={rows} cols={cols} row={r}: {p} vs {q}"
                        );
                    }
                }
            }
        }
    }

    /// Every 512-bit kernel against the AVX2 ones, bit for bit: every type,
    /// odd row counts, 1 to 9 tokens.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx512_rows_match_avx2() {
        use std::arch::is_x86_feature_detected as has;
        if !(simd::has_vnni512() && has!("avx512bw") && has!("avx2") && has!("fma")) {
            // Not `eprintln!`, which the test harness hides.
            use std::io::Write;
            let _ = writeln!(
                std::io::stderr(),
                "SKIPPED avx512_rows_match_avx2: no AVX-512 VNNI on this CPU"
            );
            return;
        }
        for ty in TEST_TYPES {
            let (be, bb) = ty.block().unwrap();
            let cols_of: &[usize] = match ty {
                GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K | GgmlType::IQ4XS => &[256, 768],
                _ => &[32, 96, 512, 544],
            };
            for &cols in cols_of {
                for rows in [1, 3, 4, 5, 7, 11] {
                    let mut st = (rows * 97 + cols * 13 + bb) as u32;
                    let mut data: Vec<u8> = (0..rows * cols / be * bb)
                        .map(|_| {
                            st = st.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                            (st >> 24) as u8
                        })
                        .collect();
                    data.chunks_mut(bb).for_each(|b| sane(ty, b));
                    // Q8_0 weights of -128, the largest MXFP4 codes and
                    // subnormal E8M0 scales.
                    if ty == GgmlType::Q8_0 {
                        data[2..34].fill(0x80);
                    }
                    if ty == GgmlType::MXFP4 {
                        data[0] = 0;
                        data[1..17].fill(0x77);
                    }
                    let m = QMatrix::new(ty, rows, cols, &data);
                    let xs: Vec<Q8> = (0..9)
                        .map(|t| {
                            // Token 8: all 127, the largest sums.
                            let x: Vec<f32> = (0..cols)
                                .map(|i| match t {
                                    8 => 1.0,
                                    _ => (i as f32 * 0.73 * (t + 1) as f32).sin(),
                                })
                                .collect();
                            Q8::new(&x)
                        })
                        .collect();
                    for t in 1..=xs.len() {
                        let xs = &xs[xs.len() - t..];
                        let (mut a, mut b) = (vec![0.0; rows * t], vec![0.0; rows * t]);
                        let mut c = vec![0.0; rows * t];
                        // SAFETY: the features were detected above.
                        unsafe {
                            simd::rows_wide(&m, 0, xs, &mut a);
                            simd::rows_avx2(&m, 0, xs, &mut b);
                            simd::rows_avx2_generic(&m, 0, xs, &mut c);
                        }
                        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                        let what = format!("{ty:?} rows={rows} cols={cols} tokens={t}");
                        assert_eq!(bits(&a), bits(&b), "{what}");
                        assert_eq!(bits(&a), bits(&c), "{what}, generic");
                        // The scalar kernel rounds its sums differently.
                        let mut p = vec![0.0; rows * t];
                        simd::rows_portable()(&m, 0, xs, &mut p);
                        for (a, p) in a.iter().zip(&p) {
                            assert!(
                                (a - p).abs() <= 1e-3 * p.abs().max(1.0),
                                "{what}: {a} vs {p}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// The 512-bit BF16 and F32 rows against the one-row reference.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx512_float_rows_match_row_dots() {
        if !std::arch::is_x86_feature_detected!("avx512f") {
            use std::io::Write;
            let _ = writeln!(
                std::io::stderr(),
                "SKIPPED avx512_float_rows_match_row_dots: no AVX-512 on this CPU"
            );
            return;
        }
        for ty in [GgmlType::BF16, GgmlType::F32] {
            let bb = ty.block().unwrap().1;
            for rows in [1, 7, 8, 9, 15, 16, 19] {
                for cols in [8, 16, 24, 512, 520] {
                    let mut st = (rows * 53 + cols * 19 + bb) as u32;
                    let mut data: Vec<u8> = (0..rows * cols * bb)
                        .map(|_| {
                            st = st.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                            (st >> 24) as u8
                        })
                        .collect();
                    // Normal exponents: FTZ/DAZ must not flush the inputs.
                    for blk in data.chunks_exact_mut(bb) {
                        blk[bb - 1] = (blk[bb - 1] & 0x87) | 0x38;
                    }
                    let m = QMatrix::new(ty, rows, cols, &data);
                    let x: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.41).cos()).collect();
                    let (mut a, mut b) = (vec![0.0; rows], vec![0.0; rows]);
                    // SAFETY: `avx512f` detected above.
                    let done = unsafe {
                        if ty == GgmlType::BF16 {
                            float_rows_avx512::<true>(&m, 0, &x, &mut a)
                        } else {
                            float_rows_avx512::<false>(&m, 0, &x, &mut a)
                        }
                    };
                    assert_eq!(done, rows / 8 * 8);
                    m.matvec_f32(&x, &mut b);
                    for (r, (p, q)) in a[..done].iter().zip(&b).enumerate() {
                        assert_eq!(
                            p.to_bits(),
                            q.to_bits(),
                            "{ty:?} rows={rows} cols={cols} row={r}: {p} vs {q}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn f16_conversion() {
        for (h, f) in [
            (0x3c00u16, 1.0f32),
            (0xc000, -2.0),
            (0x0001, 5.960_464_5e-8),
            (0x7bff, 65504.0),
            (0x0000, 0.0),
            (0x3555, 0.333_251_95),
        ] {
            assert_eq!(f16_to_f32(h), f, "{h:#x}");
        }
    }
}
