//! Q4_K experts computed on the CPU while the GPU computes the others. The
//! products and SwiGLU are defined as in kernels.cu (`quant_q8` coarse,
//! `q4k_body`, `swiglu`), so that results do not depend on which of the two
//! ran: bit for bit the same. `--cpu` does not use this.

use crate::experts::Expert;
use crate::quant::{QMatrix, f16_to_f32};
use rayon::prelude::*;

/// Needs FMA instructions: without them `mul_add` is exact but slow.
pub fn available() -> bool {
    #[cfg(target_arch = "x86_64")]
    return is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    #[cfg(not(target_arch = "x86_64"))]
    cfg!(target_arch = "aarch64")
}

/// The expert on each of `xs`, outputs one after another. Only for Q4_K
/// experts where `available`.
pub fn forward(ex: &Expert, xs: &[&[f32]]) -> Vec<f32> {
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2,fma")]
        unsafe fn avx2(ex: &Expert, xs: &[&[f32]]) -> Vec<f32> {
            run(ex, xs)
        }
        assert!(available());
        // SAFETY: the CPU has both features.
        unsafe { avx2(ex, xs) }
    }
    #[cfg(not(target_arch = "x86_64"))]
    run(ex, xs)
}

#[inline(always)]
fn run(ex: &Expert, xs: &[&[f32]]) -> Vec<f32> {
    let act: Vec<Act> = xs.iter().map(|x| Act::new(x)).collect();
    let mut g = product(&ex.proj(0), &act);
    let u = product(&ex.proj(1), &act);
    for (g, u) in g.iter_mut().zip(&u) {
        *g = *g / silu_den(*g) * u;
    }
    let act: Vec<Act> = g.chunks(ex.proj(0).rows).map(Act::new).collect();
    product(&ex.proj(2), &act)
}

/// `1 + e^-x`, with `e` as the fixed polynomial of kernels.cu's `swiglu`:
/// libm's and CUDA's `exp` differ.
#[inline(always)]
fn silu_den(x: f32) -> f32 {
    let x = (-x).clamp(-87.0, 88.0);
    let k = x.mul_add(std::f32::consts::LOG2_E, 0.5).floor();
    let r = k.mul_add(-0.693_359_4, x);
    let r = k.mul_add(2.121_944_4e-4, r);
    let mut p = r.mul_add(1.0 / 720.0, 1.0 / 120.0);
    for c in [1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0, 1.0] {
        p = p.mul_add(r, c);
    }
    p.mul_add(f32::from_bits(((k as i32 + 127) as u32) << 23), 1.0)
}

/// `quant_q8` coarse: int8 with one scale per 256 values, and the sum of each 32.
struct Act {
    q: Vec<i8>,
    d: Vec<f32>,
    s: Vec<i32>,
}

impl Act {
    #[inline(always)]
    fn new(x: &[f32]) -> Self {
        let mut a = Self {
            q: Vec::with_capacity(x.len()),
            d: Vec::with_capacity(x.len() / 256),
            s: Vec::with_capacity(x.len() / 32),
        };
        for block in x.chunks(256) {
            let sc = block.iter().fold(0.0f32, |m, v| m.max(v.abs())) / 127.0;
            let inv = if sc > 0.0 { 1.0 / sc } else { 0.0 };
            a.d.push(sc);
            a.q.extend(block.iter().map(|v| (v * inv).round() as i8));
        }
        a.s.extend(
            a.q.chunks(32)
                .map(|c| c.iter().map(|&v| v as i32).sum::<i32>()),
        );
        a
    }
}

/// `m` times each user's activations, `rows` values per user. Rows on all
/// threads: a reply's layer may have one expert, and waits for it.
fn product(m: &QMatrix, act: &[Act]) -> Vec<f32> {
    #[cfg(target_arch = "x86_64")]
    let vnni = is_x86_feature_detected!("avx512vnni") && is_x86_feature_detected!("avx512vl");
    let (rows, users) = (m.rows, act.len());
    // Each row's users together, so that threads take whole rows.
    let mut out = vec![0.0f32; users * rows];
    let per = rows.div_ceil(4 * rayon::current_num_threads()).max(1);
    out.par_chunks_mut(per * users)
        .enumerate()
        .for_each(|(i, y)| {
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx2,fma")]
                unsafe fn avx2(m: &QMatrix, act: &[Act], first: usize, y: &mut [f32]) {
                    some_rows::<false>(m, act, first, y);
                }
                #[target_feature(enable = "avx512vnni,avx512vl,avx2,fma")]
                unsafe fn avx512(m: &QMatrix, act: &[Act], first: usize, y: &mut [f32]) {
                    some_rows::<true>(m, act, first, y);
                }
                // SAFETY: `forward` checked AVX2 and FMA, `vnni` the others.
                unsafe {
                    if vnni {
                        avx512(m, act, i * per, y)
                    } else {
                        avx2(m, act, i * per, y)
                    }
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            some_rows::<false>(m, act, i * per, y)
        });
    let mut y = vec![0.0f32; users * rows];
    for (r, row) in out.chunks_exact(users).enumerate() {
        for (u, &v) in row.iter().enumerate() {
            // The kernels add the bias, zero here: -0 becomes 0.
            y[u * rows + r] = v + 0.0;
        }
    }
    y
}

/// Rows `first..` of `product` into `y`. Per super-block of 256 weights:
/// integers to its end, then the kernel's float operations.
#[inline(always)]
fn some_rows<const VNNI: bool>(m: &QMatrix, act: &[Act], first: usize, y: &mut [f32]) {
    let nsb = m.cols / 256;
    let data = m.data.chunks_exact(144 * nsb).skip(first);
    for (row, y) in data.zip(y.chunks_exact_mut(act.len())) {
        for (sb, b) in row.chunks_exact(144).enumerate() {
            let half = |i: usize| f16_to_f32(u16::from_le_bytes([b[i], b[i + 1]]));
            let (d, dmin) = (half(0), half(2));
            // 6-bit scale and minimum of each of the 8 subs.
            let q = &b[4..16];
            let mut ls = [0i16; 8];
            let mut lm = [0i32; 8];
            for i in 0..4 {
                let (a, c, e) = (q[i], q[i + 4], q[i + 8]);
                (ls[i], lm[i]) = ((a & 63) as i16, (c & 63) as i32);
                ls[i + 4] = ((e & 0xF) | ((a >> 6) << 4)) as i16;
                lm[i + 4] = ((e >> 4) | ((c >> 6) << 4)) as i32;
            }
            let nibbles: &[u8; 128] = b[16..].try_into().expect("super-block");
            for (u, a) in act.iter().enumerate() {
                let x: &[i8; 256] = a.q[256 * sb..][..256].try_into().expect("block");
                let i1 = scaled_dot::<VNNI>(nibbles, x, &ls);
                let i2: i32 = lm.iter().zip(&a.s[8 * sb..]).map(|(m, s)| m * s).sum();
                let t = d.mul_add(i1 as f32, -(dmin * i2 as f32));
                y[u] = a.d[sb].mul_add(t, y[u]);
            }
        }
    }
}

/// `sum(ls[sub] * dot(sub's nibbles, x))`: 32 bytes hold the low nibbles of
/// an even sub and the high ones of the next.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn scaled_dot<const VNNI: bool>(nibbles: &[u8; 128], x: &[i8; 256], ls: &[i16; 8]) -> i32 {
    use std::arch::x86_64::*;
    // SAFETY: `forward` checked AVX2; all loads are inside the arrays.
    unsafe {
        let low = _mm256_set1_epi8(0x0f);
        let mut sum = _mm256_setzero_si256();
        for g in 0..4 {
            let w = _mm256_loadu_si256(nibbles.as_ptr().add(32 * g).cast());
            let halves = [
                _mm256_and_si256(w, low),
                _mm256_and_si256(_mm256_srli_epi16(w, 4), low),
            ];
            for (h, w) in halves.into_iter().enumerate() {
                let x = _mm256_loadu_si256(x.as_ptr().add(64 * g + 32 * h).cast());
                // 15 * 127 * 2 fits int16.
                let pairs = _mm256_maddubs_epi16(w, x);
                let scale = _mm256_set1_epi16(ls[2 * g + h]);
                sum = if VNNI {
                    // The two below in one; the sums are far from wrapping.
                    _mm256_dpwssd_epi32(sum, pairs, scale)
                } else {
                    _mm256_add_epi32(sum, _mm256_madd_epi16(pairs, scale))
                };
            }
        }
        let s = _mm_add_epi32(
            _mm256_castsi256_si128(sum),
            _mm256_extracti128_si256(sum, 1),
        );
        let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4e));
        let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xb1));
        _mm_cvtsi128_si32(s)
    }
}

#[cfg(not(target_arch = "x86_64"))]
#[inline(always)]
fn scaled_dot<const VNNI: bool>(nibbles: &[u8; 128], x: &[i8; 256], ls: &[i16; 8]) -> i32 {
    let mut sum = 0;
    for sub in 0..8 {
        let mut dot = 0;
        for j in 0..32 {
            let w = (nibbles[32 * (sub / 2) + j] >> (4 * (sub % 2))) & 0xF;
            dot += w as i32 * x[32 * sub + j] as i32;
        }
        sum += ls[sub] as i32 * dot;
    }
    sum
}
