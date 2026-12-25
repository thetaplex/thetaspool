//! Q4_K experts computed on the CPU while the GPU computes the others. The
//! products and SwiGLU are defined as in kernels.cu (`quant_q8` coarse,
//! `q4k_body`, `swiglu`), so that results do not depend on which of the two
//! ran: bit for bit the same. `--cpu` does not use this.

use crate::experts::Expert;
use crate::quant::{QMatrix, f16_to_f32};
use crate::team;
use rayon::prelude::*;
use std::sync::Arc;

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
    assert!(available());
    let [y] = forward_on(path(), &[matrices(ex)], &[xs.to_vec()])
        .try_into()
        .expect("one expert");
    y
}

/// A reply's experts, each on its `xs`. On the spinning team, not rayon: it
/// comes ms after the last, rayon's threads are asleep by then, and this one
/// waits for them to wake. The team's caller starts at once (ADR 0023).
pub fn forward_reply(exs: &[Arc<Expert>], xs: &[Vec<&[f32]>]) -> Vec<Vec<f32>> {
    assert!(available());
    let _team = team::enter();
    let m: Vec<_> = exs.iter().map(|ex| matrices(ex)).collect();
    forward_on(path(), &m, xs)
}

fn matrices(ex: &Expert) -> [QMatrix<'_>; 3] {
    [0, 1, 2].map(|i| ex.proj(i))
}

/// The code a product runs on. All give the same bits.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Path {
    /// No instructions beyond the target's own.
    Plain,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(target_arch = "x86_64")]
    Avx512,
}

/// The fastest one here, where `available`.
fn path() -> Path {
    #[cfg(target_arch = "x86_64")]
    return if is_x86_feature_detected!("avx512vnni")
        && is_x86_feature_detected!("avx512bw")
        && is_x86_feature_detected!("avx512vl")
    {
        Path::Avx512
    } else {
        Path::Avx2
    };
    #[cfg(not(target_arch = "x86_64"))]
    Path::Plain
}

/// Experts `m` on `path`, which the CPU must have.
fn forward_on(path: Path, m: &[[QMatrix; 3]], xs: &[Vec<&[f32]>]) -> Vec<Vec<f32>> {
    #[cfg(target_arch = "x86_64")]
    if path != Path::Plain {
        #[target_feature(enable = "avx2,fma")]
        unsafe fn avx2(path: Path, m: &[[QMatrix; 3]], xs: &[Vec<&[f32]>]) -> Vec<Vec<f32>> {
            run(path, m, xs)
        }
        // SAFETY: `path` says the CPU has both features.
        return unsafe { avx2(path, m, xs) };
    }
    run(path, m, xs)
}

#[inline(always)]
fn run(path: Path, m: &[[QMatrix; 3]], xs: &[Vec<&[f32]>]) -> Vec<Vec<f32>> {
    // Loops, no closures: those would not get the caller's target features.
    let mut act = Vec::with_capacity(xs.len());
    for xs in xs {
        let mut a = Vec::with_capacity(xs.len());
        for x in xs {
            a.push(Act::new(x, path));
        }
        act.push(a);
    }
    // All experts' gates and ups in one parallel section: fewer fork-joins.
    let mut jobs = Vec::with_capacity(2 * m.len());
    for (m, a) in m.iter().zip(&act) {
        jobs.extend([(&m[0], &a[..]), (&m[1], &a[..])]);
    }
    let mut gu = products(path, &jobs);
    let mut act = Vec::with_capacity(m.len());
    for (gu, m) in gu.chunks_exact_mut(2).zip(m) {
        let [g, u] = gu else { unreachable!() };
        for (g, u) in g.iter_mut().zip(u) {
            *g = *g / silu_den(*g) * *u;
        }
        let mut a = Vec::with_capacity(g.len() / m[0].rows);
        for x in g.chunks(m[0].rows) {
            a.push(Act::new(x, path));
        }
        act.push(a);
    }
    let mut jobs = Vec::with_capacity(m.len());
    for (m, a) in m.iter().zip(&act) {
        jobs.push((&m[2], &a[..]));
    }
    products(path, &jobs)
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
    fn new(x: &[f32], path: Path) -> Self {
        let mut a = Self {
            q: Vec::with_capacity(x.len()),
            d: Vec::with_capacity(x.len() / 256),
            s: Vec::with_capacity(x.len() / 32),
        };
        for block in x.chunks(256) {
            // The largest magnitude, NaNs skipped, as integers: that vectorises.
            let max = block.iter().fold(0, |m, v| {
                let v = v.to_bits() & 0x7fff_ffff;
                m.max(if v > 0x7f80_0000 { 0 } else { v })
            });
            let sc = f32::from_bits(max) / 127.0;
            let inv = if sc > 0.0 { 1.0 / sc } else { 0.0 };
            a.d.push(sc);
            a.q.extend(block.iter().map(|v| {
                // `round` (half away from zero) without its libm call: the
                // largest f32 below a half, then truncation.
                let v = v * inv;
                (v + 0.499_999_97_f32.copysign(v)) as i8
            }));
        }
        a.s.extend(
            a.q.chunks(32)
                .map(|c| c.iter().map(|&v| v as i32).sum::<i32>()),
        );
        #[cfg(target_arch = "x86_64")]
        if path == Path::Avx512 {
            // Each block's even subs, then its odd ones: as `avx512_rows`
            // takes the nibbles.
            for block in a.q.chunks_exact_mut(256) {
                let old: [i8; 256] = (&*block).try_into().expect("block");
                for (i, to) in block.chunks_exact_mut(32).enumerate() {
                    let sub = if i < 4 { 2 * i } else { 2 * i - 7 };
                    to.copy_from_slice(&old[32 * sub..][..32]);
                }
            }
        }
        let _ = path;
        a
    }
}

/// For each job, its matrix times each user's activations, `rows` values per
/// user. Rows on all threads: a reply's layer may have one expert, and waits
/// for it.
fn products(path: Path, jobs: &[(&QMatrix, &[Act])]) -> Vec<Vec<f32>> {
    // Each row's users together, so that threads take whole rows.
    let mut out: Vec<Vec<f32>> = jobs
        .iter()
        .map(|(m, act)| vec![0.0; act.len() * m.rows])
        .collect();
    let threads = rayon::current_num_threads();
    let mut tasks = Vec::new();
    for (&(m, act), out) in jobs.iter().zip(&mut out) {
        // In fours, as `avx512_rows` takes them.
        let per = m.rows.div_ceil(4 * threads).max(1).next_multiple_of(4);
        let parts = out.chunks_mut(per * act.len()).enumerate();
        tasks.extend(parts.map(|(i, y)| (m, act, i * per, y)));
    }
    let rows = |m: &QMatrix, act: &[Act], first: usize, y: &mut [f32]| match path {
        Path::Plain => some_rows::<false>(m, act, first, y),
        #[cfg(target_arch = "x86_64")]
        Path::Avx2 => {
            #[target_feature(enable = "avx2,fma")]
            unsafe fn avx2(m: &QMatrix, act: &[Act], first: usize, y: &mut [f32]) {
                some_rows::<true>(m, act, first, y);
            }
            // SAFETY: `path` says the CPU has both features.
            unsafe { avx2(m, act, first, y) }
        }
        // SAFETY: `path` says the CPU has the features.
        #[cfg(target_arch = "x86_64")]
        Path::Avx512 => unsafe { avx512_rows(m, act, first, y) },
    };
    if team::active() {
        team::for_each_chunk_mut(&mut tasks, 1, |_, t| {
            let (m, act, first, y) = &mut t[0];
            rows(m, act, *first, y);
        });
    } else {
        tasks
            .into_par_iter()
            .for_each(|(m, act, first, y)| rows(m, act, first, y));
    }
    for (&(m, act), out) in jobs.iter().zip(&mut out) {
        // The kernels add the bias, zero here: -0 becomes 0.
        let users = act.len();
        if users == 1 {
            out.iter_mut().for_each(|v| *v += 0.0);
            continue;
        }
        let mut y = vec![0.0f32; out.len()];
        for (r, row) in out.chunks_exact(users).enumerate() {
            for (u, &v) in row.iter().enumerate() {
                y[u * m.rows + r] = v + 0.0;
            }
        }
        *out = y;
    }
    out
}

/// Rows `first..` of a product into `y`. Per super-block of 256 weights:
/// integers to its end, then the kernel's float operations. `SIMD`: by AVX2.
#[inline(always)]
fn some_rows<const SIMD: bool>(m: &QMatrix, act: &[Act], first: usize, y: &mut [f32]) {
    let nsb = m.cols / 256;
    let data = m.data.chunks_exact(144 * nsb).skip(first);
    for (row, y) in data.zip(y.chunks_exact_mut(act.len())) {
        for (sb, b) in row.chunks_exact(144).enumerate() {
            let half = |i: usize| f16_to_f32(u16::from_le_bytes([b[i], b[i + 1]]));
            let (d, dmin) = (half(0), half(2));
            let (ls, lm) = header(b);
            let nibbles: &[u8; 128] = b[16..].try_into().expect("super-block");
            for (u, a) in act.iter().enumerate() {
                let x: &[i8; 256] = a.q[256 * sb..][..256].try_into().expect("block");
                let ls = std::array::from_fn(|i| (ls >> (8 * i)) as u8 as i16);
                #[cfg(target_arch = "x86_64")]
                let i1 = if SIMD {
                    // SAFETY: only `Path::Avx2` asks for it.
                    unsafe { avx2_dot(nibbles, x, &ls) }
                } else {
                    scaled_dot(nibbles, x, &ls)
                };
                #[cfg(not(target_arch = "x86_64"))]
                let i1 = scaled_dot(nibbles, x, &ls);
                let i2: i32 = (0..8)
                    .map(|i| (lm >> (8 * i)) as u8 as i32 * a.s[8 * sb + i])
                    .sum();
                let t = d.mul_add(i1 as f32, -(dmin * i2 as f32));
                y[u] = a.d[sb].mul_add(t, y[u]);
            }
        }
    }
}

/// A super-block's 6-bit scale and minimum of each of its 8 subs, a byte each.
#[inline(always)]
fn header(b: &[u8]) -> (u64, u64) {
    let word = |i: usize| u32::from_le_bytes(b[i..i + 4].try_into().expect("header"));
    let (a, c, e) = (word(4), word(8), word(12));
    // The first four in the low 6 bits of `a` and `c`; the others in a nibble
    // of `e` and the top 2 bits of the same.
    let both = |low: u32, nib: u32| {
        let high = (nib & 0x0f0f_0f0f) | ((low >> 2) & 0x3030_3030);
        u64::from(low & 0x3f3f_3f3f) | (u64::from(high) << 32)
    };
    (both(a, e), both(c, e >> 4))
}

/// `sum(ls[sub] * dot(sub's nibbles, x))`: 32 bytes hold the low nibbles of
/// an even sub and the high ones of the next.
#[inline(always)]
fn scaled_dot(nibbles: &[u8; 128], x: &[i8; 256], ls: &[i16; 8]) -> i32 {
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

/// `scaled_dot` with AVX2.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn avx2_dot(nibbles: &[u8; 128], x: &[i8; 256], ls: &[i16; 8]) -> i32 {
    use std::arch::x86_64::*;
    // SAFETY: the caller has AVX2; all loads are inside the arrays.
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
                sum = _mm256_add_epi32(sum, _mm256_madd_epi16(pairs, scale));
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

/// `some_rows` four rows at a time, one a lane: the same integers, then the
/// same float operations on each lane. `act` has its `q` reordered (`Act::new`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx2,fma,f16c")]
unsafe fn avx512_rows(m: &QMatrix, act: &[Act], first: usize, y: &mut [f32]) {
    use std::arch::x86_64::*;
    /// The sums of the lanes of each of four.
    #[inline(always)]
    unsafe fn sums(v: [__m256i; 4]) -> __m128 {
        // SAFETY: the caller has AVX2.
        unsafe {
            let h = _mm256_hadd_epi32(_mm256_hadd_epi32(v[0], v[1]), _mm256_hadd_epi32(v[2], v[3]));
            let h = _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1));
            _mm_cvtepi32_ps(h)
        }
    }
    let (users, nsb) = (act.len(), m.cols / 256);
    // SAFETY: the caller checked the features; `data` and `q` loads are inside
    // the slices that bound them.
    unsafe {
        let low = _mm512_set1_epi8(0x0f);
        let zero = _mm512_setzero_si512();
        // Scales of subs 0 2, 4 6, 1 3, 5 7, eight lanes each.
        let pick = [(0, 2), (4, 6), (1, 3), (5, 7)]
            .map(|(a, b)| _mm512_inserti64x4(_mm512_set1_epi32(a), _mm256_set1_epi32(b), 1));
        let mut acc = vec![_mm_setzero_ps(); users];
        for (group, y) in y.chunks_mut(4 * users).enumerate() {
            // Fewer than four left: the last one again, not stored.
            let n = y.len() / users;
            let rows: [&[u8]; 4] = std::array::from_fn(|i| {
                let r = first + 4 * group + i.min(n - 1);
                &m.data[144 * nsb * r..][..144 * nsb]
            });
            acc.fill(_mm_setzero_ps());
            for sb in 0..nsb {
                let b: [&[u8]; 4] = std::array::from_fn(|i| &rows[i][144 * sb..][..144]);
                // d and dmin of the four rows.
                let mut h = [0i32; 4];
                for (h, b) in h.iter_mut().zip(b) {
                    *h = i32::from_le_bytes(b[..4].try_into().expect("header"));
                }
                let [h0, h1, h2, h3] = h;
                let halves = _mm_shuffle_epi8(
                    _mm_setr_epi32(h0, h1, h2, h3),
                    _mm_setr_epi8(0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15),
                );
                let d = _mm_cvtph_ps(halves);
                let dmin = _mm_cvtph_ps(_mm_unpackhi_epi64(halves, halves));
                // The next group's rows, early: a reply's experts are not in
                // the CPU's cache.
                for row in rows {
                    let next = row.as_ptr().wrapping_add(144 * (4 * nsb + sb));
                    for line in [0, 64, 128] {
                        _mm_prefetch(next.wrapping_add(line).cast(), _MM_HINT_T0);
                    }
                }
                let mut lm = [_mm256_setzero_si256(); 4];
                let mut ls = [[zero; 4]; 4];
                let mut w = [[zero; 4]; 4];
                for i in 0..4 {
                    let (scales, mins) = header(b[i]);
                    lm[i] = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(mins as i64));
                    let s = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(scales as i64));
                    let s = _mm512_castsi256_si512(s);
                    for (ls, p) in ls[i].iter_mut().zip(pick) {
                        *ls = _mm512_permutexvar_epi32(p, s);
                    }
                    let a = _mm512_loadu_si512(b[i][16..][..64].as_ptr().cast());
                    let c = _mm512_loadu_si512(b[i][80..][..64].as_ptr().cast());
                    w[i] = [
                        _mm512_and_si512(a, low),
                        _mm512_and_si512(c, low),
                        _mm512_and_si512(_mm512_srli_epi16(a, 4), low),
                        _mm512_and_si512(_mm512_srli_epi16(c, 4), low),
                    ];
                }
                for (a, acc) in act.iter().zip(&mut acc) {
                    let q = &a.q[256 * sb..][..256];
                    let mut x = [zero; 4];
                    for (x, q) in x.iter_mut().zip(q.chunks_exact(64)) {
                        *x = _mm512_loadu_si512(q.as_ptr().cast());
                    }
                    let sum = _mm256_loadu_si256(a.s[8 * sb..][..8].as_ptr().cast());
                    // Loops, not `from_fn`: its closures were not inlined.
                    let mut i1 = [_mm256_setzero_si256(); 4];
                    let mut i2 = i1;
                    for i in 0..4 {
                        // Lane sums are under 4 * 15 * 128, so the low halves
                        // that the second product takes hold them.
                        let dot = _mm512_dpbusd_epi32(zero, w[i][0], x[0]);
                        let mut v = _mm512_madd_epi16(dot, ls[i][0]);
                        for k in 1..4 {
                            let dot = _mm512_dpbusd_epi32(zero, w[i][k], x[k]);
                            v = _mm512_dpwssd_epi32(v, dot, ls[i][k]);
                        }
                        i1[i] = _mm256_add_epi32(
                            _mm512_castsi512_si256(v),
                            _mm512_extracti64x4_epi64(v, 1),
                        );
                        // Sums of 32 int8 fit int16 too.
                        i2[i] = _mm256_madd_epi16(sum, lm[i]);
                    }
                    // -(dmin * i2): the sign flipped.
                    let neg = _mm_xor_ps(_mm_mul_ps(dmin, sums(i2)), _mm_set1_ps(-0.0));
                    let t = _mm_fmadd_ps(d, sums(i1), neg);
                    *acc = _mm_fmadd_ps(_mm_set1_ps(a.d[sb]), t, *acc);
                }
            }
            for (u, acc) in acc.iter().enumerate() {
                let mut v = [0.0f32; 4];
                _mm_storeu_ps(v.as_mut_ptr(), *acc);
                for i in 0..n {
                    y[i * users + u] = v[i];
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::GgmlType;

    /// Every path this CPU has, against the plain one.
    #[test]
    fn paths_give_the_same_bits() {
        #[allow(unused_mut)]
        let mut paths = Vec::new();
        #[cfg(target_arch = "x86_64")]
        if available() {
            paths.push(Path::Avx2);
            if path() == Path::Avx512 {
                paths.push(Path::Avx512);
            }
        }
        if paths.is_empty() {
            return;
        }
        let mut seed = 7u32;
        let mut rand = move || {
            seed = seed.wrapping_mul(48271) % 0x7fffffff;
            seed >> 3
        };
        // Rows that are not all in fours.
        let shapes = [(256, 512), (256, 512), (130, 256)];
        for round in 0..6 {
            let data = shapes.map(|(rows, cols): (usize, usize)| {
                let mut v: Vec<u8> = (0..rows * cols / 256 * 144).map(|_| rand() as u8).collect();
                for b in v.chunks_exact_mut(144) {
                    // Finite f16s of all sizes, or small ones: large ones end
                    // in infinities that tell nothing.
                    for h in b[..4].chunks_exact_mut(2) {
                        h[1] &= if round % 2 == 0 { 0xbf } else { 0x8f };
                    }
                    if round == 4 {
                        b[4..].fill(0xff);
                    }
                }
                v
            });
            let m =
                [0, 1, 2].map(|i| QMatrix::new(GgmlType::Q4K, shapes[i].0, shapes[i].1, &data[i]));
            for users in [1, 5] {
                let xs: Vec<Vec<f32>> = (0..users)
                    .map(|u| {
                        (0..512)
                            .map(|i| {
                                let v = (rand() % 2001) as f32 / 1000.0 - 1.0;
                                match (round, i % 17) {
                                    // Halves, to round away from zero.
                                    (1, _) if i % 256 == 0 => 127.0,
                                    (1, _) => (rand() % 254) as f32 - 126.5,
                                    (2, _) => v * 1e-40,
                                    (3, _) => v * 1e30,
                                    (4, _) => 1.0,
                                    (_, 0) => -0.0,
                                    _ => v * 10f32.powi(u - 2),
                                }
                            })
                            .collect()
                    })
                    .collect();
                let xs: Vec<&[f32]> = xs.iter().map(Vec::as_slice).collect();
                let copy = || {
                    [0, 1, 2].map(|i| QMatrix::new(GgmlType::Q4K, m[i].rows, m[i].cols, &data[i]))
                };
                let one = [xs.clone()];
                let want = forward_on(Path::Plain, &[copy()], &one);
                for &p in &paths {
                    // Two experts in one call, on the team, as a reply's.
                    let two = [xs.clone(), xs.clone()];
                    let _team = team::enter();
                    let got = forward_on(p, &[copy(), copy()], &two);
                    let same = got.iter().all(|got| {
                        got.len() == want[0].len()
                            && got.iter().zip(&want[0]).all(|(a, b)| {
                                a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan()
                            })
                    });
                    assert!(same, "{p:?}, round {round}, {users} users");
                }
            }
        }
    }

    /// The rounding in `Act::new` against `round`.
    #[test]
    fn rounds_as_round() {
        let halves = (-260..=260).map(|i| i as f32 * 0.5);
        for v in halves.chain([0.499_999_97, -0.499_999_97, -0.0, f32::NAN]) {
            for v in [v, v.next_up(), v.next_down()] {
                let got = (v + 0.499_999_97_f32.copysign(v)) as i8;
                assert_eq!(got, v.round() as i8, "{v}");
            }
        }
    }
}
