//! A Q8_0 output head split into two planes, so that the greedy pick reads
//! about half of its bytes.
//!
//! Each weight is `w = 16 * hi + lo` with `hi` in [-8, 7] and `lo` in [0, 15]:
//! the two halves of its byte. A coarse pass reads the block scales and `hi`,
//! and takes 7.5 for every `lo`. A row's value is then off by the dot of
//! `lo - 7.5` with `x`, which Cauchy-Schwarz bounds by the product of the two
//! norms, one stored number per row. Only rows whose upper bound reaches the
//! best lower bound are computed in full, by the kernel of [`QMatrix`] on the
//! bytes put together again. So the pick, ties included, is the one the full
//! logits give.

use super::{Q8, QMatrix, simd};
use crate::gguf::GgmlType;
use crate::team;
use rayon::prelude::*;
use std::ops::Range;
use std::sync::{Mutex, PoisonError};

/// Bytes of a block in the coarse plane: the f16 scale, then 32 `hi` halves.
const HI: usize = 18;
/// Bytes of a block in the low plane: 32 `lo` halves. Byte `i` of either plane
/// holds weight `i` in its low half and weight `i + 16` in its high half.
const LO: usize = 16;
/// Rows a thread takes at a time.
const CHUNK: usize = 32;
/// Added to every bound, for rounding among subnormal numbers.
const TINY: f64 = 1e-30;

/// A coarse pass that gives up costs about half of the full head on top of
/// it; one that succeeds saves less than that.
const FAIL: u32 = 3;
const SUCCESS: u32 = 2;
/// Pause once failures outweigh successes by this much.
const DEBT: u32 = 3 * FAIL;
/// Passes without a coarse pass before the next probe: a model on which it
/// always fails then pays for one in 33, about 0.2 % of a reply.
const PAUSE: u32 = 32;

/// Whether the coarse pass is worth trying.
#[derive(Clone, Copy, Default, PartialEq, Debug)]
struct Backoff {
    debt: u32,
    /// Passes still to go without it.
    pause: u32,
}

impl Backoff {
    /// A pass begins: whether it tries, and the state after.
    fn next(mut self) -> (bool, Self) {
        let tries = self.pause == 0;
        self.pause = self.pause.saturating_sub(1);
        (tries, self)
    }

    /// The state after a try that found the pick, or did not. After a pause
    /// one more failure pauses again.
    fn after(mut self, found: bool) -> Self {
        if found {
            self.debt = self.debt.saturating_sub(SUCCESS);
        } else {
            self.debt = (self.debt + FAIL).min(DEBT);
            if self.debt == DEBT {
                self.pause = PAUSE;
            }
        }
        self
    }
}

/// The planes of a Q8_0 matrix.
pub struct SplitHead {
    rows: usize,
    cols: usize,
    hi: Vec<u8>,
    lo: Vec<u8>,
    /// Per row: how far its value can be from the coarse one, over `||x||`.
    bound: Vec<f32>,
    backoff: Mutex<Backoff>,
}

/// `data` in parts of `chunk`, on the team or on rayon.
fn each_part<T: Send>(data: &mut [T], chunk: usize, f: impl Fn(usize, &mut [T]) + Sync) {
    if team::engaged() {
        team::for_each_chunk_mut(data, chunk, f);
    } else {
        data.par_chunks_mut(chunk)
            .enumerate()
            .for_each(|(i, part)| f(i, part));
    }
}

impl SplitHead {
    /// Split `m`; none unless it is Q8_0 with finite scales.
    pub fn new(m: &QMatrix) -> Option<Self> {
        Self::new_in_pieces(m, usize::MAX, |_| ())
    }

    /// [`Self::new`], about `piece` bytes of `m` at a time, calling `done`
    /// with each byte range of its data once it is not needed any more.
    pub fn new_in_pieces(
        m: &QMatrix,
        piece: usize,
        mut done: impl FnMut(Range<usize>),
    ) -> Option<Self> {
        if m.ty != GgmlType::Q8_0 || m.rows == 0 || m.cols == 0 {
            return None;
        }
        let (rows, nb) = (m.rows, m.cols / 32);
        let mut hi = vec![0u8; rows * nb * HI];
        let mut lo = vec![0u8; rows * nb * LO];
        let mut bound = vec![0.0f32; rows];
        // Both the coarse and the full value are rounded: at most `nb / 2 + 3`
        // times half an ulp each, of at most `||row|| ||x||`.
        let rounding = 4.0 * (nb + 8) as f64 * (f32::EPSILON as f64);
        let step = (piece / (nb * 34)).clamp(1, rows);
        for first in (0..rows).step_by(step) {
            let end = rows.min(first + step);
            let data = first * nb * 34..end * nb * 34;
            hi[first * nb * HI..end * nb * HI]
                .par_chunks_mut(nb * HI)
                .zip(lo[first * nb * LO..end * nb * LO].par_chunks_mut(nb * LO))
                .zip(bound[first..end].par_iter_mut())
                .zip(m.data[data.clone()].par_chunks(nb * 34))
                .for_each(|(((hi, lo), bound), row)| *bound = split_row(row, hi, lo, rounding));
            done(data);
        }
        bound.iter().all(|b| b.is_finite()).then_some(Self {
            rows,
            cols: m.cols,
            hi,
            lo,
            bound,
            backoff: Mutex::default(),
        })
    }

    /// A pass of a greedy reply begins: whether to call [`Self::top_many`],
    /// which lately found its picks often enough to pay; else compute all.
    pub fn worth_trying(&self) -> bool {
        let mut backoff = self.backoff.lock().unwrap_or_else(PoisonError::into_inner);
        let (tries, next) = backoff.next();
        *backoff = next;
        tries
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Bytes held: the matrix's own, and one f32 per row.
    pub fn bytes(&self) -> usize {
        self.hi.len() + self.lo.len() + 4 * self.bound.len()
    }

    /// The values of up to four rows, `ids`, for each of `xs`, as
    /// [`QMatrix::matmul`] computes them, token by token. `buf` holds four
    /// rows of the matrix.
    fn exact(&self, ids: &[usize], xs: &[Q8], buf: &mut [u8], out: &mut [f32]) {
        let nb = self.cols / 32;
        for (i, row) in buf.chunks_exact_mut(nb * 34).enumerate() {
            let r = ids[i.min(ids.len() - 1)];
            join(
                &self.hi[r * nb * HI..][..nb * HI],
                &self.lo[r * nb * LO..][..nb * LO],
                row,
            );
        }
        let m = QMatrix::new(GgmlType::Q8_0, 4, self.cols, buf);
        simd::rows_q8()(&m, 0, xs, out);
    }

    /// `W x`, bit for bit as [`QMatrix::matvec`] of the matrix that was split.
    pub fn full(&self, x: &[f32]) -> Vec<f32> {
        self.full_many(&[x]).remove(0)
    }

    /// [`Self::full`] of each of `xs`, reading the planes once.
    pub fn full_many(&self, xs: &[&[f32]]) -> Vec<Vec<f32>> {
        assert!(xs.iter().all(|x| x.len() == self.cols));
        let q: Vec<Q8> = xs.iter().map(|x| Q8::new(x)).collect();
        let t = q.len();
        let mut flat = vec![0.0; self.rows * t];
        each_part(&mut flat, CHUNK * t.max(1), |c, out| {
            let n = out.len() / t;
            let mut buf = vec![0u8; 4 * (self.cols / 32) * 34];
            let mut four = vec![0.0; 4 * t];
            for g in 0..n.div_ceil(4) {
                let r = c * CHUNK + 4 * g;
                let take = 4.min(n - 4 * g);
                let ids = [r, r + 1, r + 2, r + 3];
                self.exact(&ids[..take], &q, &mut buf, &mut four);
                for (j, v) in four.chunks(4).enumerate() {
                    out[j * n + 4 * g..][..take].copy_from_slice(&v[..take]);
                }
            }
        });
        by_token(flat, t, self.rows)
    }

    /// Every row's value for `x` as the coarse pass sees it, in the first
    /// `rows` rows: close to [`Self::full`], at about half the bytes.
    pub fn approximate(&self, x: &[f32], rows: usize) -> Vec<f32> {
        assert_eq!(x.len(), self.cols);
        self.coarse(&[Q8::new(x)], rows.min(self.rows)).remove(0)
    }

    /// The first `rows` rows' coarse values for each of `xs`, one sweep over
    /// the plane for all of them.
    fn coarse(&self, xs: &[Q8], rows: usize) -> Vec<Vec<f32>> {
        let (nb, t) = (self.cols / 32, xs.len());
        let mut flat = vec![0.0; rows * t];
        let kernel = coarse_kernel();
        // Per chunk of rows, token by token.
        each_part(&mut flat, CHUNK * t.max(1), |c, out| {
            let n = out.len() / t;
            for g in 0..n.div_ceil(4) {
                let take = 4.min(n - 4 * g);
                let group = std::array::from_fn(|i| {
                    let r = c * CHUNK + 4 * g + i.min(take - 1);
                    &self.hi[r * nb * HI..][..nb * HI]
                });
                for (first, xs) in xs.chunks(TOKENS).enumerate() {
                    let v = kernel(group, xs);
                    for (j, v) in v[..xs.len()].iter().enumerate() {
                        let at = (first * TOKENS + j) * n + 4 * g;
                        out[at..at + take].copy_from_slice(&v[..take]);
                    }
                }
            }
        });
        by_token(flat, t, rows)
    }

    /// The rows that may hold the largest value, `banned` ones left out; none
    /// when the planes cannot tell, or when so many may that computing them
    /// one by one would not pay.
    fn candidates(&self, x: &[f32], xq: &Q8, coarse: &[f32], banned: &[u32]) -> Option<Vec<usize>> {
        let norm =
            xq.d.iter()
                .zip(xq.q.chunks_exact(32))
                .map(|(&d, q)| {
                    let q2: i64 = q.iter().map(|&v| v as i64 * v as i64).sum();
                    d as f64 * d as f64 * q2 as f64
                })
                .sum::<f64>()
                .sqrt()
                * (1.0 + 1e-9);
        // Not finite, or so large that the products may overflow.
        if !x.iter().all(|v| v.is_finite()) || norm.is_nan() || norm >= 1e30 {
            return None;
        }
        let (mut low, mut finite) = (f64::NEG_INFINITY, true);
        for (r, (&c, &b)) in coarse.iter().zip(&self.bound).enumerate() {
            finite &= c.is_finite();
            let l = c as f64 - b as f64 * norm - TINY;
            if l > low && !banned.contains(&(r as u32)) {
                low = l;
            }
        }
        if !finite || low == f64::NEG_INFINITY {
            return None;
        }
        let limit = self.rows.div_ceil(4).max(CHUNK);
        let mut ids = vec![];
        for (r, (&c, &b)) in coarse.iter().zip(&self.bound).enumerate() {
            if c as f64 + b as f64 * norm + TINY >= low && !banned.contains(&(r as u32)) {
                if ids.len() == limit {
                    return None;
                }
                ids.push(r);
            }
        }
        Some(ids)
    }

    /// The row of the largest value of `W x` that is not `banned`, the last of
    /// equal ones, as `argmax` of the full values; none when the caller has to
    /// compute those.
    pub fn top(&self, x: &[f32], banned: &[u32]) -> Option<u32> {
        self.top_many(&[x], banned).remove(0)
    }

    /// [`Self::top`] of each of `xs`, with one sweep over the coarse plane.
    pub fn top_many(&self, xs: &[&[f32]], banned: &[u32]) -> Vec<Option<u32>> {
        assert!(xs.iter().all(|x| x.len() == self.cols));
        if xs.is_empty() {
            return vec![];
        }
        let q: Vec<Q8> = xs.iter().map(|x| Q8::new(x)).collect();
        let coarse = self.coarse(&q, self.rows);
        let found: Vec<Option<u32>> = xs
            .iter()
            .zip(&q)
            .zip(&coarse)
            .map(|((x, xq), coarse)| {
                let ids = self.candidates(x, xq, coarse, banned)?;
                self.best(&ids, std::slice::from_ref(xq))
            })
            .collect();
        // One sweep serves all the tokens: it paid if it found half of them.
        let paid = 2 * found.iter().flatten().count() >= found.len();
        let mut backoff = self.backoff.lock().unwrap_or_else(PoisonError::into_inner);
        *backoff = backoff.after(paid);
        found
    }

    /// The last row of `ids` with the largest value, computed in full.
    fn best(&self, ids: &[usize], xq: &[Q8]) -> Option<u32> {
        let mut values = vec![0.0f32; ids.len()];
        each_part(&mut values, CHUNK, |c, out| {
            let mut buf = vec![0u8; 4 * (self.cols / 32) * 34];
            for (g, out) in out.chunks_mut(4).enumerate() {
                let first = c * CHUNK + 4 * g;
                let mut v = [0.0; 4];
                self.exact(&ids[first..first + out.len()], xq, &mut buf, &mut v);
                out.copy_from_slice(&v[..out.len()]);
            }
        });
        ids.iter()
            .zip(&values)
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(&r, _)| r as u32)
    }

    /// How many rows [`Self::top`] computes in full; all when it gives up.
    #[doc(hidden)]
    pub fn survivors(&self, x: &[f32], banned: &[u32]) -> usize {
        let q = [Q8::new(x)];
        self.candidates(x, &q[0], &self.coarse(&q, self.rows)[0], banned)
            .map_or(self.rows, |ids| ids.len())
    }
}

/// Split the blocks of one row into its planes, and return its bound.
fn split_row(row: &[u8], hi: &mut [u8], lo: &mut [u8], rounding: f64) -> f32 {
    let (mut rest, mut all) = (0.0f64, 0.0f64);
    for ((blk, h), l) in row
        .chunks_exact(34)
        .zip(hi.chunks_exact_mut(HI))
        .zip(lo.chunks_exact_mut(LO))
    {
        let d = super::f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) as f64;
        h[..2].copy_from_slice(&blk[..2]);
        let w = &blk[2..34];
        for i in 0..16 {
            l[i] = (w[i] & 15) | (w[i + 16] << 4);
            h[2 + i] = (w[i] >> 4) | (w[i + 16] & 0xf0);
        }
        let (mut r2, mut w2) = (0.0f64, 0.0f64);
        for &b in w {
            r2 += ((b & 15) as f64 - 7.5).powi(2);
            w2 += (b as i8 as f64).powi(2);
        }
        rest += d * d * r2;
        all += d * d * w2;
    }
    // Rounded up.
    (((rest.sqrt() + rounding * all.sqrt()) * (1.0 + 1e-6)) as f32).next_up()
}

/// `rows * t` values, in chunks of [`CHUNK`] rows laid out token by token,
/// as one vector per token.
fn by_token(flat: Vec<f32>, t: usize, rows: usize) -> Vec<Vec<f32>> {
    if t == 1 {
        return vec![flat];
    }
    let mut ys = vec![Vec::with_capacity(rows); t];
    for chunk in flat.chunks(CHUNK * t.max(1)) {
        for (y, o) in ys.iter_mut().zip(chunk.chunks(chunk.len() / t)) {
            y.extend_from_slice(o);
        }
    }
    ys
}

/// The blocks of one row put together from its planes.
fn join(hi: &[u8], lo: &[u8], row: &mut [u8]) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: `avx2` detected above.
        return unsafe { x86::join(hi, lo, row) };
    }
    for ((h, l), o) in hi
        .chunks_exact(HI)
        .zip(lo.chunks_exact(LO))
        .zip(row.chunks_exact_mut(34))
    {
        o[..2].copy_from_slice(&h[..2]);
        for i in 0..16 {
            o[2 + i] = (l[i] & 15) | (h[2 + i] << 4);
            o[18 + i] = (l[i] >> 4) | (h[2 + i] & 0xf0);
        }
    }
}

/// Tokens one kernel call takes at most.
const TOKENS: usize = 4;

/// Coarse values of four rows of the coarse plane for up to [`TOKENS`] tokens:
/// per block, the scales times `16 * dot(hi, q) + 7.5 * sum(q)`.
type Coarse = fn([&[u8]; 4], &[Q8]) -> [[f32; 4]; TOKENS];

fn coarse_kernel() -> Coarse {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma")
        && std::arch::is_x86_feature_detected!("f16c")
    {
        if super::simd::has_vnni512() && super::width::wide(super::width::Kernel::Coarse) {
            // SAFETY: likewise.
            return |rows, xs| unsafe { x86::coarse_wide(rows, xs) };
        }
        return coarse_256();
    }
    coarse_scalar
}

/// [`coarse_kernel`] at 256 bits, on a CPU with AVX2, FMA and F16C.
#[cfg(target_arch = "x86_64")]
fn coarse_256() -> Coarse {
    // SAFETY (all): the caller has AVX2, FMA and F16C, and each closure's
    // other features are detected here.
    if std::arch::is_x86_feature_detected!("avxvnni") {
        return |rows, xs| unsafe { x86::coarse_vnni(rows, xs) };
    }
    if super::simd::has_vnni512() {
        return |rows, xs| unsafe { x86::coarse_vnni512(rows, xs) };
    }
    |rows, xs| unsafe { x86::coarse_avx2(rows, xs) }
}

/// Four rows of 2048 columns a call, one token, for [`super::width::choose`].
#[cfg(target_arch = "x86_64")]
pub(super) fn width_trial() -> super::width::Trial {
    const NB: usize = 64;
    let plane = vec![0x3cu8; 16 * NB * HI];
    let x: Vec<f32> = (0..32 * NB).map(|i| (i as f32 * 0.37).sin()).collect();
    let x = [Q8::new(&x)];
    let narrow = coarse_256();
    super::width::Trial {
        kernel: super::width::Kernel::Coarse,
        run: Box::new(move |wide| {
            for four in plane.chunks_exact(4 * NB * HI) {
                let rows = std::array::from_fn(|i| &four[i * NB * HI..][..NB * HI]);
                // SAFETY: `choose` detected the features.
                std::hint::black_box(if wide {
                    unsafe { x86::coarse_wide(rows, &x) }
                } else {
                    narrow(rows, &x)
                });
            }
        }),
    }
}

fn coarse_scalar(rows: [&[u8]; 4], xs: &[Q8]) -> [[f32; 4]; TOKENS] {
    let mut out = [[0.0; 4]; TOKENS];
    for (out, x) in out.iter_mut().zip(xs) {
        *out = rows.map(|row| {
            let mut acc = 0.0f32;
            for (b, blk) in row.chunks_exact(HI).enumerate() {
                let q = &x.q[32 * b..32 * (b + 1)];
                let mut dot = 0i32;
                for i in 0..16 {
                    let h = blk[2 + i];
                    dot += (((h << 4) as i8) >> 4) as i32 * q[i] as i32;
                    dot += ((h as i8) >> 4) as i32 * q[16 + i] as i32;
                }
                // Twice the value, an exact integer.
                let twice = 32 * dot + 15 * x.s[b];
                let d = super::f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                acc += twice as f32 * (d * (0.5 * x.d[b]));
            }
            acc
        });
    }
    out
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::{HI, LO, Q8, TOKENS};
    use std::arch::x86_64::*;

    /// The 32 halves of 16 bytes: the low ones, then the high ones.
    #[inline(always)]
    unsafe fn halves(p: *const u8) -> __m256i {
        unsafe {
            let v = _mm_loadu_si128(p as *const __m128i);
            let mask = _mm_set1_epi8(0x0f);
            let lo = _mm_and_si128(v, mask);
            let hi = _mm_and_si128(_mm_srli_epi16(v, 4), mask);
            _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo), hi)
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn join(hi: &[u8], lo: &[u8], row: &mut [u8]) {
        for ((h, l), o) in hi
            .chunks_exact(HI)
            .zip(lo.chunks_exact(LO))
            .zip(row.chunks_exact_mut(34))
        {
            o[..2].copy_from_slice(&h[..2]);
            // SAFETY: `h` has 18 bytes, `l` 16 and `o` 34.
            unsafe {
                let high = _mm256_slli_epi16(halves(h.as_ptr().add(2)), 4);
                let w = _mm256_or_si256(high, halves(l.as_ptr()));
                _mm256_storeu_si256(o.as_mut_ptr().add(2) as *mut __m256i, w);
            }
        }
    }

    /// Which instructions `coarse` takes for its dot products.
    const AVX2: u8 = 0;
    const VNNI: u8 = 1;
    const VNNI512: u8 = 2;
    /// VNNI on 512-bit registers, two rows in each.
    const WIDE: u8 = 3;

    #[inline(always)]
    unsafe fn coarse<const DOT: u8, const N: usize>(
        rows: [&[u8]; 4],
        xs: &[Q8],
    ) -> [[f32; 4]; TOKENS] {
        let nb = rows[0].len() / HI;
        assert!(rows.iter().all(|r| r.len() == nb * HI));
        let xs: &[Q8; N] = xs.first_chunk().expect("N tokens");
        assert!(
            xs.iter()
                .all(|x| x.q.len() >= 32 * nb && x.d.len() >= nb && x.s.len() >= nb)
        );
        let p = rows.map(<[u8]>::as_ptr);
        // SAFETY: each `p[i]` has `nb` blocks of 18 bytes, and each token at
        // least `nb` blocks, as asserted; a prefetch past the plane does not
        // fault.
        unsafe {
            let eight = _mm256_set1_epi8(8);
            let mut acc = [[_mm_setzero_ps(); 2]; N];
            for b in 0..nb {
                let off = HI * b;
                let weights = |i: usize| {
                    // These rows are what this thread reads four rows on.
                    _mm_prefetch::<_MM_HINT_T0>(p[i].wrapping_add(off + 4 * nb * HI) as *const i8);
                    let n = _mm256_xor_si256(halves(p[i].add(off + 2)), eight);
                    // `WIDE`'s dot takes unsigned weights: the value plus 8.
                    if DOT == WIDE {
                        n
                    } else {
                        _mm256_sub_epi8(n, eight)
                    }
                };
                let w = [weights(0), weights(1), weights(2), weights(3)];
                let scale = |i: usize| (p[i].add(off) as *const u16).read_unaligned() as i16;
                let scales = _mm_cvtph_ps(_mm_setr_epi16(
                    scale(0),
                    scale(1),
                    scale(2),
                    scale(3),
                    0,
                    0,
                    0,
                    0,
                ));
                for (x, acc) in xs.iter().zip(&mut acc) {
                    let vx = _mm256_loadu_si256(x.q.as_ptr().add(32 * b) as *const __m256i);
                    let dot = |w: __m256i| {
                        let (u, s) = (_mm256_sign_epi8(w, w), _mm256_sign_epi8(vx, w));
                        match DOT {
                            VNNI => _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), u, s),
                            VNNI512 => _mm256_dpbusd_epi32(_mm256_setzero_si256(), u, s),
                            _ => {
                                _mm256_madd_epi16(_mm256_maddubs_epi16(u, s), _mm256_set1_epi16(1))
                            }
                        }
                    };
                    let [i0, i1, i2, i3] = if DOT == WIDE {
                        let vx = _mm512_broadcast_i64x4(vx);
                        let zero = _mm512_setzero_si512();
                        // Minus the 8 that each weight has too much.
                        let start = _mm512_dpbusd_epi32(zero, _mm512_set1_epi8(8), vx);
                        let start = _mm512_sub_epi32(zero, start);
                        let two = |a: __m256i, b: __m256i| {
                            let w = _mm512_inserti64x4(_mm512_castsi256_si512(a), b, 1);
                            let d = _mm512_dpbusd_epi32(start, w, vx);
                            [_mm512_castsi512_si256(d), _mm512_extracti64x4_epi64(d, 1)]
                        };
                        let ([i0, i1], [i2, i3]) = (two(w[0], w[1]), two(w[2], w[3]));
                        [i0, i1, i2, i3]
                    } else {
                        [dot(w[0]), dot(w[1]), dot(w[2]), dot(w[3])]
                    };
                    let h = _mm256_hadd_epi32(_mm256_hadd_epi32(i0, i1), _mm256_hadd_epi32(i2, i3));
                    let h =
                        _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1));
                    // Twice the value, an exact integer.
                    let twice = _mm_add_epi32(_mm_slli_epi32(h, 5), _mm_set1_epi32(15 * x.s[b]));
                    let d = _mm_mul_ps(scales, _mm_set1_ps(0.5 * x.d[b]));
                    let sum = &mut acc[b % 2];
                    *sum = _mm_fmadd_ps(_mm_cvtepi32_ps(twice), d, *sum);
                }
            }
            let mut out = [[0.0f32; 4]; TOKENS];
            for (out, [a0, a1]) in out.iter_mut().zip(acc) {
                _mm_storeu_ps(out.as_mut_ptr(), _mm_add_ps(a0, a1));
            }
            out
        }
    }

    macro_rules! coarse_with {
        ($name:ident, $dot:ident, $features:literal) => {
            #[target_feature(enable = $features)]
            pub unsafe fn $name(rows: [&[u8]; 4], xs: &[Q8]) -> [[f32; 4]; TOKENS] {
                unsafe {
                    match xs.len() {
                        1 => coarse::<$dot, 1>(rows, xs),
                        2 => coarse::<$dot, 2>(rows, xs),
                        3 => coarse::<$dot, 3>(rows, xs),
                        _ => coarse::<$dot, 4>(rows, xs),
                    }
                }
            }
        };
    }
    coarse_with!(coarse_avx2, AVX2, "avx2,fma,f16c");
    coarse_with!(coarse_vnni, VNNI, "avx2,fma,f16c,avxvnni");
    coarse_with!(
        coarse_vnni512,
        VNNI512,
        "avx2,fma,f16c,avx512f,avx512vl,avx512vnni"
    );
    coarse_with!(
        coarse_wide,
        WIDE,
        "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        /// In [-1, 1].
        fn unit(&mut self) -> f32 {
            (self.next() >> 40) as f32 / (1u64 << 23) as f32 - 1.0
        }
    }

    /// Q8_0 bytes; `weight(row, index)`, `scale(row, block)` as f16 bits.
    fn q8(
        rows: usize,
        cols: usize,
        mut weight: impl FnMut(usize, usize) -> i8,
        mut scale: impl FnMut(usize, usize) -> u16,
    ) -> Vec<u8> {
        let mut data = vec![];
        for r in 0..rows {
            for b in 0..cols / 32 {
                data.extend(scale(r, b).to_le_bytes());
                data.extend((0..32).map(|i| weight(r, 32 * b + i) as u8));
            }
        }
        data
    }

    fn pick(y: &[f32], banned: &[u32]) -> u32 {
        y.iter()
            .enumerate()
            .filter(|(r, _)| !banned.contains(&(*r as u32)))
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(r, _)| r as u32)
            .unwrap()
    }

    /// The planes of `data` against the matrix itself; returns whether `top`
    /// answered.
    fn check(data: &[u8], rows: usize, cols: usize, x: &[f32]) -> bool {
        let m = QMatrix::new(GgmlType::Q8_0, rows, cols, data);
        let split = SplitHead::new(&m).unwrap();
        let mut want = vec![0.0; rows];
        m.matvec(x, &mut want);
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&split.full(x)), bits(&want));

        let xq = Q8::new(x);
        let norm: f64 =
            xq.d.iter()
                .zip(xq.q.chunks(32))
                .map(|(&d, q)| {
                    q.iter()
                        .map(|&v| (d as f64 * v as f64).powi(2))
                        .sum::<f64>()
                })
                .sum::<f64>()
                .sqrt();
        let nb = cols / 32;
        let xq = [xq];
        let fast = split.coarse(&xq, rows).remove(0);
        for r in 0..rows {
            let row = &split.hi[r * nb * HI..][..nb * HI];
            let slow = coarse_scalar([row; 4], &xq)[0][0];
            for c in [fast[r], slow] {
                let off = (c as f64 - want[r] as f64).abs();
                assert!(
                    !c.is_finite() || off <= split.bound[r] as f64 * norm * (1.0 + 1e-9) + TINY,
                    "row {r}: {c} is {off} from {}",
                    want[r]
                );
            }
        }

        let mut banned = vec![];
        let mut answered = true;
        // Ban the winner, again and again.
        for _ in 0..4 {
            match split.top(x, &banned) {
                Some(got) => assert_eq!(got, pick(&want, &banned), "banned {banned:?}"),
                None => answered = false,
            }
            if banned.len() + 1 < rows {
                banned.push(pick(&want, &banned));
            }
        }
        answered
    }

    fn vector(rng: &mut Rng, cols: usize, scale: f32) -> Vec<f32> {
        (0..cols).map(|_| rng.unit() * scale).collect()
    }

    #[test]
    fn top_matches_argmax_of_the_full_product() {
        let mut rng = Rng(1);
        let (mut answered, mut cases) = (0, 0);
        for (rows, cols) in [(1, 32), (7, 64), (130, 96), (1001, 256), (515, 288)] {
            for _ in 0..12 {
                let small = rng.next().is_multiple_of(2);
                // Every block its own scale, or all the same.
                let bytes: Vec<u8> = (0..rows * cols).map(|_| rng.next() as u8).collect();
                let scales: Vec<u16> = (0..rows * cols / 32)
                    .map(|_| {
                        0x3000
                            + if small {
                                0
                            } else {
                                (rng.next() % 0x1000) as u16
                            }
                    })
                    .collect();
                let data = q8(
                    rows,
                    cols,
                    |r, i| bytes[r * cols + i] as i8,
                    |r, b| scales[r * cols / 32 + b],
                );
                // Some rows stand out, as in a model's head.
                let towards = (rng.next() as usize) % rows;
                let m = QMatrix::new(GgmlType::Q8_0, rows, cols, &data);
                let row = m.row(towards);
                let x: Vec<f32> = row.iter().map(|v| v * 0.3 + rng.unit()).collect();
                answered += check(&data, rows, cols, &x) as usize;
                check(&data, rows, cols, &vector(&mut rng, cols, 3.0));
                cases += 1;
            }
        }
        assert!(answered > cases / 2, "{answered} of {cases} used the bound");
    }

    #[test]
    fn top_matches_argmax_on_adversarial_heads() {
        // On the team, as a reply runs it.
        let _team = team::enter();
        let mut rng = Rng(7);
        let (rows, cols) = (403, 128);
        let base: Vec<i8> = (0..cols).map(|_| (rng.next() % 256) as u8 as i8).collect();
        let x = vector(&mut rng, cols, 2.0);
        let one = |_: usize, _: usize| 0x3c00u16;

        // Equal rows: the last wins.
        let equal = q8(rows, cols, |_, i| base[i], one);
        check(&equal, rows, cols, &x);
        // A few equal winners among weak rows.
        let towards = |i: usize| if x[i] < 0.0 { -128 } else { 127 };
        let winners = [3, 200, 201, 402];
        let few = q8(
            rows,
            cols,
            |r, i| {
                if winners.contains(&r) {
                    towards(i)
                } else {
                    base[i] / 8
                }
            },
            one,
        );
        assert!(check(&few, rows, cols, &x));
        // Near ties: winners one step apart in one weight.
        let near = q8(
            rows,
            cols,
            |r, i| {
                if !winners.contains(&r) {
                    base[i] / 8
                } else if i == r % cols {
                    towards(i).saturating_add(1).min(126)
                } else {
                    towards(i)
                }
            },
            one,
        );
        assert!(check(&near, rows, cols, &x));
        // Extreme weights.
        for w in [-128i8, 127] {
            check(&q8(rows, cols, |_, _| w, one), rows, cols, &x);
        }
        let mixed = q8(
            rows,
            cols,
            |r, i| if (r + i) % 3 == 0 { -128 } else { 127 },
            one,
        );
        check(&mixed, rows, cols, &x);
        // A zero x: every value is zero.
        check(&few, rows, cols, &vec![0.0; cols]);
        // Huge, tiny, negative and subnormal scales, and huge or tiny x.
        for scale in [0x7bff, 0x0400, 0x0001, 0xbc00, 0x0000] {
            let data = q8(rows, cols, |r, i| base[(r + i) % cols], |_, _| scale);
            for size in [1e-42, 1e-20, 1.0, 1e20, 1e36] {
                let x: Vec<f32> = x.iter().map(|v| v * size).collect();
                check(&data, rows, cols, &x);
            }
        }
    }

    #[test]
    fn several_tokens_at_once_match_one_by_one() {
        let mut rng = Rng(3);
        let (rows, cols) = (515, 96);
        let bytes: Vec<u8> = (0..rows * cols).map(|_| rng.next() as u8).collect();
        let data = q8(rows, cols, |r, i| bytes[r * cols + i] as i8, |_, _| 0x3000);
        let m = QMatrix::new(GgmlType::Q8_0, rows, cols, &data);
        let split = SplitHead::new(&m).unwrap();
        let xs: Vec<Vec<f32>> = (0..11)
            .map(|k| {
                let row = m.row(40 * k + 1);
                row.iter().map(|v| v * 0.5 + rng.unit()).collect()
            })
            .collect();
        for t in 1..=xs.len() {
            let xs: Vec<&[f32]> = xs[..t].iter().map(Vec::as_slice).collect();
            let q: Vec<Q8> = xs.iter().map(|x| Q8::new(x)).collect();
            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            for (coarse, one) in split.coarse(&q, rows).iter().zip(&q) {
                let alone = split.coarse(std::slice::from_ref(one), rows).remove(0);
                assert_eq!(bits(coarse), bits(&alone), "{t} tokens");
            }
            let one: Vec<_> = xs.iter().map(|x| split.top(x, &[7])).collect();
            assert_eq!(split.top_many(&xs, &[7]), one, "{t} tokens");
            for (many, x) in split.full_many(&xs).iter().zip(&xs) {
                let mut want = vec![0.0; rows];
                m.matvec(x, &mut want);
                assert_eq!(bits(many), bits(&want), "{t} tokens");
                assert_eq!(bits(&split.approximate(x, 100)).len(), 100);
            }
            assert!(one.iter().all(Option::is_some));
        }
    }

    #[test]
    fn the_coarse_pass_pauses_where_it_keeps_failing() {
        let run = |found: &dyn Fn(usize) -> bool| {
            let (mut b, mut tried) = (Backoff::default(), 0);
            for i in 0..3300 {
                let (tries, next) = b.next();
                b = next;
                if tries {
                    tried += 1;
                    b = b.after(found(i));
                }
            }
            tried
        };
        assert_eq!(run(&|_| true), 3300);
        // Three failures, then one probe in 33.
        assert_eq!(run(&|_| false), 3 + 99);
        // One success in ten does not keep it going.
        assert!(run(&|i| i % 10 == 0) < 3300 / 8);
        // Mostly successes do.
        assert_eq!(run(&|i| i % 4 != 0), 3300);
    }

    #[test]
    fn top_leaves_odd_cases_to_the_caller() {
        let data = q8(64, 64, |r, i| (r * i) as i8, |_, _| 0x3c00);
        let split = SplitHead::new(&QMatrix::new(GgmlType::Q8_0, 64, 64, &data)).unwrap();
        let mut x = vec![1.0; 64];
        x[5] = f32::NAN;
        assert_eq!(split.top(&x, &[]), None);
        x[5] = f32::INFINITY;
        assert_eq!(split.top(&x, &[]), None);
        let all: Vec<u32> = (0..64).collect();
        assert_eq!(split.top(&vec![1.0; 64], &all), None);
        // A scale that is not finite: no planes.
        let data = q8(4, 64, |_, _| 1, |r, _| if r == 2 { 0x7c00 } else { 0x3c00 });
        assert!(SplitHead::new(&QMatrix::new(GgmlType::Q8_0, 4, 64, &data)).is_none());
    }

    /// The 512-bit coarse pass against the AVX2 one, bit for bit.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx512_coarse_matches_avx2() {
        use std::arch::is_x86_feature_detected as has;
        if !(super::super::simd::has_vnni512() && has!("avx512bw") && has!("avx2")) {
            use std::io::Write;
            let _ = writeln!(
                std::io::stderr(),
                "SKIPPED avx512_coarse_matches_avx2: no AVX-512 VNNI on this CPU"
            );
            return;
        }
        let mut rng = Rng(5);
        for nb in [1, 2, 7, 16] {
            let data: [Vec<u8>; 4] = std::array::from_fn(|_| {
                let mut row: Vec<u8> = (0..nb * HI).map(|_| rng.next() as u8).collect();
                for blk in row.chunks_exact_mut(HI) {
                    blk[1] &= 0x3b;
                }
                row
            });
            let rows: [&[u8]; 4] = std::array::from_fn(|i| data[i].as_slice());
            let xs: Vec<Q8> = (0..TOKENS)
                .map(|_| Q8::new(&vector(&mut rng, 32 * nb, 3.0)))
                .collect();
            for t in 1..=TOKENS {
                // SAFETY: the features are detected above.
                let (a, b) = unsafe {
                    (
                        x86::coarse_wide(rows, &xs[..t]),
                        x86::coarse_avx2(rows, &xs[..t]),
                    )
                };
                let bits =
                    |v: &[[f32; 4]]| v.iter().flatten().map(|x| x.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&a), bits(&b), "nb={nb} tokens={t}");
            }
        }
    }
}
