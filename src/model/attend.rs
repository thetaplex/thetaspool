//! CPU attention over the cached keys and values, for both architectures.
//!
//! The query heads that share a KV head are taken eight at a time, one head
//! per lane, so a key is read once for all of them and every lane adds its
//! products in the order a single dot product would. Softmax and the value sum
//! keep each head's key order too. Every product is added with one rounding
//! (fused), and [`exp`] is this file's own, so the result is bit for bit that
//! of one dot product and one softmax per head, for any batch.

use crate::kv::{Half, KvRef};
use crate::quant::f16_to_f32;
#[cfg(target_arch = "x86_64")]
use crate::quant::width::{Kernel, Trial, wide};
use crate::team;
use rayon::prelude::*;

/// Lanes of a vector: the query heads taken together.
const L: usize = 8;
type Lanes = [f32; L];
/// Keys whose dot products run at once, to hide the latency of the adds.
const TILE: usize = 8;
/// Query heads whose value sums run at once, so that a value is read once for
/// all of them.
const QUAD: usize = 4;
/// Value floats that four heads sum at once, and that one or two do: as many
/// sums as hide the latency of the adds and still fit the registers.
const NARROW: usize = 16;
const SLICE: usize = 32;
/// Keys taken at a time: one unit of the score pass of a lone token, and the
/// block a run of tokens shares.
const KEYS: usize = 256;
/// The most neighbouring tokens that take the keys together, once a KV head's
/// keys and values pass `NEAR` floats: below it they stay in a core's cache
/// while one token at a time reads them.
const RUN: usize = 4;
const NEAR: usize = 1 << 19;
/// Below this many key and head pairs a fork costs more than it saves.
const INLINE: usize = 1 << 11;
/// [`exp`] is exactly zero below this: the results would be subnormal.
const ZERO: f32 = -87.0;
/// Jobs a thread gets in the value pass of a lone token, at least.
const JOBS: usize = 4;
/// How many keys ahead the loops ask for.
const AHEAD: usize = 16;

/// The keys one token attends to.
pub(crate) enum Keys<'a> {
    /// Positions `lo..hi`.
    Span(usize, usize),
    /// These positions, in this order.
    List(&'a [usize]),
}

impl Keys<'_> {
    fn len(&self) -> usize {
        match *self {
            Self::Span(lo, hi) => hi - lo,
            Self::List(l) => l.len(),
        }
    }

    fn at(&self, i: usize) -> usize {
        match *self {
            Self::Span(lo, _) => lo + i,
            Self::List(l) => l[i],
        }
    }
}

/// The heads of one layer: `group` query heads share each of the `nkv` heads
/// of the caches, all `hd` wide.
#[derive(Clone, Copy)]
pub(crate) struct Heads {
    pub nkv: usize,
    pub group: usize,
    pub hd: usize,
    pub scale: f32,
}

/// What the keys and values of a cache are made of.
trait Elem: Copy + Default + Send + Sync {
    /// What [`pack`] keeps a value as, for [`together`]. On x86-64 that is
    /// f32: a batch reads each key and value once for every query, and F16C
    /// each time cost more than the f16 rows saved.
    type Packed: Elem;
    /// Whether these are f16 values, converted as they are read.
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    const HALF: bool;

    /// `src` as [`Self::Packed`] into `dst`, as long.
    fn widen(src: &[Self], dst: &mut [Self::Packed]);

    /// The first `N` values of `s` as f32.
    fn load<const N: usize>(s: &[Self]) -> [f32; N];

    /// The 4 values at `p`.
    ///
    /// # Safety
    /// `p` points to 4 of them.
    #[cfg(target_arch = "aarch64")]
    unsafe fn quad(p: *const Self) -> std::arch::aarch64::float32x4_t;

    /// The 16 values at `p`.
    ///
    /// # Safety
    /// `p` points to 16 of them, and the CPU has AVX-512F.
    #[cfg(target_arch = "x86_64")]
    unsafe fn wide(p: *const Self) -> std::arch::x86_64::__m512;

    /// The 8 values at `a`, then the 8 at `b`.
    ///
    /// # Safety
    /// Each points to 8 of them, and the CPU has AVX-512F.
    #[cfg(target_arch = "x86_64")]
    unsafe fn wide2(a: *const Self, b: *const Self) -> std::arch::x86_64::__m512;
}

/// Bytes of a value in [`pack`]'s copy of f16 caches.
pub(crate) const PACKED_BYTES: usize = size_of::<<Half as Elem>::Packed>();

impl Elem for f32 {
    type Packed = f32;
    const HALF: bool = false;

    fn widen(src: &[Self], dst: &mut [Self]) {
        dst.copy_from_slice(src);
    }

    #[inline(always)]
    fn load<const N: usize>(s: &[Self]) -> [f32; N] {
        *s.first_chunk().expect("N values")
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn quad(p: *const Self) -> std::arch::aarch64::float32x4_t {
        // SAFETY: by this function's contract.
        unsafe { std::arch::aarch64::vld1q_f32(p) }
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn wide(p: *const Self) -> std::arch::x86_64::__m512 {
        // SAFETY: by the function's contract.
        unsafe { std::arch::x86_64::_mm512_loadu_ps(p) }
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn wide2(a: *const Self, b: *const Self) -> std::arch::x86_64::__m512 {
        use std::arch::x86_64::*;
        // SAFETY: by the function's contract.
        unsafe {
            let a = _mm512_castsi256_si512(_mm256_loadu_si256(a.cast()));
            _mm512_castsi512_ps(_mm512_inserti64x4(a, _mm256_loadu_si256(b.cast()), 1))
        }
    }
}

/// `fcvtl`, baseline on ARM64 (`vcvt_f32_f16` is unstable).
#[cfg(target_arch = "aarch64")]
impl Elem for Half {
    // f16 stays: converting once was slower here, in attention 1.93 against
    // 1.42 s on a 1,302-token gpt-oss prompt and 3.21 against 2.95 s on a
    // 1,390-token Gemma 4 one (M3 Pro, means of 3).
    type Packed = Half;
    const HALF: bool = true;

    fn widen(src: &[Self], dst: &mut [Self]) {
        dst.copy_from_slice(src);
    }

    #[inline(always)]
    fn load<const N: usize>(s: &[Self]) -> [f32; N] {
        let s = &s[..N];
        let mut out = [0.0f32; N];
        let whole = N / 4 * 4;
        for at in (0..whole).step_by(4) {
            // SAFETY: `at + 4 <= N`, the length of both.
            unsafe {
                let v = Self::quad(s.as_ptr().add(at));
                std::arch::aarch64::vst1q_f32(out.as_mut_ptr().add(at), v);
            }
        }
        for at in whole..N {
            out[at] = f16_to_f32(s[at].0);
        }
        out
    }

    #[inline(always)]
    unsafe fn quad(p: *const Self) -> std::arch::aarch64::float32x4_t {
        let out: std::arch::aarch64::float32x4_t;
        // SAFETY: by this function's contract; the conversion is baseline NEON.
        unsafe {
            let h = std::arch::aarch64::vld1_u16(p.cast());
            std::arch::asm!("fcvtl {0:v}.4s, {1:v}.4h", out(vreg) out, in(vreg) h,
                options(pure, nomem, nostack, preserves_flags));
        }
        out
    }
}

#[cfg(not(target_arch = "aarch64"))]
impl Elem for Half {
    type Packed = f32;
    const HALF: bool = true;

    fn widen(src: &[Self], dst: &mut [f32]) {
        for (d, s) in dst.iter_mut().zip(src) {
            *d = f16_to_f32(s.0);
        }
    }

    #[inline(always)]
    fn load<const N: usize>(s: &[Self]) -> [f32; N] {
        let s = &s[..N];
        std::array::from_fn(|i| f16_to_f32(s[i].0))
    }

    // AVX-512 CPUs have F16C, so theirs are [`F16c`]; these complete the
    // trait.
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn wide(p: *const Self) -> std::arch::x86_64::__m512 {
        // SAFETY: by the function's contract.
        unsafe {
            let v = Self::load::<16>(std::slice::from_raw_parts(p, 16));
            std::arch::x86_64::_mm512_loadu_ps(v.as_ptr())
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn wide2(a: *const Self, b: *const Self) -> std::arch::x86_64::__m512 {
        // SAFETY: by the function's contract.
        unsafe {
            let mut v = [0.0f32; 16];
            v[..8].copy_from_slice(&Self::load::<8>(std::slice::from_raw_parts(a, 8)));
            v[8..].copy_from_slice(&Self::load::<8>(std::slice::from_raw_parts(b, 8)));
            std::arch::x86_64::_mm512_loadu_ps(v.as_ptr())
        }
    }
}

/// [`Half`] on a CPU that has F16C.
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy, Default)]
#[repr(transparent)]
struct F16c(Half);

#[cfg(target_arch = "x86_64")]
impl Elem for F16c {
    type Packed = f32;
    const HALF: bool = true;

    fn widen(src: &[Self], dst: &mut [f32]) {
        // SAFETY: a `F16c` slice is made only after F16C was detected.
        unsafe { widen_f16c(src, dst) }
    }

    #[inline(always)]
    fn load<const N: usize>(s: &[Self]) -> [f32; N] {
        use std::arch::x86_64::*;
        let s = &s[..N];
        let mut out = [0.0f32; N];
        let whole = N / 8 * 8;
        for at in (0..whole).step_by(8) {
            // SAFETY: `at + 8 <= N`, the length of both; a `F16c` slice is
            // made only after F16C was detected (`attend`).
            unsafe {
                let v = _mm256_cvtph_ps(_mm_loadu_si128(s.as_ptr().add(at).cast()));
                _mm256_storeu_ps(out.as_mut_ptr().add(at), v);
            }
        }
        // Then four, which is what [`dots`] asks for.
        let fours = N / 4 * 4;
        if whole < fours {
            // SAFETY: `whole + 4 <= N`; F16C as above.
            unsafe {
                let h = _mm_loadl_epi64(s.as_ptr().add(whole).cast());
                _mm_storeu_ps(out.as_mut_ptr().add(whole), _mm_cvtph_ps(h));
            }
        }
        for at in fours..N {
            out[at] = f16_to_f32(s[at].0.0);
        }
        out
    }

    #[inline(always)]
    unsafe fn wide(p: *const Self) -> std::arch::x86_64::__m512 {
        use std::arch::x86_64::*;
        // SAFETY: by the function's contract.
        unsafe { _mm512_cvtph_ps(_mm256_loadu_si256(p.cast())) }
    }

    #[inline(always)]
    unsafe fn wide2(a: *const Self, b: *const Self) -> std::arch::x86_64::__m512 {
        use std::arch::x86_64::*;
        // SAFETY: by the function's contract.
        unsafe {
            let v = _mm256_castsi128_si256(_mm_loadu_si128(a.cast()));
            _mm512_cvtph_ps(_mm256_inserti128_si256::<1>(v, _mm_loadu_si128(b.cast())))
        }
    }
}

/// [`Elem::widen`] of [`F16c`]: a function of its own, so that the conversion
/// is inlined.
///
/// # Safety
/// The CPU has F16C.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,f16c")]
unsafe fn widen_f16c(src: &[F16c], dst: &mut [f32]) {
    use std::arch::x86_64::*;
    let whole = src.len().min(dst.len()) / 8 * 8;
    for at in (0..whole).step_by(8) {
        // SAFETY: `at + 8` values are inside both slices.
        unsafe {
            let v = _mm256_cvtph_ps(_mm_loadu_si128(src.as_ptr().add(at).cast()));
            _mm256_storeu_ps(dst.as_mut_ptr().add(at), v);
        }
    }
    for (d, s) in dst[whole..].iter_mut().zip(&src[whole..]) {
        *d = f16_to_f32(s.0.0);
    }
}

/// One KV head's rows of a cache: position `p` starts at `p * step + offset`.
#[derive(Clone, Copy)]
struct Rows<'a, E> {
    data: &'a [E],
    step: usize,
    offset: usize,
    /// The position of the first row in `data`.
    base: usize,
}

impl<'a, E: Elem> Rows<'a, E> {
    /// The rows of KV head `g` where they lie in a cache.
    fn cached(h: Heads, cache: &'a [E], g: usize) -> Self {
        Self {
            data: cache,
            step: h.nkv * h.hd,
            offset: g * h.hd,
            base: 0,
        }
    }

    fn at(&self, p: usize, hd: usize) -> &'a [E] {
        &self.data[(p - self.base) * self.step + self.offset..][..hd]
    }
}

/// Positions `base..base + len` of each KV head of a cache, side by side: a
/// head read in its own stride crowds into a few sets of the CPU's caches.
/// The values are [`Elem::Packed`], for this call only.
fn pack<E: Elem>(h: Heads, cache: &[E], base: usize, len: usize, small: bool) -> Vec<E::Packed> {
    let mut packed = vec![E::Packed::default(); h.nkv * len * h.hd];
    let mut heads: Vec<(usize, &mut [E::Packed])> =
        packed.chunks_mut(len * h.hd).enumerate().collect();
    each(&mut heads, small, |(g, out)| {
        for (p, out) in out.chunks_mut(h.hd).enumerate() {
            E::widen(Rows::cached(h, cache, *g).at(base + p, h.hd), out);
        }
    });
    packed
}

/// Up to `L` query heads of one token that share KV head `g`.
struct Set {
    token: usize,
    g: usize,
    /// The first of them among the group's heads, and how many.
    first: usize,
    n: usize,
    /// Their queries, transposed: `q[d][lane]`.
    q: Vec<Lanes>,
}

/// Run `f` on every part, on the team or rayon.
fn each<T: Send>(parts: &mut [T], small: bool, f: impl Fn(&mut T) + Send + Sync) {
    if small || parts.len() < 2 {
        parts.iter_mut().for_each(f);
    } else if team::engaged() {
        team::for_each_chunk_mut(parts, 1, |_, p| f(&mut p[0]));
    } else {
        parts.par_iter_mut().for_each(f);
    }
}

/// What an architecture adds to a score: `bias(token, head, key position)`,
/// added after `scale`, such as a relative-position term.
pub(crate) type Bias<'a> = &'a (dyn Fn(usize, usize, usize) -> f32 + Sync);

/// For each token `t`, the output of each query head of `q[t]` over the keys
/// `keys[t]` of the caches. A head's sink, when `sinks` is given, is one more
/// logit with no value behind it.
pub(crate) fn attend(
    h: Heads,
    q: &[&[f32]],
    kc: KvRef,
    vc: KvRef,
    keys: &[Keys],
    sinks: Option<&[f32]>,
    bias: Option<Bias>,
) -> Vec<Vec<f32>> {
    match (kc, vc) {
        (KvRef::Full(k), KvRef::Full(v)) => attend_on(h, q, k, v, keys, sinks, bias),
        (KvRef::Half(k), KvRef::Half(v)) => {
            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("f16c")
                && std::arch::is_x86_feature_detected!("fma")
            {
                let wide = |x: &[Half]| {
                    // SAFETY: `F16c` is a `Half` by another name.
                    unsafe { std::slice::from_raw_parts(x.as_ptr().cast::<F16c>(), x.len()) }
                };
                return attend_on(h, q, wide(k), wide(v), keys, sinks, bias);
            }
            attend_on(h, q, k, v, keys, sinks, bias)
        }
        _ => unreachable!("a layer's keys and values are of one kind"),
    }
}

fn attend_on<E: Elem>(
    h: Heads,
    q: &[&[f32]],
    kc: &[E],
    vc: &[E],
    keys: &[Keys],
    sinks: Option<&[f32]>,
    bias: Option<Bias>,
) -> Vec<Vec<f32>> {
    let Heads { nkv, group, hd, .. } = h;
    let nh = nkv * group;
    let mut out: Vec<Vec<f32>> = q.iter().map(|_| vec![0.0f32; nh * hd]).collect();
    let per_group = group.div_ceil(L);
    let set = |i: usize| {
        let (token, rest) = (i / (nkv * per_group), i % (nkv * per_group));
        let (g, first) = (rest / per_group, rest % per_group * L);
        let n = L.min(group - first);
        let mut t = vec![[0.0; L]; hd];
        for (d, t) in t.iter_mut().enumerate() {
            for (lane, t) in t[..n].iter_mut().enumerate() {
                *t = q[token][(g * group + first + lane) * hd + d];
            }
        }
        Set {
            token,
            g,
            first,
            n,
            q: t,
        }
    };
    let total: usize = keys.iter().map(Keys::len).sum();
    let small = total * nh < INLINE;
    let sets = q.len() * nkv * per_group;
    // Enough tokens to keep every thread busy: each unit is some neighbouring
    // tokens and one KV head, and does all of its work. Otherwise the keys of
    // a set, and then its heads in pairs, are shared out.
    let threads = team::threads();
    if q.len() > 1 && q.len() * nkv >= 4 * threads {
        // The positions any token reads: `base..end`.
        let span = |k: &Keys| match *k {
            Keys::Span(lo, hi) => (lo, hi),
            Keys::List(l) => (
                l.iter().copied().min().unwrap_or(0),
                l.iter().max().map_or(0, |p| p + 1),
            ),
        };
        let base = keys.iter().map(|k| span(k).0).min().unwrap_or(0);
        let end = keys.iter().map(|k| span(k).1).max().unwrap_or(0);
        let len = (end - base).max(1);
        let run = if len * hd * 2 > NEAR {
            (q.len() * nkv / (4 * threads)).clamp(1, RUN)
        } else {
            1
        };
        let mut units: Vec<(usize, usize, Vec<&mut [f32]>)> = vec![];
        let mut rows: Vec<_> = out.iter_mut().map(|o| o.chunks_mut(group * hd)).collect();
        for (r, rows) in rows.chunks_mut(run).enumerate() {
            for g in 0..nkv {
                let os = rows.iter_mut().map(|o| o.next().expect("one per KV head"));
                units.push((r * run, g, os.collect()));
            }
        }
        let ks = pack(h, kc, base, len, small);
        let vs = pack(h, vc, base, len, small);
        let packed = |data, g| Rows {
            data,
            step: hd,
            offset: g * len * hd,
            base,
        };
        each(&mut units, small, |(first, g, os)| {
            let sets: Vec<Set> = (0..os.len())
                .flat_map(|t| (0..per_group).map(move |p| (t, p)))
                .map(|(t, p)| set(((*first + t) * nkv + *g) * per_group + p))
                .collect();
            let (k, v) = (packed(&ks, *g), packed(&vs, *g));
            together(h, &sets, k, v, keys, (sinks, bias), os);
        });
        return out;
    }
    let sets: Vec<Set> = (0..sets).map(set).collect();
    let mut sc: Vec<Vec<Lanes>> = sets
        .iter()
        .map(|s| vec![[0.0; L]; keys[s.token].len()])
        .collect();
    let mut chunks: Vec<(usize, usize, &mut [Lanes])> = sc
        .iter_mut()
        .enumerate()
        .flat_map(|(i, sc)| {
            sc.chunks_mut(KEYS)
                .enumerate()
                .map(move |(c, sc)| (i, c * KEYS, sc))
        })
        .collect();
    each(&mut chunks, small, |(i, from, sc)| {
        let s = &sets[*i];
        let k = Rows::cached(h, kc, s.g);
        scores(h, s, k, &keys[s.token], bias, *from, sc);
    });
    let mut all: Vec<(&Set, &mut Vec<Lanes>)> = sets.iter().zip(&mut sc).collect();
    each(&mut all, small, |(s, sc)| softmax(h, s, sc, sinks));
    // The value sums of a few heads at a time. Their dimensions are cut into
    // ranges, so that every thread gets several jobs; a range adds in the same
    // order as a whole head.
    let mut quads: Vec<(usize, usize, &mut [f32])> = out
        .iter_mut()
        .flat_map(|o| o.chunks_mut(group * hd))
        .flat_map(|o| o.chunks_mut(L * hd))
        .enumerate()
        .flat_map(|(i, o)| {
            o.chunks_mut(QUAD * hd)
                .enumerate()
                .map(move |(p, o)| (i, QUAD * p, o))
        })
        .collect();
    let parts = (JOBS * threads).div_ceil(quads.len().max(1));
    let len = hd.div_ceil(parts).next_multiple_of(NARROW);
    let mut jobs = vec![];
    for (i, lane, o) in &mut quads {
        let mut heads: Vec<_> = o.chunks_mut(hd).map(|o| o.chunks_mut(len)).collect();
        for d in (0..hd).step_by(len) {
            let o: Vec<&mut [f32]> = heads.iter_mut().filter_map(Iterator::next).collect();
            jobs.push((*i, *lane, d, o));
        }
    }
    each(&mut jobs, small, |(i, lane, d, o)| {
        let s = &sets[*i];
        let mut v = Rows::cached(h, vc, s.g);
        v.offset += *d;
        let h = Heads {
            hd: o[0].len(),
            ..h
        };
        let mut sum = vec![0.0; o.len() * h.hd];
        values(h, &sc[*i], *lane, 0, v, &keys[s.token], &mut sum);
        for (o, sum) in o.iter_mut().zip(sum.chunks(h.hd)) {
            o.copy_from_slice(sum);
        }
    });
    out
}

/// `sets` of neighbouring tokens that share a KV head, `KEYS` keys at a time,
/// so that a key or value in cache serves all of them. `os[t]` is the output
/// of the KV head's query heads for the `t`th token.
fn together<E: Elem>(
    h: Heads,
    sets: &[Set],
    kc: Rows<E>,
    vc: Rows<E>,
    keys: &[Keys],
    (sinks, bias): (Option<&[f32]>, Option<Bias>),
    os: &mut [&mut [f32]],
) {
    let mut sc: Vec<Vec<Lanes>> = sets
        .iter()
        .map(|s| vec![[0.0; L]; keys[s.token].len()])
        .collect();
    let most = sc.iter().map(Vec::len).max().unwrap_or(0);
    for from in (0..most).step_by(KEYS) {
        for (s, sc) in sets.iter().zip(&mut sc) {
            if from < sc.len() {
                let to = sc.len().min(from + KEYS);
                scores(h, s, kc, &keys[s.token], bias, from, &mut sc[from..to]);
            }
        }
    }
    for (s, sc) in sets.iter().zip(&mut sc) {
        softmax(h, s, sc, sinks);
    }
    // A token's outputs, a few heads at a time.
    let mut quads = vec![];
    let first = sets[0].token;
    for (t, o) in os.iter_mut().enumerate() {
        let of_token = sets.iter().zip(&sc).filter(|(s, _)| s.token == first + t);
        for ((s, sc), o) in of_token.zip(o.chunks_mut(L * h.hd)) {
            for (p, o) in o.chunks_mut(QUAD * h.hd).enumerate() {
                quads.push((&keys[s.token], QUAD * p, sc, o));
            }
        }
    }
    for from in (0..most).step_by(KEYS) {
        for (k, lane, w, o) in &mut quads {
            if from < w.len() {
                let to = w.len().min(from + KEYS);
                values(h, &w[from..to], *lane, from, vc, k, o);
            }
        }
    }
}

/// The scaled dot products of `set`'s heads with the keys from `from` on,
/// each plus its bias, if any.
fn scores<E: Elem>(
    h: Heads,
    set: &Set,
    kc: Rows<E>,
    keys: &Keys,
    bias: Option<Bias>,
    from: usize,
    sc: &mut [Lanes],
) {
    dots_scaled(h, set, kc, keys, from, sc);
    let Some(bias) = bias else { return };
    let first = set.g * h.group + set.first;
    for (i, sc) in sc.iter_mut().enumerate() {
        let p = keys.at(from + i);
        for (lane, s) in sc[..set.n].iter_mut().enumerate() {
            *s += bias(set.token, first + lane, p);
        }
    }
}

/// [`scores`] without the bias, on the widest vectors there are.
fn dots_scaled<E: Elem>(
    h: Heads,
    set: &Set,
    kc: Rows<E>,
    keys: &Keys,
    from: usize,
    sc: &mut [Lanes],
) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("f16c")
        && std::arch::is_x86_feature_detected!("fma")
    {
        let kernel = if set.n <= 2 {
            Kernel::Transposed(E::HALF)
        } else {
            Kernel::Dots(E::HALF)
        };
        if wide(kernel) {
            // SAFETY: the CPU has AVX-512F too.
            return unsafe { scores_avx512(h, set, kc, keys, from, sc) };
        }
        // SAFETY: the CPU has AVX2, F16C and FMA.
        return unsafe { scores_avx2(h, set, kc, keys, from, sc) };
    }
    // How many keys, from the first, are scored transposed.
    #[cfg(target_arch = "aarch64")]
    let done = {
        let key = |i: usize| kc.at(keys.at(from + i), h.hd);
        match set.n {
            1 if h.hd.is_multiple_of(4) => neon::scores::<E, 1>(&set.q, key, sc),
            2 if h.hd.is_multiple_of(4) => neon::scores::<E, 2>(&set.q, key, sc),
            _ if h.hd.is_multiple_of(4) => neon::dots(&set.q, key, sc),
            _ => 0,
        }
    };
    #[cfg(not(target_arch = "aarch64"))]
    let done = 0;
    scores_body(h, set, kc, keys, from, sc, done)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c,fma")]
fn scores_avx2<E: Elem>(
    h: Heads,
    set: &Set,
    kc: Rows<E>,
    keys: &Keys,
    from: usize,
    sc: &mut [Lanes],
) {
    let key = |i: usize| kc.at(keys.at(from + i), h.hd);
    // Groups of eight keys in flight: with two heads, three groups' sums and
    // one group's transpose fill the 16 vector registers.
    let done = match set.n {
        1 if h.hd.is_multiple_of(8) => avx2::scores::<E, 1, 4>(&set.q, key, sc),
        2 if h.hd.is_multiple_of(8) => avx2::scores::<E, 2, 3>(&set.q, key, sc),
        _ if h.hd.is_multiple_of(8) => avx2::dots(&set.q, key, sc),
        _ => 0,
    };
    scores_body(h, set, kc, keys, from, sc, done)
}

/// [`scores_avx2`] with 512-bit registers: two heads' tiles of eight keys side
/// by side, then what is left at 256 bits.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx2,f16c,fma")]
fn scores_avx512<E: Elem>(
    h: Heads,
    set: &Set,
    kc: Rows<E>,
    keys: &Keys,
    from: usize,
    sc: &mut [Lanes],
) {
    let key = |i: usize| kc.at(keys.at(from + i), h.hd);
    let done = match set.n {
        _ if !h.hd.is_multiple_of(8) => 0,
        // As many groups as at 256 bits, each of sixteen keys.
        1 => {
            let done = avx512::scores::<E, 1, 4>(&set.q, key, sc);
            done + avx2::scores::<E, 1, 4>(&set.q, |i| key(done + i), &mut sc[done..])
        }
        2 => {
            let done = avx512::scores::<E, 2, 3>(&set.q, key, sc);
            done + avx2::scores::<E, 2, 3>(&set.q, |i| key(done + i), &mut sc[done..])
        }
        _ => avx512::dots(&set.q, key, sc),
    };
    scores_body(h, set, kc, keys, from, sc, done)
}

#[inline(always)]
fn scores_body<E: Elem>(
    h: Heads,
    set: &Set,
    kc: Rows<E>,
    keys: &Keys,
    from: usize,
    sc: &mut [Lanes],
    done: usize,
) {
    let Heads { hd, scale, .. } = h;
    let key = |i: usize| kc.at(keys.at(from + i), hd);
    let tiles = done + (sc.len() - done) / TILE * TILE;
    for (t, sc) in sc[done..tiles].chunks_exact_mut(TILE).enumerate() {
        let at = done + t * TILE;
        let k: [&[E]; TILE] = std::array::from_fn(|i| key(at + i));
        for i in 0..TILE {
            let ahead = at + i + AHEAD;
            if from + ahead < keys.len() {
                prefetch(key(ahead));
            }
        }
        sc.copy_from_slice(&dots(&set.q, k));
    }
    for (i, sc) in sc.iter_mut().enumerate().skip(tiles) {
        *sc = dots(&set.q, [key(i)])[0];
    }
    for s in sc.iter_mut().flatten() {
        *s *= scale;
    }
}

/// A KV head with one or two query heads leaves most lanes of [`dots`] empty. Here
/// the lanes are four keys instead, transposed as they are read, so every
/// lane does work. Each score still adds its products in key order.
#[cfg(target_arch = "aarch64")]
mod neon {
    use super::Lanes;
    use std::arch::aarch64::*;

    /// Groups of four keys in flight, to hide the latency of the adds.
    const GROUPS: usize = 4;

    /// The first `N` lanes of `sc` for the keys that fill whole tiles of
    /// `4 * GROUPS`; returns how many keys that was. `q[d][lane]` is a
    /// multiple of 4 long.
    #[inline(always)]
    pub(super) fn scores<'a, E: super::Elem + 'a, const N: usize>(
        q: &[Lanes],
        key: impl Fn(usize) -> &'a [E],
        sc: &mut [Lanes],
    ) -> usize {
        const TILE: usize = 4 * GROUPS;
        let hd = q.len();
        for (t, sc) in sc.chunks_exact_mut(TILE).enumerate() {
            let k: [&[E]; TILE] = std::array::from_fn(|i| &key(t * TILE + i)[..hd]);
            // SAFETY: NEON is baseline; every key holds `hd` floats, read
            // four at a time below `hd`, a multiple of 4.
            unsafe {
                // -0.0: what `Iterator::sum` starts from.
                let mut a = [[vdupq_n_f32(-0.0); N]; GROUPS];
                for d in (0..hd).step_by(4) {
                    for (g, a) in a.iter_mut().enumerate() {
                        let r: [float32x4_t; 4] =
                            std::array::from_fn(|i| E::quad(k[4 * g + i].as_ptr().add(d)));
                        let lo = (vtrn1q_f32(r[0], r[1]), vtrn1q_f32(r[2], r[3]));
                        let hi = (vtrn2q_f32(r[0], r[1]), vtrn2q_f32(r[2], r[3]));
                        let pair = |a, b, second: bool| {
                            let (a, b) = (vreinterpretq_f64_f32(a), vreinterpretq_f64_f32(b));
                            vreinterpretq_f32_f64(if second {
                                vtrn2q_f64(a, b)
                            } else {
                                vtrn1q_f64(a, b)
                            })
                        };
                        // `c[j][key]` is `key[d + j]`.
                        let c = [
                            pair(lo.0, lo.1, false),
                            pair(hi.0, hi.1, false),
                            pair(lo.0, lo.1, true),
                            pair(hi.0, hi.1, true),
                        ];
                        for (j, c) in c.into_iter().enumerate() {
                            for (lane, a) in a.iter_mut().enumerate() {
                                *a = vfmaq_n_f32(*a, c, q[d + j][lane]);
                            }
                        }
                    }
                }
                for (a, sc) in a.iter().zip(sc.chunks_exact_mut(4)) {
                    for (lane, a) in a.iter().enumerate() {
                        let mut v = [0.0f32; 4];
                        vst1q_f32(v.as_mut_ptr(), *a);
                        sc.iter_mut().zip(v).for_each(|(s, v)| s[lane] = v);
                    }
                }
            }
        }
        sc.len() / TILE * TILE
    }

    /// [`super::dots`] of eight keys for the keys that fill whole tiles;
    /// returns how many that was. `q.len()` is a multiple of 4.
    #[inline(always)]
    pub(super) fn dots<'a, E: super::Elem + 'a>(
        q: &[Lanes],
        key: impl Fn(usize) -> &'a [E],
        sc: &mut [Lanes],
    ) -> usize {
        const TILE: usize = super::TILE;
        let hd = q.len();
        for (t, sc) in sc.chunks_exact_mut(TILE).enumerate() {
            let k: [&[E]; TILE] = std::array::from_fn(|i| &key(t * TILE + i)[..hd]);
            // SAFETY: NEON is baseline; every key holds `hd` values, read four
            // at a time below `hd`, a multiple of 4, and a lane set holds 8.
            unsafe {
                let mut a = [[vdupq_n_f32(-0.0); 2]; TILE];
                for d in (0..hd).step_by(4) {
                    let x: [float32x4_t; TILE] =
                        std::array::from_fn(|i| E::quad(k[i].as_ptr().add(d)));
                    macro_rules! add {
                        ($($j:literal)*) => {$(
                            let y = q[d + $j].as_ptr();
                            let y = [vld1q_f32(y), vld1q_f32(y.add(4))];
                            for (a, x) in a.iter_mut().zip(x) {
                                a[0] = vfmaq_laneq_f32::<$j>(a[0], y[0], x);
                                a[1] = vfmaq_laneq_f32::<$j>(a[1], y[1], x);
                            }
                        )*};
                    }
                    add!(0 1 2 3);
                }
                for (a, sc) in a.iter().zip(sc) {
                    vst1q_f32(sc.as_mut_ptr(), a[0]);
                    vst1q_f32(sc.as_mut_ptr().add(4), a[1]);
                }
            }
        }
        sc.len() / TILE * TILE
    }
}

/// [`neon`] with eight lanes: eight keys, transposed as they are read.
#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::{AHEAD, Lanes};
    use std::arch::x86_64::*;

    /// The first `N` lanes of `sc` for the keys that fill whole tiles of
    /// `8 * G`; returns how many keys that was. `q[d][lane]` is a multiple of
    /// 8 long.
    #[target_feature(enable = "avx2,f16c,fma")]
    pub(super) fn scores<'a, E: super::Elem + 'a, const N: usize, const G: usize>(
        q: &[Lanes],
        key: impl Fn(usize) -> &'a [E],
        sc: &mut [Lanes],
    ) -> usize {
        let (hd, tile, len) = (q.len(), 8 * G, sc.len());
        for (t, sc) in sc.chunks_exact_mut(tile).enumerate() {
            let k: [[&[E]; 8]; G] =
                std::array::from_fn(|g| std::array::from_fn(|i| &key((t * G + g) * 8 + i)[..hd]));
            for i in t * tile + AHEAD..len.min((t + 1) * tile + AHEAD) {
                super::prefetch(key(i));
            }
            // -0.0: what `Iterator::sum` starts from.
            let mut a = [[_mm256_set1_ps(-0.0); N]; G];
            for d in (0..hd).step_by(8) {
                for (a, k) in a.iter_mut().zip(&k) {
                    let r: [__m256; 8] = std::array::from_fn(|i| {
                        let v = E::load::<8>(&k[i][d..]);
                        // SAFETY: `v` holds eight floats.
                        unsafe { _mm256_loadu_ps(v.as_ptr()) }
                    });
                    // `c[j][key]` is `key[d + j]`.
                    for (j, c) in transpose(r).into_iter().enumerate() {
                        for (lane, a) in a.iter_mut().enumerate() {
                            *a = _mm256_fmadd_ps(c, _mm256_set1_ps(q[d + j][lane]), *a);
                        }
                    }
                }
            }
            for (a, sc) in a.iter().zip(sc.chunks_exact_mut(8)) {
                for (lane, a) in a.iter().enumerate() {
                    let mut v = [0.0f32; 8];
                    // SAFETY: `v` holds eight floats.
                    unsafe { _mm256_storeu_ps(v.as_mut_ptr(), *a) };
                    sc.iter_mut().zip(v).for_each(|(s, v)| s[lane] = v);
                }
            }
        }
        len / tile * tile
    }

    /// [`super::dots`] of eight keys for the keys that fill whole tiles;
    /// returns how many that was. `q.len()` is a multiple of 8.
    #[target_feature(enable = "avx2,f16c,fma")]
    pub(super) fn dots<'a, E: super::Elem + 'a>(
        q: &[Lanes],
        key: impl Fn(usize) -> &'a [E],
        sc: &mut [Lanes],
    ) -> usize {
        const TILE: usize = super::TILE;
        let (hd, len) = (q.len(), sc.len());
        for (t, sc) in sc.chunks_exact_mut(TILE).enumerate() {
            let k: [&[E]; TILE] = std::array::from_fn(|i| &key(t * TILE + i)[..hd]);
            for i in t * TILE + AHEAD..len.min((t + 1) * TILE + AHEAD) {
                super::prefetch(key(i));
            }
            let mut a = [_mm256_set1_ps(-0.0); TILE];
            for d in (0..hd).step_by(8) {
                let x: [[f32; 8]; TILE] = std::array::from_fn(|i| E::load::<8>(&k[i][d..]));
                for (j, q) in q[d..d + 8].iter().enumerate() {
                    // SAFETY: a lane set holds eight floats.
                    let q = unsafe { _mm256_loadu_ps(q.as_ptr()) };
                    for (a, x) in a.iter_mut().zip(&x) {
                        *a = _mm256_fmadd_ps(q, _mm256_set1_ps(x[j]), *a);
                    }
                }
            }
            for (a, sc) in a.iter().zip(sc) {
                // SAFETY: as above.
                unsafe { _mm256_storeu_ps(sc.as_mut_ptr(), *a) };
            }
        }
        len / TILE * TILE
    }

    #[target_feature(enable = "avx2")]
    fn transpose(r: [__m256; 8]) -> [__m256; 8] {
        let t: [__m256; 8] = std::array::from_fn(|i| {
            let (a, b) = (r[i / 2 * 2], r[i / 2 * 2 + 1]);
            if i % 2 == 0 {
                _mm256_unpacklo_ps(a, b)
            } else {
                _mm256_unpackhi_ps(a, b)
            }
        });
        // `s[i]` holds values `i % 4` of the first or second four rows, and
        // those four further on.
        let s: [__m256; 8] = std::array::from_fn(|i| {
            let (a, b) = (t[i / 4 * 4 + i % 4 / 2], t[i / 4 * 4 + i % 4 / 2 + 2]);
            if i % 2 == 0 {
                _mm256_shuffle_ps::<0x44>(a, b)
            } else {
                _mm256_shuffle_ps::<0xEE>(a, b)
            }
        });
        std::array::from_fn(|j| {
            if j < 4 {
                _mm256_permute2f128_ps::<0x20>(s[j], s[j + 4])
            } else {
                _mm256_permute2f128_ps::<0x31>(s[j - 4], s[j])
            }
        })
    }
}

/// The 512-bit kernels. Every float sum is that of the 256-bit code, lane for
/// lane: a wider register holds more keys or floats side by side.
#[cfg(target_arch = "x86_64")]
mod avx512 {
    use super::{AHEAD, Elem, L, Lanes, SLICE, prefetch};
    use std::arch::x86_64::*;

    /// [`super::avx2::scores`] with sixteen keys a register.
    #[target_feature(enable = "avx512f,avx2,f16c,fma")]
    pub(super) fn scores<'a, E: Elem + 'a, const N: usize, const G: usize>(
        q: &[Lanes],
        key: impl Fn(usize) -> &'a [E],
        sc: &mut [Lanes],
    ) -> usize {
        let (hd, tile, len) = (q.len(), 16 * G, sc.len());
        for (t, sc) in sc.chunks_exact_mut(tile).enumerate() {
            let k: [[&[E]; 16]; G] =
                std::array::from_fn(|g| std::array::from_fn(|i| &key((t * G + g) * 16 + i)[..hd]));
            for i in t * tile + AHEAD..len.min((t + 1) * tile + AHEAD) {
                prefetch(key(i));
            }
            // -0.0: what `Iterator::sum` starts from.
            let mut a = [[_mm512_set1_ps(-0.0); N]; G];
            for d in (0..hd).step_by(8) {
                for (a, k) in a.iter_mut().zip(&k) {
                    // `r[i]` is eight floats of keys `i` and `8 + i`.
                    let mut r = [_mm512_setzero_ps(); 8];
                    for (i, r) in r.iter_mut().enumerate() {
                        let (x, y) = (&k[i][d..d + 8], &k[8 + i][d..d + 8]);
                        // SAFETY: eight values each.
                        *r = unsafe { E::wide2(x.as_ptr(), y.as_ptr()) };
                    }
                    // `c[j][key]` is `key[d + j]`.
                    for (j, c) in transpose(r).into_iter().enumerate() {
                        for (lane, a) in a.iter_mut().enumerate() {
                            *a = _mm512_fmadd_ps(c, _mm512_set1_ps(q[d + j][lane]), *a);
                        }
                    }
                }
            }
            for (a, sc) in a.iter().zip(sc.chunks_exact_mut(16)) {
                for (lane, a) in a.iter().enumerate() {
                    let mut v = [0.0f32; 16];
                    // SAFETY: `v` holds sixteen floats.
                    unsafe { _mm512_storeu_ps(v.as_mut_ptr(), *a) };
                    sc.iter_mut().zip(v).for_each(|(s, v)| s[lane] = v);
                }
            }
        }
        len / tile * tile
    }

    /// The 256-bit transpose in both halves: from rows of keys `i` and `8 + i`
    /// to values `j` of the sixteen keys in order.
    #[target_feature(enable = "avx512f")]
    fn transpose(r: [__m512; 8]) -> [__m512; 8] {
        let t: [__m512; 8] = std::array::from_fn(|i| {
            let (a, b) = (r[i / 2 * 2], r[i / 2 * 2 + 1]);
            if i % 2 == 0 {
                _mm512_unpacklo_ps(a, b)
            } else {
                _mm512_unpackhi_ps(a, b)
            }
        });
        let s: [__m512; 8] = std::array::from_fn(|i| {
            let (a, b) = (t[i / 4 * 4 + i % 4 / 2], t[i / 4 * 4 + i % 4 / 2 + 2]);
            if i % 2 == 0 {
                _mm512_shuffle_ps::<0x44>(a, b)
            } else {
                _mm512_shuffle_ps::<0xEE>(a, b)
            }
        });
        // The first 128 bits of each half of the two, or the second.
        let low = _mm512_setr_epi32(0, 1, 2, 3, 16, 17, 18, 19, 8, 9, 10, 11, 24, 25, 26, 27);
        let high = _mm512_add_epi32(low, _mm512_set1_epi32(4));
        std::array::from_fn(|j| {
            if j < 4 {
                _mm512_permutex2var_ps(s[j], low, s[j + 4])
            } else {
                _mm512_permutex2var_ps(s[j - 4], high, s[j])
            }
        })
    }

    /// [`super::dots`] of eight keys, two a register, for the keys that fill
    /// whole tiles; returns how many that was. `q.len()` is a multiple of 8.
    #[target_feature(enable = "avx512f,avx2,f16c,fma")]
    pub(super) fn dots<'a, E: Elem + 'a>(
        q: &[Lanes],
        key: impl Fn(usize) -> &'a [E],
        sc: &mut [Lanes],
    ) -> usize {
        const TILE: usize = 8;
        let (hd, len) = (q.len(), sc.len());
        // Lanes of the low half take value `i` of its key, of the high half
        // value `i` of the other.
        let first = _mm512_inserti64x4(_mm512_setzero_si512(), _mm256_set1_epi32(8), 1);
        for (t, sc) in sc.chunks_exact_mut(TILE).enumerate() {
            let k: [&[E]; TILE] = std::array::from_fn(|i| &key(t * TILE + i)[..hd]);
            for i in t * TILE + AHEAD..len.min((t + 1) * TILE + AHEAD) {
                prefetch(key(i));
            }
            let mut a = [_mm512_set1_ps(-0.0); TILE / 2];
            for d in (0..hd).step_by(8) {
                let mut v = [_mm512_setzero_ps(); TILE / 2];
                for (p, v) in v.iter_mut().enumerate() {
                    let (x, y) = (&k[2 * p][d..d + 8], &k[2 * p + 1][d..d + 8]);
                    // SAFETY: eight values each.
                    *v = unsafe { E::wide2(x.as_ptr(), y.as_ptr()) };
                }
                for (i, q) in q[d..d + 8].iter().enumerate() {
                    // SAFETY: a lane set holds eight floats.
                    let q = unsafe { _mm256_loadu_si256(q.as_ptr().cast()) };
                    let q = _mm512_castsi512_ps(_mm512_broadcast_i64x4(q));
                    let at = _mm512_add_epi32(first, _mm512_set1_epi32(i as i32));
                    for (a, v) in a.iter_mut().zip(v) {
                        *a = _mm512_fmadd_ps(q, _mm512_permutexvar_ps(at, v), *a);
                    }
                }
            }
            for (a, sc) in a.iter().zip(sc.chunks_exact_mut(2)) {
                // SAFETY: two lane sets hold sixteen floats.
                unsafe { _mm512_storeu_ps(sc.as_mut_ptr().cast(), *a) };
            }
        }
        const { assert!(L == 8) };
        len / TILE * TILE
    }

    /// [`super::sum`] of `SLICE` floats, sixteen a register.
    #[target_feature(enable = "avx512f,avx2,f16c,fma")]
    pub(super) fn sum<'a, E: Elem + 'a, const N: usize>(
        w: &[Lanes],
        lane: usize,
        value: impl Fn(usize) -> &'a [E],
        o: [&mut [f32]; N],
    ) {
        const HALVES: usize = SLICE / 16;
        let o = o.map(|o| &mut o[..SLICE]);
        let mut x = [[_mm512_setzero_ps(); HALVES]; N];
        for (x, o) in x.iter_mut().zip(&o) {
            for (i, x) in x.iter_mut().enumerate() {
                // SAFETY: `16 * i + 16 <= SLICE`.
                *x = unsafe { _mm512_loadu_ps(o.as_ptr().add(16 * i)) };
            }
        }
        for (i, w) in w.iter().enumerate() {
            let v = &value(i)[..SLICE];
            // SAFETY: as above.
            let v: [__m512; HALVES] =
                std::array::from_fn(|i| unsafe { E::wide(v.as_ptr().add(16 * i)) });
            for (x, &w) in x.iter_mut().zip(&w[lane..lane + N]) {
                let w = _mm512_set1_ps(w);
                for (x, v) in x.iter_mut().zip(v) {
                    *x = _mm512_fmadd_ps(w, v, *x);
                }
            }
        }
        for (x, o) in x.iter().zip(o) {
            for (i, x) in x.iter().enumerate() {
                // SAFETY: as above.
                unsafe { _mm512_storeu_ps(o.as_mut_ptr().add(16 * i), *x) };
            }
        }
    }
}

/// A few µs of each attention kernel at both widths, for
/// [`crate::quant::width::choose`]: on f16 rows, as replies read them, and on
/// the f32 rows of a prompt ([`Elem::Packed`]).
#[cfg(target_arch = "x86_64")]
pub(crate) fn trials() -> Vec<Trial> {
    // 1.0 in each.
    let mut all = trials_on(F16c(Half(0x3c00)));
    all.extend(trials_on(1.0f32));
    all
}

#[cfg(target_arch = "x86_64")]
fn trials_on<E: Elem + 'static>(one: E) -> Vec<Trial> {
    const HD: usize = 128;
    const N: usize = 256;
    const HEADS: Heads = Heads {
        nkv: 1,
        group: L,
        hd: HD,
        scale: 0.1,
    };
    let scores = |kernel, n| {
        let cache = vec![one; N * HD];
        let set = Set {
            token: 0,
            g: 0,
            first: 0,
            n,
            q: vec![[0.1; L]; HD],
        };
        let run = move |wide| {
            let kc = Rows::cached(HEADS, &cache, 0);
            let mut sc = vec![[0.0; L]; N];
            // SAFETY: `choose` detected the features.
            unsafe {
                if wide {
                    scores_avx512(HEADS, &set, kc, &Keys::Span(0, N), 0, &mut sc);
                } else {
                    scores_avx2(HEADS, &set, kc, &Keys::Span(0, N), 0, &mut sc);
                }
            }
            std::hint::black_box(sc);
        };
        Trial {
            kernel,
            run: Box::new(run),
        }
    };
    let cache = vec![one; N * HD];
    let values = move |wide| {
        let vc = Rows::cached(HEADS, &cache, 0);
        let w = [[1.0 / N as f32; L]; N];
        let mut o = [0.0; QUAD * HD];
        let keys = Keys::Span(0, N);
        // SAFETY: `choose` detected the features.
        unsafe {
            if wide {
                values_avx512(HEADS, &w, 0, 0, vc, &keys, &mut o);
            } else {
                values_avx2(HEADS, &w, 0, 0, vc, &keys, &mut o);
            }
        }
        std::hint::black_box(o);
    };
    vec![
        scores(Kernel::Transposed(E::HALF), 2),
        scores(Kernel::Dots(E::HALF), L),
        Trial {
            kernel: Kernel::Values(E::HALF),
            run: Box::new(values),
        },
    ]
}

/// Ask for `x`'s cache lines: a head's keys and values lie a stride apart,
/// which the hardware prefetcher follows badly.
#[inline(always)]
fn prefetch<E>(x: &[E]) {
    #[cfg(target_arch = "x86_64")]
    for line in x.chunks(64 / size_of::<E>()) {
        use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
        // SAFETY: a hint about memory that `x` borrows.
        unsafe { _mm_prefetch::<_MM_HINT_T0>(line.as_ptr().cast()) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = x;
}

/// Each lane of `q` times each of `keys`, summed in order.
#[inline(always)]
fn dots<E: Elem, const N: usize>(q: &[Lanes], keys: [&[E]; N]) -> [Lanes; N] {
    let keys = keys.map(|k| &k[..q.len()]);
    // -0.0: what `Iterator::sum` starts from.
    let mut a = [[-0.0f32; L]; N];
    let mut add = |q: &Lanes, x: [f32; N]| {
        for (a, x) in a.iter_mut().zip(x) {
            for (a, q) in a.iter_mut().zip(q) {
                *a = q.mul_add(x, *a);
            }
        }
    };
    // Four values of each key at a time, so that f16 ones convert together.
    let whole = q.len() / 4 * 4;
    for d in (0..whole).step_by(4) {
        let x = keys.map(|k| E::load::<4>(&k[d..]));
        for i in 0..4 {
            add(&q[d + i], x.map(|x| x[i]));
        }
    }
    for d in whole..q.len() {
        add(&q[d], keys.map(|k| E::load::<1>(&k[d..])[0]));
    }
    a
}

/// `e^x` for `x <= 0`, within 2 units in the last place, and zero below
/// [`ZERO`]. Without branches or calls, so that it runs on whole vectors.
#[inline(always)]
fn exp(x: f32) -> f32 {
    /// Adding it leaves the nearest integer in the low bits.
    const ROUND: f32 = 12_582_912.0;
    let t = x.mul_add(std::f32::consts::LOG2_E, ROUND);
    let n = t - ROUND;
    // `x - n ln 2`, in two steps, then a polynomial (Cephes `expf`).
    let r = n.mul_add(-0.693_359_4, x);
    let r = n.mul_add(2.121_944_4e-4, r);
    let p = 1.987_569_1e-4_f32;
    let p = p.mul_add(r, 1.398_2e-3);
    let p = p.mul_add(r, 8.333_452e-3);
    let p = p.mul_add(r, 4.166_579_6e-2);
    let p = p.mul_add(r, 1.666_666_5e-1);
    let p = p.mul_add(r, 0.5);
    let p = (p * r).mul_add(r, r) + 1.0;
    // Times 2^n, by its exponent bits.
    let y = f32::from_bits(p.to_bits().wrapping_add(t.to_bits() << 23));
    if x < ZERO { 0.0 } else { y }
}

/// Turns the scores `sc` of `set`'s heads into each key's weight.
fn softmax(h: Heads, set: &Set, sc: &mut [Lanes], sinks: Option<&[f32]>) {
    let first = set.g * h.group + set.first;
    let mut sink = [f32::NEG_INFINITY; L];
    if let Some(s) = sinks {
        sink[..set.n].copy_from_slice(&s[first..first + set.n]);
    }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        // SAFETY: the CPU has AVX2 and FMA.
        return unsafe { softmax_avx2(sc, sink) };
    }
    softmax_body(sc, sink)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn softmax_avx2(sc: &mut [Lanes], sink: Lanes) {
    softmax_body(sc, sink)
}

#[inline(always)]
fn softmax_body(sc: &mut [Lanes], sink: Lanes) {
    let mut m = sink;
    for s in sc.iter() {
        for (m, s) in m.iter_mut().zip(s) {
            *m = if *s > *m { *s } else { *m };
        }
    }
    // Without a sink this is `exp(-inf)`, zero.
    let mut sum: Lanes = std::array::from_fn(|i| exp(sink[i] - m[i]));
    for s in sc.iter_mut() {
        for i in 0..L {
            s[i] = exp(s[i] - m[i]);
            sum[i] += s[i];
        }
    }
    for s in sc {
        for (s, sum) in s.iter_mut().zip(sum) {
            *s /= sum;
        }
    }
}

/// Adds to the heads of `o` (up to `QUAD`, from lane `lane` on) the values of
/// the keys from `from` on, each times its weight in `w`, key by key.
fn values<E: Elem>(
    h: Heads,
    w: &[Lanes],
    lane: usize,
    from: usize,
    vc: Rows<E>,
    keys: &Keys,
    o: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("f16c")
        && std::arch::is_x86_feature_detected!("fma")
    {
        if wide(Kernel::Values(E::HALF)) {
            // SAFETY: the CPU has AVX-512F too.
            return unsafe { values_avx512(h, w, lane, from, vc, keys, o) };
        }
        // SAFETY: the CPU has AVX2, F16C and FMA.
        return unsafe { values_avx2(h, w, lane, from, vc, keys, o) };
    }
    values_body::<E, false>(h, w, lane, from, vc, keys, o)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c,fma")]
fn values_avx2<E: Elem>(
    h: Heads,
    w: &[Lanes],
    lane: usize,
    from: usize,
    vc: Rows<E>,
    keys: &Keys,
    o: &mut [f32],
) {
    values_body::<E, false>(h, w, lane, from, vc, keys, o)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx2,f16c,fma")]
fn values_avx512<E: Elem>(
    h: Heads,
    w: &[Lanes],
    lane: usize,
    from: usize,
    vc: Rows<E>,
    keys: &Keys,
    o: &mut [f32],
) {
    values_body::<E, true>(h, w, lane, from, vc, keys, o)
}

/// `WIDE`: with 512-bit registers, which the caller has detected.
#[inline(always)]
fn values_body<E: Elem, const WIDE: bool>(
    h: Heads,
    w: &[Lanes],
    mut lane: usize,
    from: usize,
    vc: Rows<E>,
    keys: &Keys,
    mut o: &mut [f32],
) {
    while !o.is_empty() {
        let n = match o.len() / h.hd {
            4.. => 4,
            2.. => 2,
            _ => 1,
        };
        let (now, rest) = o.split_at_mut(n * h.hd);
        match n {
            4 => heads::<E, 4, WIDE>(h, w, lane, from, vc, keys, now),
            2 => heads::<E, 2, WIDE>(h, w, lane, from, vc, keys, now),
            _ => heads::<E, 1, WIDE>(h, w, lane, from, vc, keys, now),
        }
        (lane, o) = (lane + n, rest);
    }
}

/// [`values_body`] for `N` heads, some of their floats at a time.
#[inline(always)]
fn heads<E: Elem, const N: usize, const WIDE: bool>(
    h: Heads,
    w: &[Lanes],
    lane: usize,
    from: usize,
    vc: Rows<E>,
    keys: &Keys,
    o: &mut [f32],
) {
    let mut at = 0;
    while at < h.hd {
        let value = |i: usize| &vc.at(keys.at(from + i), h.hd)[at..];
        let left = h.hd - at;
        let mut rows = o.chunks_exact_mut(h.hd);
        let o: [&mut [f32]; N] = std::array::from_fn(|_| &mut rows.next().expect("N heads")[at..]);
        at += match left {
            #[cfg(target_arch = "x86_64")]
            SLICE.. if WIDE => {
                // SAFETY: by the contract of `WIDE`.
                unsafe { avx512::sum(w, lane, value, o) };
                SLICE
            }
            SLICE.. if N < QUAD => sum::<E, N, SLICE>(w, lane, value, o),
            NARROW.. => sum::<E, N, NARROW>(w, lane, value, o),
            8.. => sum::<E, N, 8>(w, lane, value, o),
            _ => sum::<E, N, 1>(w, lane, value, o),
        };
    }
}

/// `o[head][d] += w[key][lane + head] * value(key)[d]` for the first `S`
/// floats; returns `S`.
#[inline(always)]
fn sum<'a, E: Elem + 'a, const N: usize, const S: usize>(
    w: &[Lanes],
    lane: usize,
    value: impl Fn(usize) -> &'a [E],
    o: [&mut [f32]; N],
) -> usize {
    let mut x: [[f32; S]; N] = std::array::from_fn(|i| *o[i].first_chunk().expect("S floats"));
    for (i, w) in w.iter().enumerate() {
        let w: &[f32; N] = w[lane..].first_chunk().expect("N lanes");
        let v = E::load::<S>(value(i));
        for (x, w) in x.iter_mut().zip(w) {
            for (x, v) in x.iter_mut().zip(&v) {
                *x = w.mul_add(*v, *x);
            }
        }
    }
    for (o, x) in o.into_iter().zip(&x) {
        o[..S].copy_from_slice(x);
    }
    S
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The reference: one head at a time.
    fn one_by_one(
        h: Heads,
        q: &[&[f32]],
        kc: &[f32],
        vc: &[f32],
        keys: &[Keys],
        sinks: Option<&[f32]>,
        bias: Option<Bias>,
    ) -> Vec<Vec<f32>> {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("fma") {
            #[target_feature(enable = "fma")]
            fn fused(
                h: Heads,
                q: &[&[f32]],
                kc: &[f32],
                vc: &[f32],
                keys: &[Keys],
                sinks: Option<&[f32]>,
                bias: Option<Bias>,
            ) -> Vec<Vec<f32>> {
                one_by_one_body(h, q, kc, vc, keys, sinks, bias)
            }
            // SAFETY: the CPU has FMA. Without it, `mul_add` is a slow call.
            return unsafe { fused(h, q, kc, vc, keys, sinks, bias) };
        }
        one_by_one_body(h, q, kc, vc, keys, sinks, bias)
    }

    #[inline(always)]
    fn one_by_one_body(
        h: Heads,
        q: &[&[f32]],
        kc: &[f32],
        vc: &[f32],
        keys: &[Keys],
        sinks: Option<&[f32]>,
        bias: Option<Bias>,
    ) -> Vec<Vec<f32>> {
        let Heads {
            nkv,
            group,
            hd,
            scale,
        } = h;
        q.iter()
            .zip(keys)
            .enumerate()
            .map(|(t, (q, keys))| {
                let mut out = vec![0.0f32; nkv * group * hd];
                for (head, o) in out.chunks_mut(hd).enumerate() {
                    let g = head / group;
                    let qh = &q[head * hd..(head + 1) * hd];
                    let at = |c: &[f32], j: usize| c[(j * nkv + g) * hd..][..hd].to_vec();
                    let idx: Vec<usize> = (0..keys.len()).map(|i| keys.at(i)).collect();
                    let mut sc: Vec<f32> = idx
                        .iter()
                        .map(|&j| {
                            let k = at(kc, j);
                            let dot = qh
                                .iter()
                                .zip(&k)
                                .fold(-0.0, |a: f32, (x, y)| x.mul_add(*y, a))
                                * scale;
                            bias.map_or(dot, |b| dot + b(t, head, j))
                        })
                        .collect();
                    let sink = sinks.map_or(f32::NEG_INFINITY, |s| s[head]);
                    let m = sc.iter().cloned().fold(sink, f32::max);
                    let mut sum = if sinks.is_some() { exp(sink - m) } else { 0.0 };
                    sc.iter_mut().for_each(|s| {
                        *s = exp(*s - m);
                        sum += *s;
                    });
                    for (&j, s) in idx.iter().zip(&sc) {
                        let w = s / sum;
                        o.iter_mut()
                            .zip(at(vc, j))
                            .for_each(|(o, v)| *o = w.mul_add(v, *o));
                    }
                }
                out
            })
            .collect()
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn f16c_loads_match_the_scalar_conversion() {
        if !(std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("f16c")
            && std::arch::is_x86_feature_detected!("fma"))
        {
            return;
        }
        fn agree<const N: usize>(all: &[u16]) {
            for c in all.chunks_exact(N) {
                let half: Vec<Half> = c.iter().map(|&h| Half(h)).collect();
                let wide: Vec<F16c> = half.iter().map(|&h| F16c(h)).collect();
                let (a, b) = (F16c::load::<N>(&wide), Half::load::<N>(&half));
                for (a, b) in a.iter().zip(b) {
                    assert!(a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan());
                }
            }
        }
        let all: Vec<u16> = (0..=u16::MAX).collect();
        // The batch's one conversion, a tail included.
        let wide: Vec<F16c> = all.iter().map(|&h| F16c(Half(h))).collect();
        let mut got = vec![0.0; wide.len() - 3];
        F16c::widen(&wide[3..], &mut got);
        for (a, &h) in got.iter().zip(&all[3..]) {
            let b = f16_to_f32(h);
            assert!(a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan());
        }
        agree::<1>(&all);
        agree::<4>(&all);
        agree::<8>(&all);
    }

    #[test]
    fn exp_is_close() {
        assert_eq!(
            (exp(0.0), exp(-0.0), exp(f32::NEG_INFINITY)),
            (1.0, 1.0, 0.0)
        );
        for i in 0..870_000 {
            let x = i as f32 * -1e-4;
            let (got, want) = (exp(x), x.exp());
            assert!(
                got.to_bits().abs_diff(want.to_bits()) <= 2,
                "{x}: {got} {want}"
            );
        }
    }

    fn values(n: usize, seed: u64, spread: f32) -> Vec<f32> {
        let mut s = seed * 2 + 1;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * spread
            })
            .collect()
    }

    fn check(h: Heads, tokens: usize, pos: usize, window: usize, sinks: bool, list: bool) {
        let nh = h.nkv * h.group;
        let end = pos + tokens;
        // A spread wide enough that some weights underflow to zero.
        let kc = values(end * h.nkv * h.hd, 1, 8.0);
        let vc = values(end * h.nkv * h.hd, 2, 1.0);
        let q: Vec<Vec<f32>> = (0..tokens)
            .map(|t| values(nh * h.hd, 3 + t as u64, 8.0))
            .collect();
        let q: Vec<&[f32]> = q.iter().map(Vec::as_slice).collect();
        let sink = values(nh, 99, 20.0);
        let lists: Vec<Vec<usize>> = (0..tokens)
            .map(|t| {
                (0..=pos + t)
                    .filter(|j| j % 3 != 1 || *j == pos + t)
                    .collect()
            })
            .collect();
        let keys: Vec<Keys> = (0..tokens)
            .map(|t| {
                let p = pos + t;
                if list {
                    Keys::List(&lists[t])
                } else if window > 0 {
                    Keys::Span((p + 1).saturating_sub(window), p + 1)
                } else {
                    Keys::Span(0, p + 1)
                }
            })
            .collect();
        let sinks = sinks.then_some(sink.as_slice());
        let term = |t: usize, head: usize, p: usize| ((t + 3 * head + 7 * p) % 11) as f32 - 5.0;
        at_both_widths(|| {
            for bias in [None, Some(&term as Bias)] {
                let want = one_by_one(h, &q, &kc, &vc, &keys, sinks, bias);
                for team in [false, true] {
                    let _team = team.then(crate::team::enter);
                    let got = attend(
                        h,
                        &q,
                        KvRef::Full(&kc),
                        KvRef::Full(&vc),
                        &keys,
                        sinks,
                        bias,
                    );
                    // f16 caches: the same sums over the values they hold.
                    let half = |x: &[f32]| {
                        let mut kv = crate::kv::Kv::Half(vec![]);
                        kv.extend_from_slice(x);
                        kv
                    };
                    let (hk, hv) = (half(&kc), half(&vc));
                    let wide = |kv: &crate::kv::Kv| match kv.view() {
                        KvRef::Half(x) => x.iter().map(|h| f16_to_f32(h.0)).collect::<Vec<f32>>(),
                        KvRef::Full(_) => unreachable!(),
                    };
                    let want_half = one_by_one(h, &q, &wide(&hk), &wide(&hv), &keys, sinks, bias);
                    let got_half = attend(h, &q, hk.view(), hv.view(), &keys, sinks, bias);
                    let same = got_half.iter().flatten().zip(want_half.iter().flatten());
                    assert!(
                        same.into_iter().all(|(a, b)| a.to_bits() == b.to_bits()),
                        "f16: hd {} tokens {tokens} team {team}",
                        h.hd
                    );
                    let bits = |v: &[Vec<f32>]| -> Vec<u32> {
                        v.iter().flatten().map(|x| x.to_bits()).collect()
                    };
                    assert!(
                        bits(&got) == bits(&want),
                        "nkv {} group {} hd {} tokens {tokens} pos {pos} window {window} sinks {} list {list} bias {} team {team}",
                        h.nkv,
                        h.group,
                        h.hd,
                        sinks.is_some(),
                        bias.is_some(),
                    );
                }
            }
        });
    }

    /// Runs `f` with the attention kernels at 256 bits, and on a CPU with
    /// AVX-512 again at 512, whatever timing would choose.
    fn at_both_widths(f: impl Fn()) {
        #[cfg(target_arch = "x86_64")]
        {
            use crate::quant::width::set;
            static ONE_AT_A_TIME: std::sync::Mutex<()> = std::sync::Mutex::new(());
            let _held = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
            let widths: &[bool] = if crate::quant::wide() {
                &[false, true]
            } else {
                &[false]
            };
            for &wide in widths {
                for half in [false, true] {
                    for k in [Kernel::Transposed, Kernel::Dots, Kernel::Values] {
                        set(k(half), wide);
                    }
                }
                f();
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        f()
    }

    #[test]
    fn long_runs_match_one_head_at_a_time() {
        // Keys enough that neighbouring tokens share them.
        let h = Heads {
            nkv: 2,
            group: 12,
            hd: 256,
            scale: 1.0 / 16.0,
        };
        for (window, list) in [(0, false), (0, true), (1200, false)] {
            check(h, 64, 1100, window, false, list);
        }
    }

    #[test]
    fn matches_one_head_at_a_time() {
        // Not `eprintln!`, which the test harness hides.
        #[cfg(target_arch = "x86_64")]
        {
            use std::io::Write;
            let _ = writeln!(
                std::io::stderr(),
                "attention test: AVX2 {} F16C {} AVX-512 {}{}",
                std::arch::is_x86_feature_detected!("avx2"),
                std::arch::is_x86_feature_detected!("f16c")
                    && std::arch::is_x86_feature_detected!("fma"),
                std::arch::is_x86_feature_detected!("avx512f"),
                if crate::quant::wide() {
                    ""
                } else {
                    ": 512-bit paths SKIPPED"
                }
            );
        }
        // gpt-oss, Qwen4 and Qwen3.8 head shapes, and odd small ones.
        let shapes = [
            (8, 8, 64),
            (2, 8, 256),
            (2, 12, 256),
            (2, 1, 8),
            (1, 3, 40),
            (3, 9, 12),
            (8, 2, 256),
            (2, 4, 64),
            // Eight heads and a lone ninth, and lone heads of a longer width.
            (2, 9, 64),
            (2, 1, 64),
        ];
        for (nkv, group, hd) in shapes {
            let h = Heads {
                nkv,
                group,
                hd,
                scale: 1.0 / (hd as f32).sqrt(),
            };
            for tokens in (1..=9).chain([64]) {
                // Every batch size with and without window, sinks and lists;
                // the positions take turns.
                let positions = [0, 1, 3, 7, 130, 600];
                for (i, pos) in positions.into_iter().enumerate() {
                    if (tokens + i) % 3 != 0 && !(tokens == 1) {
                        continue;
                    }
                    for (window, sinks, list) in [
                        (0, false, false),
                        (0, true, false),
                        (128, true, false),
                        (5, false, false),
                        (0, false, true),
                    ] {
                        check(h, tokens, pos, window, sinks, list);
                    }
                }
            }
        }
    }
}
