//! Attention keys and values as a sequence keeps them: f16 on the CPU and on
//! CUDA, as llama.cpp does, and f32 for the Metal kernels (ADR 45).

use crate::store::Store;

/// An IEEE 754 binary16 value.
#[derive(Clone, Copy, Default, Debug, PartialEq)]
#[repr(transparent)]
pub struct Half(pub u16);

/// The largest finite f16. llama.cpp's conversion gives infinity past it, and
/// one infinite key or value spoils every later token, so values stop here.
const MAX: f32 = 65504.0;

impl Half {
    /// Nearest, ties to even; out of range stops at `MAX`, NaN stays NaN.
    pub(crate) fn new(v: f32) -> Self {
        let x = v.clamp(-MAX, MAX).to_bits();
        let (sign, a) = (((x >> 16) & 0x8000) as u16, x & 0x7fff_ffff);
        let magnitude = if a > 0x7f80_0000 {
            0x7e00
        } else if a >= 0x3880_0000 {
            // Normal in f16: round off 13 bits and move the exponent.
            ((a + 0x0fff + ((a >> 13) & 1) - 0x3800_0000) >> 13) as u16
        } else {
            // Subnormal: 0.5's last place is f16's smallest step, so the add
            // rounds the value to it.
            (f32::from_bits(a) + 0.5)
                .to_bits()
                .wrapping_sub(0x3f00_0000) as u16
        };
        Self(sign | magnitude)
    }
}

/// Appends `x` to `out`, each value as [`Half::new`] has it.
fn narrow(x: &[f32], out: &mut Vec<Half>) {
    out.reserve(x.len());
    #[allow(unused_mut)]
    let mut done = 0;
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        for x in x.chunks_exact(4) {
            let mut h = [Half::default(); 4];
            // SAFETY: NEON is baseline; 4 floats read and 4 halves written.
            // `vmin` and `vmax` pass a NaN on.
            unsafe {
                let v = vld1q_f32(x.as_ptr());
                let v = vmaxq_f32(vminq_f32(v, vdupq_n_f32(MAX)), vdupq_n_f32(-MAX));
                let n: uint16x4_t;
                std::arch::asm!("fcvtn {0:v}.4h, {1:v}.4s", out(vreg) n, in(vreg) v,
                    options(pure, nomem, nostack, preserves_flags));
                vst1_u16(h.as_mut_ptr().cast(), n);
            }
            out.extend_from_slice(&h);
            done += 4;
        }
    }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("f16c") && std::arch::is_x86_feature_detected!("avx") {
        #[target_feature(enable = "avx,f16c")]
        unsafe fn eights(x: &[f32], out: &mut Vec<Half>) -> usize {
            use std::arch::x86_64::*;
            for x in x.chunks_exact(8) {
                let mut h = [Half::default(); 8];
                // SAFETY: 8 floats read and 8 halves written. With the value
                // second, `min` and `max` pass a NaN on.
                unsafe {
                    let v = _mm256_loadu_ps(x.as_ptr());
                    let v = _mm256_min_ps(_mm256_set1_ps(MAX), v);
                    let v = _mm256_max_ps(_mm256_set1_ps(-MAX), v);
                    let n = _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(v);
                    _mm_storeu_si128(h.as_mut_ptr().cast(), n);
                }
                out.extend_from_slice(&h);
            }
            x.len() / 8 * 8
        }
        // SAFETY: the features were just detected.
        done = unsafe { eights(x, out) };
    }
    out.extend(x[done..].iter().map(|&v| Half::new(v)));
}

/// One layer's keys or its values.
#[derive(Clone)]
pub(crate) enum Kv {
    Half(Vec<Half>),
    /// In memory that the CUDA kernels read and write.
    Device(Store<Half>),
    /// In memory that the Metal kernels read and write.
    Full(Store),
}

/// A [`Kv`] to read.
#[derive(Clone, Copy)]
pub(crate) enum KvRef<'a> {
    Half(&'a [Half]),
    Full(&'a [f32]),
}

impl Kv {
    /// An empty cache: `full` for f32.
    pub fn new(full: bool) -> Self {
        if full {
            Self::Full(Store::default())
        } else {
            Self::Half(vec![])
        }
    }

    pub fn len(&self) -> usize {
        match self {
            Self::Half(v) => v.len(),
            Self::Device(s) => s.len(),
            Self::Full(s) => s.len(),
        }
    }

    pub fn bytes(&self) -> usize {
        match self {
            Self::Half(v) => v.len() * 2,
            Self::Device(s) => s.len() * 2,
            Self::Full(s) => s.len() * 4,
        }
    }

    pub fn reserve_total(&mut self, n: usize) {
        match self {
            Self::Half(v) => v.reserve_exact(n.saturating_sub(v.len())),
            Self::Device(s) => s.reserve_total(n),
            Self::Full(s) => s.reserve_total(n),
        }
    }

    pub fn truncate(&mut self, n: usize) {
        match self {
            Self::Half(v) => v.truncate(n),
            Self::Device(s) => s.truncate(n),
            Self::Full(s) => s.truncate(n),
        }
    }

    pub fn extend_from_slice(&mut self, x: &[f32]) {
        match self {
            Self::Half(v) => narrow(x, v),
            // The CPU ran a layer that has no kernel.
            Self::Device(s) => {
                let mut h = vec![];
                narrow(x, &mut h);
                s.extend_from_slice(&h);
            }
            Self::Full(s) => s.extend_from_slice(x),
        }
    }

    pub fn view(&self) -> KvRef<'_> {
        match self {
            Self::Half(v) => KvRef::Half(v),
            Self::Device(s) => KvRef::Half(s),
            Self::Full(s) => KvRef::Full(s),
        }
    }

    /// The f16 buffer, for a CUDA kernel.
    #[cfg(feature = "cuda")]
    pub fn device_mut(&mut self) -> &mut Store<Half> {
        match self {
            Self::Device(s) => s,
            _ => unreachable!("CUDA keeps f16 keys and values"),
        }
    }

    /// The f32 buffer, for a Metal kernel.
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    pub fn full_mut(&mut self) -> &mut Store {
        match self {
            Self::Full(s) => s,
            _ => unreachable!("Metal keeps f32 keys and values"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::f16_to_f32;

    #[test]
    fn a_device_cache_narrows_like_the_cpu_one() {
        let x: Vec<f32> = (0..3000).map(|i| (i as f32 * 0.7).sin() * 1e5).collect();
        let (mut a, mut b) = (Kv::new(false), Kv::Device(Store::default()));
        for kv in [&mut a, &mut b] {
            kv.extend_from_slice(&x[..1001]);
            kv.truncate(999);
            kv.extend_from_slice(&x[999..]);
        }
        let halves = |kv: &Kv| match kv.view() {
            KvRef::Half(h) => h.to_vec(),
            KvRef::Full(_) => unreachable!(),
        };
        assert_eq!(halves(&a), halves(&b));
        assert_eq!((b.len(), b.bytes()), (3000, 6000));
        assert_eq!(halves(&b.clone()), halves(&a));
    }

    #[test]
    fn narrows_to_the_nearest_f16_and_never_to_infinity() {
        // Every finite f16 comes back, and the midpoint to the next one goes
        // to the even of the two.
        for h in 0..0x7bffu16 {
            let (a, b) = (f16_to_f32(h), f16_to_f32(h + 1));
            assert_eq!(Half::new(a), Half(h));
            assert_eq!(Half::new(-a), Half(h | 0x8000));
            assert_eq!(Half::new((a + b) / 2.0), Half(h + (h & 1)), "{h}");
        }
        let x: Vec<f32> = [65504.0, 65520.0, 1e9, -1e9, f32::INFINITY, 1e-9, -0.0, 0.1]
            .into_iter()
            .chain((0..4000).map(|i| ((i as f32 * 0.7).sin() * 1e3).powi(3) * 1e-4))
            .collect();
        let mut got = vec![];
        narrow(&x, &mut got);
        let want: Vec<Half> = x.iter().map(|&v| Half::new(v)).collect();
        assert_eq!(got, want, "vector and scalar paths");
        assert_eq!(
            &got[..5].iter().map(|h| h.0).collect::<Vec<_>>(),
            &[0x7bff, 0x7bff, 0x7bff, 0xfbff, 0x7bff]
        );
        let mut nan = vec![];
        narrow(&[f32::NAN; 9], &mut nan);
        assert!(nan.iter().all(|h| f16_to_f32(h.0).is_nan()));
    }
}
