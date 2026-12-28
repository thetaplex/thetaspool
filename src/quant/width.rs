//! Which register width each kernel with a 512-bit path runs (ADR 46).
//!
//! Some CPUs are slower with 512-bit registers, mostly because they lower
//! their clock, and which kernels gain differs from CPU to CPU. So
//! [`choose`] times both widths of each kernel on all threads at once. A
//! kernel that was not timed runs at 256 bits. `THETASPOOL_SIMD` is `avx2`
//! for 256 bits everywhere, or `avx512` for 512 bits without timing.

use crate::gguf::GgmlType;

#[cfg(all(test, target_arch = "x86_64"))]
pub(crate) use x86::set;
#[cfg(target_arch = "x86_64")]
pub(crate) use x86::{Kernel, Trial, wide};

/// Choose the widths for a model with matrices of `types`; `q8_head`: its
/// output head is Q8_0, which the split head's coarse pass reads. Call after
/// the thread pool is built. Returns what was chosen, for
/// `THETASPOOL_PROFILE`; none on other architectures.
pub fn choose(types: impl Iterator<Item = GgmlType>, q8_head: bool) -> Option<String> {
    #[cfg(target_arch = "x86_64")]
    return Some(x86::choose(types.collect(), q8_head));
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (types.count(), q8_head);
        None
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::super::{Q8, QMatrix, float_rows_avx2, float_rows_avx512, simd};
    use crate::gguf::GgmlType;
    use std::hint::black_box;
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::{Duration, Instant};

    /// A kernel with a 256-bit and a 512-bit path.
    #[derive(Clone, Copy, PartialEq, Debug)]
    pub(crate) enum Kernel {
        /// The 8-bit products of a weight type for one token.
        One(GgmlType),
        /// And for several.
        Batch(GgmlType),
        /// BF16 or F32 weight rows: the same code for any number of tokens.
        Float(GgmlType),
        /// The coarse pass of the split head.
        Coarse,
        /// Attention scores of one or two query heads per KV head, on f16
        /// rows (`true`: replies) or f32 ones (prompts).
        Transposed(bool),
        /// Attention scores of more.
        Dots(bool),
        /// Attention value sums.
        Values(bool),
    }

    const INTS: [GgmlType; 6] = [
        GgmlType::Q4K,
        GgmlType::Q5K,
        GgmlType::Q8_0,
        GgmlType::MXFP4,
        GgmlType::Q4_0,
        GgmlType::IQ4NL,
    ];
    const COUNT: usize = 2 * INTS.len() + 9;

    impl Kernel {
        /// None: the type has no 512-bit kernel.
        fn index(self) -> Option<usize> {
            let after = 2 * INTS.len();
            Some(match self {
                Self::One(ty) => 2 * INTS.iter().position(|&t| t == ty)?,
                Self::Batch(ty) => 2 * INTS.iter().position(|&t| t == ty)? + 1,
                Self::Float(GgmlType::BF16) => after,
                Self::Float(GgmlType::F32) => after + 1,
                Self::Float(_) => return None,
                Self::Coarse => after + 2,
                Self::Transposed(half) => after + 3 + half as usize,
                Self::Dots(half) => after + 5 + half as usize,
                Self::Values(half) => after + 7 + half as usize,
            })
        }
    }

    static CHOSEN: [AtomicBool; COUNT] = [const { AtomicBool::new(false) }; COUNT];

    /// `THETASPOOL_SIMD=avx512`: every 512-bit path the CPU has.
    fn forced() -> bool {
        static FORCED: OnceLock<bool> = OnceLock::new();
        *FORCED.get_or_init(|| std::env::var_os("THETASPOOL_SIMD").is_some_and(|v| v == "avx512"))
    }

    /// Whether `k` runs at 512 bits. A kernel that needs more than
    /// [`super::super::wide`] checks for, such as VNNI, must check it too.
    pub(crate) fn wide(k: Kernel) -> bool {
        k.index().is_some_and(|i| {
            super::super::wide() && (forced() || CHOSEN[i].load(Ordering::Relaxed))
        })
    }

    pub(crate) fn set(k: Kernel, wide: bool) {
        if let Some(i) = k.index() {
            CHOSEN[i].store(wide, Ordering::Relaxed);
        }
    }

    /// Some work of a kernel, at 256 bits or (`true`) at 512, a few µs of it.
    /// The 512-bit one is only run on a CPU that has its features.
    pub(crate) struct Trial {
        pub kernel: Kernel,
        pub run: Box<dyn Fn(bool) + Send + Sync>,
    }

    /// Before timing, so that the threads are awake and the clock has settled
    /// at the width's level: Intel's takes up to about 0.5 ms to change.
    const WARM: Duration = Duration::from_micros(700);
    /// Each thread takes its best of [`ROUNDS`] rounds of this, so that an
    /// interruption does not decide.
    const ROUND: Duration = Duration::from_micros(100);
    const ROUNDS: usize = 3;
    /// 512 bits only when this much faster: two runs of `just bench` differ
    /// by up to about 3 % (four x86-64 CPUs), and these timings are shorter.
    const MARGIN: f64 = 1.05;

    /// Calls per second of `run` over all threads of the pool, all at once:
    /// an older Intel CPU lowers its clock only as far as its busy cores ask.
    fn speed(run: &(dyn Fn(bool) + Send + Sync), wide: bool) -> f64 {
        rayon::broadcast(|_| {
            let start = Instant::now();
            while start.elapsed() < WARM {
                run(wide);
            }
            (0..ROUNDS)
                .map(|_| {
                    let (start, mut calls) = (Instant::now(), 0u32);
                    while start.elapsed() < ROUND {
                        run(wide);
                        calls += 1;
                    }
                    calls as f64 / start.elapsed().as_secs_f64()
                })
                .fold(0.0, f64::max)
        })
        .into_iter()
        .sum()
    }

    /// The speed of each trial at 512 bits over its speed at 256.
    fn ratios(trials: &[Trial]) -> Vec<f64> {
        // All of 256 bits first: the clock stays low for a few ms after
        // 512-bit code.
        let narrow: Vec<f64> = trials.iter().map(|t| speed(&*t.run, false)).collect();
        trials
            .iter()
            .zip(narrow)
            .map(|(t, narrow)| speed(&*t.run, true) / narrow)
            .collect()
    }

    /// Bytes of 0x3c: scales near 1 as f16, small normal floats as BF16 and
    /// F32, so that no timing is of subnormal arithmetic.
    const BYTE: u8 = 0x3c;
    /// Small enough for a core's cache.
    const COLS: usize = 2048;

    fn activations() -> Vec<f32> {
        (0..COLS).map(|i| (i as f32 * 0.37).sin()).collect()
    }

    fn int_trial(ty: GgmlType, tokens: usize) -> Trial {
        const ROWS: usize = 64;
        let (be, bb) = ty.block().expect("block type");
        let data = vec![BYTE; ROWS * COLS / be * bb];
        let xs = vec![Q8::new(&activations()); tokens];
        let narrow = simd::rows_256();
        Trial {
            kernel: if tokens == 1 {
                Kernel::One(ty)
            } else {
                Kernel::Batch(ty)
            },
            run: Box::new(move |wide| {
                let m = QMatrix::new(ty, ROWS, COLS, &data);
                let mut y = vec![0.0; ROWS * tokens];
                if wide {
                    // SAFETY: `choose` detected the features.
                    unsafe { simd::rows_wide(&m, 0, &xs, &mut y) }
                } else {
                    narrow(&m, 0, &xs, &mut y)
                }
                black_box(y);
            }),
        }
    }

    fn float_trial(ty: GgmlType) -> Trial {
        const ROWS: usize = 32;
        let bb = ty.block().expect("block type").1;
        let data = vec![BYTE; ROWS * COLS * bb];
        let x = activations();
        Trial {
            kernel: Kernel::Float(ty),
            run: Box::new(move |wide| {
                let m = QMatrix::new(ty, ROWS, COLS, &data);
                let mut y = vec![0.0; ROWS];
                // SAFETY: `choose` detected the features; `COLS` is a
                // multiple of 8.
                unsafe {
                    match (ty == GgmlType::BF16, wide) {
                        (true, true) => float_rows_avx512::<true>(&m, 0, &x, &mut y),
                        (false, true) => float_rows_avx512::<false>(&m, 0, &x, &mut y),
                        (true, false) => float_rows_avx2::<true>(&m, 0, &x, &mut y),
                        (false, false) => float_rows_avx2::<false>(&m, 0, &x, &mut y),
                    };
                }
                black_box(y);
            }),
        }
    }

    pub(super) fn choose(types: Vec<GgmlType>, q8_head: bool) -> String {
        use std::arch::is_x86_feature_detected as has;
        if !super::super::wide() {
            return "simd: 256-bit kernels (no AVX-512, or THETASPOOL_SIMD=avx2)".into();
        }
        if forced() {
            return "simd: 512-bit kernels (THETASPOOL_SIMD=avx512)".into();
        }
        let has_type = |t| types.contains(&t);
        let vnni = simd::has_vnni512();
        let mut trials = vec![];
        if vnni {
            for ty in INTS.into_iter().filter(|&t| has_type(t)) {
                trials.extend([int_trial(ty, 1), int_trial(ty, 4)]);
            }
            if q8_head {
                trials.push(super::super::split::width_trial());
            }
        }
        // Every CPU with AVX-512 has these; they are what these paths need.
        if has!("avx2") && has!("fma") && has!("f16c") {
            let floats = [GgmlType::BF16, GgmlType::F32];
            trials.extend(floats.into_iter().filter(|&t| has_type(t)).map(float_trial));
            trials.extend(crate::model::attention_trials());
        }
        let start = Instant::now();
        let mut report = String::from("simd: speed at 512 bits over 256:");
        for (t, r) in trials.iter().zip(ratios(&trials)) {
            set(t.kernel, r > MARGIN);
            let bits = if r > MARGIN { 512 } else { 256 };
            report += &format!(" {:?} {r:.2} ({bits});", t.kernel);
        }
        report + &format!(" timed in {:.0} ms", start.elapsed().as_secs_f64() * 1e3)
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// Every trial runs at both widths, and the slots are distinct.
        /// Nothing is stored: other tests set the widths they need.
        #[test]
        fn trials_run() {
            if !(super::super::super::wide() && simd::has_vnni512()) {
                use std::io::Write;
                let _ = writeln!(
                    std::io::stderr(),
                    "SKIPPED trials_run: no AVX-512 VNNI on this CPU"
                );
                return;
            }
            let mut trials = vec![super::super::super::split::width_trial()];
            for ty in INTS {
                trials.extend([int_trial(ty, 1), int_trial(ty, 4)]);
            }
            trials.extend([GgmlType::BF16, GgmlType::F32].map(float_trial));
            trials.extend(crate::model::attention_trials());
            let mut slots: Vec<usize> = trials.iter().filter_map(|t| t.kernel.index()).collect();
            slots.sort_unstable();
            assert_eq!(slots, (0..COUNT).collect::<Vec<_>>());
            assert!(ratios(&trials).iter().all(|r| r.is_finite() && *r > 0.0));
        }
    }
}
