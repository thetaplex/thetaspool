//! Kernel throughput: `cargo bench --bench matvec` (`just bench`). Random
//! blocks; measures speed only. Prints GMAC/s per weight type on one thread
//! and on all, and on a CPU with AVX-512 with 256-bit and with 512-bit
//! kernels (`THETASPOOL_SIMD`).
//! Env knobs: ROWS (default 4096), COLS (default 2048, a multiple of 256),
//! TYPE (default all types; a Debug name such as MXFP4, ignoring case).
use std::time::{Duration, Instant};
use thetaspool::gguf::GgmlType;
use thetaspool::quant::QMatrix;

/// Time spent on each figure.
const BUDGET: Duration = Duration::from_millis(250);
/// Set in the child processes: the kernels and the thread count are read once
/// per process, so each combination runs in its own.
const CHILD: &str = "MATVEC_CHILD";

fn main() {
    if std::env::var_os(CHILD).is_some() {
        return measure();
    }
    #[cfg(target_arch = "x86_64")]
    let widths: &[(&str, &str)] = if std::arch::is_x86_feature_detected!("avx512f") {
        &[("avx2", "256-bit"), ("avx512", "512-bit")]
    } else {
        println!("No AVX-512 on this CPU: 256-bit kernels only.");
        &[("avx2", "256-bit")]
    };
    #[cfg(not(target_arch = "x86_64"))]
    let widths: &[(&str, &str)] = &[("", "")];
    for threads in ["1", "0"] {
        for &(simd, name) in widths {
            let on = if threads == "1" {
                "1 thread"
            } else {
                "all threads"
            };
            println!("\n{on} {name}: GMAC/s for 1 token, and for a batch of 64");
            let status = std::process::Command::new(std::env::current_exe().expect("this binary"))
                .env(CHILD, "1")
                .env("THETASPOOL_SIMD", simd)
                // 0 is rayon's default: every core.
                .env("RAYON_NUM_THREADS", threads)
                .status()
                .expect("child process");
            assert!(status.success(), "the measurement failed");
        }
    }
}

/// The best round of `f` in [`BUDGET`]: a busy machine only ever makes a
/// round slower.
fn best(mut f: impl FnMut()) -> f64 {
    f();
    let (start, mut best) = (Instant::now(), f64::MAX);
    while start.elapsed() < BUDGET {
        let t = Instant::now();
        f();
        best = best.min(t.elapsed().as_secs_f64());
    }
    best
}

fn measure() {
    // ROWS=256 keeps the matrix in cache, to see the kernel's own ceiling.
    let env = |name: &str, default: usize| {
        std::env::var(name)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(default)
    };
    let (rows, cols) = (env("ROWS", 4096), env("COLS", 2048));
    assert!(
        cols > 0 && cols.is_multiple_of(256),
        "COLS must be a multiple of 256, got {cols}"
    );
    use GgmlType::*;
    let all = [
        Q4K, Q5K, Q8_0, MXFP4, Q4_0, IQ4NL, Q6K, Q4_1, Q5_0, Q5_1, IQ4XS, BF16, F32,
    ];
    let types: Vec<GgmlType> = match std::env::var("TYPE") {
        Ok(name) => {
            let picked: Vec<GgmlType> = all
                .into_iter()
                .filter(|t| format!("{t:?}").eq_ignore_ascii_case(&name))
                .collect();
            if picked.is_empty() {
                let names: Vec<String> = all.iter().map(|t| format!("{t:?}")).collect();
                panic!(
                    "TYPE={name} matches no benchmarked type; expected one of: {}",
                    names.join(", ")
                );
            }
            picked
        }
        Err(_) => all.to_vec(),
    };
    for ty in types {
        let (be, bb) = ty.block().unwrap();
        let mut data = vec![0u8; rows * cols / be * bb];
        let mut s = 1u32;
        for b in data.iter_mut() {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            *b = (s >> 24) as u8;
        }
        // Keep scales and float weights small and finite: clear top bits.
        for blk in data.chunks_mut(bb) {
            match ty {
                MXFP4 => blk[0] = 120 + blk[0] % 10,
                Q6K => blk[209] &= 0x3b,
                BF16 | F32 => blk[bb - 1] = (blk[bb - 1] & 0x87) | 0x38,
                _ => {
                    blk[1] &= 0x3b;
                    blk[3] &= 0x3b;
                }
            }
        }
        let m = QMatrix::new(ty, rows, cols, &data);
        let x: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.37).sin()).collect();
        let mut y = vec![0.0; rows];
        let macs = (rows * cols) as f64;
        let one = macs / best(|| m.matvec(&x, &mut y)) / 1e9;
        let xs = vec![x.clone(); 64];
        let batch = 64.0 * macs
            / best(|| {
                std::hint::black_box(m.matmul(&xs));
            })
            / 1e9;
        println!("  {:<6} {one:8.1} {batch:8.1}", format!("{ty:?}"));
    }
}
