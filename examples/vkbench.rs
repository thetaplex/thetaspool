//! Vulkan and CPU speed on one 4096x2048 matrix: `cargo run --release --features vulkan --example vkbench`.
use std::time::Instant;
use thetaspool::{gguf::GgmlType, quant::QMatrix, vulkan::Vulkan};
fn main() {
    let v = Vulkan::new().expect("no Vulkan");
    println!("{}  (GMAC/s, best of rounds in 1 s)", v.name());
    let (rows, cols) = (4096usize, 2048usize);
    for ty in [GgmlType::Q8_0, GgmlType::Q4K] {
        let (be, bb) = ty.block().unwrap();
        let mut s = 1u32;
        let mut data: Vec<u8> = (0..rows * cols / be * bb)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                (s >> 24) as u8
            })
            .collect();
        for b in data.chunks_mut(bb) {
            b[1] &= 0x3b;
            b[3] &= 0x3b;
        }
        let data: &'static [u8] = data.leak();
        let m = QMatrix::new(ty, rows, cols, data);
        for n in [2usize, 8, 32, 128, 512] {
            let xs: Vec<Vec<f32>> = (0..n)
                .map(|t| {
                    (0..cols)
                        .map(|c| ((c * 13 + t * 7) % 29) as f32 / 7.0 - 2.0)
                        .collect()
                })
                .collect();
            let best = |f: &dyn Fn()| {
                f();
                let t0 = Instant::now();
                let mut b = f64::MAX;
                let mut k = 0;
                while k < 3 || t0.elapsed().as_secs_f64() < 1.0 {
                    let t = Instant::now();
                    f();
                    b = b.min(t.elapsed().as_secs_f64());
                    k += 1;
                }
                b
            };
            let g = best(&|| {
                v.matmul(&m, &xs).expect("gpu");
            });
            let c = best(&|| {
                m.matmul(&xs);
            });
            let mac = (rows * cols * n) as f64 / 1e9;
            println!(
                "{ty:?} n={n:<4} gpu {:7.1}  cpu {:7.1}  gpu/cpu {:.2}  (gpu {:.2} ms)",
                mac / g,
                mac / c,
                c / g,
                g * 1e3
            );
        }
    }
}
