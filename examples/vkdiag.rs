//! Vulkan products against exact f32 ones, by shape and token count: `cargo run --release --features vulkan --example vkdiag`.
#![allow(clippy::needless_range_loop)] // t and r index both the result and the inputs
use thetaspool::{gguf::GgmlType, quant::QMatrix, vulkan::Vulkan};
fn main() {
    let v = Vulkan::new().expect("no Vulkan");
    for ty in [GgmlType::Q8_0, GgmlType::Q4K] {
        let (be, bb) = ty.block().unwrap();
        for (rows, cols) in [
            (1usize, 256usize),
            (4, 256),
            (37, 256),
            (64, 256),
            (5, 32),
            (5, 64),
            (37, 96),
            (5, 224),
            (64, 1024),
            (64, 2048),
            (64, 4096),
            (512, 2048),
        ] {
            if cols % be != 0 {
                continue;
            }
            for n in [2usize, 3, 8, 13] {
                let mut s = (rows * 31 + cols * 7 + n) as u32;
                let mut data: Vec<u8> = (0..rows * cols / be * bb)
                    .map(|_| {
                        s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                        (s >> 24) as u8
                    })
                    .collect();
                for b in data.chunks_mut(bb) {
                    b[1] = 0x1c | (b[1] & 3);
                    if bb > 34 {
                        b[3] = 0x1c | (b[3] & 3);
                    }
                }
                let m = QMatrix::new(ty, rows, cols, data.leak());
                let xs: Vec<Vec<f32>> = (0..n)
                    .map(|t| {
                        (0..cols)
                            .map(|c| (((c * 13 + t * 7) % 29) as f32 - 14.0) / 7.0)
                            .collect()
                    })
                    .collect();
                let run = || v.matmul(&m, &xs).unwrap();
                let (g, g2) = (run(), run());
                let (mut bad, mut first, mut badt) = (0, String::new(), vec![0; n]);
                for t in 0..n {
                    for r in 0..rows {
                        let w: f32 = m.row(r).iter().zip(&xs[t]).map(|(a, b)| a * b).sum();
                        if (g[t][r] - w).abs() > 1e-3 * (1.0 + w.abs()) {
                            bad += 1;
                            badt[t] += 1;
                            if bad <= 3 {
                                first += &format!(" t{t}r{r}:{:.3}/{w:.3}", g[t][r]);
                            }
                        }
                    }
                }
                println!(
                    "{ty:?} {rows}x{cols} n={n}: bad {bad}/{} by token {badt:?} repeatable {}{first}",
                    n * rows,
                    g == g2
                );
            }
        }
    }
}
