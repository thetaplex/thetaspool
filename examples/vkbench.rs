//! How fast the Vulkan matrix kernels are, by type, by the threads that share
//! a row (lanes) and by the rows a thread takes (tile): `cargo run --release --features vulkan --example vkbench`.
//! 12 matrices of 2880 x 2880 (4 experts' worth, more than a GPU caches) in one
//! submission; GB/s counts each weight read once per 8 tokens.
use std::time::Instant;
use thetaspool::{gguf::GgmlType, quant::QMatrix, vulkan::Vulkan};

fn main() {
    const N: usize = 2880;
    const MATRICES: usize = 12;
    let types = [
        GgmlType::MXFP4,
        GgmlType::Q4_0,
        GgmlType::IQ4NL,
        GgmlType::Q8_0,
        GgmlType::Q4K,
        GgmlType::Q5K,
    ];
    // Q4_K and Q5_K take 256 weights a block.
    let cols = |ty: GgmlType| N.next_multiple_of(ty.block().unwrap().0);
    let xs: Vec<Vec<f32>> = (0..64)
        .map(|t| {
            (0..cols(GgmlType::Q4K))
                .map(|c| ((c * 13 + t * 7) % 29) as f32 / 7.0 - 2.0)
                .collect()
        })
        .collect();
    // Weights of the expert cases, ordinary numbers in every type, enough for
    // 96 matrices of 3072 x 3072 Q8_0.
    let weights: &'static [u8] = vec![0x3c; 96 * 3072 * 3072 / 32 * 34].leak();
    // The weights of the first cases, made once: the GPU keeps a copy of each
    // matrix it has seen.
    let matrices: Vec<Vec<&'static [u8]>> = types
        .iter()
        .map(|&ty| {
            let (be, bb) = ty.block().unwrap();
            let cols = cols(ty);
            let mut s = 1u32;
            (0..MATRICES)
                .map(|_| {
                    let mut data: Vec<u8> = (0..N * cols / be * bb)
                        .map(|_| {
                            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                            (s >> 24) as u8
                        })
                        .collect();
                    // Finite f16 scales; a small MXFP4 exponent.
                    for b in data.chunks_mut(bb) {
                        b[1] &= 0x3b;
                        b[3] &= 0x3b;
                        if ty == GgmlType::MXFP4 {
                            b[0] = 119 + b[0] % 4;
                        }
                    }
                    &*data.leak()
                })
                .collect()
        })
        .collect();
    // One GPU for every shape.
    let mut v = Vulkan::with_shape(1, 1).expect("no Vulkan: THETASPOOL_VULKAN=1 says why");
    let shapes = [1, 4, 16, 32, 64].map(|l| (l, 1)).into_iter();
    for (lanes, tile) in shapes.chain([1, 4, 8, 16, 32, 64].map(|l| (l, 4))) {
        v.set_shape(lanes, tile);
        if (lanes, tile) == (1, 1) {
            println!("{}", v.name());
        }
        for (k, ty) in types.into_iter().enumerate() {
            let cols = cols(ty);
            let datas = &matrices[k];
            let ms: Vec<QMatrix> = datas.iter().map(|d| QMatrix::new(ty, N, cols, d)).collect();
            for n in [1usize, 64] {
                let xs: Vec<&[f32]> = xs[..n].iter().map(|x| &x[..cols]).collect();
                let run = || {
                    v.matmul_each(&ms, &xs).expect("gpu");
                };
                // The first run copies the weights.
                run();
                let t0 = Instant::now();
                let (mut best, mut k) = (f64::MAX, 0);
                while k < 3 || t0.elapsed().as_secs_f64() < 0.5 {
                    let t = Instant::now();
                    run();
                    best = best.min(t.elapsed().as_secs_f64());
                    k += 1;
                }
                let read = (MATRICES * datas[0].len() * n.div_ceil(8)) as f64;
                println!(
                    "lanes {lanes:<2} tile {tile} {:<6} tokens {n:<2} {:7.1} GB/s {:7.1} GMAC/s {:8.2} ms",
                    format!("{ty:?}"),
                    read / best / 1e9,
                    (MATRICES * N * cols * n) as f64 / best / 1e9,
                    best * 1e3
                );
            }
        }
        // As the experts of a reply token: 4 of 32, gate, up and down, others
        // each time so that no cache holds them.
        for ty in types {
            let (be, bb) = ty.block().unwrap();
            let n = cols(ty);
            let size = n * n / be * bb;
            let ms: Vec<QMatrix> = weights
                .chunks(size)
                .take(96)
                .map(|d| QMatrix::new(ty, n, n, d))
                .collect();
            let x = vec![0.5f32; n];
            let users = vec![vec![0u32]; 12];
            let mut next = 0;
            let mut run = || {
                let four: Vec<QMatrix> = (0..12).map(|i| ms[(next + i) % 96]).collect();
                next = (next + 12) % 96;
                v.matmul_users(&four, &[&x], &users).expect("gpu");
            };
            // The first runs copy the weights.
            (0..8).for_each(|_| run());
            let t0 = Instant::now();
            let (mut best, mut k) = (f64::MAX, 0);
            while k < 8 || t0.elapsed().as_secs_f64() < 0.5 {
                let t = Instant::now();
                run();
                best = best.min(t.elapsed().as_secs_f64());
                k += 1;
            }
            println!(
                "lanes {lanes:<2} tile {tile} {:<6} experts 1 token {:7.1} GB/s {:7.1} GMAC/s {:8.2} ms",
                format!("{ty:?}"),
                (12 * size) as f64 / best / 1e9,
                (12 * n * n) as f64 / best / 1e9,
                best * 1e3
            );
        }
        // As the experts of a prompt: 32 matrices, each times its own rows of
        // 1,302 tokens, 160 on average and uneven.
        for ty in types {
            let (be, bb) = ty.block().unwrap();
            let (rows, cols) = (2048, cols(ty));
            let ms: Vec<QMatrix> = weights
                .chunks(rows * cols / be * bb)
                .take(32)
                .map(|d| QMatrix::new(ty, rows, cols, d))
                .collect();
            let users: Vec<Vec<u32>> = (0..ms.len())
                .map(|m| {
                    let n = 40 + (m * 97) % 241;
                    (0..n).map(|i| ((i * 131 + m * 7) % 1302) as u32).collect()
                })
                .collect();
            let x = vec![0.5f32; cols];
            let xs = vec![x.as_slice(); 1302];
            let run = || v.matmul_users(&ms, &xs, &users).expect("gpu");
            run();
            let best = (0..3)
                .map(|_| {
                    let t = Instant::now();
                    run();
                    t.elapsed().as_secs_f64()
                })
                .fold(f64::MAX, f64::min);
            let pairs: usize = users.iter().map(Vec::len).sum();
            println!(
                "lanes {lanes:<2} tile {tile} {:<6} experts {:7.1} GMAC/s {:8.2} ms",
                format!("{ty:?}"),
                (pairs * rows * cols) as f64 / best / 1e9,
                best * 1e3
            );
        }
    }
    // Attention with gpt-oss-like heads: a prompt, and one token after it, with
    // every key and with a window of 128.
    for (t, pos) in [(1300usize, 0usize), (1, 1299)] {
        for window in [0usize, 128] {
            let Some(s) = v.bench_attention(t, pos, window) else {
                println!("attention: did not run");
                continue;
            };
            // Keys each query reads, on average.
            let keys: usize = (pos..pos + t)
                .map(|p| {
                    if window > 0 {
                        (p + 1).min(window)
                    } else {
                        p + 1
                    }
                })
                .sum();
            println!(
                "attention queries {t:<4} window {window:<3} {:7.1} GMAC/s {:8.2} ms",
                (keys * 64 * 64 * 2) as f64 / s / 1e9,
                s * 1e3
            );
        }
    }
}
