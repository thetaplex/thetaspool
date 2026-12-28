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
    let shapes = [1, 4, 16, 32, 64].map(|l| (l, 1)).into_iter();
    for (lanes, tile) in shapes.chain([1, 4, 16, 64].map(|l| (l, 4))) {
        let v = Vulkan::with_shape(lanes, tile).expect("no Vulkan");
        if (lanes, tile) == (1, 1) {
            println!("{}", v.name());
        }
        for ty in types {
            let (be, bb) = ty.block().unwrap();
            let cols = cols(ty);
            let mut s = 1u32;
            let datas: Vec<&'static [u8]> = (0..MATRICES)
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
                .collect();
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
    }
}
