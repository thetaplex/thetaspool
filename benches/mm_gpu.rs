//! GPU batched matmul throughput: `cargo bench --bench mm_gpu` (macOS).
//! Random blocks; measures speed only.
#[cfg(target_os = "macos")]
fn main() {
    use std::time::Instant;
    use thetaspool::gguf::GgmlType;
    use thetaspool::quant::QMatrix;
    let g = thetaspool::metal::Gpu::new().expect("no Metal GPU");
    let (rows, cols, ntok) = (2880usize, 3072usize, 512usize);
    for ty in [
        GgmlType::MXFP4,
        GgmlType::Q8_0,
        GgmlType::Q4K,
        GgmlType::Q6K,
    ] {
        let (be, bb) = ty.block().unwrap();
        let mut data = vec![0u8; rows * cols / be * bb];
        let mut s = 1u32;
        for b in data.iter_mut() {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            *b = (s >> 24) as u8;
        }
        // Small finite f16 scales (and E8M0 near 1 for MXFP4).
        for blk in data.chunks_mut(bb) {
            if ty == GgmlType::MXFP4 {
                blk[0] = 120 + blk[0] % 8;
            } else {
                blk[1] &= 0x3b;
                blk[bb - 1] &= 0x3b;
                if bb > 2 {
                    blk[3] &= 0x3b;
                }
            }
        }
        let m = QMatrix::new(ty, rows, cols, &data);
        let w = g.wrap_matrix(&m);
        let xs: Vec<Vec<f32>> = (0..ntok)
            .map(|t| {
                (0..cols)
                    .map(|i| ((i * 7 + t) as f32 * 0.37).sin())
                    .collect()
            })
            .collect();
        let x = g.upload(&xs);
        let y = g.buf(ntok * rows * 4);
        let run = |n: usize| {
            let mut b = g.batch();
            for _ in 0..n {
                b.matmul(&m, &w, x.at(0), None, ntok, y.at(0));
            }
            b.run();
        };
        run(2);
        let n = 20;
        let t = Instant::now();
        run(n);
        let dt = t.elapsed().as_secs_f64() / n as f64;
        println!(
            "{ty:?} {rows}x{cols}, {ntok} tokens: {:.3} ms, {:.2} TFLOPS",
            dt * 1e3,
            2.0 * (rows * cols * ntok) as f64 / dt / 1e12
        );
    }
}

#[cfg(not(target_os = "macos"))]
fn main() {}
