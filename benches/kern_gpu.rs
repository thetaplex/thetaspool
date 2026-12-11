//! Single-token GPU kernel timings: `cargo bench --bench kern_gpu` (macOS).
#[cfg(target_os = "macos")]
fn main() {
    use std::time::Instant;
    use thetaspool::gguf::GgmlType;
    use thetaspool::quant::QMatrix;
    let g = thetaspool::metal::Gpu::new().expect("no Metal GPU");
    let time = |name: &str, f: &dyn Fn(&mut thetaspool::metal::Batch)| {
        let n = 400;
        let run = |n: usize| {
            let mut b = g.batch();
            for _ in 0..n {
                f(&mut b);
                b.barrier();
            }
            b.run();
        };
        run(20);
        let t = Instant::now();
        run(n);
        println!(
            "{name:<28} {:7.1} us",
            t.elapsed().as_secs_f64() / n as f64 * 1e6
        );
    };
    let mat = |ty: GgmlType, rows: usize, cols: usize| {
        let (be, bb) = ty.block().unwrap();
        let mut data = vec![0u8; rows * cols / be * bb];
        let mut s = 1u32;
        for b in data.iter_mut() {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            *b = (s >> 24) as u8;
        }
        for blk in data.chunks_mut(bb) {
            blk[1] &= 0x3b;
            blk[bb - 1] &= 0x3b;
            if bb > 2 {
                blk[3] &= 0x3b;
            }
        }
        data
    };
    for (ty, rows, cols) in [
        (GgmlType::Q8_0, 260, 8192),
        (GgmlType::Q8_0, 12288, 2048),
        (GgmlType::Q8_0, 8192, 2048),
        (GgmlType::Q8_0, 2048, 4096),
        (GgmlType::Q8_0, 512, 2048),
        (GgmlType::BF16, 260, 8192),
        (GgmlType::BF16, 8192, 256),
        (GgmlType::Q8_0, 2048, 512),
        (GgmlType::F32, 256, 2048),
        (GgmlType::Q8_0, 8192, 256),
        (GgmlType::Q4K, 512, 2048),
        (GgmlType::Q4K, 4096, 2048),
    ] {
        let data = mat(ty, rows, cols);
        // Enough copies to exceed the caches, as in a model's layers.
        let copies = (512 << 20) / data.len() + 1;
        let datas: Vec<Vec<u8>> = (0..copies).map(|_| data.clone()).collect();
        let ms: Vec<QMatrix> = datas
            .iter()
            .map(|d| QMatrix::new(ty, rows, cols, d))
            .collect();
        let ws: Vec<_> = ms.iter().map(|m| g.wrap_matrix(m)).collect();
        let x = g.upload(&[vec![0.5f32; cols]]);
        let y = g.buf(rows * 4);
        let bytes = data.len() as f64;
        let n = copies * 4;
        let pass = |n: usize| {
            let mut b = g.batch();
            for i in 0..n {
                let k = i % copies;
                b.matmul(&ms[k], &ws[k], x.at(0), None, 1, y.at(0));
                b.barrier();
            }
            b.run();
        };
        pass(copies);
        let t = Instant::now();
        pass(n);
        let dt = t.elapsed().as_secs_f64() / n as f64;
        println!(
            "mv {ty:?} {rows}x{cols}: {:7.1} us, {:.0} GB/s",
            dt * 1e6,
            bytes / dt / 1e9
        );
    }
    let (d, hc, topk, lr) = (2048usize, 4usize, 8usize, 4usize);
    let h = g.upload(&[vec![0.1f32; hc * d]]);
    let ys = g.upload(&[vec![0.1f32; topk * d]]);
    let dn = g.upload(&[vec![0.1f32; 260]]);
    let nw = g.upload(&[vec![1.0f32; hc * d]]);
    let normed = g.buf(hc * d * 4);
    let mut row = g.buf(topk * 4);
    row.u32s_mut()
        .iter_mut()
        .enumerate()
        .for_each(|(i, r)| *r = i as u32);
    let wt = g.upload(&[vec![0.1f32; topk]]);
    let sg = g.upload(&[vec![0.1f32; 1]]);
    let sh = g.upload(&[vec![0.1f32; d]]);
    for (moe, thr) in [(0u32, 1024usize), (1, 1024), (1, 256)] {
        time(&format!("inject_norm moe {moe} tg {thr}"), &|b| {
            b.call(
                "inject_norm",
                &[
                    h.at(0).into(),
                    ys.at(0).into(),
                    dn.at(0).into(),
                    d.into(),
                    hc.into(),
                    lr.into(),
                    260usize.into(),
                    nw.at(0).into(),
                    normed.at(0).into(),
                    1e-6f32.into(),
                    moe.into(),
                    row.at(0).into(),
                    wt.at(0).into(),
                    sg.at(0).into(),
                    sh.at(0).into(),
                    topk.into(),
                ],
                [hc, 1, 1],
                thr,
            )
        });
    }
    time("empty swiglu 1", &|b| b.swiglu(h.at(0), h.at(0), 1));
}

#[cfg(not(target_os = "macos"))]
fn main() {}
