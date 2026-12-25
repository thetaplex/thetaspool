//! Kernel throughput: `cargo bench --bench matvec`. Random blocks; measures speed only.
//! Env knobs: ROWS (default 4096), COLS (default 2048, a multiple of 256),
//! TYPE (default all types; a Debug name such as MXFP4, ignoring case).
use std::time::Instant;
use thetaspool::gguf::GgmlType;
use thetaspool::quant::QMatrix;

fn main() {
    // ROWS=256 keeps the matrix in cache, to see the kernel's own ceiling.
    let rows: usize = std::env::var("ROWS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4096);
    let cols: usize = std::env::var("COLS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2048);
    assert!(
        cols > 0 && cols.is_multiple_of(256),
        "COLS must be a multiple of 256, got {cols}"
    );
    let all = [
        GgmlType::Q8_0,
        GgmlType::Q4K,
        GgmlType::IQ4NL,
        GgmlType::MXFP4,
        GgmlType::Q6K,
        GgmlType::BF16,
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
        // Keep f16 scales small and finite: clear the top bits of every block's first bytes.
        for blk in data.chunks_mut(bb) {
            match ty {
                GgmlType::MXFP4 => blk[0] = 120 + blk[0] % 10,
                GgmlType::Q6K => blk[209] &= 0x3b,
                _ => {
                    blk[1] &= 0x3b;
                    if bb > 2 {
                        blk[3] &= 0x3b;
                    }
                }
            }
        }
        let m = QMatrix::new(ty, rows, cols, &data);
        let x: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.37).sin()).collect();
        let mut y = vec![0.0; rows];
        m.matvec(&x, &mut y);
        // Best of 10 rounds: a busy machine only ever makes a round slower.
        let dt = (0..10)
            .map(|_| {
                let t = Instant::now();
                for _ in 0..20 {
                    m.matvec(&x, &mut y);
                }
                t.elapsed().as_secs_f64() / 20.0
            })
            .fold(f64::MAX, f64::min);
        println!(
            "{ty:?}: {:.2} ms per {rows}x{cols} matvec, {:.1} GB/s of weights",
            dt * 1e3,
            data.len() as f64 / dt / 1e9
        );
        let xs = vec![x.clone(); 64];
        m.matmul(&xs);
        let dt = (0..5)
            .map(|_| {
                let t = Instant::now();
                m.matmul(&xs);
                t.elapsed().as_secs_f64() / 64.0
            })
            .fold(f64::MAX, f64::min);
        println!("{ty:?}: {:.3} ms per token in a batch of 64", dt * 1e3);
    }
}
