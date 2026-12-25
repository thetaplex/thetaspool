//! CPU attention of one layer: `ATTENTION=1 cargo bench --bench reply`.
//! Passes of one token and of a batch at 500, 2,500 and 8,000 positions, in
//! the shapes of gpt-oss (a layer that sees everything and a sliding one) and
//! Qwen4 (past 2,048 positions it reads 2,048 keys). Each one-token pass reads
//! another layer's caches, so that they come from RAM. GB/s counts the keys
//! and values a token attends to, once each.

use super::vector;
use std::time::Instant;
use thetaspool::model::bench_attention;
use thetaspool::team;

const LAYERS: usize = 8;
const BATCH: usize = 64;

struct Shape {
    name: &'static str,
    heads: (usize, usize, usize),
    window: usize,
    top: usize,
    sinks: bool,
}

const SHAPES: [Shape; 3] = [
    Shape {
        name: "gpt-oss",
        heads: (8, 8, 64),
        window: 0,
        top: 0,
        sinks: true,
    },
    Shape {
        name: "gpt-oss swa",
        heads: (8, 8, 64),
        window: 128,
        top: 0,
        sinks: true,
    },
    Shape {
        name: "qwen4",
        heads: (2, 8, 256),
        window: 0,
        top: 2048,
        sinks: false,
    },
];

pub fn run(size: usize, passes: usize) {
    let _team = team::enter_sized(size);
    println!("team of {size}, {passes} passes, median ms");
    println!("shape        positions  tokens       ms    GB/s");
    for s in &SHAPES {
        let (nkv, group, hd) = s.heads;
        for positions in [500, 2500, 8000] {
            let values = positions * nkv * hd;
            let caches: Vec<[Vec<f32>; 2]> = (0..LAYERS)
                .map(|l| [0.013, 0.017].map(|step| vector(values, step + l as f32 * 1e-4)))
                .collect();
            let q: Vec<Vec<f32>> = (0..BATCH)
                .map(|t| vector(nkv * group * hd, 0.37 + 0.01 * t as f32))
                .collect();
            let q: Vec<&[f32]> = q.iter().map(Vec::as_slice).collect();
            let sink = vector(nkv * group, 0.5);
            let sinks = s.sinks.then_some(sink.as_slice());
            for tokens in [1, BATCH] {
                let pos = positions - tokens;
                let mut took: Vec<f64> = (0..=passes)
                    .map(|pass| {
                        let [k, v] = &caches[pass % LAYERS];
                        let at = Instant::now();
                        std::hint::black_box(bench_attention(
                            s.heads,
                            &q[..tokens],
                            k,
                            v,
                            pos,
                            s.window,
                            s.top,
                            sinks,
                        ));
                        at.elapsed().as_secs_f64()
                    })
                    .skip(1)
                    .collect();
                took.sort_by(f64::total_cmp);
                let median = took[took.len() / 2];
                let read: usize = (pos..positions)
                    .map(|p| match (s.window, s.top) {
                        (0, top) if top > 0 => (p + 1).min(top),
                        (0, _) => p + 1,
                        (w, _) => (p + 1).min(w),
                    })
                    .sum();
                println!(
                    "{:<12} {positions:>9} {tokens:>7} {:>8.2} {:>7.1}",
                    s.name,
                    median * 1e3,
                    (read * nkv * hd * 8) as f64 / median / 1e9
                );
            }
        }
    }
}
