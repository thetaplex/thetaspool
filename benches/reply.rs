//! The weight products of one gpt-oss reply token, with the reply's code and
//! the thread team: `cargo bench --bench reply`. Random weights, different for
//! every layer, so each pass reads about 2.6 GB of them from RAM. After each
//! pass, the same head split in two planes: the full logits, and the greedy
//! pick on an input whose best row stands as far out as in a model. Then whole
//! passes of 1 to 4 tokens, routed to 4 of 32 experts at random, or each token
//! sharing 2 of the 4 with the one before.
//! Env knobs: PASSES (default 20), THREADS (default all), TEAM (default
//! THREADS). With QWEN4 set, the Qwen4 mode of `qwen4/mod.rs` instead; with
//! ATTENTION set, the attention mode of `attention/mod.rs`.
use std::io;
use std::sync::Arc;
use std::time::Instant;
use thetaspool::experts::{Expert, Pending};
use thetaspool::gguf::GgmlType;
use thetaspool::model::bench_moe;
use thetaspool::quant::{QMatrix, SplitHead};
use thetaspool::team;

mod attention;
mod qwen4;

const LAYERS: usize = 24;
const D: usize = 2880;
/// Attention head outputs together.
const ATTN: usize = 4096;
const KV: usize = 512;
const EXPERTS: usize = 4;
const ROUTING: [f32; EXPERTS] = [0.4, 0.3, 0.2, 0.1];
const VOCAB: usize = 201_088;

/// Bytes of a `rows` x `cols` matrix of random `ty` blocks with finite scales.
fn weights(ty: GgmlType, rows: usize, cols: usize, seed: u64) -> Vec<u8> {
    let (be, bb) = ty.block().unwrap();
    let mut data = vec![0u8; rows * cols / be * bb];
    let mut s = seed * 2 + 1;
    for word in data.chunks_mut(8) {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        word.copy_from_slice(&s.to_le_bytes()[..word.len()]);
    }
    for block in data.chunks_mut(bb) {
        match ty {
            GgmlType::MXFP4 => block[0] = 120 + block[0] % 10,
            _ => block[1] &= 0x3b,
        }
    }
    data
}

fn vector(n: usize, step: f32) -> Vec<f32> {
    (0..n).map(|i| (i as f32 * step).sin()).collect()
}

#[cfg(windows)]
fn free_bytes() -> Option<u64> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut m = MEMORYSTATUSEX {
        dwLength: size_of::<MEMORYSTATUSEX>() as u32,
        ..Default::default()
    };
    // SAFETY: `m` is writable and says its own size.
    (unsafe { GlobalMemoryStatusEx(&mut m) } != 0).then_some(m.ullAvailPhys)
}

#[cfg(not(windows))]
fn free_bytes() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let line = text.lines().find(|l| l.starts_with("MemAvailable:"))?;
    let kib: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kib * 1024)
}

/// One layer's weights: q, k, v, the attention output and the routed experts.
struct Layer {
    qkv: [Vec<u8>; 3],
    out: Vec<u8>,
    experts: Vec<Arc<Expert>>,
}

/// Which tokens of a pass of `tokens` go to each distinct expert of `layer`:
/// 4 of 32 each, at random, or with `shared` of the token before among them.
fn routed(layer: usize, tokens: usize, shared: usize) -> Vec<Vec<usize>> {
    let mut s = (layer as u64 + 1) * 0x9E37_79B9_7F4A_7C15;
    let mut pick = |n: usize| {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 20) as usize % n
    };
    let mut experts: Vec<(usize, Vec<usize>)> = vec![];
    let mut last: Vec<usize> = vec![];
    for t in 0..tokens {
        let mut mine: Vec<usize> = last.iter().take(shared).copied().collect();
        while mine.len() < EXPERTS {
            let e = pick(32);
            if !mine.contains(&e) && (shared == 0 || !last.contains(&e)) {
                mine.push(e);
            }
        }
        for &e in &mine {
            match experts.iter_mut().find(|x| x.0 == e) {
                Some(x) => x.1.push(t),
                None => experts.push((e, vec![t])),
            }
        }
        last = mine;
    }
    experts.into_iter().map(|x| x.1).collect()
}

/// The weight products of one pass of `xs` through all layers and the head.
fn pass(
    layers: &[Layer],
    split: &SplitHead,
    xs: &[&[f32]],
    contexts: &[&[f32]],
    routes: &[Vec<Vec<usize>>],
    bias: &[f32],
) -> io::Result<()> {
    let q8 = GgmlType::Q8_0;
    let pool: Vec<&Arc<Expert>> = layers.iter().flat_map(|l| &l.experts).collect();
    for (l, (layer, users)) in layers.iter().zip(routes).enumerate() {
        let jobs: Vec<(QMatrix, &[&[f32]])> = [ATTN, KV, KV]
            .iter()
            .zip(&layer.qkv)
            .map(|(&rows, data)| (QMatrix::new(q8, rows, D, data), xs))
            .collect();
        std::hint::black_box(QMatrix::matmuls(&jobs));
        let out = QMatrix::new(q8, D, ATTN, &layer.out);
        std::hint::black_box(QMatrix::matmuls(&[(out, contexts)]));
        // Other weights than the last layer's, so that they come from RAM.
        let experts: Vec<Pending> = (0..users.len())
            .map(|i| Pending::loaded(pool[(l * 13 + i) % pool.len()].clone()))
            .collect();
        let biases = [bias; 3];
        std::hint::black_box(bench_moe(&experts, xs, users, biases, &ROUTING)?);
    }
    std::hint::black_box(split.top_many(xs, &[]));
    Ok(())
}

const STEPS: [&str; 4] = ["attn qkv", "attn output", "experts", "head"];

/// An input whose best row of the head is about nine standard deviations above
/// the rest, as gpt-oss's are: `noise`, turned a little towards that row.
fn standing_out(head: &QMatrix, noise: &[f32]) -> Vec<f32> {
    let unit = |v: &[f32]| {
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        v.iter().map(|x| x / norm).collect::<Vec<f32>>()
    };
    let (row, noise) = (unit(&head.row(12_345)), unit(noise));
    let towards = 9.0 / (head.cols as f32).sqrt();
    row.iter()
        .zip(&noise)
        .map(|(r, n)| towards * r + (1.0 - towards * towards).sqrt() * n)
        .collect()
}

fn main() -> io::Result<()> {
    // `cargo test --benches` builds and runs this: it does nothing there.
    if !std::env::args().any(|a| a == "--bench") {
        return Ok(());
    }
    let number = |name: &str| std::env::var(name).ok().and_then(|v| v.parse().ok());
    let threads = number("THREADS")
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(4, |n| n.get()));
    let size: usize = number("TEAM").unwrap_or(threads);
    let passes: usize = number("PASSES").unwrap_or(20).max(10);
    if free_bytes().is_some_and(|free| free < 5 << 30) {
        eprintln!("needs 5 GB of free memory");
        std::process::exit(1);
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build_global()
        .expect("the first use of rayon");
    if std::env::var_os("ATTENTION").is_some() {
        attention::run(size, number("PASSES").unwrap_or(10));
        return Ok(());
    }
    if std::env::var_os("QWEN4").is_some() {
        // SAFETY: no other thread reads the environment yet.
        unsafe { std::env::set_var("THETASPOOL_PROFILE", "1") };
        return qwen4::run(number("PASSES").unwrap_or(24));
    }

    let q8 = GgmlType::Q8_0;
    let layers: Vec<Layer> = (0..LAYERS)
        .map(|l| {
            let seed = (l as u64) << 8;
            Layer {
                qkv: [ATTN, KV, KV].map(|rows| weights(q8, rows, D, seed + rows as u64)),
                out: weights(q8, D, ATTN, seed + 1),
                experts: (0..EXPERTS)
                    .map(|e| {
                        let parts = [0, 1, 2].map(|i| {
                            weights(GgmlType::MXFP4, D, D, seed + (10 + 3 * e + i) as u64)
                        });
                        let shapes = [(D, D); 3];
                        Arc::new(Expert::in_memory(GgmlType::MXFP4, shapes, parts))
                    })
                    .collect(),
            }
        })
        .collect();
    let mut head = weights(q8, VOCAB, D, 7);
    // One scale: a head's rows are of much the same size.
    for block in head.chunks_mut(34) {
        block[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
    }
    let (x, context) = (vector(D, 0.37), vector(ATTN, 0.11));
    let split = SplitHead::new(&QMatrix::new(q8, VOCAB, D, &head)).expect("Q8_0");
    let clear = standing_out(&QMatrix::new(q8, VOCAB, D, &head), &x);
    let bias = vector(32 * D, 0.23);

    let bytes: [usize; 4] = [
        layers.iter().flat_map(|l| &l.qkv).map(Vec::len).sum(),
        layers.iter().map(|l| l.out.len()).sum(),
        LAYERS * EXPERTS * 3 * D * D / 32 * 17,
        head.len(),
    ];
    let mut times: Vec<[f64; 8]> = vec![];
    let mut y = vec![0.0; D];
    let mut logits = vec![0.0; VOCAB];
    let _team = team::enter_sized(size);
    // The first pass is not counted.
    for pass in 0..=passes {
        let mut t = [0.0; 8];
        let start = Instant::now();
        for layer in &layers {
            let at = Instant::now();
            let jobs: Vec<(QMatrix, &[f32])> = [ATTN, KV, KV]
                .iter()
                .zip(&layer.qkv)
                .map(|(&rows, data)| (QMatrix::new(q8, rows, D, data), x.as_slice()))
                .collect();
            std::hint::black_box(QMatrix::matvecs(&jobs));
            t[0] += at.elapsed().as_secs_f64();
            let at = Instant::now();
            QMatrix::new(q8, D, ATTN, &layer.out).matvec(&context, &mut y);
            std::hint::black_box(&y);
            t[1] += at.elapsed().as_secs_f64();
            let at = Instant::now();
            let biases = [bias.as_slice(); 3];
            let experts: Vec<Pending> = (layer.experts.iter().cloned())
                .map(Pending::loaded)
                .collect();
            let users = vec![vec![0]; EXPERTS];
            let moe = bench_moe(&experts, &[&x], &users, biases, &ROUTING)?;
            std::hint::black_box(moe);
            t[2] += at.elapsed().as_secs_f64();
        }
        let at = Instant::now();
        QMatrix::new(q8, VOCAB, D, &head).matvec(&x, &mut logits);
        std::hint::black_box(&logits);
        t[3] = at.elapsed().as_secs_f64();
        t[4] = start.elapsed().as_secs_f64();
        t[5] = t[4] - t[..4].iter().sum::<f64>();
        let at = Instant::now();
        std::hint::black_box(split.full(&x));
        t[6] = at.elapsed().as_secs_f64();
        let at = Instant::now();
        std::hint::black_box(split.top(&clear, &[]));
        t[7] = at.elapsed().as_secs_f64();
        if pass > 0 {
            times.push(t);
        }
    }

    println!("{threads} threads, team of {size}, {passes} passes");
    println!("step           best ms   GB/s  median ms   GB/s");
    let total: usize = bytes.iter().sum();
    let rows = STEPS
        .iter()
        .copied()
        .zip(bytes.map(Some))
        .chain([("whole pass", Some(total)), ("between steps", None)])
        // The split head, its GB/s over the whole head's bytes.
        .chain([
            ("split: full", Some(bytes[3])),
            ("split: greedy", Some(bytes[3])),
        ]);
    for (i, (name, bytes)) in rows.enumerate() {
        let mut v: Vec<f64> = times.iter().map(|t| t[i]).collect();
        v.sort_by(f64::total_cmp);
        let (best, median) = (v[0], (v[(v.len() - 1) / 2] + v[v.len() / 2]) / 2.0);
        match bytes {
            Some(b) => println!(
                "{name:<13} {:>8.2} {:>6.1} {:>10.2} {:>6.1}",
                best * 1e3,
                b as f64 / best / 1e9,
                median * 1e3,
                b as f64 / median / 1e9,
            ),
            None => println!("{name:<13} {:>8.3} {:>17.3}", best * 1e3, median * 1e3),
        }
    }
    // Passes of several tokens, each kind measured in every round.
    let inputs: Vec<Vec<f32>> = (0..4)
        .map(|t| {
            let head = QMatrix::new(q8, VOCAB, D, &head);
            standing_out(&head, &vector(D, 0.37 + 0.11 * t as f32))
        })
        .collect();
    let inputs: Vec<&[f32]> = inputs.iter().map(Vec::as_slice).collect();
    let contexts: Vec<Vec<f32>> = (0..4)
        .map(|t| vector(ATTN, 0.11 + 0.03 * t as f32))
        .collect();
    let contexts: Vec<&[f32]> = contexts.iter().map(Vec::as_slice).collect();
    let kinds: Vec<(usize, usize, Vec<_>)> = [0, 2]
        .iter()
        .flat_map(|&shared| (1..=4).map(move |t| (shared, t)))
        .map(|(shared, t)| {
            let routes: Vec<_> = (0..LAYERS).map(|l| routed(l, t, shared)).collect();
            (shared, t, routes)
        })
        .collect();
    let mut took: Vec<Vec<f64>> = vec![vec![]; kinds.len()];
    for round in 0..=passes / 2 {
        for ((_, t, routes), took) in kinds.iter().zip(&mut took) {
            let at = Instant::now();
            let (xs, contexts) = (&inputs[..*t], &contexts[..*t]);
            pass(&layers, &split, xs, contexts, routes, &bias)?;
            if round > 0 {
                took.push(at.elapsed().as_secs_f64());
            }
        }
    }
    println!("tokens  routing      experts/layer  best ms  x one  median ms  x one");
    let mut one = (0.0, 0.0);
    for ((shared, t, routes), took) in kinds.iter().zip(&mut took) {
        took.sort_by(f64::total_cmp);
        let (best, median) = (took[0], took[took.len() / 2]);
        if *t == 1 {
            one = (best, median);
        }
        let experts = routes.iter().map(Vec::len).sum::<usize>() as f64 / LAYERS as f64;
        println!(
            "{t:>6}  {:<11} {experts:>14.1} {:>8.1} {:>6.2} {:>10.1} {:>6.2}",
            if *shared == 0 { "random" } else { "50% shared" },
            best * 1e3,
            best / one.0,
            median * 1e3,
            median / one.1,
        );
    }

    let survivors = split.survivors(&clear, &[]);
    println!("greedy: {survivors} of {VOCAB} rows computed in full");
    let mut y = vec![0.0; VOCAB];
    QMatrix::new(q8, VOCAB, D, &head).matvec(&clear, &mut y);
    let best = y.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1));
    assert_eq!(split.top(&clear, &[]), best.map(|(r, _)| r as u32));
    Ok(())
}
