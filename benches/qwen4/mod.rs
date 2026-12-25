//! `QWEN4=1 cargo bench --bench reply`: whole greedy reply passes of a model
//! with Qwen4-35B-A3B's shapes, types and layer order, and random weights,
//! through [`Model::forward_top`]: the step times are the reply profile's.
//! Unlike the real model it routes over 16 experts a layer, not 256, so that
//! all are in RAM (the router is then cheaper), and its PLE table is small.
//!
//! The weights are written to a file in `target` (4.4 GB), removed at the end.
//! Env knobs: PASSES (default 24), THREADS (default all).

use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::Path;
use std::time::Instant;
use thetaspool::model::{Model, profile_take};

const D: u64 = 2048;
const HC: u64 = 4;
const LOWRANK: u64 = 256;
const LAYERS: u64 = 40;
const VOCAB: u64 = 248_320;
const EXPERTS: u64 = 16;
const FF: u64 = 512;
const NK: u64 = 16;
const NV: u64 = 32;
const DK: u64 = 128;
const HEADS: u64 = 16;
const KV: u64 = 2;
const HD: u64 = 256;
const PLE_HEAD: u64 = 128;
const PLE_VOCAB: u64 = 1009;

const F32: u32 = 0;
const Q8_0: u32 = 8;
const Q4K: u32 = 12;
const IQ4NL: u32 = 20;
const BF16: u32 = 30;

enum Meta {
    U32(u32),
    F32(f32),
    Str(&'static str),
    U64s(Vec<u64>),
    Bools(Vec<bool>),
}

struct Tensor {
    name: String,
    dims: Vec<u64>,
    ty: u32,
}

impl Tensor {
    fn bytes(&self) -> u64 {
        let n: u64 = self.dims.iter().product();
        match self.ty {
            F32 => n * 4,
            BF16 => n * 2,
            Q8_0 => n / 32 * 34,
            Q4K => n / 256 * 144,
            _ => n / 32 * 18,
        }
    }
}

fn next(s: &mut u64) -> u64 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    *s
}

/// Random bytes of `t`, scaled so that a product with a vector of unit RMS
/// comes out near unit RMS too.
fn fill(t: &Tensor, out: &mut [u8], seed: &mut u64) {
    let cols = t.dims[0] as f32;
    // A uniform value in [-1, 1).
    let unit = |s: &mut u64| (next(s) >> 40) as f32 / (1u64 << 23) as f32 - 1.0;
    let f16 = |v: f32| {
        // Round down to a power of two.
        let e = (v.log2().floor() as i32).clamp(-14, 15);
        (((e + 15) as u16) << 10).to_le_bytes()
    };
    let spread = (3.0 / cols).sqrt();
    let mut random = |out: &mut [u8]| {
        for word in out.chunks_mut(8) {
            word.copy_from_slice(&next(seed).to_le_bytes()[..word.len()]);
        }
    };
    match t.ty {
        // Norm weights are ones; other vectors and matrices random.
        F32 if t.name.contains("norm") => {
            out.chunks_exact_mut(4)
                .for_each(|o| o.copy_from_slice(&1f32.to_le_bytes()));
        }
        F32 => out
            .chunks_exact_mut(4)
            .for_each(|o| o.copy_from_slice(&(unit(seed) * spread).to_le_bytes())),
        BF16 => out.chunks_exact_mut(2).for_each(|o| {
            let v = (unit(seed) * spread).to_bits();
            o.copy_from_slice(&((v >> 16) as u16).to_le_bytes());
        }),
        Q8_0 => {
            random(out);
            let d = f16(spread / 90.0);
            out.chunks_exact_mut(34)
                .for_each(|b| b[..2].copy_from_slice(&d));
        }
        Q4K => {
            random(out);
            // Weights are scale * nibble - min: small, around zero.
            let (d, min) = (f16(spread / 256.0), f16(spread / 32.0));
            for b in out.chunks_exact_mut(144) {
                b[..2].copy_from_slice(&d);
                b[2..4].copy_from_slice(&min);
            }
        }
        _ => {
            random(out);
            let d = f16(1.0 / 256.0);
            out.chunks_exact_mut(18)
                .for_each(|b| b[..2].copy_from_slice(&d));
        }
    }
}

fn tensors() -> Vec<Tensor> {
    let mut t: Vec<Tensor> = vec![];
    let mut add = |name: String, dims: &[u64], ty: u32| {
        t.push(Tensor {
            name,
            dims: dims.to_vec(),
            ty,
        });
    };
    let hcd = HC * D;
    let qkv = 2 * NK * DK + NV * DK;
    add("token_embd.weight".into(), &[D, VOCAB], Q8_0);
    add("output.weight".into(), &[D, VOCAB], Q8_0);
    add("output_hc_norm.weight".into(), &[hcd], F32);
    add("output_hc_down.weight".into(), &[hcd, LOWRANK], BF16);
    add("output_hc_up.weight".into(), &[LOWRANK, hcd], BF16);
    add(
        "per_layer_token_embd.weight".into(),
        &[PLE_HEAD, 16 * PLE_VOCAB],
        IQ4NL,
    );
    for l in 0..LAYERS {
        let p = |n: &str| format!("blk.{l}.{n}");
        for (m, ty) in [("attn", Q8_0), ("ffn", BF16)] {
            add(p(&format!("hc_{m}_norm.weight")), &[hcd], F32);
            add(
                p(&format!("hc_{m}_down_inject.weight")),
                &[hcd, LOWRANK + HC],
                ty,
            );
            add(p(&format!("hc_{m}_up.weight")), &[LOWRANK, hcd], ty);
        }
        if l == 1 {
            add(p("ple_key.weight"), &[D, HC * D], Q8_0);
            add(p("ple_value.weight"), &[D, D], Q8_0);
            add(p("ple_conv1d.weight"), &[4, HC * D], BF16);
            for n in ["ple_norm_conv", "ple_norm_key", "ple_norm_query"] {
                add(p(&format!("{n}.weight")), &[HC * D], F32);
            }
        }
        if l % 4 == 3 {
            add(p("attn_q.weight"), &[D, 2 * HEADS * HD], Q8_0);
            add(p("attn_k.weight"), &[D, KV * HD], Q8_0);
            add(p("attn_v.weight"), &[D, KV * HD], Q8_0);
            add(p("attn_output.weight"), &[HEADS * HD, D], Q8_0);
            add(p("attn_q_norm.weight"), &[HD], F32);
            add(p("attn_k_norm.weight"), &[HD], F32);
            add(p("indexer.q_proj.weight"), &[D, 4 * 128], BF16);
            add(p("indexer.k_proj.weight"), &[D, 128], BF16);
            add(p("indexer.q_norm.weight"), &[128], F32);
            add(p("indexer.k_norm.weight"), &[128], F32);
        } else {
            add(p("attn_qkv_gate.weight"), &[D, qkv + NV * DK], Q8_0);
            add(p("ssm_beta_alpha.weight"), &[D, 2 * NV], BF16);
            add(p("ssm_conv1d.weight"), &[4, qkv], F32);
            add(p("ssm_dt.bias"), &[NV], F32);
            add(p("ssm_a"), &[NV], F32);
            add(p("ssm_norm.weight"), &[DK], F32);
            add(p("ssm_out.weight"), &[NV * DK, D], Q8_0);
        }
        add(p("ffn_gate_inp.weight"), &[D, EXPERTS], F32);
        add(p("ffn_gate_exps.weight"), &[D, FF, EXPERTS], Q4K);
        add(p("ffn_up_exps.weight"), &[D, FF, EXPERTS], Q4K);
        add(p("ffn_down_exps.weight"), &[FF, D, EXPERTS], Q4K);
        add(p("ffn_gate_inp_shexp.weight"), &[D], F32);
        add(p("ffn_gate_shexp.weight"), &[D, FF], Q8_0);
        add(p("ffn_up_shexp.weight"), &[D, FF], Q8_0);
        add(p("ffn_down_shexp.weight"), &[FF, D], Q8_0);
    }
    t
}

fn meta() -> Vec<(&'static str, Meta)> {
    use Meta::*;
    let u = |v: u64| U32(v as u32);
    let recurrent = (0..LAYERS).map(|l| l % 4 != 3).collect();
    let ratios = (0..LAYERS)
        .map(|l| if l % 4 == 3 { 4 } else { 0 })
        .collect();
    let heads = 16;
    let mut m = vec![("general.architecture", Str("qwen4exp"))];
    for (k, v) in [
        ("block_count", u(LAYERS)),
        ("embedding_length", u(D)),
        ("attention.head_count", u(HEADS)),
        ("attention.head_count_kv", u(KV)),
        ("attention.key_length", u(HD)),
        ("attention.layer_norm_rms_epsilon", F32(1e-6)),
        ("rope.dimension_count", u(64)),
        ("rope.freq_base", F32(1e7)),
        ("expert_count", u(EXPERTS)),
        ("expert_used_count", u(8)),
        ("expert_feed_forward_length", u(FF)),
        ("ssm.group_count", u(NK)),
        ("ssm.time_step_rank", u(NV)),
        ("ssm.state_size", u(DK)),
        ("ssm.conv_kernel", u(4)),
        ("attention.recurrent_layers", Bools(recurrent)),
        ("hyper_connection.count", u(HC)),
        ("hyper_connection.low_rank", u(LOWRANK)),
        ("attention.indexer.head_count", u(4)),
        ("attention.indexer.key_length", u(128)),
        ("attention.indexer.top_k", u(2048)),
        ("attention.compress_ratios", U64s(ratios)),
        ("ple.ngram_size", u(3)),
        ("ple.heads_per_ngram", u(8)),
        ("embedding_length_per_layer_input", u(PLE_HEAD)),
        ("ple.layers", U64s(vec![1])),
        ("ple.conv_kernel", u(4)),
        ("ple.eos_token_id", u(248_044)),
        ("ple.head_vocab_sizes", U64s(vec![PLE_VOCAB; heads])),
        (
            "ple.head_offsets",
            U64s((0..heads as u64).map(|i| i * PLE_VOCAB).collect()),
        ),
        (
            "ple.layer_multipliers",
            U64s(vec![23703573157769, 20109073645365, 8052911324071]),
        ),
    ] {
        // Leaked once, for the writer's `&str` keys.
        m.push((&*format!("qwen4exp.{k}").leak(), v));
    }
    m
}

fn write(path: &Path) -> io::Result<()> {
    let mut head: Vec<u8> = vec![];
    let s = |b: &mut Vec<u8>, x: &str| {
        b.extend((x.len() as u64).to_le_bytes());
        b.extend(x.as_bytes());
    };
    let (meta, tensors) = (meta(), tensors());
    head.extend(b"GGUF");
    head.extend(3u32.to_le_bytes());
    head.extend((tensors.len() as u64).to_le_bytes());
    head.extend((meta.len() as u64).to_le_bytes());
    for (k, v) in &meta {
        s(&mut head, k);
        match v {
            Meta::U32(x) => {
                head.extend(4u32.to_le_bytes());
                head.extend(x.to_le_bytes());
            }
            Meta::F32(x) => {
                head.extend(6u32.to_le_bytes());
                head.extend(x.to_le_bytes());
            }
            Meta::Str(x) => {
                head.extend(8u32.to_le_bytes());
                s(&mut head, x);
            }
            Meta::U64s(a) => {
                head.extend(9u32.to_le_bytes());
                head.extend(10u32.to_le_bytes());
                head.extend((a.len() as u64).to_le_bytes());
                a.iter().for_each(|x| head.extend(x.to_le_bytes()));
            }
            Meta::Bools(a) => {
                head.extend(9u32.to_le_bytes());
                head.extend(7u32.to_le_bytes());
                head.extend((a.len() as u64).to_le_bytes());
                a.iter().for_each(|&x| head.push(x as u8));
            }
        }
    }
    let mut off = 0u64;
    for t in &tensors {
        s(&mut head, &t.name);
        head.extend((t.dims.len() as u32).to_le_bytes());
        t.dims.iter().for_each(|d| head.extend(d.to_le_bytes()));
        head.extend(t.ty.to_le_bytes());
        head.extend(off.to_le_bytes());
        off += t.bytes().next_multiple_of(32);
    }
    head.resize(head.len().next_multiple_of(32), 0);
    let mut f = BufWriter::with_capacity(1 << 22, File::create(path)?);
    f.write_all(&head)?;
    let mut seed = 0x9E37_79B9_7F4A_7C15;
    let mut data = vec![];
    for t in &tensors {
        data.clear();
        data.resize(t.bytes() as usize, 0);
        fill(t, &mut data, &mut seed);
        data.resize(data.len().next_multiple_of(32), 0);
        f.write_all(&data)?;
    }
    f.into_inner()?.sync_all()
}

/// Profile labels, in the order of a layer, and the bytes a reply token reads
/// for each step where that bounds it (weights, and the 2 MB of state read and
/// written per DeltaNet layer).
fn floors() -> Vec<(&'static str, Option<u64>)> {
    let t = tensors();
    let sum = |names: &[&str]| -> u64 {
        t.iter()
            .filter(|t| names.iter().any(|n| t.name.contains(n)))
            .map(Tensor::bytes)
            .sum()
    };
    // 8 of the experts of each layer, and the shared one, which runs in their
    // fork-joins: "shared expert" is then zero.
    let experts = sum(&["_exps."]) * 8 / EXPERTS + sum(&["_shexp.weight"]);
    let linear = (0..LAYERS).filter(|l| l % 4 != 3).count() as u64;
    let state = linear * NV * DK * DK * 4;
    vec![
        ("ple", None),
        ("hyper", Some(sum(&[".hc_attn", ".hc_ffn", "output_hc"]))),
        (". hyper norm", None),
        (
            ". hyper down",
            Some(sum(&["down_inject", "output_hc_down"])),
        ),
        (
            ". hyper up",
            Some(sum(&["hc_attn_up", "hc_ffn_up", "output_hc_up"])),
        ),
        (". hyper mix", None),
        ("deltanet", None),
        (
            ". delta qkv+beta",
            Some(sum(&["attn_qkv_gate", "ssm_beta_alpha"])),
        ),
        (". delta conv", None),
        (". delta ssm", Some(2 * state)),
        (". delta out", Some(sum(&["ssm_out"]))),
        (
            "attention",
            Some(sum(&[
                ".attn_q.",
                ".attn_k.",
                ".attn_v.",
                "attn_output",
                "indexer",
            ])),
        ),
        ("router", Some(sum(&["ffn_gate_inp.weight"]))),
        ("shared expert", None),
        ("experts", Some(experts)),
        (". expert wait", None),
        (". expert math", Some(experts)),
        ("head", Some(sum(&["output.weight"]))),
    ]
}

pub fn run(passes: usize) -> io::Result<()> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/bench-qwen4.gguf");
    let written = Instant::now();
    write(&path)?;
    eprintln!(
        "weights written in {:.0} s",
        written.elapsed().as_secs_f64()
    );
    let result = measure(&path, passes);
    std::fs::remove_file(&path)?;
    result
}

fn measure(path: &Path, passes: usize) -> io::Result<()> {
    let mut m = Model::open(path, None, 0, 16)?;
    m.force_cpu();
    // Every expert is in RAM: nothing to read ahead.
    m.early.on = false;
    m.split_head().expect("a Q8_0 head on x86-64");
    m.g.copy_trunk()?;
    let total = m.experts.total_bytes();
    m.experts.set_budget(total);
    m.experts.prefetch_all();
    // Let every expert arrive.
    for l in 0..LAYERS as usize {
        m.experts
            .get(l, &(0..EXPERTS as usize).collect::<Vec<_>>())?;
    }
    let mut st = m.new_state();
    let mut token = 1234;
    let mut times = vec![];
    let mut steps: Vec<Vec<(&str, f64, u64)>> = vec![];
    // The first passes are not counted.
    for pass in 0..passes + 4 {
        profile_take();
        let at = Instant::now();
        m.forward_top(&mut st, token, &[])?;
        let took = at.elapsed().as_secs_f64();
        // Tokens that do not depend on the arithmetic.
        token = (1000 + 7919 * pass as u32) % VOCAB as u32;
        if pass >= 4 {
            times.push(took);
            steps.push(profile_take());
        }
    }
    let median = |mut v: Vec<f64>| {
        v.sort_by(f64::total_cmp);
        (v[(v.len() - 1) / 2] + v[v.len() / 2]) / 2.0
    };
    let best = times.iter().copied().fold(f64::INFINITY, f64::min);
    println!(
        "qwen4, {} threads, {passes} passes: whole pass median {:.1} ms, best {:.1} ms",
        rayon::current_num_threads(),
        median(times) * 1e3,
        best * 1e3
    );
    println!("step               median ms   floor ms at 35 GB/s");
    for (name, bytes) in floors() {
        let ms: Vec<f64> = steps
            .iter()
            .map(|s| s.iter().find(|e| e.0 == name).map_or(0.0, |e| e.1))
            .collect();
        let floor = bytes.map_or(String::new(), |b| format!("{:.1}", b as f64 / 35e9 * 1e3));
        println!("{name:<18} {:>9.2} {floor:>10}", median(ms) * 1e3);
    }
    Ok(())
}
