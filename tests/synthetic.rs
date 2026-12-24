//! End-to-end checks on a tiny random `qwen4exp` model written as GGUF.
//! They test the plumbing (loader, expert streaming, cache, state snapshots);
//! numerical agreement on real weights is checked elsewhere.

use std::io::Write;
use std::path::{Path, PathBuf};
use thetaspool::model::Model;

// Tiny dimensions; layer 3 is full attention, the rest DeltaNet.
const D: u64 = 64; // hidden
const HC: u64 = 2;
const LOWRANK: u64 = 32;
const LAYERS: u64 = 4;
const VOCAB: u64 = 50;
const EXPERTS: u64 = 8;
const FF: u64 = 32;
const NK: u64 = 2;
const NV: u64 = 4;
const DK: u64 = 32;
const HEADS: u64 = 4;
const KV: u64 = 2;
const HD: u64 = 32;
const IDX_HEADS: u64 = 2;
const IDX_DIM: u64 = 32;
const PLE_SIZES: [u64; 4] = [11, 13, 17, 19];

enum Meta {
    U32(u32),
    F32(f32),
    Str(&'static str),
    ArrU32(Vec<u32>),
    ArrBool(Vec<bool>),
    ArrU64(Vec<u64>),
}

fn write_gguf(path: &Path, meta: &[(&str, Meta)], tensors: &[(String, Vec<u64>, Vec<f32>)]) {
    let mut b: Vec<u8> = Vec::new();
    let s = |b: &mut Vec<u8>, x: &str| {
        b.extend((x.len() as u64).to_le_bytes());
        b.extend(x.as_bytes());
    };
    b.extend(b"GGUF");
    b.extend(3u32.to_le_bytes());
    b.extend((tensors.len() as u64).to_le_bytes());
    b.extend((meta.len() as u64).to_le_bytes());
    for (k, v) in meta {
        s(&mut b, k);
        match v {
            Meta::U32(x) => {
                b.extend(4u32.to_le_bytes());
                b.extend(x.to_le_bytes());
            }
            Meta::F32(x) => {
                b.extend(6u32.to_le_bytes());
                b.extend(x.to_le_bytes());
            }
            Meta::Str(x) => {
                b.extend(8u32.to_le_bytes());
                s(&mut b, x);
            }
            Meta::ArrU32(a) => {
                b.extend(9u32.to_le_bytes());
                b.extend(4u32.to_le_bytes());
                b.extend((a.len() as u64).to_le_bytes());
                a.iter().for_each(|x| b.extend(x.to_le_bytes()));
            }
            Meta::ArrBool(a) => {
                b.extend(9u32.to_le_bytes());
                b.extend(7u32.to_le_bytes());
                b.extend((a.len() as u64).to_le_bytes());
                a.iter().for_each(|x| b.push(*x as u8));
            }
            Meta::ArrU64(a) => {
                b.extend(9u32.to_le_bytes());
                b.extend(10u32.to_le_bytes());
                b.extend((a.len() as u64).to_le_bytes());
                a.iter().for_each(|x| b.extend(x.to_le_bytes()));
            }
        }
    }
    let mut off = 0u64;
    for (name, dims, data) in tensors {
        s(&mut b, name);
        b.extend((dims.len() as u32).to_le_bytes());
        dims.iter().for_each(|d| b.extend(d.to_le_bytes()));
        b.extend(0u32.to_le_bytes()); // F32
        b.extend(off.to_le_bytes());
        off += (data.len() as u64 * 4).div_ceil(32) * 32;
    }
    while !b.len().is_multiple_of(32) {
        b.push(0);
    }
    for (_, _, data) in tensors {
        let start = b.len();
        data.iter().for_each(|x| b.extend(x.to_le_bytes()));
        while !(b.len() - start).is_multiple_of(32) {
            b.push(0);
        }
    }
    std::fs::File::create(path).unwrap().write_all(&b).unwrap();
}

/// Deterministic pseudo-random weights, scaled by fan-in.
fn rand(n: u64, scale: f32, seed: &mut u64) -> Vec<f32> {
    (0..n)
        .map(|_| {
            *seed ^= *seed << 13;
            *seed ^= *seed >> 7;
            *seed ^= *seed << 17;
            ((*seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 2.0 * scale
        })
        .collect()
}

fn build_model(dir: &Path, split: bool) -> PathBuf {
    build(dir, split, false).0
}

/// The model, and with `mtp` its MTP block in a second file (as published).
fn build(dir: &Path, split: bool, mtp: bool) -> (PathBuf, Option<PathBuf>) {
    let mut seed = 0x9E37_79B9_7F4A_7C15;
    let mut t: Vec<(String, Vec<u64>, Vec<f32>)> = Vec::new();
    let mat = |t: &mut Vec<_>, name: String, cols: u64, rows: u64, seed: &mut u64| {
        t.push((
            name,
            vec![cols, rows],
            rand(cols * rows, 1.0 / (cols as f32).sqrt(), seed),
        ));
    };
    let mat_split = |t: &mut Vec<_>,
                     [fused, a, b]: [String; 3],
                     cols: u64,
                     (ra, rb): (u64, u64),
                     seed: &mut u64| {
        let data = rand(cols * (ra + rb), 1.0 / (cols as f32).sqrt(), seed);
        if split {
            let cut = (cols * ra) as usize;
            t.push((a, vec![cols, ra], data[..cut].to_vec()));
            t.push((b, vec![cols, rb], data[cut..].to_vec()));
        } else {
            t.push((fused, vec![cols, ra + rb], data));
        }
    };
    let ones = |n: u64| vec![1.0f32; n as usize];
    let hcd = HC * D;
    let conv = 2 * NK * DK + NV * DK;
    mat(&mut t, "token_embd.weight".into(), D, VOCAB, &mut seed);
    mat(&mut t, "output.weight".into(), D, VOCAB, &mut seed);
    t.push(("output_hc_norm.weight".into(), vec![hcd], ones(hcd)));
    mat(
        &mut t,
        "output_hc_down.weight".into(),
        hcd,
        LOWRANK,
        &mut seed,
    );
    mat(
        &mut t,
        "output_hc_up.weight".into(),
        LOWRANK,
        hcd,
        &mut seed,
    );
    let ple_rows: u64 = PLE_SIZES.iter().sum();
    t.push((
        "per_layer_token_embd.weight".into(),
        vec![D / 4, ple_rows],
        rand(D / 4 * ple_rows, 1.0, &mut seed),
    ));
    for l in 0..LAYERS + mtp as u64 {
        let p = format!("blk.{l}");
        for m in ["attn", "ffn"] {
            t.push((format!("{p}.hc_{m}_norm.weight"), vec![hcd], ones(hcd)));
            mat_split(
                &mut t,
                [
                    format!("{p}.hc_{m}_down_inject.weight"),
                    format!("{p}.hc_{m}_down.weight"),
                    format!("{p}.hc_{m}_inject.weight"),
                ],
                hcd,
                (LOWRANK, HC),
                &mut seed,
            );
            mat(
                &mut t,
                format!("{p}.hc_{m}_up.weight"),
                LOWRANK,
                hcd,
                &mut seed,
            );
        }
        if l >= 3 {
            mat(
                &mut t,
                format!("{p}.attn_q.weight"),
                D,
                2 * HEADS * HD,
                &mut seed,
            );
            mat(&mut t, format!("{p}.attn_k.weight"), D, KV * HD, &mut seed);
            mat(&mut t, format!("{p}.attn_v.weight"), D, KV * HD, &mut seed);
            mat(
                &mut t,
                format!("{p}.attn_output.weight"),
                HEADS * HD,
                D,
                &mut seed,
            );
            t.push((format!("{p}.attn_q_norm.weight"), vec![HD], ones(HD)));
            t.push((format!("{p}.attn_k_norm.weight"), vec![HD], ones(HD)));
            mat(
                &mut t,
                format!("{p}.indexer.q_proj.weight"),
                D,
                IDX_HEADS * IDX_DIM,
                &mut seed,
            );
            mat(
                &mut t,
                format!("{p}.indexer.k_proj.weight"),
                D,
                IDX_DIM,
                &mut seed,
            );
            t.push((
                format!("{p}.indexer.q_norm.weight"),
                vec![IDX_DIM],
                ones(IDX_DIM),
            ));
            t.push((
                format!("{p}.indexer.k_norm.weight"),
                vec![IDX_DIM],
                ones(IDX_DIM),
            ));
        } else {
            mat_split(
                &mut t,
                [
                    format!("{p}.attn_qkv_gate.weight"),
                    format!("{p}.attn_qkv.weight"),
                    format!("{p}.attn_gate.weight"),
                ],
                D,
                (conv, NV * DK),
                &mut seed,
            );
            mat_split(
                &mut t,
                [
                    format!("{p}.ssm_beta_alpha.weight"),
                    format!("{p}.ssm_beta.weight"),
                    format!("{p}.ssm_alpha.weight"),
                ],
                D,
                (NV, NV),
                &mut seed,
            );
            t.push((
                format!("{p}.ssm_conv1d.weight"),
                vec![4, conv],
                rand(4 * conv, 0.5, &mut seed),
            ));
            t.push((format!("{p}.ssm_dt.bias"), vec![NV], ones(NV)));
            t.push((format!("{p}.ssm_a"), vec![NV], vec![-1.0; NV as usize]));
            t.push((format!("{p}.ssm_norm.weight"), vec![DK], ones(DK)));
            mat(&mut t, format!("{p}.ssm_out.weight"), NV * DK, D, &mut seed);
        }
        if l == 1 {
            mat(&mut t, format!("{p}.ple_key.weight"), D, hcd, &mut seed);
            mat(&mut t, format!("{p}.ple_value.weight"), D, D, &mut seed);
            for n in ["key", "query", "conv"] {
                t.push((format!("{p}.ple_norm_{n}.weight"), vec![hcd], ones(hcd)));
            }
            t.push((
                format!("{p}.ple_conv1d.weight"),
                vec![4, hcd],
                rand(4 * hcd, 0.5, &mut seed),
            ));
        }
        mat(
            &mut t,
            format!("{p}.ffn_gate_inp.weight"),
            D,
            EXPERTS,
            &mut seed,
        );
        // The MTP block's experts are larger, as published: on CUDA they get
        // VRAM slots of their own.
        let ff = if l == LAYERS { 2 * FF } else { FF };
        for (n, c, r) in [("gate", D, ff), ("up", D, ff), ("down", ff, D)] {
            t.push((
                format!("{p}.ffn_{n}_exps.weight"),
                vec![c, r, EXPERTS],
                rand(c * r * EXPERTS, 1.0 / (c as f32).sqrt(), &mut seed),
            ));
            mat(&mut t, format!("{p}.ffn_{n}_shexp.weight"), c, r, &mut seed);
        }
        t.push((
            format!("{p}.ffn_gate_inp_shexp.weight"),
            vec![D],
            rand(D, 0.1, &mut seed),
        ));
    }
    let mut offs = vec![0u64];
    PLE_SIZES
        .iter()
        .for_each(|s| offs.push(offs.last().unwrap() + s));
    offs.pop();
    let a = |k: &'static str| -> &'static str { k };
    let meta = vec![
        ("general.architecture", Meta::Str("qwen4exp")),
        (a("qwen4exp.block_count"), Meta::U32(LAYERS as u32)),
        ("qwen4exp.embedding_length", Meta::U32(D as u32)),
        ("qwen4exp.attention.layer_norm_rms_epsilon", Meta::F32(1e-6)),
        if split {
            ("qwen4exp.full_attention_interval", Meta::U32(4))
        } else {
            (
                "qwen4exp.attention.recurrent_layers",
                Meta::ArrBool(vec![true, true, true, false]),
            )
        },
        ("qwen4exp.attention.head_count", Meta::U32(HEADS as u32)),
        ("qwen4exp.attention.head_count_kv", Meta::U32(KV as u32)),
        ("qwen4exp.attention.key_length", Meta::U32(HD as u32)),
        ("qwen4exp.rope.dimension_count", Meta::U32(8)),
        ("qwen4exp.rope.freq_base", Meta::F32(10000.0)),
        ("qwen4exp.ssm.group_count", Meta::U32(NK as u32)),
        ("qwen4exp.ssm.time_step_rank", Meta::U32(NV as u32)),
        ("qwen4exp.ssm.state_size", Meta::U32(DK as u32)),
        ("qwen4exp.ssm.conv_kernel", Meta::U32(4)),
        ("qwen4exp.expert_count", Meta::U32(EXPERTS as u32)),
        ("qwen4exp.expert_used_count", Meta::U32(2)),
        ("qwen4exp.hyper_connection.count", Meta::U32(HC as u32)),
        (
            "qwen4exp.hyper_connection.low_rank",
            Meta::U32(LOWRANK as u32),
        ),
        (
            "qwen4exp.attention.indexer.head_count",
            Meta::U32(IDX_HEADS as u32),
        ),
        (
            "qwen4exp.attention.indexer.key_length",
            Meta::U32(IDX_DIM as u32),
        ),
        // A budget of 8 tokens, so a 20-token run exercises the sparse selection.
        ("qwen4exp.attention.indexer.top_k", Meta::U32(8)),
        (
            "qwen4exp.attention.compress_ratios",
            Meta::ArrU32(vec![0, 0, 0, 4]),
        ),
        ("qwen4exp.ple.ngram_size", Meta::U32(3)),
        ("qwen4exp.ple.heads_per_ngram", Meta::U32(2)),
        (
            "qwen4exp.embedding_length_per_layer_input",
            Meta::U32((D / 4) as u32),
        ),
        ("qwen4exp.ple.layers", Meta::ArrU32(vec![1])),
        ("qwen4exp.ple.conv_kernel", Meta::U32(4)),
        ("qwen4exp.ple.eos_token_id", Meta::U32(1)),
        (
            "qwen4exp.ple.head_vocab_sizes",
            Meta::ArrU64(PLE_SIZES.to_vec()),
        ),
        ("qwen4exp.ple.head_offsets", Meta::ArrU64(offs)),
        (
            "qwen4exp.ple.layer_multipliers",
            Meta::ArrU64(vec![7, 11, 13]),
        ),
    ];
    let path = dir.join(if split {
        "tiny-split.gguf"
    } else {
        "tiny.gguf"
    });
    if !mtp {
        write_gguf(&path, &meta, &t);
        return (path, None);
    }
    let own = format!("blk.{LAYERS}.");
    let (mut head, main): (Vec<_>, Vec<_>) = t.into_iter().partition(|x| x.0.starts_with(&own));
    let p = format!("{own}nextn");
    head.push((format!("{p}.hnorm.weight"), vec![hcd], ones(hcd)));
    head.push((format!("{p}.enorm.weight"), vec![D], ones(D)));
    mat(
        &mut head,
        format!("{p}.eh_proj.weight"),
        2 * D,
        D,
        &mut seed,
    );
    // Large, so the MTP head is sure enough of its tokens for `draft` to keep them.
    head.push((
        format!("{p}.hc_head_norm.weight"),
        vec![hcd],
        vec![100.0; hcd as usize],
    ));
    mat(
        &mut head,
        format!("{p}.hc_head_down.weight"),
        hcd,
        LOWRANK,
        &mut seed,
    );
    mat(
        &mut head,
        format!("{p}.hc_head_up.weight"),
        LOWRANK,
        hcd,
        &mut seed,
    );
    write_gguf(&path, &meta, &main);
    let side = dir.join("tiny-mtp.gguf");
    write_gguf(
        &side,
        &[
            ("general.architecture", Meta::Str("qwen4exp")),
            (
                "qwen4exp.attention.compress_ratios",
                Meta::ArrU32(vec![0, 0, 0, 4, 4]),
            ),
        ],
        &head,
    );
    (path, Some(side))
}

fn tmpdir(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("thetaspool-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn run(model: &Model, tokens: &[u32]) -> Vec<Vec<f32>> {
    let mut st = model.new_state();
    tokens
        .iter()
        .map(|&t| model.forward(&mut st, t, None).unwrap())
        .collect()
}

#[test]
fn runs_and_is_deterministic_across_cache_budgets() {
    let dir = tmpdir("det");
    let path = build_model(&dir, false);
    let tokens: Vec<u32> = (0..20).map(|i| (i * 7 + 3) % VOCAB as u32).collect();
    // A cache of 1 expert forces a re-read from disk on nearly every use.
    let small = Model::open(&path, None, 1, 2).unwrap();
    let big = Model::open(&path, None, 1 << 30, 2).unwrap();
    let a = run(&small, &tokens);
    let b = run(&big, &tokens);
    // Close, not equal: on the GPU, with every expert cached, routing moves to
    // the GPU and the expert kernels sum in another order.
    let close = |x: &[Vec<f32>], y: &[Vec<f32>]| {
        let d = x.iter().flatten().zip(y.iter().flatten());
        d.map(|(p, q)| (p - q).abs()).fold(0.0, f32::max) < 1e-4
    };
    assert!(
        close(&a, &b),
        "streamed experts must give the same logits as cached ones"
    );
    assert!(a.iter().flatten().all(|x| x.is_finite()));
    // On CUDA both read each expert once, into VRAM, which then serves it.
    if small.backend() != "cuda" {
        assert!(small.experts.stats().misses > big.experts.stats().misses);
    }
    // All experts read up front: same logits, and decoding never misses.
    let mut all = Model::open(&path, None, 1, 2).unwrap();
    all.experts.load_all().unwrap();
    assert!(close(&run(&all, &tokens), &a));
    assert_eq!(all.experts.stats().misses, 0);
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn prompt_state_snapshot_resumes_exactly() {
    let dir = tmpdir("snap");
    let path = build_model(&dir, false);
    let mut model = Model::open(&path, None, 1 << 30, 2).unwrap();
    model.force_cpu();
    let prefix: Vec<u32> = (0..13).map(|i| (i * 5 + 2) % VOCAB as u32).collect();
    let turn = [4u32, 9, 1, 30, 22];

    let mut st = model.new_state();
    for &t in &prefix {
        model.forward(&mut st, t, None).unwrap();
    }
    let snapshot = st.clone();
    let first: Vec<_> = turn
        .iter()
        .map(|&t| model.forward(&mut st, t, None).unwrap())
        .collect();
    let mut resumed = snapshot.clone();
    let second: Vec<_> = turn
        .iter()
        .map(|&t| model.forward(&mut resumed, t, None).unwrap())
        .collect();
    assert_eq!(first, second);
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn batched_prompt_matches_token_by_token() {
    let dir = tmpdir("batch");
    let path = build_model(&dir, false);
    let mut model = Model::open(&path, None, 1 << 30, 2).unwrap();
    model.force_cpu();
    let tokens: Vec<u32> = (0..23).map(|i| (i * 11 + 5) % VOCAB as u32).collect();
    let one = run(&model, &tokens);
    let mut st = model.new_state();
    model.forward_batch(&mut st, &tokens[..9], None).unwrap();
    let last = model.forward_batch(&mut st, &tokens[9..], None).unwrap();
    assert_eq!(&last, one.last().unwrap());
    // Decoding continues identically after a batched prefill.
    let mut seq = model.new_state();
    tokens.iter().for_each(|&t| {
        model.forward(&mut seq, t, None).unwrap();
    });
    assert_eq!(
        model.forward(&mut st, 7, None).unwrap(),
        model.forward(&mut seq, 7, None).unwrap()
    );
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn large_batch_matches_512_chunks() {
    let dir = tmpdir("bigbatch");
    let path = build_model(&dir, false);
    let mut model = Model::open(&path, None, 1 << 30, 2).unwrap();
    model.force_cpu();
    let tokens: Vec<u32> = (0..600).map(|i| (i * 11 + 5) % VOCAB as u32).collect();
    let mut big = model.new_state();
    let want = model.forward_batch(&mut big, &tokens, None).unwrap();
    let mut chunked = model.new_state();
    model
        .forward_batch(&mut chunked, &tokens[..512], None)
        .unwrap();
    let got = model
        .forward_batch(&mut chunked, &tokens[512..], None)
        .unwrap();
    assert_eq!(got, want);
    std::fs::remove_dir_all(dir).ok();
}

/// Once tokens of these sizes have been decoded, the pool holds every buffer
/// they need: no cuMemAlloc (and so no cuMemFree) per token.
#[cfg(feature = "cuda")]
#[test]
fn steady_decode_allocates_nothing() {
    let dir = tmpdir("allocs");
    let (path, mtp) = build(&dir, false, true);
    let tokens: Vec<u32> = (0..23).map(|i| (i * 11 + 5) % VOCAB as u32).collect();
    // Plain decoding, then draft and verify (the MTP model's two expert sizes).
    for mtp in [None, mtp.as_deref()] {
        let model = Model::open(&path, mtp, 1 << 30, 2).unwrap();
        if model.backend() != "cuda" {
            break;
        }
        let mut st = model.new_state();
        model.forward_batch(&mut st, &tokens, None).unwrap();
        // From the same state each time, so the sizes are the same.
        let decode = || {
            let mut st = st.clone();
            for &t in &tokens[..8] {
                if mtp.is_none() {
                    model.forward(&mut st, t, None).unwrap();
                    continue;
                }
                let d = model.draft(&mut st, t, 3).unwrap();
                let stop = |_| false;
                model
                    .verify(
                        &mut st,
                        t,
                        &d,
                        &mut |lg| thetaspool::model::argmax(lg),
                        &stop,
                    )
                    .unwrap();
            }
        };
        decode();
        decode();
        let warm = model.cuda_allocations();
        decode();
        assert_eq!(model.cuda_allocations(), warm, "mtp {}", mtp.is_some());
    }
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn verify_keeps_only_accepted_drafts() {
    let dir = tmpdir("verify");
    let (path, mtp) = build(&dir, false, true);
    let open = |budget| Model::open(&path, mtp.as_deref(), budget, 2).unwrap();
    // With a cache of 1 expert, the GPU routes the MTP block on the CPU.
    let (gpu, small) = (open(1 << 30), open(1));
    let mut cpu = open(1 << 30);
    cpu.force_cpu();
    let tokens: Vec<u32> = (0..23).map(|i| (i * 11 + 5) % VOCAB as u32).collect();
    let wrong = |t: u32| (t + 1) % VOCAB as u32;
    for model in [&cpu, &gpu, &small] {
        // Exact on the CPU; on the GPU a batch sums in another order.
        let exact = model.backend() == "cpu";
        let same = |x: &[f32], y: &[f32]| {
            if exact {
                assert_eq!(x, y);
            }
            for (x, y) in x.iter().zip(y) {
                assert!((x - y).abs() < 1e-3 * (1.0 + y.abs()), "{x} vs {y}");
            }
        };
        let want = run(model, &tokens);
        // The drafts that would follow each possible next token: what the MTP
        // cache and its pending output say.
        let probe = |st: &thetaspool::model::State| -> Vec<Vec<u32>> {
            (0..VOCAB as u32)
                .map(|t| model.draft(&mut st.clone(), t, 3).unwrap())
                .collect()
        };
        // The same, after `n` tokens, from a state that never drafted.
        let fresh = |n: usize| {
            let mut st = model.new_state();
            model.forward_batch(&mut st, &tokens[..n], None).unwrap();
            (probe(&st), st.bytes())
        };
        // A long prompt at once (a GPU may run its MTP block on the rows where
        // they are) drafts what the same tokens in two short batches do.
        let mut halves = model.new_state();
        model
            .forward_batch(&mut halves, &tokens[..9], None)
            .unwrap();
        model
            .forward_batch(&mut halves, &tokens[9..], None)
            .unwrap();
        assert_eq!(fresh(tokens.len()), (probe(&halves), halves.bytes()));
        let mut drafted = 0;
        // (drafts after tokens[9], how many the "trunk" agrees with)
        for (drafts, ok) in [
            (vec![], 0),
            (vec![tokens[10], tokens[11], wrong(tokens[12])], 2),
            (vec![wrong(tokens[10])], 0),
            (vec![tokens[10], tokens[11], tokens[12]], 3),
        ] {
            // With and without a `draft` first, whose first step `verify` reuses.
            for draft_first in [false, true] {
                let mut st = model.new_state();
                model.forward_batch(&mut st, &tokens[..9], None).unwrap();
                if draft_first {
                    model.draft(&mut st, tokens[9], 3).unwrap();
                }
                let mut seen = vec![];
                let mut pick = |lg: &[f32]| {
                    seen.push(lg.to_vec());
                    tokens[10 + seen.len() - 1]
                };
                let got = model
                    .verify(&mut st, tokens[9], &drafts, &mut pick, &|_| false)
                    .unwrap();
                assert_eq!(got, tokens[10..11 + ok]);
                seen.iter()
                    .zip(&want[9..10 + ok])
                    .for_each(|(x, y)| same(x, y));
                // The state holds exactly the kept tokens: decoding continues as if
                // sequential, in the trunk and in the MTP block.
                let n = 10 + ok;
                assert_eq!(st.pos, n);
                let (next, bytes) = fresh(n);
                assert_eq!(st.bytes(), bytes);
                drafted += next.iter().map(Vec::len).sum::<usize>();
                assert_eq!(probe(&st), next);
                // Twice: the second draft replaces the first one's entry.
                for _ in 0..2 {
                    let d = model.draft(&mut st, tokens[n], 3).unwrap();
                    assert_eq!(d, next[tokens[n] as usize]);
                }
                same(&model.forward(&mut st, tokens[n], None).unwrap(), &want[n]);
                // A token other than the drafted one follows: the entry goes.
                model.draft(&mut st, wrong(tokens[n + 1]), 3).unwrap();
                same(
                    &model.forward(&mut st, tokens[n + 1], None).unwrap(),
                    &want[n + 1],
                );
                let (next, bytes) = fresh(n + 2);
                assert_eq!(st.bytes(), bytes);
                assert_eq!(probe(&st), next);
            }
        }
        assert!(drafted > 0, "no drafts: the MTP state was not compared");
    }
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn gpu_matches_cpu() {
    let dir = tmpdir("gpu");
    let path = build_model(&dir, false);
    let gpu = Model::open(&path, None, 1 << 30, 2).unwrap();
    if gpu.backend() == "cpu" {
        eprintln!("no usable GPU; skipped");
        return;
    }
    let mut cpu = Model::open(&path, None, 1 << 30, 2).unwrap();
    cpu.force_cpu();
    let tokens: Vec<u32> = (0..20).map(|i| (i * 7 + 3) % VOCAB as u32).collect();
    let (a, b) = (run(&gpu, &tokens), run(&cpu, &tokens));
    for (x, y) in a.iter().flatten().zip(b.iter().flatten()) {
        assert!((x - y).abs() < 1e-3 * (1.0 + y.abs()), "{x} vs {y}");
    }
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn loaded_bytes_counts_each_load() {
    let dir = tmpdir("loaded");
    let path = build_model(&dir, false);
    // A cache of 1 expert: every new expert evicts the previous one.
    let m = Model::open(&path, None, 1, 2).unwrap();
    let loaded = || m.experts.stats().loaded_bytes;
    m.experts.get(0, &[0]).unwrap();
    let one = loaded();
    assert!(one > 0);
    m.experts.get(0, &[0]).unwrap(); // cached: no read
    assert_eq!(loaded(), one);
    m.experts.get(0, &[1]).unwrap();
    m.experts.get(0, &[0]).unwrap(); // evicted: read again
    let s = m.experts.stats();
    assert_eq!(s.misses, 3);
    assert_eq!(s.loaded_bytes, 3 * one);
    std::fs::remove_dir_all(dir).ok();
}

#[cfg(unix)]
#[test]
fn lock_trunk_locks_the_trunk() {
    let dir = tmpdir("lock");
    let path = build_model(&dir, false);
    let m = Model::open(&path, None, 1, 2).unwrap();
    let tokens = [3u32, 5, 7];
    let before = run(&m, &tokens);
    assert!(m.g.lock_trunk().unwrap() > 0);
    assert_eq!(run(&m, &tokens), before);
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn copy_trunk_keeps_output() {
    let dir = tmpdir("copy");
    let path = build_model(&dir, false);
    let mut m = Model::open(&path, None, 1, 2).unwrap();
    m.force_cpu();
    let tokens = [3u32, 5, 7];
    let before = run(&m, &tokens);
    let saved: Vec<(String, Vec<u8>)> =
        m.g.tensors
            .keys()
            .filter(|name| m.g.is_trunk(name))
            .map(|name| (name.clone(), m.g.bytes(name).unwrap().to_vec()))
            .collect();
    assert!(!saved.is_empty());
    assert!(m.g.copy_trunk().unwrap() > 0);
    for (name, want) in &saved {
        let got = m.g.bytes(name).unwrap();
        assert_eq!(got, want.as_slice(), "trunk tensor {name} changed");
        assert!(
            (got.as_ptr() as usize).is_multiple_of(64),
            "trunk tensor {name} not 64-byte aligned"
        );
    }
    let exp =
        m.g.tensors
            .iter()
            .find(|(name, _)| name.contains("_exps."))
            .expect("synthetic model has expert tensors");
    assert!(exp.1.copied.is_none());
    assert_eq!(run(&m, &tokens), before);
    std::fs::remove_dir_all(dir).ok();
}

/// One prompt pass over `ids` of every layer, as `forward_batch` does it.
fn run_sweep(m: &Model, ids: &[usize]) {
    let _s = m.experts.sweep();
    m.experts.prefetch(0, ids);
    for l in 0..4 {
        m.experts.prefetch(l + 1, ids);
        m.experts.get(l, ids).unwrap();
    }
}

#[test]
fn sweep_keeps_cached_experts() {
    let dir = tmpdir("sweepkeep");
    let path = build_model(&dir, false);
    let mut m = Model::open(&path, None, 1 << 30, 2).unwrap();
    let eb = m.experts.total_bytes() / 32;
    m.experts.set_budget(16 * eb);
    for l in 0..4 {
        m.experts.get(l, &[7]).unwrap(); // 4 normal entries
    }
    run_sweep(&m, &[0, 1, 2, 3]); // 16 loads; plain LRU would evict all 4 warm ones
    let before = m.experts.stats().misses;
    for l in 0..4 {
        m.experts.get(l, &[7]).unwrap();
    }
    assert_eq!(m.experts.stats().misses, before);
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn second_sweep_reads_less() {
    let dir = tmpdir("sweeptwice");
    let path = build_model(&dir, false);
    let mut m = Model::open(&path, None, 1 << 30, 2).unwrap();
    let eb = m.experts.total_bytes() / 32;
    m.experts.set_budget(12 * eb);
    run_sweep(&m, &[0, 1, 2, 3]);
    let first = m.experts.stats().loaded_bytes;
    run_sweep(&m, &[0, 1, 2, 3]);
    let second = m.experts.stats().loaded_bytes - first;
    assert!(second < first, "{second} >= {first}");
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn replies_evict_lru() {
    let dir = tmpdir("replylru");
    let path = build_model(&dir, false);
    let mut m = Model::open(&path, None, 1 << 30, 2).unwrap();
    let eb = m.experts.total_bytes() / 32;
    m.experts.set_budget(2 * eb);
    for e in [0, 1, 0, 2] {
        m.experts.get(0, &[e]).unwrap();
    }
    let misses = || m.experts.stats().misses;
    let before = misses();
    m.experts.get(0, &[0]).unwrap(); // kept
    assert_eq!(misses(), before);
    m.experts.get(0, &[1]).unwrap(); // evicted as the LRU
    assert_eq!(misses(), before + 1);
    std::fs::remove_dir_all(dir).ok();
}

// Truncating a memory-mapped file to inject an I/O error is disallowed on
// Windows (ERROR_USER_MAPPED_FILE).
#[cfg(unix)]
#[test]
fn failed_expert_load_is_retried() {
    let dir = tmpdir("retry");
    let path = build_model(&dir, false);
    let bytes = std::fs::read(&path).unwrap();
    let model = Model::open(&path, None, 1 << 30, 2).unwrap();
    // The experts are gone from disk: the load fails...
    std::fs::OpenOptions::new()
        .write(true)
        .open(&path)
        .unwrap()
        .set_len(4096)
        .unwrap();
    assert!(model.experts.get(0, &[0]).is_err());
    // ...and once they are back it is read again, not the cached error.
    std::fs::write(&path, &bytes).unwrap();
    assert!(model.experts.get(0, &[0]).is_ok());
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn split_matches_fused() {
    let dir = tmpdir("split");
    let fused_path = build_model(&dir, false);
    let split_path = build_model(&dir, true);
    let mut fused = Model::open(&fused_path, None, 1 << 30, 2).unwrap();
    let mut split = Model::open(&split_path, None, 1 << 30, 2).unwrap();
    assert_eq!(fused.cfg.is_linear, split.cfg.is_linear);
    fused.force_cpu();
    split.force_cpu();
    let tokens: Vec<u32> = (0..20).map(|i| (i * 7 + 3) % VOCAB as u32).collect();
    let (a, b) = (run(&fused, &tokens), run(&split, &tokens));
    for (x, y) in a.iter().flatten().zip(b.iter().flatten()) {
        assert!((x - y).abs() < 1e-4 * (1.0 + y.abs()), "{x} vs {y}");
    }
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn gpu_matches_cpu_split() {
    let dir = tmpdir("gpu-split");
    let path = build_model(&dir, true);
    let gpu = Model::open(&path, None, 1 << 30, 2).unwrap();
    if gpu.backend() == "cpu" {
        eprintln!("no usable GPU; skipped");
        return;
    }
    let mut cpu = Model::open(&path, None, 1 << 30, 2).unwrap();
    cpu.force_cpu();
    let tokens: Vec<u32> = (0..20).map(|i| (i * 7 + 3) % VOCAB as u32).collect();
    let (a, b) = (run(&gpu, &tokens), run(&cpu, &tokens));
    for (x, y) in a.iter().flatten().zip(b.iter().flatten()) {
        assert!((x - y).abs() < 1e-3 * (1.0 + y.abs()), "{x} vs {y}");
    }
    std::fs::remove_dir_all(dir).ok();
}
