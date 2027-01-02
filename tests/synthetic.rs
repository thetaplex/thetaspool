//! End-to-end checks on a tiny random `qwen4exp` model written as GGUF.
//! They test the plumbing (loader, expert streaming, cache, state snapshots);
//! numerical agreement on real weights is checked elsewhere.

use std::io::Write;
use std::path::{Path, PathBuf};
use thetaspool::gguf::Gguf;
use thetaspool::model::{Model, pick};
use thetaspool::saved::SavedStates;
use thetaspool::tokenizer::Tokenizer;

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
    Bool(bool),
    ArrStr(Vec<String>),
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
            Meta::Bool(x) => {
                b.extend(7u32.to_le_bytes());
                b.push(*x as u8);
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
            Meta::ArrStr(a) => {
                b.extend(9u32.to_le_bytes());
                b.extend(8u32.to_le_bytes());
                b.extend((a.len() as u64).to_le_bytes());
                a.iter().for_each(|x| s(&mut b, x));
            }
        }
    }
    let mut off = 0u64;
    // A tensor named `..#q8` is stored as Q8_0, `..#i64` as I64, the others as F32.
    let tensors: Vec<(&str, &Vec<u64>, u32, Vec<u8>)> = tensors
        .iter()
        .map(|(name, dims, data)| match name.strip_suffix("#q8") {
            Some(name) => (name, dims, 8, q8(data)),
            None => match name.strip_suffix("#i64") {
                Some(name) => {
                    let bytes = data.iter().flat_map(|&x| (x as i64).to_le_bytes());
                    (name, dims, 27, bytes.collect())
                }
                None => {
                    let bytes = data.iter().flat_map(|x| x.to_le_bytes()).collect();
                    (name.as_str(), dims, 0, bytes)
                }
            },
        })
        .collect();
    for (name, dims, ty, data) in &tensors {
        s(&mut b, name);
        b.extend((dims.len() as u32).to_le_bytes());
        dims.iter().for_each(|d| b.extend(d.to_le_bytes()));
        b.extend(ty.to_le_bytes());
        b.extend(off.to_le_bytes());
        off += (data.len() as u64).div_ceil(32) * 32;
    }
    while !b.len().is_multiple_of(32) {
        b.push(0);
    }
    for (_, _, _, data) in &tensors {
        let start = b.len();
        b.extend(data);
        while !(b.len() - start).is_multiple_of(32) {
            b.push(0);
        }
    }
    std::fs::File::create(path).unwrap().write_all(&b).unwrap();
}

/// `data` as Q8_0 blocks: an f16 scale and 32 weights each.
fn q8(data: &[f32]) -> Vec<u8> {
    data.chunks(32)
        .flat_map(|c| {
            // A power of two, so that it is exact as f16.
            let max = c.iter().fold(0f32, |a, v| a.max(v.abs()));
            let exp = (max / 127.0).log2().ceil().max(-14.0) as i32;
            let scale = 2f32.powi(exp);
            let head = (((exp + 15) as u16) << 10).to_le_bytes();
            head.into_iter()
                .chain(c.iter().map(move |v| (v / scale).round() as i8 as u8))
        })
        .collect()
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
    build_head(dir, split, mtp, "output.weight")
}

/// [`build`], with `head` as the name of the output head (`#q8`: as Q8_0).
fn build_head(dir: &Path, split: bool, mtp: bool, head: &str) -> (PathBuf, Option<PathBuf>) {
    build_experts(dir, split, mtp, head, "")
}

/// [`build_head`], with `exps` after the expert weights' names (`#q8`).
fn build_experts(
    dir: &Path,
    split: bool,
    mtp: bool,
    head: &str,
    exps: &str,
) -> (PathBuf, Option<PathBuf>) {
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
    mat(&mut t, head.into(), D, VOCAB, &mut seed);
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
                format!("{p}.ffn_{n}_exps.weight{exps}"),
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

/// With the trunk copied and the files unmapped (Windows), nothing is read
/// from them but experts and embedding rows: same logits, tokens and drafts
/// for gpt-oss (with expert biases), Qwen4 and Qwen4 with its MTP file.
#[test]
fn unmapped_models_give_the_same_logits() {
    let dir = tmpdir("unmap");
    let oss = build_oss(&dir);
    let eagle = build_eagle(&dir, "eagle3-oss.gguf", OSS);
    let (qwen, mtp) = build_head(&dir, false, true, "output.weight#q8");
    for (name, path, mtp) in [
        ("gpt-oss", &oss, None),
        ("gpt-oss eagle3", &oss, Some(eagle.as_path())),
        ("qwen4", &qwen, None),
        ("qwen4 mtp", &qwen, mtp.as_deref()),
    ] {
        for split in [false, true] {
            // A cache of one expert reads each from its file at every use.
            let open = || {
                let mut m = Model::open_cpu(path, mtp, 1, 2).unwrap();
                if split {
                    m.split_head();
                }
                m
            };
            let mapped = open();
            let mut unmapped = open();
            unmapped.g.copy_trunk().unwrap();
            assert_eq!(unmapped.unmap_files().unwrap(), cfg!(windows), "{name}");
            let out = |model: &Model| {
                let tokens: Vec<u32> = (0..20).map(|i| (i * 7 + 3) % VOCAB as u32).collect();
                let drafts = model.mtp.then(|| {
                    let mut st = model.new_state();
                    model.forward_batch(&mut st, &tokens[..9], None).unwrap();
                    model.draft(&mut st, tokens[9], 3).unwrap()
                });
                (run(model, &tokens), greedy(model, &[], 12), drafts)
            };
            assert_eq!(out(&mapped), out(&unmapped), "{name}, split {split}");
        }
    }
    std::fs::remove_dir_all(dir).ok();
}

/// A tensor that is neither copied nor streamed keeps the files mapped.
#[test]
fn an_unaccounted_tensor_keeps_the_files_mapped() {
    let dir = tmpdir("keepmaps");
    let path = build_oss(&dir);
    let mut model = Model::open_cpu(&path, None, 1, 2).unwrap();
    let tokens = [3, 1, 4, 1, 5];
    let want = run(&model, &tokens);
    // Expert weights of a layer the model has none of: not in the copy of the
    // trunk, and not streamed.
    let name = "blk.7.ffn_gate_exps.weight";
    assert!(!model.experts.streams(name));
    assert!(model.experts.streams("blk.1.ffn_down_exps.weight"));
    assert!(!model.experts.streams("blk.1.ffn_down_exps.bias"));
    let t = model
        .g
        .tensors
        .remove("blk.0.ffn_gate_exps.weight")
        .unwrap();
    model.g.tensors.insert(name.into(), t);
    model.g.copy_trunk().unwrap();
    let kept = model.unmap_files();
    if cfg!(windows) {
        assert!(kept.unwrap_err().to_string().contains(name));
    } else {
        assert!(!kept.unwrap());
    }
    assert!(model.g.bytes(name).is_ok());
    assert_eq!(run(&model, &tokens), want);
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn prompt_state_snapshot_resumes_exactly() {
    let dir = tmpdir("snap");
    let path = build_model(&dir, false);
    let model = Model::open_cpu(&path, None, 1 << 30, 2).unwrap();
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

/// Saves the state after a prefix, loads it, and goes on from both.
fn check_saved_state(name: &str, model: &Model) {
    let dir = tmpdir(&format!("saved-{name}"));
    let saved = SavedStates::new(dir.join("states"), model).unwrap();
    let ids: Vec<u32> = (0..23).map(|i| (i * 11 + 5) % I_VOCAB as u32).collect();
    let mut st = model.new_state();
    model.forward_batch(&mut st, &ids, None).unwrap();
    assert!(saved.load(model, &ids).is_none());
    saved.save(&ids, &mut st).unwrap();
    let mut back = saved.load(model, &ids).expect("the saved state");
    assert_eq!((back.pos, back.bytes()), (st.pos, st.bytes()), "{name}");
    assert!(saved.load(model, &ids[..22]).is_none());
    for t in [4, 9, 1, 30, 22] {
        assert_eq!(
            model.draft(&mut st, t, 3).unwrap(),
            model.draft(&mut back, t, 3).unwrap()
        );
        let want = model.forward(&mut st, t, None).unwrap();
        assert_eq!(want, model.forward(&mut back, t, None).unwrap(), "{name}");
    }
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn saved_states_resume_exactly() {
    let dir = tmpdir("saved-models");
    let (path, mtp) = build(&dir, false, true);
    let (oss, side) = (build_oss(&dir), build_eagle(&dir, "eagle3-oss.gguf", OSS));
    let open = |p: &Path, m: Option<&Path>| Model::open_cpu(p, m, 1 << 30, 2).unwrap();
    check_saved_state("qwen", &open(&path, None));
    check_saved_state("qwen-mtp", &open(&path, mtp.as_deref()));
    check_saved_state("oss", &open(&oss, None));
    check_saved_state("oss-eagle", &open(&oss, Some(&side)));
    check_saved_state("gemma4", &open(&build_gemma(&dir, false, true).0, None));
    check_saved_state("inkling", &open(&build_inkling(&dir, true, |_| {}).0, None));
    // The same on this machine's GPU, if it has one.
    check_saved_state("qwen-gpu", &Model::open(&path, None, 1 << 30, 2).unwrap());
    check_saved_state("oss-gpu", &Model::open(&oss, None, 1 << 30, 2).unwrap());
    std::fs::remove_dir_all(dir).ok();
}

/// The states that `prime` makes outlive those of `serve`, until it drops them.
#[test]
fn primed_states_stay() {
    let dir = tmpdir("primed");
    let model = Model::open_cpu(&build_model(&dir, false), None, 1 << 30, 2).unwrap();
    let saved = SavedStates::new(dir.join("states"), &model).unwrap();
    assert_eq!(saved.primed(), dir.join("primed").join(model.name()));
    let state = |ids: &[u32]| {
        let mut st = model.new_state();
        model.forward_batch(&mut st, ids, None).unwrap();
        st
    };
    saved
        .save_primed(&[3, 1, 4], &mut state(&[3, 1, 4]))
        .unwrap();
    for i in 0..6 {
        saved.save(&[i, 7], &mut state(&[i, 7])).unwrap();
    }
    assert!(saved.load(&model, &[3, 1, 4]).is_none());
    assert_eq!(saved.load_primed(&model, &[3, 1, 4]).unwrap().pos, 3);
    saved.save_primed(&[5, 9], &mut state(&[5, 9])).unwrap();
    assert_eq!(saved.load_primed(&model, &[3, 1, 4]).unwrap().pos, 3);
    saved.keep_primed(&[vec![5, 9]]).unwrap();
    assert!(saved.load_primed(&model, &[3, 1, 4]).is_none());
    assert_eq!(saved.load_primed(&model, &[5, 9]).unwrap().pos, 2);
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn unsound_saved_states_are_not_used() {
    let dir = tmpdir("saved-unsound");
    let path = build_model(&dir, false);
    let model = Model::open_cpu(&path, None, 1 << 30, 2).unwrap();
    let states = dir.join("states");
    let saved = SavedStates::new(states.clone(), &model).unwrap();
    let save = |ids: &[u32]| {
        let mut st = model.new_state();
        model.forward_batch(&mut st, ids, None).unwrap();
        saved.save(ids, &mut st).unwrap();
    };
    let files = || -> Vec<PathBuf> {
        let all = std::fs::read_dir(&states).unwrap();
        all.map(|e| e.unwrap().path()).collect()
    };
    let ids = [3, 1, 4, 1, 5];
    save(&ids);
    let file = files().pop().unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = |p: &Path| std::fs::metadata(p).unwrap().permissions().mode() & 0o777;
        assert_eq!((mode(&states), mode(&file)), (0o700, 0o600));
    }
    let whole = std::fs::read(&file).unwrap();
    // Any one damaged byte, and any cut, is noticed.
    for i in (0..whole.len()).step_by(whole.len() / 150 + 1) {
        let mut bad = whole.clone();
        bad[i] ^= 0x40;
        std::fs::write(&file, &bad).unwrap();
        assert!(saved.load(&model, &ids).is_none(), "byte {i}");
        std::fs::write(&file, &whole[..i]).unwrap();
        assert!(saved.load(&model, &ids).is_none(), "cut at {i}");
    }
    std::fs::write(&file, &whole).unwrap();
    assert!(saved.load(&model, &ids).is_some());
    // A changed model file makes other states.
    let f = std::fs::File::options().append(true).open(&path).unwrap();
    f.set_modified(std::time::UNIX_EPOCH).unwrap();
    let other = SavedStates::new(states.clone(), &model).unwrap();
    assert!(other.load(&model, &ids).is_none());
    // Four files stay; `ids` was used after the others were written.
    let tick = || std::thread::sleep(std::time::Duration::from_millis(20));
    for t in 10..13 {
        tick();
        save(&[t, 2, 3]);
    }
    tick();
    assert!(saved.load(&model, &ids).is_some());
    tick();
    save(&[13, 2, 3]);
    assert_eq!(files().len(), 4);
    assert!(saved.load(&model, &ids).is_some());
    assert!(saved.load(&model, &[10, 2, 3]).is_none());
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn a_moving_budget_keeps_the_logits() {
    use thetaspool::budget::ALLOWANCE;
    let dir = tmpdir("moving-budget");
    let path = build_model(&dir, false);
    let tokens: Vec<u32> = (0..23).map(|i| (i * 11 + 5) % VOCAB as u32).collect();
    let model = Model::open_cpu(&path, None, 1 << 30, 2).unwrap();
    let want = run(&model, &tokens);
    let all = model.experts.total_bytes();
    let mut model = Model::open_cpu(&path, None, all, 2).unwrap();
    model.experts.adapt(None);
    model.experts.set_floor(0);
    let mut st = model.new_state();
    for (i, &t) in tokens.iter().enumerate() {
        // All, about half and none of the experts may stay.
        let gone = [0, all / 2, all][i % 3] as u64;
        model.experts.reserve(ALLOWANCE + gone);
        assert_eq!(model.experts.budget() as u64, all as u64 - gone);
        assert_eq!(model.forward(&mut st, t, None).unwrap(), want[i], "{i}");
    }
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn batched_prompt_matches_token_by_token() {
    let dir = tmpdir("batch");
    let path = build_model(&dir, false);
    let model = Model::open_cpu(&path, None, 1 << 30, 2).unwrap();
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
    let model = Model::open_cpu(&path, None, 1 << 30, 2).unwrap();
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
fn mtp_catch_up_skips_experts_and_matches_full_draft_steps() {
    let dir = tmpdir("mtp-catch-up");
    let (path, mtp) = build(&dir, false, true);
    let tokens: Vec<u32> = (0..27).map(|i| (i * 11 + 5) % VOCAB as u32).collect();
    for cpu in [true, false] {
        let open = |side: Option<&Path>| {
            let load = if cpu { Model::open_cpu } else { Model::open };
            load(&path, side, 1 << 30, 2).unwrap()
        };
        let m = open(mtp.as_deref());
        if !cpu && m.backend() == "cpu" {
            continue;
        }
        let plain = open(None);
        let requests = |model: &Model| {
            // Draft probes can warm all MTP experts in VRAM. A subsequent
            // lookup in that cache would not show up in the host counters.
            #[cfg(feature = "cuda")]
            if let Some((hits, misses, _)) = model.cuda_expert_stats() {
                return hits + misses;
            }
            let s = model.experts.stats();
            s.hits + s.misses
        };
        let mut batch = m.new_state();
        let mut full = m.new_state();
        let mut trunk = plain.new_state();
        let mut seen = 0;
        // Complete an index block, reach the budget, then go past it.
        // The final 17 tokens also exercise the long prompt path on CUDA.
        for end in [5, 9, 10, 27] {
            let ids = &tokens[full.pos..end];
            let before = (requests(&m), requests(&plain));
            m.forward_batch(&mut batch, ids, None).unwrap();
            plain.forward_batch(&mut trunk, ids, None).unwrap();
            assert_eq!(requests(&m) - before.0, requests(&plain) - before.1);
            for &id in ids {
                // Each full draft step leaves the real pair for forward to reuse.
                m.draft(&mut full, id, 1).unwrap();
                m.forward(&mut full, id, None).unwrap();
            }
            for next in 0..VOCAB as u32 {
                let want = m.draft(&mut full.clone(), next, 3).unwrap();
                seen += want.len();
                assert_eq!(m.draft(&mut batch.clone(), next, 3).unwrap(), want);
            }
        }
        assert!(seen > 0);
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
    let (oss, side) = (build_oss(&dir), build_eagle(&dir, "eagle3-oss.gguf", OSS));
    // (model, whether its draft cache is filled by two backends)
    let mut models = vec![(cpu, false), (gpu, false), (small, false)];
    let eagle = Model::open_cpu(&oss, Some(&side), 1 << 30, 2).unwrap();
    models.push((eagle, false));
    // The GPU runs EAGLE-3 on Metal only; CUDA and Vulkan refuse it.
    if let Ok(m) = Model::open(&oss, Some(&side), 1 << 30, 2) {
        let mixed = m.backend() != "cpu";
        models.push((m, mixed));
    }
    for (model, mixed) in &models {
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
        // EAGLE-3 on Metal fills its cache on the GPU for prompt batches and
        // on the CPU for single tokens, which round differently (the CPU
        // rounds a product's input to Q8). So its drafts may differ with the
        // path taken; the CPU model above compares them exactly.
        let same_drafts = |a: &[Vec<u32>], b: &[Vec<u32>]| {
            if !*mixed {
                assert_eq!(a, b);
            }
        };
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
        let (long, bytes) = fresh(tokens.len());
        same_drafts(&long, &probe(&halves));
        assert_eq!(bytes, halves.bytes());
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
                same_drafts(&probe(&st), &next);
                // Twice: the second draft replaces the first one's entry.
                for _ in 0..2 {
                    let d = model.draft(&mut st, tokens[n], 3).unwrap();
                    same_drafts(&[d], &next[tokens[n] as usize..][..1]);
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
                same_drafts(&probe(&st), &next);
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
    let cpu = Model::open_cpu(&path, None, 1 << 30, 2).unwrap();
    let tokens: Vec<u32> = (0..20).map(|i| (i * 7 + 3) % VOCAB as u32).collect();
    let (a, b) = (run(&gpu, &tokens), run(&cpu, &tokens));
    for (x, y) in a.iter().flatten().zip(b.iter().flatten()) {
        assert!((x - y).abs() < 1e-3 * (1.0 + y.abs()), "{x} vs {y}");
    }
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn gpt_oss_gpu_cache_survives_growth_rewind_and_snapshot() {
    let dir = tmpdir("oss-kv");
    // Compare cache behaviour without Q8 activation rounding in the CPU head.
    let path = build_oss_with(&dir, "output.weight", HEADS, KV);
    let gpu = Model::open(&path, None, 1 << 30, 2).unwrap();
    if gpu.backend() == "cpu" {
        std::fs::remove_dir_all(dir).ok();
        return;
    }
    let cpu = Model::open_cpu(&path, None, 1 << 30, 2).unwrap();
    let (mut dev, mut host) = (gpu.new_state(), cpu.new_state());
    let tokens: Vec<u32> = (0..40).map(|i| (i * 7 + 3) % VOCAB as u32).collect();
    let check = |a: &[f32], b: &[f32]| {
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b) {
            assert!((x - y).abs() < 1e-3 * (1.0 + y.abs()), "{x} vs {y}");
        }
    };
    // Cross the sliding window and grow past the initial 1024 floats per store.
    for end in [6, 7, 8, 16, 17, 31] {
        let ids = &tokens[dev.pos..end];
        check(
            &gpu.forward_batch(&mut dev, ids, None).unwrap(),
            &cpu.forward_batch(&mut host, ids, None).unwrap(),
        );
    }
    // Reject all proposals, then snapshot only the kept prefix.
    gpu.verify(&mut dev, tokens[31], &[1, 2, 3], &mut |_| 4, &|_| false)
        .unwrap();
    cpu.forward(&mut host, tokens[31], None).unwrap();
    assert_eq!(dev.pos, 32);
    let mut resumed = dev.clone();
    for &id in &tokens[32..] {
        let got = gpu.forward(&mut dev, id, None).unwrap();
        check(&got, &cpu.forward(&mut host, id, None).unwrap());
        assert_eq!(got, gpu.forward(&mut resumed, id, None).unwrap());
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
    let mut m = Model::open_cpu(&path, None, 1, 2).unwrap();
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
    for l in 0..4 {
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

/// A gpt-oss prompt is a sweep too: what replies used stays cached.
#[test]
fn a_gpt_oss_prompt_keeps_cached_experts() {
    let dir = tmpdir("osssweep");
    let path = build_oss(&dir);
    let mut m = Model::open_cpu(&path, None, 1 << 30, 2).unwrap();
    // The prompt loads 11 more experts, over both layers: not all of them fit,
    // but a layer's own and the 2 used before do.
    let expert = m.experts.total_bytes() / 32;
    m.experts.set_budget(10 * expert);
    m.experts.get(0, &[3, 7]).unwrap();
    let prompt: Vec<u32> = (0..40).map(|i| (i * 7 + 3) % VOCAB as u32).collect();
    m.forward_batch(&mut m.new_state(), &prompt, None).unwrap();
    let before = m.experts.stats().misses;
    m.experts.get(0, &[3, 7]).unwrap();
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

/// Prompts over 16 tokens with 8 query heads to a KV head take their own
/// attention kernel on CUDA.
#[test]
fn gpu_matches_cpu_gpt_oss_prompt() {
    let dir = tmpdir("gpuoss");
    let path = build_oss_with(&dir, "output.weight#q8", 16, 2);
    let gpu = Model::open(&path, None, 1 << 30, 2).unwrap();
    if gpu.backend() == "cpu" {
        eprintln!("no usable GPU; skipped");
        return;
    }
    let cpu = Model::open_cpu(&path, None, 1 << 30, 2).unwrap();
    let tokens: Vec<u32> = (0..41).map(|i| (i * 7 + 3) % VOCAB as u32).collect();
    let logits = |m: &Model| {
        let mut st = m.new_state();
        // The second batch starts after earlier keys.
        let a = m.forward_batch(&mut st, &tokens[..20], None).unwrap();
        let b = m.forward_batch(&mut st, &tokens[20..], None).unwrap();
        // A reply has its own kernel too.
        let c = m.forward_batch(&mut st, &tokens[..1], None).unwrap();
        [a, b, c]
    };
    let (a, b) = (logits(&gpu), logits(&cpu));
    for (x, y) in a.iter().flatten().zip(b.iter().flatten()) {
        // Looser than the other GPU tests: CUDA attends here in half precision,
        // and Metal is already 1.8e-3 off on this model.
        assert!((x - y).abs() < 5e-3 * (1.0 + y.abs()), "{x} vs {y}");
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
    let cpu = Model::open_cpu(&path, None, 1 << 30, 2).unwrap();
    let tokens: Vec<u32> = (0..20).map(|i| (i * 7 + 3) % VOCAB as u32).collect();
    let (a, b) = (run(&gpu, &tokens), run(&cpu, &tokens));
    for (x, y) in a.iter().flatten().zip(b.iter().flatten()) {
        assert!((x - y).abs() < 1e-3 * (1.0 + y.abs()), "{x} vs {y}");
    }
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn early_reads_change_no_logits() {
    let dir = tmpdir("early");
    let path = build_model(&dir, false);
    let split = build_model(&dir, true);
    let tokens: Vec<u32> = (0..60).map(|i| (i * 7 + 3) % VOCAB as u32).collect();
    // One expert, about ten of the 32, and all of them.
    let one = (3 * D * FF * 4) as usize;
    for path in [&path, &split] {
        let mut want = None;
        for budget in [1, 10 * one, 1 << 30] {
            // Off, then on with these threads while guessing.
            for threads in [None, Some(1), Some(2), Some(8), Some(usize::MAX)] {
                // With the usual thresholds, and always guessing.
                for always in [false, true] {
                    let mut m = Model::open_cpu(path, None, budget, 2).unwrap();
                    m.early.on = threads.is_some();
                    m.early.threads = threads;
                    if always {
                        (m.early.on_above, m.early.threads_on_above) = (-1.0, -1.0);
                    }
                    let mut st = m.new_state();
                    m.forward_batch(&mut st, &tokens[..4], None).unwrap();
                    let logits: Vec<Vec<f32>> = tokens[4..]
                        .iter()
                        .map(|&t| m.forward(&mut st, t, None).unwrap())
                        .collect();
                    assert_eq!(
                        want.get_or_insert_with(|| logits.clone()),
                        &logits,
                        "budget {budget} threads {threads:?} always {always}"
                    );
                    let guessed = m.experts.stats().early.issued;
                    if threads.is_none() {
                        assert_eq!(guessed, 0);
                    } else if always && budget == 10 * one {
                        assert!(guessed > 0, "nothing read ahead");
                    }
                }
            }
        }
    }
    std::fs::remove_dir_all(dir).ok();
}

/// The same on the default backend, whose routed path reads ahead too.
#[test]
fn early_reads_change_no_logits_on_the_gpu() {
    let dir = tmpdir("early-gpu");
    let path = build_model(&dir, false);
    let tokens: Vec<u32> = (0..40).map(|i| (i * 7 + 3) % VOCAB as u32).collect();
    // About twenty experts of the 32: room for guesses in a pass of a few tokens.
    let budget = (20 * 3 * D * FF * 4) as usize;
    let run = |on| {
        let mut m = Model::open(&path, None, budget, 2).unwrap();
        m.early.on = on;
        (m.early.on_above, m.early.threads_on_above) = (-1.0, -1.0);
        let mut st = m.new_state();
        // A prompt pass, then one token at a time, then a few as with drafts.
        let first = m.forward_batch(&mut st, &tokens[..12], None).unwrap();
        let prompt = m.experts.stats().early.issued;
        if m.backend() == "metal" {
            assert_eq!(prompt > 0, on, "{prompt} guesses in the prompt");
        }
        let mut logits: Vec<Vec<f32>> = tokens[12..37]
            .iter()
            .map(|&t| m.forward(&mut st, t, None).unwrap())
            .collect();
        logits.push(first);
        let guessed = m.experts.stats().early.issued - prompt;
        // The GPU backends that take the experts read none ahead.
        if !["cuda", "vulkan"].contains(&m.backend()) {
            assert_eq!(guessed > 0, on, "{guessed} guesses");
        }
        let before = m.experts.stats().early.issued;
        logits.push(m.forward_batch(&mut st, &tokens[37..], None).unwrap());
        if m.backend() == "metal" {
            let few = m.experts.stats().early.issued - before;
            assert_eq!(few > 0, on, "{few} guesses for a few tokens");
        }
        logits
    };
    assert_eq!(run(true), run(false));
    std::fs::remove_dir_all(dir).ok();
}

/// The drift guess needs the previous token's router inputs: none after a
/// rewind or in a new conversation. Reads ahead change no logits meanwhile.
#[test]
fn drift_guess_forgets_on_rewind_and_new_conversation() {
    let dir = tmpdir("drift");
    let (path, mtp) = build(&dir, false, true);
    let tokens: Vec<u32> = (0..40).map(|i| (i * 11 + 5) % VOCAB as u32).collect();
    let one = (3 * D * FF * 4) as usize;
    // (logits, the guesses each one-token pass queued).
    let run = |on: bool| {
        let mut m = Model::open_cpu(&path, mtp.as_deref(), 10 * one, 2).unwrap();
        m.early.on = on;
        (m.early.on_above, m.early.threads_on_above) = (-1.0, -1.0);
        let (mut logits, mut queued) = (vec![], vec![]);
        let mut step = |st: &mut thetaspool::model::State, t: u32| {
            let before = m.experts.stats().early.issued;
            logits.push(m.forward(st, t, None).unwrap());
            queued.push(m.experts.stats().early.issued - before);
        };
        let mut st = m.new_state();
        m.forward_batch(&mut st, &tokens[..4], None).unwrap();
        tokens[4..20].iter().for_each(|&t| step(&mut st, t));
        // Two drafts of which the first is rejected: a rewind.
        let drafts = [tokens[21], tokens[22]];
        let wrong = (tokens[21] + 1) % VOCAB as u32;
        let got = m
            .verify(&mut st, tokens[20], &drafts, &mut |_| wrong, &|_| false)
            .unwrap();
        assert_eq!((got.len(), st.pos), (1, 21));
        tokens[21..30].iter().for_each(|&t| step(&mut st, t));
        let mut new = m.new_state();
        tokens[30..].iter().for_each(|&t| step(&mut new, t));
        (logits, queued)
    };
    let (want, none) = run(false);
    assert!(none.iter().all(|&q| q == 0));
    // The first pass after the rewind and the first of the new conversation.
    let (after_rewind, fresh) = (16, 25);
    let (logits, queued) = run(true);
    assert_eq!(logits, want);
    assert_eq!((queued[after_rewind], queued[fresh]), (0, 0), "{queued:?}");
    assert!(queued.iter().sum::<u64>() > 0, "{queued:?}");
    // Three layers are guessed, never layer 0: one expert each, half the top 2.
    assert!(queued.iter().all(|&q| q <= 3), "{queued:?}");
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn split_head_picks_the_same_tokens_and_logits() {
    let dir = tmpdir("splithead");
    let path = build_head(&dir, false, false, "output.weight#q8").0;
    let open = || Model::open_cpu(&path, None, 1 << 30, 2).unwrap();
    let (whole, mut split) = (open(), open());
    assert_eq!(split.split_head().is_some(), cfg!(target_arch = "x86_64"));
    let (mut a, mut b, mut c) = (whole.new_state(), split.new_state(), split.new_state());
    let mut token = 3;
    let mut banned = vec![];
    for i in 0..40 {
        let want = whole.forward(&mut a, token, None).unwrap();
        assert_eq!(split.forward(&mut b, token, None).unwrap(), want);
        let got = split.forward_top(&mut c, token, &banned).unwrap();
        assert_eq!(got, pick(&want, &banned), "token {i}");
        // Ban some winners, so that others have to win.
        if i % 8 == 0 {
            banned.push(got);
        }
        token = (i * 7 + 3) % VOCAB as u32;
    }
    std::fs::remove_dir_all(dir).ok();
}

/// A tiny gpt-oss: two layers, the first with a sliding window of `WINDOW`,
/// 16 experts of which 4 are used, and a Q8_0 output head.
fn build_oss(dir: &Path) -> PathBuf {
    build_oss_with(dir, "output.weight#q8", HEADS, KV)
}

fn build_oss_with(dir: &Path, head: &str, n_heads: u64, n_kv: u64) -> PathBuf {
    build_oss_experts(dir, head, n_heads, n_kv, "")
}

/// [`build_oss_with`], with `exps` after the expert weights' names (`#q8`).
fn build_oss_experts(dir: &Path, head: &str, n_heads: u64, n_kv: u64, exps: &str) -> PathBuf {
    const L: u64 = 2;
    let mut seed = 0x1234_5678_9ABC_DEF1;
    let mut t: Vec<(String, Vec<u64>, Vec<f32>)> = Vec::new();
    let mut tensor = |name: String, dims: Vec<u64>| {
        let n = dims.iter().product();
        let data = rand(n, 1.5 / (dims[0] as f32).sqrt(), &mut seed);
        t.push((name, dims, data));
    };
    tensor("token_embd.weight".into(), vec![D, VOCAB]);
    tensor(head.into(), vec![D, VOCAB]);
    tensor("output_norm.weight".into(), vec![D]);
    for l in 0..L {
        let p = format!("blk.{l}");
        let (heads, kv) = (n_heads * HD, n_kv * HD);
        for (name, dims) in [
            ("attn_q", vec![D, heads]),
            ("attn_k", vec![D, kv]),
            ("attn_v", vec![D, kv]),
            ("attn_output", vec![heads, D]),
            ("ffn_gate_inp", vec![D, 16]),
        ] {
            tensor(format!("{p}.{name}.weight"), dims.clone());
            tensor(format!("{p}.{name}.bias"), vec![dims[1]]);
        }
        tensor(format!("{p}.attn_norm.weight"), vec![D]);
        tensor(format!("{p}.post_attention_norm.weight"), vec![D]);
        tensor(format!("{p}.attn_sinks.weight"), vec![n_heads]);
        for (name, cols, rows) in [("gate", D, FF), ("up", D, FF), ("down", FF, D)] {
            let weight = format!("{p}.ffn_{name}_exps.weight{exps}");
            tensor(weight, vec![cols, rows, 16]);
            tensor(format!("{p}.ffn_{name}_exps.bias"), vec![rows, 16]);
        }
    }
    let k = |name: &str| -> &'static str { format!("gpt-oss.{name}").leak() };
    let meta = vec![
        ("general.architecture", Meta::Str("gpt-oss")),
        (k("block_count"), Meta::U32(L as u32)),
        (k("embedding_length"), Meta::U32(D as u32)),
        (k("attention.head_count"), Meta::U32(n_heads as u32)),
        (k("attention.head_count_kv"), Meta::U32(n_kv as u32)),
        (k("attention.key_length"), Meta::U32(HD as u32)),
        (k("attention.layer_norm_rms_epsilon"), Meta::F32(1e-5)),
        (k("attention.sliding_window"), Meta::U32(WINDOW as u32)),
        (k("rope.freq_base"), Meta::F32(10000.0)),
        (k("expert_count"), Meta::U32(16)),
        (k("expert_used_count"), Meta::U32(4)),
    ];
    let path = dir.join("oss.gguf");
    write_gguf(&path, &meta, &t);
    path
}

const WINDOW: u64 = 7;

/// What a tiny EAGLE-3 file says about its target.
struct Target {
    hidden: u64,
    vocab: u64,
    layers: [u32; 3],
}

const OSS: Target = Target {
    hidden: D,
    vocab: VOCAB,
    layers: [1, 0, 1],
};

/// A tiny EAGLE-3 draft model, with a vocabulary of its own that maps to
/// every other target token.
fn build_eagle(dir: &Path, name: &str, t: Target) -> PathBuf {
    let mut seed = 0x0BAD_5EED_1234_5678;
    let mut out: Vec<(String, Vec<u64>, Vec<f32>)> = Vec::new();
    let draft_vocab = VOCAB / 2;
    let (heads, kv) = (HEADS * HD, KV * HD);
    for (name, dims) in [
        ("token_embd", vec![D, t.vocab]),
        ("output#q8", vec![D, draft_vocab]),
        ("fc#q8", vec![3 * t.hidden, D]),
        ("blk.0.attn_q", vec![2 * D, heads]),
        ("blk.0.attn_k", vec![2 * D, kv]),
        ("blk.0.attn_v", vec![2 * D, kv]),
        ("blk.0.attn_output", vec![heads, D]),
        ("blk.0.ffn_gate", vec![D, FF]),
        ("blk.0.ffn_up", vec![D, FF]),
        ("blk.0.ffn_down", vec![FF, D]),
    ] {
        let n = dims.iter().product();
        let data = rand(n, 1.5 / (dims[0] as f32).sqrt(), &mut seed);
        let name = match name.strip_suffix("#q8") {
            Some(name) => format!("{name}.weight#q8"),
            None => format!("{name}.weight"),
        };
        out.push((name, dims, data));
    }
    for (name, n, w) in [
        ("enc.output_norm", 3 * t.hidden, 1.0),
        ("blk.0.attn_norm", D, 1.0),
        ("blk.0.attn_norm_2", D, 1.0),
        ("blk.0.ffn_norm", D, 1.0),
        // Large, so the draft is sure enough of its tokens to keep them.
        ("output_norm", D, 100.0),
    ] {
        out.push((format!("{name}.weight"), vec![n], vec![w; n as usize]));
    }
    let map = (0..draft_vocab).map(|i| (2 * i + 1) as f32).collect();
    out.push(("d2t#i64".into(), vec![draft_vocab], map));
    let k = |name: &str| -> &'static str { format!("eagle3.{name}").leak() };
    let meta = vec![
        ("general.architecture", Meta::Str("eagle3")),
        (k("target_layers"), Meta::ArrU32(t.layers.to_vec())),
        (k("target_hidden_size"), Meta::U32(t.hidden as u32)),
        (k("norm_before_residual"), Meta::Bool(true)),
        (k("norm_before_fc"), Meta::Bool(true)),
        (k("block_count"), Meta::U32(1)),
        (k("embedding_length"), Meta::U32(D as u32)),
        (k("feed_forward_length"), Meta::U32(FF as u32)),
        (k("attention.head_count"), Meta::U32(HEADS as u32)),
        (k("attention.head_count_kv"), Meta::U32(KV as u32)),
        (k("attention.key_length"), Meta::U32(HD as u32)),
        (k("attention.layer_norm_rms_epsilon"), Meta::F32(1e-5)),
        (k("rope.freq_base"), Meta::F32(10000.0)),
    ];
    let path = dir.join(name);
    write_gguf(&path, &meta, &out);
    path
}

/// A draft file for another model or architecture is refused, and so are
/// CUDA and Vulkan.
#[test]
fn a_wrong_draft_file_is_refused() {
    let dir = tmpdir("wrongdraft");
    let oss = build_oss(&dir);
    let (qwen, mtp) = build(&dir, false, true);
    let mtp = mtp.unwrap();
    let good = build_eagle(&dir, "eagle3-good.gguf", OSS);
    let refused = |model: &Path, side: &Path, why: &str| {
        let e = Model::open_cpu(model, Some(side), 1 << 30, 2)
            .err()
            .unwrap_or_else(|| panic!("opened: {why}"))
            .to_string();
        assert!(e.contains(why), "{e}");
    };
    refused(&qwen, &good, "for gpt-oss only");
    refused(&oss, &mtp, "EAGLE-3");
    for (name, t, why) in [
        (
            "h",
            Target {
                hidden: D / 2,
                ..OSS
            },
            "hidden size",
        ),
        (
            "v",
            Target {
                vocab: VOCAB - 1,
                ..OSS
            },
            "vocabulary",
        ),
        (
            "l",
            Target {
                layers: [0, 1, 2],
                ..OSS
            },
            "target_layers",
        ),
    ] {
        refused(&oss, &build_eagle(&dir, name, t), why);
    }
    // On a GPU: a message, not wrong text.
    match Model::open(&oss, Some(&good), 1 << 30, 2) {
        Ok(m) => assert!(["cpu", "metal"].contains(&m.backend())),
        Err(e) => assert!(e.to_string().contains("--cpu"), "{e}"),
    }
    std::fs::remove_dir_all(dir).ok();
}

/// Both architectures' models on the CPU, also each with its draft model, and
/// each also with its head split where it can be.
fn drafting_models(dir: &Path) -> Vec<(&'static str, Model)> {
    let oss = build_oss(dir);
    let eagle = build_eagle(dir, "eagle3-oss.gguf", OSS);
    let (qwen, mtp) = build_head(dir, false, true, "output.weight#q8");
    let open = |path: &Path, mtp: Option<&Path>, split: bool| {
        let mut m = Model::open_cpu(path, mtp, 1 << 30, 2).unwrap();
        if split {
            m.split_head();
        }
        m
    };
    let mut models = vec![];
    for split in [false, true] {
        models.push(("gpt-oss", open(&oss, None, split)));
        models.push(("gpt-oss eagle3", open(&oss, Some(&eagle), split)));
        models.push(("qwen4", open(&qwen, None, split)));
        models.push(("qwen4 mtp", open(&qwen, mtp.as_deref(), split)));
    }
    models
}

const PROMPT: [u32; 9] = [3, 14, 15, 9, 2, 6, 5, 3, 5];

/// The greedy reply of `n` tokens, one pass each.
fn greedy(model: &Model, banned: &[u32], n: usize) -> Vec<u32> {
    let mut st = model.new_state();
    let logits = model.forward_batch(&mut st, &PROMPT, None).unwrap();
    let mut out = vec![pick(&logits, banned)];
    while out.len() < n {
        let next = *out.last().unwrap();
        out.push(model.forward_top(&mut st, next, banned).unwrap());
    }
    out
}

/// The same reply, `step` giving the tokens that follow the last picked one.
fn drafted(
    model: &Model,
    banned: &[u32],
    n: usize,
    stop: &[u32],
    mut step: impl FnMut(&mut thetaspool::model::State, u32, &[u32]) -> Vec<u32>,
) -> Vec<u32> {
    let mut st = model.new_state();
    let logits = model.forward_batch(&mut st, &PROMPT, None).unwrap();
    let mut out = vec![pick(&logits, banned)];
    while out.len() < n && !stop.contains(out.last().unwrap()) {
        let next = *out.last().unwrap();
        let got = step(&mut st, next, &out);
        let cut = got.iter().position(|t| stop.contains(t));
        assert!(
            cut.is_none_or(|i| i == got.len() - 1),
            "a token after a stop"
        );
        out.extend(got);
    }
    out.truncate(n);
    out
}

#[test]
fn every_draft_setting_writes_the_same_text() {
    let dir = tmpdir("drafting");
    let mut models = drafting_models(&dir);
    // EAGLE-3 drafts on Metal too, from the streams its passes copy out.
    // Its own directory: Windows cannot rewrite a file that `models` still maps.
    let gpu = tmpdir("drafting-gpu");
    let (oss, eagle) = (build_oss(&gpu), build_eagle(&gpu, "eagle3-gpu.gguf", OSS));
    if let Ok(m) = Model::open(&oss, Some(&eagle), 1 << 30, 2) {
        models.push(("gpt-oss eagle3, gpu", m));
    }
    for (name, model) in &models {
        // Past the window, so that a rewind crosses it.
        let n = 40;
        let want = greedy(model, &[], n);
        // One that the reply holds past its start, to ban and to stop at.
        let one = *want.iter().find(|&&t| t != want[0]).unwrap();
        let without = greedy(model, &[one], n);
        assert!(!without.contains(&one));
        let cut = want.iter().position(|&t| t == one).unwrap();
        for (stop, banned, want) in [
            (vec![], vec![], want.clone()),
            (vec![one], vec![], want[..=cut].to_vec()),
            (vec![], vec![one], without),
        ] {
            let is_stop = |t: u32| stop.contains(&t);
            // Drafts that are right, wrong from some position on, or stop tokens.
            for right in 0..=4 {
                for len in 1..=6 {
                    let got = drafted(model, &banned, n, &stop, |st, next, out| {
                        let drafts: Vec<u32> = (0..len)
                            .map(|i| {
                                let t = want.get(out.len() + i).copied().unwrap_or(one);
                                if i < right { t } else { (t + 1) % VOCAB as u32 }
                            })
                            .collect();
                        model
                            .verify_top(st, next, &drafts, &banned, &is_stop)
                            .unwrap()
                    });
                    assert_eq!(got, want, "{name}: {right} right of {len}");
                }
            }
            // Drafts from the draft model itself.
            if model.mtp {
                for most in [1, 3, 6] {
                    let (mut made, mut accepted) = (0, 0);
                    let got = drafted(model, &banned, n, &stop, |st, next, _| {
                        let drafts = model.draft(st, next, most).unwrap();
                        let got = model
                            .verify_top(st, next, &drafts, &banned, &is_stop)
                            .unwrap();
                        made += drafts.len();
                        accepted += got.len() - 1;
                        got
                    });
                    assert_eq!(got, want, "{name}: {accepted} of {made} drafts");
                    assert!(made > 0, "{name}: no drafts");
                }
            }
        }
    }
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn passes_of_a_few_tokens_give_the_same_logits_and_rewind() {
    let dir = tmpdir("fewtokens");
    for (name, model) in &drafting_models(&dir) {
        let tokens: Vec<u32> = (0..30).map(|i| (i * 11 + 5) % VOCAB as u32).collect();
        let mut st = model.new_state();
        let want: Vec<Vec<f32>> = tokens
            .iter()
            .map(|&t| model.forward(&mut st, t, None).unwrap())
            .collect();
        for size in 1..=5 {
            let mut st = model.new_state();
            let mut at = 0;
            while at + size <= tokens.len() {
                // All drafts right: the logits of every row come to `pick`.
                let drafts = &tokens[at + 1..at + size];
                let mut rows = vec![];
                let mut pick = |lg: &[f32]| {
                    rows.push(lg.to_vec());
                    // Accept up to `keep` drafts, then differ.
                    let keep = (at / size) % size;
                    drafts
                        .get(rows.len() - 1)
                        .filter(|_| rows.len() <= keep)
                        .map_or(VOCAB as u32, |&t| t)
                };
                let kept = model
                    .verify(&mut st, tokens[at], drafts, &mut pick, &|_| false)
                    .unwrap()
                    .len();
                for (i, row) in rows.iter().enumerate() {
                    assert_eq!(row, &want[at + i], "{name}: size {size}, token {}", at + i);
                }
                // What was rewound is run again by the next pass.
                at += kept;
                assert_eq!(st.pos, at, "{name}: size {size}");
            }
        }
    }
    std::fs::remove_dir_all(dir).ok();
}

// ---------- gemma4 ----------

// Three layers: sliding, full, sliding. Heads are wider in the full one.
const G_D: usize = 64;
const G_HEADS: usize = 4;
const G_HD: usize = 32; // sliding
const G_HD_FULL: usize = 64;
const G_KV: [usize; 3] = [2, 1, 2];
const G_SLIDES: [bool; 3] = [true, false, true];
const G_WINDOW: usize = 5;
const G_SHARED: usize = 48;
const G_FF: usize = 32;
const G_EXPERTS: usize = 16;
const G_TOP: usize = 4;
const G_VOCAB: usize = 50;
/// Unrotated pairs of the full layer's heads, after these.
const G_ROTATED: usize = 8;
const G_CAP: f32 = 4.0;
const G_EPS: f32 = 1e-6;

type Weights = std::collections::HashMap<String, Vec<f32>>;

/// A tiny gemma4 model and its weights. `fused`: gate and up in
/// `ffn_gate_up_exps`, gate rows first. `q8`: the experts as Q8_0.
fn build_gemma(dir: &Path, fused: bool, q8: bool) -> (PathBuf, Weights) {
    build_gemma_sized(dir, fused, q8, G_HD, G_HD_FULL)
}

/// [`build_gemma`] with head sizes `swa_hd` (sliding) and `full_hd`.
fn build_gemma_sized(
    dir: &Path,
    fused: bool,
    q8: bool,
    swa_hd: usize,
    full_hd: usize,
) -> (PathBuf, Weights) {
    let mut seed = 0x2468_ACE0_1357_9BDF;
    let mut t: Vec<(String, Vec<u64>, Vec<f32>)> = Vec::new();
    let d = G_D as u64;
    let mut tensor = |name: String, dims: Vec<u64>, scale: f32| {
        let n = dims.iter().product();
        let data = rand(n, scale, &mut seed);
        t.push((name, dims, data));
    };
    let by_fan_in = |cols: usize| 1.5 / (cols as f32).sqrt();
    tensor("token_embd.weight".into(), vec![d, G_VOCAB as u64], 0.2);
    tensor("output_norm.weight".into(), vec![d], 2.0);
    for l in 0..3 {
        let p = format!("blk.{l}");
        let hd = if G_SLIDES[l] { swa_hd } else { full_hd } as u64;
        let (q, kv) = (G_HEADS as u64 * hd, G_KV[l] as u64 * hd);
        for (name, cols, rows) in [
            ("attn_q", d, q),
            ("attn_k", d, kv),
            ("attn_v", d, kv),
            ("attn_output", q, d),
            ("ffn_gate", d, G_SHARED as u64),
            ("ffn_up", d, G_SHARED as u64),
            ("ffn_down", G_SHARED as u64, d),
            ("ffn_gate_inp", d, G_EXPERTS as u64),
        ] {
            // As in 26B, whose full layers use the keys as values.
            if name == "attn_v" && !G_SLIDES[l] {
                continue;
            }
            let name = format!("{p}.{name}.weight");
            tensor(name, vec![cols, rows], by_fan_in(cols as usize));
        }
        for name in [
            "attn_norm",
            "post_attention_norm",
            "ffn_norm",
            "post_ffw_norm",
            "post_ffw_norm_1",
            "post_ffw_norm_2",
            "pre_ffw_norm_2",
        ] {
            tensor(format!("{p}.{name}.weight"), vec![d], 1.5);
        }
        tensor(format!("{p}.attn_q_norm.weight"), vec![hd], 2.0);
        tensor(format!("{p}.attn_k_norm.weight"), vec![hd], 2.0);
        tensor(format!("{p}.layer_output_scale.weight"), vec![1], 1.5);
        tensor(format!("{p}.ffn_gate_inp.scale"), vec![d], 8.0);
        tensor(
            format!("{p}.ffn_down_exps.scale"),
            vec![G_EXPERTS as u64],
            3.0,
        );
    }
    let (ff, e) = (G_FF as u64, G_EXPERTS as u64);
    let q = if q8 { "#q8" } else { "" };
    for l in 0..3 {
        let p = format!("blk.{l}.ffn_");
        let gate = rand(d * ff * e, by_fan_in(G_D), &mut seed);
        let up = rand(d * ff * e, by_fan_in(G_D), &mut seed);
        if fused {
            let rows = d as usize * G_FF;
            let both = gate
                .chunks(rows)
                .zip(up.chunks(rows))
                .flat_map(|(g, u)| [g, u].concat())
                .collect();
            t.push((
                format!("{p}gate_up_exps.weight{q}"),
                vec![d, 2 * ff, e],
                both,
            ));
        } else {
            t.push((format!("{p}gate_exps.weight{q}"), vec![d, ff, e], gate));
            t.push((format!("{p}up_exps.weight{q}"), vec![d, ff, e], up));
        }
        let down = rand(ff * d * e, by_fan_in(G_FF), &mut seed);
        t.push((format!("{p}down_exps.weight{q}"), vec![ff, d, e], down));
    }
    let mut factors = vec![1.0; full_hd / 2];
    factors[G_ROTATED..].fill(1e30);
    t.push((
        "rope_freqs.weight".into(),
        vec![full_hd as u64 / 2],
        factors,
    ));
    let k = |name: &str| -> &'static str { format!("gemma4.{name}").leak() };
    let u = |x: usize| Meta::U32(x as u32);
    let meta = vec![
        ("general.architecture", Meta::Str("gemma4")),
        (k("block_count"), u(3)),
        (k("embedding_length"), u(G_D)),
        (k("attention.head_count"), u(G_HEADS)),
        (
            k("attention.head_count_kv"),
            Meta::ArrU32(G_KV.iter().map(|&x| x as u32).collect()),
        ),
        (k("attention.key_length"), u(full_hd)),
        (k("attention.key_length_swa"), u(swa_hd)),
        (k("attention.layer_norm_rms_epsilon"), Meta::F32(G_EPS)),
        (k("attention.sliding_window"), u(G_WINDOW)),
        (
            k("attention.sliding_window_pattern"),
            Meta::ArrBool(G_SLIDES.to_vec()),
        ),
        (k("rope.freq_base"), Meta::F32(1e6)),
        (k("rope.freq_base_swa"), Meta::F32(1e4)),
        (k("rope.dimension_count"), u(full_hd)),
        (k("rope.dimension_count_swa"), u(swa_hd)),
        (k("expert_count"), u(G_EXPERTS)),
        (k("expert_used_count"), u(G_TOP)),
        (k("final_logit_softcapping"), Meta::F32(G_CAP)),
    ];
    let path = dir.join(format!("gemma-{fused}-{q8}.gguf"));
    write_gguf(&path, &meta, &t);
    let weights = t.into_iter().map(|(n, _, d)| (n, d)).collect();
    (path, weights)
}

/// The logits after each of `tokens`, computed plainly in f64 from the F32
/// weights: the whole sequence at once, no caches.
fn gemma_reference(w: &Weights, tokens: &[u32]) -> Vec<Vec<f64>> {
    let get = |n: &str| -> Vec<f64> { w[n].iter().map(|&x| x as f64).collect() };
    let mul = |m: &[f64], x: &[f64]| -> Vec<f64> {
        m.chunks(x.len())
            .map(|r| r.iter().zip(x).map(|(a, b)| a * b).sum())
            .collect()
    };
    let rms = |x: &[f64]| -> Vec<f64> {
        let ms = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
        x.iter().map(|v| v / (ms + G_EPS as f64).sqrt()).collect()
    };
    let times =
        |a: &[f64], b: &[f64]| -> Vec<f64> { a.iter().zip(b).map(|(a, b)| a * b).collect() };
    let plus = |a: &[f64], b: &[f64]| -> Vec<f64> { a.iter().zip(b).map(|(a, b)| a + b).collect() };
    let norm = |x: &[f64], n: &str| times(&rms(x), &get(n));
    let gelu = |x: f64| {
        let k = (2.0 / std::f64::consts::PI).sqrt();
        0.5 * x * (1.0 + (k * x * (1.0 + 0.044715 * x * x)).tanh())
    };
    let ffn = |g: &[f64], u: &[f64], down: &[f64], x: &[f64]| {
        let a: Vec<f64> = mul(g, x)
            .iter()
            .zip(mul(u, x))
            .map(|(&g, u)| gelu(g) * u)
            .collect();
        mul(down, &a)
    };
    let embd = get("token_embd.weight");
    let mut h: Vec<Vec<f64>> = tokens
        .iter()
        .map(|&t| {
            let row = &embd[t as usize * G_D..][..G_D];
            row.iter().map(|v| v * (G_D as f64).sqrt()).collect()
        })
        .collect();
    for l in 0..3 {
        let n = |name: &str| format!("blk.{l}.{name}.weight");
        let hd = if G_SLIDES[l] { G_HD } else { G_HD_FULL };
        let (nkv, theta) = (G_KV[l], if G_SLIDES[l] { 1e4f64 } else { 1e6 });
        // RMS per head, weighted when `weight` is, then RoPE when a query or key.
        let heads = |x: Vec<f64>, weight: Option<&str>, p: Option<usize>| -> Vec<f64> {
            x.chunks(hd)
                .flat_map(|c| {
                    let mut c = rms(c);
                    if let Some(weight) = weight {
                        c = times(&c, &get(&n(weight)));
                    }
                    for i in 0..hd / 2 {
                        let Some(p) = p else { break };
                        if !G_SLIDES[l] && i >= G_ROTATED {
                            break;
                        }
                        let angle = p as f64 * theta.powf(-(2.0 * i as f64) / hd as f64);
                        let (s, co) = angle.sin_cos();
                        let (a, b) = (c[i], c[i + hd / 2]);
                        (c[i], c[i + hd / 2]) = (a * co - b * s, a * s + b * co);
                    }
                    c
                })
                .collect()
        };
        let xs: Vec<Vec<f64>> = h.iter().map(|h| norm(h, &n("attn_norm"))).collect();
        let q: Vec<Vec<f64>> = (xs.iter().enumerate())
            .map(|(p, x)| heads(mul(&get(&n("attn_q")), x), Some("attn_q_norm"), Some(p)))
            .collect();
        let k: Vec<Vec<f64>> = (xs.iter().enumerate())
            .map(|(p, x)| heads(mul(&get(&n("attn_k")), x), Some("attn_k_norm"), Some(p)))
            .collect();
        let v: Vec<Vec<f64>> = xs
            .iter()
            .map(|x| {
                let m = if G_SLIDES[l] { "attn_v" } else { "attn_k" };
                heads(mul(&get(&n(m)), x), None, None)
            })
            .collect();
        for p in 0..tokens.len() {
            let lo = if G_SLIDES[l] {
                (p + 1).saturating_sub(G_WINDOW)
            } else {
                0
            };
            let mut out = vec![0.0; G_HEADS * hd];
            for (head, o) in out.chunks_mut(hd).enumerate() {
                let g = head / (G_HEADS / nkv);
                let qh = &q[p][head * hd..][..hd];
                let sc: Vec<f64> = (lo..=p)
                    .map(|j| times(qh, &k[j][g * hd..][..hd]).iter().sum())
                    .collect();
                let max = sc.iter().cloned().fold(f64::MIN, f64::max);
                let sum: f64 = sc.iter().map(|s| (s - max).exp()).sum();
                for (j, s) in (lo..=p).zip(&sc) {
                    let a = (s - max).exp() / sum;
                    o.iter_mut()
                        .zip(&v[j][g * hd..][..hd])
                        .for_each(|(o, v)| *o += a * v);
                }
            }
            let y = norm(
                &mul(&get(&n("attn_output")), &out),
                &n("post_attention_norm"),
            );
            h[p] = plus(&h[p], &y);
        }
        for h in &mut h {
            let shared = ffn(
                &get(&n("ffn_gate")),
                &get(&n("ffn_up")),
                &get(&n("ffn_down")),
                &norm(h, &n("ffn_norm")),
            );
            let shared = norm(&shared, &n("post_ffw_norm_1"));
            let x = norm(h, &n("pre_ffw_norm_2"));
            let scale = get(&format!("blk.{l}.ffn_gate_inp.scale"));
            let r: Vec<f64> = times(&rms(h), &scale)
                .iter()
                .map(|v| v / (G_D as f64).sqrt())
                .collect();
            let logits = mul(&get(&n("ffn_gate_inp")), &r);
            let mut order: Vec<usize> = (0..G_EXPERTS).collect();
            order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
            let top = &order[..G_TOP];
            let sum: f64 = top.iter().map(|&e| logits[e].exp()).sum();
            let down_scale = get(&format!("blk.{l}.ffn_down_exps.scale"));
            let part = |name: &str, rows: usize, cols: usize, e: usize| -> Vec<f64> {
                match w.get(&format!("blk.{l}.ffn_{name}_exps.weight")) {
                    Some(t) => t[e * rows * cols..][..rows * cols]
                        .iter()
                        .map(|&x| x as f64)
                        .collect(),
                    None => {
                        let at = e * 2 * rows * cols + if name == "up" { rows * cols } else { 0 };
                        get(&format!("blk.{l}.ffn_gate_up_exps.weight"))[at..][..rows * cols]
                            .to_vec()
                    }
                }
            };
            let mut moe = vec![0.0; G_D];
            for &e in top {
                let y = ffn(
                    &part("gate", G_FF, G_D, e),
                    &part("up", G_FF, G_D, e),
                    &part("down", G_D, G_FF, e),
                    &x,
                );
                let weight = logits[e].exp() / sum * down_scale[e];
                moe.iter_mut().zip(y).for_each(|(m, y)| *m += weight * y);
            }
            let y = plus(&shared, &norm(&moe, &n("post_ffw_norm_2")));
            let y = plus(h, &norm(&y, &n("post_ffw_norm")));
            let s = get(&n("layer_output_scale"))[0];
            *h = y.iter().map(|v| v * s).collect();
        }
    }
    let cap = G_CAP as f64;
    h.iter()
        .map(|h| {
            let logits = mul(&embd, &norm(h, "output_norm.weight"));
            logits.iter().map(|v| cap * (v / cap).tanh()).collect()
        })
        .collect()
}

fn gemma_tokens() -> Vec<u32> {
    // Past the window, more than once.
    (0..17).map(|i| (i * 7 + 3) % G_VOCAB as u32).collect()
}

/// f16 keys and values move the logits of these random weights a little: one
/// value that rounds the other way is enough for 3e-2 (ADR 45).
fn near_f16(half: &[Vec<f32>], full: &[Vec<f32>]) {
    for (a, b) in half.iter().flatten().zip(full.iter().flatten()) {
        assert!((a - b).abs() < 0.1, "f16 {a}, f32 {b}");
    }
}

#[test]
fn gemma4_matches_a_plain_reference() {
    let dir = tmpdir("gemma-ref");
    let tokens = gemma_tokens();
    for fused in [true, false] {
        let (path, weights) = build_gemma(&dir, fused, false);
        let mut model = Model::open_cpu(&path, None, 1 << 30, 2).unwrap();
        let half = model.forward_all(&mut model.new_state(), &tokens).unwrap();
        model.keep_f32_kv();
        let got = model.forward_all(&mut model.new_state(), &tokens).unwrap();
        near_f16(&half, &got);
        let want = gemma_reference(&weights, &tokens);
        for (p, (got, want)) in got.iter().zip(&want).enumerate() {
            for (g, w) in got.iter().zip(want) {
                assert!((*g as f64 - w).abs() < 2e-3, "position {p}: {g} != {w}");
            }
        }
        // CUDA does not take this model yet.
        let any = Model::open(&path, None, 1 << 30, 2).unwrap();
        assert!(["cpu", "metal", "vulkan"].contains(&any.backend()));
        // The reference tells logits apart, so the check above means something.
        let spread = want[3].iter().cloned().fold(f64::MIN, f64::max)
            - want[3].iter().cloned().fold(f64::MAX, f64::min);
        assert!(spread > 0.5, "{spread}");
    }
    std::fs::remove_dir_all(dir).ok();
}

/// Fused gate and up read the same as two tensors, with quantised blocks
/// and a cache too small to keep an expert.
#[test]
fn gemma4_fused_experts_match_split_ones() {
    let dir = tmpdir("gemma-fused");
    let tokens = gemma_tokens();
    let logits = |fused, budget| {
        let (path, _) = build_gemma(&dir, fused, true);
        let model = Model::open_cpu(&path, None, budget, 2).unwrap();
        run(&model, &tokens)
    };
    let want = logits(false, 1 << 30);
    assert_eq!(logits(true, 1 << 30), want);
    assert_eq!(logits(true, 1), want);
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn gemma4_batches_snapshots_and_rewinds() {
    let dir = tmpdir("gemma-state");
    let (path, _) = build_gemma(&dir, true, true);
    let model = Model::open_cpu(&path, None, 1 << 30, 2).unwrap();
    let tokens = gemma_tokens();
    let one = run(&model, &tokens);
    let mut st = model.new_state();
    model.forward_batch(&mut st, &tokens[..9], None).unwrap();
    let snapshot = st.clone();
    for _ in 0..2 {
        let mut st = snapshot.clone();
        let last = model.forward_batch(&mut st, &tokens[9..], None).unwrap();
        assert_eq!(&last, one.last().unwrap());
    }
    // A wrong draft is taken back: the next token sees no trace of it.
    let mut seq = model.new_state();
    for &t in &tokens {
        model.forward(&mut seq, t, None).unwrap();
    }
    let mut st = snapshot.clone();
    model.forward_batch(&mut st, &tokens[9..16], None).unwrap();
    let kept = model
        .verify(&mut st, tokens[16], &[1, 2, 3], &mut |_| 0, &|_| false)
        .unwrap();
    assert_eq!(kept, [0]);
    assert_eq!(st.pos, seq.pos);
    assert_eq!(
        model.forward(&mut st, 7, None).unwrap(),
        model.forward(&mut seq, 7, None).unwrap()
    );
    std::fs::remove_dir_all(dir).ok();
}

/// Metal against the CPU on both layer kinds, with gemma4's head sizes and
/// with small ones: one token and batches, across the window and the sizes at
/// which routing on the GPU changes, then a snapshot and a rejected draft.
/// With every expert in RAM, and with a cache too small to keep one.
#[test]
fn gemma4_gpu_matches_cpu() {
    let dir = tmpdir("gemma-gpu");
    let tokens: Vec<u32> = (0..40).map(|i| (i * 7 + 3) % G_VOCAB as u32).collect();
    // Both keep f16 keys and values, and their sums differ in the last bits:
    // one that rounds the other way moves a logit as in `near_f16`.
    let check = |a: &[f32], b: &[f32], at: usize| {
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b) {
            assert!((x - y).abs() < 0.03, "{at}: {x} vs {y}");
        }
    };
    for (swa_hd, full_hd) in [(256, 512), (G_HD, G_HD_FULL)] {
        let (path, _) = build_gemma_sized(&dir, true, false, swa_hd, full_hd);
        let cpu = Model::open_cpu(&path, None, 1 << 30, 2).unwrap();
        for budget in [1 << 30, 1] {
            let gpu = Model::open(&path, None, budget, 2).unwrap();
            if gpu.backend() != "metal" {
                eprintln!("no Metal GPU; skipped");
                std::fs::remove_dir_all(dir).ok();
                return;
            }
            let (mut dev, mut host) = (gpu.new_state(), cpu.new_state());
            for end in [1, 2, 4, 7, 16, 17, 31] {
                let ids = &tokens[dev.pos..end];
                check(
                    &gpu.forward_batch(&mut dev, ids, None).unwrap(),
                    &cpu.forward_batch(&mut host, ids, None).unwrap(),
                    end,
                );
            }
            let mut resumed = dev.clone();
            gpu.verify(&mut dev, tokens[31], &[1, 2, 3], &mut |_| 4, &|_| false)
                .unwrap();
            cpu.forward(&mut host, tokens[31], None).unwrap();
            assert_eq!(dev.pos, 32);
            gpu.forward(&mut resumed, tokens[31], None).unwrap();
            for (at, &id) in tokens.iter().enumerate().skip(32) {
                let got = gpu.forward(&mut dev, id, None).unwrap();
                check(&got, &cpu.forward(&mut host, id, None).unwrap(), at);
                assert_eq!(got, gpu.forward(&mut resumed, id, None).unwrap());
            }
        }
    }
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn gemma4_tokenizer_round_trips() {
    let dir = tmpdir("gemma-tok");
    // (token, type): control 3, user-defined 4, normal 1, byte 6.
    let mut vocab: Vec<(String, u32)> = [
        ("<pad>", 3),
        ("<eos>", 3),
        ("<bos>", 3),
        ("<unk>", 3),
        ("<turn|>", 3),
        ("<|channel>", 4),
        ("\u{2581}", 1),
        ("H", 1),
        ("i", 1),
        ("Hi", 1),
        ("\u{2581}H", 1),
        ("\u{2581}Hi", 1),
        ("\n", 1),
        ("\n\n", 1),
    ]
    .map(|(t, ty)| (t.to_string(), ty))
    .to_vec();
    let bytes = vocab.len() as u32;
    vocab.extend((0..=255u8).map(|b| (format!("<0x{b:02X}>"), 6)));
    let merges = ["\u{2581} H", "\u{2581}H i", "H i", "\n \n"];
    let meta = vec![
        ("tokenizer.ggml.model", Meta::Str("gemma4")),
        (
            "tokenizer.ggml.tokens",
            Meta::ArrStr(vocab.iter().map(|x| x.0.clone()).collect()),
        ),
        (
            "tokenizer.ggml.token_type",
            Meta::ArrU32(vocab.iter().map(|x| x.1).collect()),
        ),
        (
            "tokenizer.ggml.merges",
            Meta::ArrStr(merges.map(String::from).to_vec()),
        ),
        ("tokenizer.ggml.bos_token_id", Meta::U32(2)),
    ];
    let path = dir.join("tok.gguf");
    write_gguf(&path, &meta, &[("t".into(), vec![1], vec![0.0])]);
    let tok = Tokenizer::from_gguf(&Gguf::open(&path).unwrap()).unwrap();
    // Space becomes `▁`, newlines split, `é` is two bytes, special tokens
    // match whole, and BOS comes once.
    let text = "Hi Hi\n\né<turn|><|channel>";
    let want = vec![2, 9, 11, 13, bytes + 0xC3, bytes + 0xA9, 4, 5];
    assert_eq!(tok.encode(text).unwrap(), want);
    assert_eq!(tok.encode(&format!("<bos>{text}")).unwrap(), want);
    assert_eq!(tok.decode(&want[1..]), text);
    std::fs::remove_dir_all(dir).ok();
}

// ---------- inkling2_loop ----------

// Eight layers in blocks of two, layers 2..6 run three times; every other
// layer of a block's second is global.
const I_D: usize = 32;
const I_HEADS: usize = 4;
const I_KV: usize = 2;
const I_HD: usize = 8;
const I_LAYERS: usize = 8;
const I_SLIDES: [bool; I_LAYERS] = [true, false, true, false, true, true, true, false];
const I_BLOCK: usize = 2;
const I_LOOP: std::ops::Range<usize> = 2..6;
const I_PASSES: usize = 3;
const I_WINDOW: usize = 5;
const I_EXTENT: usize = 7;
const I_REL: usize = 4;
const I_CONV: usize = 4;
const I_FF: usize = 32;
const I_EXPERTS: usize = 16;
const I_TOP: usize = 4;
const I_RANK: usize = 8;
const I_VOCAB: usize = 40;
const I_PADDED: usize = 48;
const I_QK_CLIP: f32 = 3.0;
const I_REL_CLIP: f32 = 1.0;
const I_FLOOR: usize = 4;
const I_ALPHA: f32 = 0.3;
const I_BETA: f32 = 1.5;
const I_LINEAR: f32 = 2.0;
const I_SCALE: f32 = 8.0;
const I_EPS: f32 = 1e-6;
const I_CAP: f32 = 4.0;

type Tensors = Vec<(String, Vec<u64>, Vec<f32>)>;

/// A tiny inkling2_loop model and its weights. `q8`: experts in Q8_0.
/// `edit` changes the tensors before they are written.
fn build_inkling(dir: &Path, q8: bool, edit: impl Fn(&mut Tensors)) -> (PathBuf, Weights) {
    let mut seed = 0x1357_9BDF_2468_ACE0;
    let mut t = Tensors::new();
    let mut tensor = |name: String, dims: &[usize], scale: f32| {
        let data = rand(dims.iter().product::<usize>() as u64, scale, &mut seed);
        t.push((name, dims.iter().map(|&d| d as u64).collect(), data));
    };
    let by_fan_in = |cols: usize| 2.0 / (cols as f32).sqrt();
    let (d, q, kv) = (I_D, I_HEADS * I_HD, I_KV * I_HD);
    tensor("token_embd.weight".into(), &[d, I_PADDED], 1.0);
    tensor("token_embd_norm.weight".into(), &[d], 1.5);
    tensor("output.weight".into(), &[d, I_PADDED], by_fan_in(d));
    tensor("output_norm.weight".into(), &[d], 2.0);
    tensor("output_res_query.weight".into(), &[d], 2.0);
    for (l, &slides) in I_SLIDES.iter().enumerate() {
        let p = format!("blk.{l}");
        let w = |n: &str| format!("{p}.{n}.weight");
        let global = !slides;
        for (name, cols, rows) in [
            ("attn_q", d, q),
            ("attn_k", d, kv),
            ("attn_v", d, kv),
            ("attn_output", q, d),
            ("attn_gate", d, q),
            ("attn_sink_proj", d, I_HEADS),
            ("attn_rel", d, I_REL * I_HEADS),
            ("ffn_gate_inp", d, I_EXPERTS),
        ] {
            tensor(w(name), &[cols, rows], by_fan_in(cols));
        }
        tensor(w("attn_q_clip"), &[I_HD, I_HEADS], 3.0);
        let extent = if global { I_EXTENT } else { I_WINDOW };
        tensor(w("attn_rel_bias"), &[I_REL, extent], 1.5);
        tensor(w("attn_rel_clip"), &[I_REL, I_HEADS], 2.0);
        tensor(w("attn_k_conv"), &[I_CONV, kv], 1.0);
        tensor(w("attn_v_conv"), &[I_CONV, kv], 1.0);
        tensor(w("attn_post_conv"), &[I_CONV, d], 1.0);
        tensor(w("ffn_post_conv"), &[I_CONV, d], 1.0);
        if global {
            for name in ["attn_q_inp_norm", "attn_k_inp_norm", "attn_v_inp_norm"] {
                tensor(w(name), &[d], 1.5);
            }
            tensor(w("attn_k_conv_proj"), &[d, I_CONV * I_KV], by_fan_in(d));
            tensor(w("attn_v_conv_proj"), &[d, I_CONV * I_KV], by_fan_in(d));
        } else {
            tensor(w("attn_norm"), &[d], 1.5);
        }
        if l > 0 {
            tensor(w("attn_res_query"), &[d, if global { 3 } else { 1 }], 3.0);
        }
        tensor(w("ffn_res_query"), &[d], 3.0);
        tensor(w("ffn_norm"), &[d], 1.5);
        tensor(format!("{p}.exp_probs_b.bias"), &[I_EXPERTS], 0.5);
        if I_LOOP.contains(&l) {
            tensor(w("loop_msg_query"), &[d, 4], 3.0);
            for x in ["q", "k", "v", "ffn"] {
                let w = |n: &str| w(&format!("loop_{x}_ctrl_{n}"));
                tensor(w("down"), &[2 * d, I_RANK], by_fan_in(2 * d));
                tensor(w("gain"), &[I_RANK, d], by_fan_in(I_RANK));
                tensor(w("forget"), &[I_RANK, d], by_fan_in(I_RANK));
            }
        }
    }
    let suffix = if q8 { "#q8" } else { "" };
    for l in 0..I_LAYERS {
        for (name, cols, rows) in [("gate_up", d, 2 * I_FF), ("down", I_FF, d)] {
            tensor(
                format!("blk.{l}.ffn_{name}_exps.weight{suffix}"),
                &[cols, rows, I_EXPERTS],
                by_fan_in(cols),
            );
        }
    }
    edit(&mut t);
    let k = |name: &str| -> &'static str { format!("inkling2_loop.{name}").leak() };
    let u = |x: usize| Meta::U32(x as u32);
    let per_layer = |x: usize| Meta::ArrU32(vec![x as u32; I_LAYERS]);
    let meta = vec![
        ("general.architecture", Meta::Str("inkling2_loop")),
        (k("block_count"), u(I_LAYERS)),
        (k("embedding_length"), u(I_D)),
        (k("attention.head_count"), per_layer(I_HEADS)),
        (k("attention.head_count_kv"), per_layer(I_KV)),
        (k("attention.key_length"), u(I_HD)),
        (k("attention.value_length"), u(I_HD)),
        (k("attention.layer_norm_rms_epsilon"), Meta::F32(I_EPS)),
        (k("attention.sliding_window"), u(I_WINDOW)),
        (
            k("attention.sliding_window_pattern"),
            Meta::ArrBool(I_SLIDES.to_vec()),
        ),
        (k("attention.relative_length"), u(I_REL)),
        (k("attention.relative_extent"), u(I_EXTENT)),
        (k("attention.relative_clip"), Meta::F32(I_REL_CLIP)),
        (k("attention.qk_clip"), Meta::F32(I_QK_CLIP)),
        (k("attention.log_scale_floor"), u(I_FLOOR)),
        (k("attention.log_scale_alpha"), Meta::F32(I_ALPHA)),
        (k("shortconv.l_cache"), u(I_CONV)),
        (k("expert_count"), u(I_EXPERTS)),
        (k("expert_used_count"), u(I_TOP)),
        (k("expert_feed_forward_length"), u(I_FF)),
        (k("expert_weights_scale"), Meta::F32(I_SCALE)),
        (k("activation.situ_beta"), Meta::F32(I_BETA)),
        (k("activation.situ_linear_beta"), Meta::F32(I_LINEAR)),
        (k("attn_res.block_size"), u(I_BLOCK)),
        (k("loop.start"), u(I_LOOP.start)),
        (k("loop.end"), u(I_LOOP.end)),
        (k("loop.count"), u(I_PASSES)),
        (k("loop.gate_rank"), u(I_RANK)),
        (k("vocab_size"), u(I_PADDED)),
        (k("vocab_size_unpadded"), u(I_VOCAB)),
        (k("final_logit_softcapping"), Meta::F32(I_CAP)),
    ];
    let path = dir.join(format!("inkling-{q8}.gguf"));
    write_gguf(&path, &meta, &t);
    let weights = t.into_iter().map(|(n, _, d)| (n, d)).collect();
    (path, weights)
}

/// One vector per position.
type Seq = Vec<Vec<f64>>;

/// The logits of each of `tokens` as llama.cpp's `inkling2.cpp` and
/// `inkling2-loop.cpp` compute them, plainly in f64 from F32 weights: the
/// whole sequence at once, layer by layer, without caches.
struct InklingRef<'a>(&'a Weights);

impl InklingRef<'_> {
    fn get(&self, n: &str) -> Vec<f64> {
        self.0[n].iter().map(|&x| x as f64).collect()
    }

    /// Matrix `n` times each of `x`.
    fn mul(&self, n: &str, x: &Seq) -> Seq {
        let m = self.get(n);
        x.iter()
            .map(|x| m.chunks(x.len()).map(|r| dot64(r, x)).collect())
            .collect()
    }

    fn norm(&self, n: &str, x: &Seq) -> Seq {
        let w = self.get(n);
        x.iter()
            .map(|x| {
                let y = rms64(x, I_EPS as f64);
                y.iter().zip(&w).map(|(a, b)| a * b).collect()
            })
            .collect()
    }

    /// For each query row of tensor `query`: each position's mix of its
    /// normalised `states`.
    fn mix(&self, states: &[Seq], query: &str) -> Vec<Seq> {
        let q = self.get(query);
        q.chunks(I_D)
            .map(|q| {
                (0..states[0].len())
                    .map(|p| {
                        let s: Seq = states.iter().map(|x| rms64(&x[p], 1e-6)).collect();
                        let scores: Vec<f64> = (s.iter())
                            .map(|s| dot64(q, s) / (I_D as f64).sqrt())
                            .collect();
                        let max = scores.iter().cloned().fold(f64::MIN, f64::max);
                        let sum: f64 = scores.iter().map(|x| (x - max).exp()).sum();
                        let mut out = vec![0.0; I_D];
                        for (s, x) in s.iter().zip(&scores) {
                            let a = (x - max).exp() / sum;
                            out.iter_mut().zip(s).for_each(|(o, v)| *o += a * v);
                        }
                        out
                    })
                    .collect()
            })
            .collect()
    }

    fn control(&self, l: usize, x: &str, cur: &Seq, msg: &Seq) -> Seq {
        let w = |n: &str| format!("blk.{l}.loop_{x}_ctrl_{n}.weight");
        let both: Seq = (cur.iter().zip(msg))
            .map(|(c, m)| [rms64(c, 1e-6), rms64(m, 1e-6)].concat())
            .collect();
        let gate = self.mul(&w("down"), &both);
        let gain = self.mul(&w("gain"), &gate);
        let forget = self.mul(&w("forget"), &gate);
        (0..cur.len())
            .map(|p| {
                (0..I_D)
                    .map(|i| {
                        (1.0 - forget[p][i].tanh()) * cur[p][i] + gain[p][i].tanh() * msg[p][i]
                    })
                    .collect()
            })
            .collect()
    }

    /// `(x + conv(x)) / sqrt(..)`; static taps are oldest first, the per
    /// position `taps` of each head newest first.
    fn conv(&self, n: &str, x: &Seq, taps: Option<&Seq>) -> Seq {
        let w = self.get(n);
        let width = x[0].len();
        let terms = if taps.is_some() { 2 * I_CONV } else { I_CONV };
        let at = |p: usize, back: usize, c: usize| if p >= back { x[p - back][c] } else { 0.0 };
        (0..x.len())
            .map(|p| {
                (0..width)
                    .map(|c| {
                        let mut y = x[p][c];
                        for i in 0..I_CONV {
                            y += w[c * I_CONV + i] * at(p, I_CONV - 1 - i, c);
                        }
                        if let Some(taps) = taps {
                            let head = c / I_HD;
                            for lag in 0..I_CONV {
                                y += taps[p][head * I_CONV + lag] * at(p, lag, c);
                            }
                        }
                        y / ((terms + 1) as f64).sqrt()
                    })
                    .collect()
            })
            .collect()
    }

    /// Layer `l` on `h`, with the controllers' messages on a later pass.
    fn layer(&self, l: usize, h: &Seq, blocks: &mut Vec<Seq>, msg: Option<&[Seq]>) -> Seq {
        let w = |n: &str| format!("blk.{l}.{n}.weight");
        let global = !I_SLIDES[l];
        let n = h.len();
        let states = |h: &Seq, blocks: &[Seq]| [blocks, std::slice::from_ref(h)].concat();

        let mut inputs = [h.clone(), h.clone(), h.clone()];
        if l > 0 {
            let mixed = self.mix(&states(h, blocks), &w("attn_res_query"));
            for j in 0..3 {
                inputs[j] = mixed[if global { j } else { 0 }].clone();
            }
        }
        if let Some(m) = msg {
            for (j, x) in ["q", "k", "v"].iter().enumerate() {
                inputs[j] = self.control(l, x, &inputs[j], &m[j]);
            }
        }
        let [q_in, k_in, v_in] = if global {
            [
                self.norm(&w("attn_q_inp_norm"), &inputs[0]),
                self.norm(&w("attn_k_inp_norm"), &inputs[1]),
                self.norm(&w("attn_v_inp_norm"), &inputs[2]),
            ]
        } else if msg.is_some() {
            [0, 1, 2].map(|j| self.norm(&w("attn_norm"), &inputs[j]))
        } else {
            let x = self.norm(&w("attn_norm"), &inputs[0]);
            [x.clone(), x.clone(), x]
        };
        let taps = |name: &str, x: &Seq| global.then(|| self.mul(&w(name), x));
        let q = self.mul(&w("attn_q"), &q_in);
        let k = self.conv(
            &w("attn_k_conv"),
            &self.mul(&w("attn_k"), &k_in),
            taps("attn_k_conv_proj", &k_in).as_ref(),
        );
        let v = self.conv(
            &w("attn_v_conv"),
            &self.mul(&w("attn_v"), &v_in),
            taps("attn_v_conv_proj", &v_in).as_ref(),
        );
        let rel = self.mul(&w("attn_rel"), &q_in);
        let sinks = self.mul(&w("attn_sink_proj"), &q_in);
        let gate = self.mul(&w("attn_gate"), &q_in);
        let (q_scale, rel_scale) = (self.get(&w("attn_q_clip")), self.get(&w("attn_rel_clip")));
        let table = self.get(&w("attn_rel_bias"));
        let extent = if global { I_EXTENT } else { I_WINDOW };

        let limit = |x: &[f64], max: f32| -> Vec<f64> {
            let norm = dot64(x, x).sqrt();
            let s = (max as f64 / norm).min(1.0);
            x.iter().map(|v| v * s).collect()
        };
        let tau = |p: usize| {
            if !global {
                return 1.0;
            }
            1.0 + I_ALPHA as f64 * ((p + 1) as f64 / I_FLOOR as f64).max(1.0).ln()
        };
        let part = |x: &[f64], h: usize, len: usize| x[h * len..][..len].to_vec();
        let scaled =
            |x: Vec<f64>, s: &[f64]| -> Vec<f64> { x.iter().zip(s).map(|(a, b)| a * b).collect() };
        let keys: Vec<Seq> = (0..n)
            .map(|p| {
                (0..I_KV)
                    .map(|g| limit(&part(&k[p], g, I_HD), I_QK_CLIP))
                    .collect()
            })
            .collect();
        let values: Vec<Seq> = (0..n)
            .map(|p| {
                (0..I_KV)
                    .map(|g| rms64(&part(&v[p], g, I_HD), I_EPS as f64))
                    .collect()
            })
            .collect();
        let attended: Seq = (0..n)
            .map(|p| {
                let mut out = vec![];
                for (head, sink) in sinks[p].iter().enumerate() {
                    let g = head / (I_HEADS / I_KV);
                    let q = scaled(part(&q[p], head, I_HD), &part(&q_scale, head, I_HD));
                    let q: Vec<f64> = limit(&q, I_QK_CLIP).iter().map(|x| x * tau(p)).collect();
                    let r = scaled(part(&rel[p], head, I_REL), &part(&rel_scale, head, I_REL));
                    let r: Vec<f64> = limit(&r, I_REL_CLIP).iter().map(|x| x * tau(p)).collect();
                    let lo = if global {
                        0
                    } else {
                        (p + 1).saturating_sub(I_WINDOW)
                    };
                    let e: Vec<f64> = (lo..=p)
                        .map(|j| {
                            let dist = p - j;
                            let bias = if dist < extent {
                                dot64(&part(&table, dist, I_REL), &r)
                            } else {
                                0.0
                            };
                            (dot64(&q, &keys[j][g]) / (I_HD as f64).sqrt() + bias - sink).exp()
                        })
                        .collect();
                    let sum = 1.0 + e.iter().sum::<f64>();
                    let mut a = vec![0.0; I_HD];
                    for (j, e) in (lo..=p).zip(&e) {
                        a.iter_mut()
                            .zip(&values[j][g])
                            .for_each(|(a, v)| *a += e / sum * v);
                    }
                    out.extend(a);
                }
                out.iter()
                    .zip(&gate[p])
                    .map(|(a, g)| a / (1.0 + (-g).exp()))
                    .collect()
            })
            .collect();
        let out = self.conv(
            &w("attn_post_conv"),
            &self.mul(&w("attn_output"), &attended),
            None,
        );

        let h1 = if l.is_multiple_of(I_BLOCK) {
            blocks.push(h.clone());
            out
        } else {
            add64(h, &out)
        };

        let mut x = self
            .mix(&states(&h1, blocks), &w("ffn_res_query"))
            .remove(0);
        if let Some(m) = msg {
            x = self.control(l, "ffn", &x, &m[3]);
        }
        let x = self.norm(&w("ffn_norm"), &x);
        let logits = self.mul(&w("ffn_gate_inp"), &x);
        let bias = self.get(&format!("blk.{l}.exp_probs_b.bias"));
        let gate_up = self.get(&format!("blk.{l}.ffn_gate_up_exps.weight"));
        let down = self.get(&format!("blk.{l}.ffn_down_exps.weight"));
        let moe: Seq = (0..n)
            .map(|p| {
                let probs: Vec<f64> = (logits[p].iter())
                    .map(|v| 1.0 / (1.0 + (-v).exp()))
                    .collect();
                let mut order: Vec<usize> = (0..I_EXPERTS).collect();
                order.sort_by(|&a, &b| (probs[b] + bias[b]).total_cmp(&(probs[a] + bias[a])));
                let top = &order[..I_TOP];
                let sum: f64 = top.iter().map(|&e| probs[e]).sum::<f64>() + 1e-20;
                let mut out = vec![0.0; I_D];
                for &e in top {
                    let gu: Vec<f64> = gate_up[e * 2 * I_FF * I_D..][..2 * I_FF * I_D]
                        .chunks(I_D)
                        .map(|r| dot64(r, &x[p]))
                        .collect();
                    let (beta, lin) = (I_BETA as f64, I_LINEAR as f64);
                    let act: Vec<f64> = (0..I_FF)
                        .map(|i| {
                            let (g, u) = (gu[i], gu[I_FF + i]);
                            beta * (g / beta).tanh() / (1.0 + (-g).exp()) * lin * (u / lin).tanh()
                        })
                        .collect();
                    let y = down[e * I_D * I_FF..][..I_D * I_FF].chunks(I_FF);
                    let weight = probs[e] / sum * I_SCALE as f64;
                    out.iter_mut()
                        .zip(y)
                        .for_each(|(o, r)| *o += weight * dot64(r, &act));
                }
                out
            })
            .collect();
        add64(&h1, &self.conv(&w("ffn_post_conv"), &moe, None))
    }

    fn logits(&self, tokens: &[u32]) -> Seq {
        let embd = self.get("token_embd.weight");
        let rows: Seq = tokens
            .iter()
            .map(|&t| embd[t as usize * I_D..][..I_D].to_vec())
            .collect();
        let mut h = self.norm("token_embd_norm.weight", &rows);
        let mut blocks = vec![];
        for l in 0..I_LOOP.start {
            h = self.layer(l, &h, &mut blocks, None);
        }
        let (start, start_blocks) = (h.clone(), blocks.clone());
        for pass in 0..I_PASSES {
            let mut bank = vec![];
            if pass > 0 {
                bank = blocks[start_blocks.len() + 1..].to_vec();
                bank.push(h);
                h = start.clone();
                blocks = start_blocks.clone();
            }
            for l in I_LOOP {
                let msg =
                    (pass > 0).then(|| self.mix(&bank, &format!("blk.{l}.loop_msg_query.weight")));
                h = self.layer(l, &h, &mut blocks, msg.as_deref());
            }
        }
        for l in I_LOOP.end..I_LAYERS {
            h = self.layer(l, &h, &mut blocks, None);
        }
        blocks.push(h);
        let x = self.mix(&blocks, "output_res_query.weight").remove(0);
        let x = self.norm("output_norm.weight", &x);
        let cap = I_CAP as f64;
        self.mul("output.weight", &x)
            .iter()
            .map(|y| {
                y[..I_VOCAB]
                    .iter()
                    .map(|v| cap * (v / cap).tanh())
                    .collect()
            })
            .collect()
    }
}

fn dot64(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn rms64(x: &[f64], eps: f64) -> Vec<f64> {
    let s = (dot64(x, x) / x.len() as f64 + eps).sqrt();
    x.iter().map(|v| v / s).collect()
}

fn add64(a: &Seq, b: &Seq) -> Seq {
    a.iter()
        .zip(b)
        .map(|(a, b)| a.iter().zip(b).map(|(a, b)| a + b).collect())
        .collect()
}

fn inkling_tokens() -> Vec<u32> {
    // Past the window and the extent of the bias.
    (0..17).map(|i| (i * 7 + 3) % I_VOCAB as u32).collect()
}

#[test]
fn inkling_matches_a_plain_reference() {
    let dir = tmpdir("inkling-ref");
    let tokens = inkling_tokens();
    // The padded rows would win every pick if the head had them.
    let (path, weights) = build_inkling(&dir, false, |t| {
        let out = t.iter_mut().find(|t| t.0 == "output.weight").unwrap();
        out.2[I_VOCAB * I_D..].iter_mut().for_each(|v| *v *= 1e3);
    });
    // The reference is checked on the CPU; `vulkan_experts_match_cpu` covers
    // the GPU.
    let mut model = Model::open_cpu(&path, None, 1 << 30, 2).unwrap();
    // The reference is f32. There is no f16 check here: these random weights
    // turn one value that rounds the other way into 0.5 of a logit.
    model.keep_f32_kv();
    let got = model.forward_all(&mut model.new_state(), &tokens).unwrap();
    let want = InklingRef(&weights).logits(&tokens);
    for (p, (got, want)) in got.iter().zip(&want).enumerate() {
        assert_eq!(got.len(), I_VOCAB);
        for (g, w) in got.iter().zip(want) {
            assert!((*g as f64 - w).abs() < 2e-3, "position {p}: {g} != {w}");
        }
    }
    // The reference tells positions apart, so the above means something.
    let apart: f64 = (want[3].iter().zip(&want[4]))
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    assert!(apart > 0.1, "{apart}");
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn inkling_batches_snapshots_rewinds_and_evicts() {
    let dir = tmpdir("inkling-state");
    let (path, _) = build_inkling(&dir, true, |_| {});
    let open = |budget| Model::open_cpu(&path, None, budget, 2).unwrap();
    let model = open(1 << 30);
    let tokens = inkling_tokens();
    let n = tokens.len();
    let one = run(&model, &tokens);
    // A cache too small to keep an expert.
    assert_eq!(run(&open(1), &tokens), one);
    for split in 1..n {
        let mut st = model.new_state();
        let head = model
            .forward_batch(&mut st, &tokens[..split], None)
            .unwrap();
        assert_eq!(head, one[split - 1], "split {split}");
        let snapshot = st.clone();
        for _ in 0..2 {
            let mut st = snapshot.clone();
            let last = model
                .forward_batch(&mut st, &tokens[split..], None)
                .unwrap();
            assert_eq!(last, one[n - 1], "split {split}");
        }
    }
    // Drafts are taken back after any number of them: the next token sees no
    // trace of the others.
    for right in 0..4 {
        let at = 9;
        let mut st = model.new_state();
        model.forward_batch(&mut st, &tokens[..at], None).unwrap();
        let mut picks = 0;
        let mut pick = |_: &[f32]| {
            picks += 1;
            if picks <= right {
                tokens[at + picks]
            } else {
                1
            }
        };
        let kept = model
            .verify(
                &mut st,
                tokens[at],
                &tokens[at + 1..at + 5],
                &mut pick,
                &|_| false,
            )
            .unwrap();
        assert_eq!(kept.len(), right + 1);
        assert_eq!(st.pos, at + right + 1);
        // Enough tokens to read the whole convolution history back.
        for t in at + right + 1..n {
            let got = model.forward(&mut st, tokens[t], None).unwrap();
            assert_eq!(got, one[t], "{right} right, position {t}");
        }
    }
    // A key and a value in each of the 16 slots: 8 layers, 4 of them twice more.
    let shape = model.memory_shape();
    // 2 bytes a value on the CPU.
    assert_eq!(shape.per_position, 16 * (I_KV * I_HD) as u64 * 4);
    assert_eq!(
        shape.fixed,
        16 * (I_CONV - 1) as u64 * 2 * (I_KV * I_HD + I_D) as u64 * 4
    );
    // What a state reports is what the shape promises.
    let mut st = model.new_state();
    model.forward_all(&mut st, &tokens).unwrap();
    assert_eq!(
        st.bytes() as u64,
        shape.fixed + n as u64 * shape.per_position
    );
    // In f32 the keys and values take twice that.
    let mut full = open(1 << 30);
    full.keep_f32_kv();
    let mut wide = full.new_state();
    full.forward_all(&mut wide, &tokens).unwrap();
    assert_eq!(wide.bytes() - st.bytes(), n * shape.per_position as usize);
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn inkling_rejects_a_missing_or_misshaped_tensor() {
    let dir = tmpdir("inkling-bad");
    let open = |edit: &dyn Fn(&mut Tensors)| {
        let (path, _) = build_inkling(&dir, false, edit);
        match Model::open_cpu(&path, None, 1 << 30, 2) {
            Ok(_) => String::new(),
            Err(e) => e.to_string(),
        }
    };
    // One of each kind of layer: global only, sliding only, looped only, last.
    for name in [
        "blk.7.attn_v_conv_proj.weight",
        "blk.6.attn_norm.weight",
        "blk.5.loop_ffn_ctrl_gain.weight",
        "blk.7.ffn_down_exps.weight",
    ] {
        let e = open(&|t| t.retain(|t| t.0 != name));
        assert!(e.contains(name), "{name}: {e}");
    }
    // A sliding layer's bias table is as long as the window, and a global
    // layer mixes three inputs.
    for name in ["blk.6.attn_rel_bias.weight", "blk.7.attn_res_query.weight"] {
        let e = open(&|t| {
            let t = t.iter_mut().find(|t| t.0 == name).unwrap();
            t.1[1] -= 1;
            t.2.truncate((t.1[0] * t.1[1]) as usize);
        });
        assert!(e.contains(name) && e.contains("shape"), "{name}: {e}");
    }
    assert_eq!(open(&|_| {}), "");
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn inkling_tokenizer_takes_whole_words_before_merges() {
    let dir = tmpdir("inkling-tok");
    // No merge makes `abc`, so only `inkling2` finds the word in the vocabulary.
    let vocab = [
        "a",
        "b",
        "c",
        "ab",
        "abc",
        "<|message_user|>",
        "<|end_message|>",
    ];
    let types = [1, 1, 1, 1, 1, 3, 3];
    for (pre, word) in [("inkling2", vec![4]), ("gpt-4o", vec![3, 2])] {
        let meta = vec![
            ("tokenizer.ggml.model", Meta::Str("gpt2")),
            ("tokenizer.ggml.pre", Meta::Str(pre)),
            (
                "tokenizer.ggml.tokens",
                Meta::ArrStr(vocab.map(String::from).to_vec()),
            ),
            ("tokenizer.ggml.token_type", Meta::ArrU32(types.to_vec())),
            (
                "tokenizer.ggml.merges",
                Meta::ArrStr(vec!["a b".to_string()]),
            ),
        ];
        let path = dir.join(format!("{pre}.gguf"));
        write_gguf(&path, &meta, &[("t".into(), vec![1], vec![0.0])]);
        let tok = Tokenizer::from_gguf(&Gguf::open(&path).unwrap()).unwrap();
        let text = "<|message_user|>abc<|end_message|>";
        let want = [&[5][..], &word, &[6]].concat();
        assert_eq!(tok.encode(text).unwrap(), want, "{pre}");
        assert_eq!(tok.decode(&want), text);
    }
    std::fs::remove_dir_all(dir).ok();
}

/// Experts on the Vulkan GPU give the CPU's logits, for gpt-oss (with biases),
/// Qwen4 (with a shared expert), Gemma 4 and Inkling: all of them in its memory; with room for
/// only 3, the rest on the CPU, and weights staged as to a discrete GPU; and with a buffer limit that cuts a long batch
/// into parts. Skipped without a Vulkan device; on a Mac set
/// `THETASPOOL_VULKAN=1`.
#[cfg(feature = "vulkan")]
#[test]
fn vulkan_experts_match_cpu() {
    let dir = tmpdir("vulkan");
    let oss = build_oss_experts(&dir, "output.weight#q8", HEADS, KV, "#q8");
    let qwen = build_experts(&dir, false, false, "output.weight#q8", "#q8").0;
    // Below every model's vocabulary.
    let tokens: Vec<u32> = (0..80).map(|i| (i * 7 + 3) % I_VOCAB as u32).collect();
    let run = |m: &Model| {
        let mut st = m.new_state();
        // A long batch, a few tokens, then one at a time.
        let mut out = vec![m.forward_batch(&mut st, &tokens[..70], None).unwrap()];
        out.push(m.forward_batch(&mut st, &tokens[70..73], None).unwrap());
        for &t in &tokens[73..] {
            out.push(m.forward(&mut st, t, None).unwrap());
        }
        out
    };
    let (gemma_dir, inkling_dir) = (tmpdir("vulkan-gemma"), tmpdir("vulkan-inkling"));
    let gemma = build_gemma(&gemma_dir, true, true).0;
    let inkling = build_inkling(&inkling_dir, true, |_| {}).0;
    let models = [
        ("gpt-oss", &oss),
        ("qwen4", &qwen),
        ("gemma4", &gemma),
        ("inkling", &inkling),
    ];
    for (name, path) in models {
        let mut cpu = Model::open_cpu(path, None, 1 << 30, 2).unwrap();
        cpu.keep_f32_kv();
        let want = run(&cpu);
        // These random Inkling weights turn a small difference into whole
        // logits (see `inkling_matches_a_plain_reference`), and the CPU's
        // experts take 8-bit activations: compare Vulkan with itself there.
        let mut first: Option<Vec<Vec<f32>>> = None;
        let all = usize::MAX;
        for (slots, range, staged) in [
            (0, all, false),
            (all, all, false),
            (3, all, true),
            (99, 1 << 16, true),
        ] {
            let mut m = Model::open(path, None, 1 << 30, 2).unwrap();
            if m.backend() != "vulkan" {
                eprintln!("no Vulkan device, skipping");
                return;
            }
            m.force_vulkan(slots, range, staged);
            m.keep_f32_kv();
            let got = run(&m);
            assert!(got.iter().flatten().all(|v| v.is_finite()));
            let against = match name {
                // The same experts on the GPU, staged or not. With none or only
                // 3 there it is the CPU that differs.
                "inkling" if slots > 3 => first.get_or_insert_with(|| got.clone()),
                "inkling" => &got,
                _ => &want,
            };
            let far = (against.iter().flatten().zip(got.iter().flatten()))
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f32::max);
            // The CPU takes 8-bit activations, the shaders f32.
            assert!(far < 0.1, "{name}, {slots} slots: logits differ by {far}");
            let held = m.vulkan_experts_held();
            assert!(held <= slots, "{held} experts on the GPU");
            eprintln!("{name}, {slots} slots: {held} on the GPU, logits within {far}");
        }
    }
    for dir in [dir, gemma_dir, inkling_dir] {
        std::fs::remove_dir_all(dir).ok();
    }
}
