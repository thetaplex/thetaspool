//! MoE text models from a GGUF file, f32 activations. The architecture comes
//! from `general.architecture`: Qwen4 (`qwen4exp`) here, gpt-oss in `oss.rs`,
//! Gemma 4 in `gemma4.rs`, Inkling 2 in `inkling.rs`.
//!
//! For GGUF architecture `qwen4exp`, the file stores the DeltaNet value heads
//! tiled (value head `j` reads key head `j % n_k`), `ssm_a` as `-exp(A_log)`,
//! and norm weights already folded to `1 + w`.
//! Routed experts stream through `ExpertCache`; everything else is read via mmap.

use crate::budget;
use crate::experts::{ExpertCache, ExpertStore, Pending};
use crate::gguf::{self, GgmlType, Gguf};
use crate::kv::{Kv, KvRef};
use crate::quant::{QMatrix, SplitHead};
use crate::store::Store;
use crate::team;
use attend::{Heads, Keys};

#[cfg(target_os = "macos")]
mod gpu;
// For the kernel tests in metal/mod.rs.
#[cfg(all(test, target_os = "macos"))]
pub(crate) use gpu::{fattn, narrow};
use rayon::prelude::*;
use serde_json::Value;
use std::io;
use std::path::Path;
use std::sync::Arc;

pub(crate) mod attend;
#[cfg(target_arch = "x86_64")]
pub(crate) use attend::trials as attention_trials;
#[cfg(feature = "cuda")]
mod cuda_layers;
#[cfg(feature = "cuda")]
mod cuda_ops;
mod eagle;
mod early;
mod gemma4;
mod inkling;
pub(crate) mod ops;
mod oss;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Arch {
    #[default]
    Qwen4,
    GptOss,
    Gemma4,
    Inkling,
}

/// YaRN RoPE scaling (as ggml's `rope_yarn`).
#[derive(Debug, Clone, Copy)]
pub struct Yarn {
    pub factor: f32,
    pub orig_ctx: f32,
    pub beta_fast: f32,
    pub beta_slow: f32,
}

#[derive(Debug, Clone, Default)]
pub struct Config {
    pub arch: Arch,
    pub hidden: usize,
    pub layers: usize,
    pub vocab: usize,
    pub eps: f32,
    pub is_linear: Vec<bool>,
    // full attention
    pub n_heads: usize,
    pub n_kv: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub rope_theta: f32,
    // deltanet
    pub lin_nk: usize,
    pub lin_nv: usize,
    pub lin_dk: usize,
    pub lin_dv: usize,
    pub conv_k: usize,
    // moe
    pub n_experts: usize,
    pub top_k: usize,
    // hyper-connections
    pub hc: usize,
    pub lowrank: usize,
    // QSA indexer
    pub idx_heads: usize,
    pub idx_dim: usize,
    pub idx_budget: usize,
    pub idx_ratio: Vec<usize>,
    // n-gram PLE
    pub ngram: usize,
    pub heads_per_ngram: usize,
    pub ple_head_dim: usize,
    pub ple_layers: Vec<usize>,
    pub ple_conv_k: usize,
    pub ple_eos: u64,
    pub ple_sizes: Vec<u64>,
    pub ple_offsets: Vec<u64>,
    pub ple_mults: Vec<u64>,
    // gpt-oss
    pub yarn: Option<Yarn>,
    /// Sliding-window size, and which layers use it.
    pub swa: usize,
    pub swa_layers: Vec<bool>,
    // gemma4
    /// The attention shape of the layers without a window, when it is not
    /// `n_kv`, `head_dim` and `rope_theta`.
    pub global: Option<Global>,
    /// The logits are `softcap * tanh(x / softcap)` when above 0.
    pub softcap: f32,
    // inkling2_loop
    pub inkling: Option<Inkling>,
}

/// [`Config::inkling`].
#[derive(Debug, Clone, Copy)]
pub struct Inkling {
    /// Rows of the embedding and output matrices; `vocab` of them are used.
    pub vocab_padded: usize,
    /// Width of an expert.
    pub ff: usize,
    /// Relative-position bias: buckets per head, and distances with a bias
    /// on global layers.
    pub rel_buckets: usize,
    pub rel_extent: usize,
    pub log_floor: f32,
    pub log_alpha: f32,
    pub qk_clip: f32,
    pub rel_clip: f32,
    /// Taps of the short convolutions.
    pub conv_len: usize,
    pub situ_beta: f32,
    pub situ_linear: f32,
    pub weight_scale: f32,
    /// Layers in one residual stream.
    pub block: usize,
    /// Layers `loop_start..loop_end` run `passes` times.
    pub loop_start: usize,
    pub loop_end: usize,
    pub passes: usize,
    /// Rank of the loop controllers.
    pub rank: usize,
}

/// [`Config::global`].
#[derive(Debug, Clone, Copy)]
pub struct Global {
    pub n_kv: usize,
    pub head_dim: usize,
    pub rope_theta: f32,
}

fn bad(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

impl Config {
    /// Caches of keys and values: one for every time a layer runs.
    pub(crate) fn slots(&self) -> usize {
        let again = |k: Inkling| (k.passes - 1) * (k.loop_end - k.loop_start);
        self.layers + self.inkling.map_or(0, again)
    }

    pub fn from_gguf(g: &Gguf) -> io::Result<Self> {
        let arch = g
            .meta
            .get("general.architecture")
            .and_then(Value::as_str)
            .unwrap_or("");
        match arch {
            "qwen4exp" => {}
            "gpt-oss" => return oss::config(g),
            "gemma4" => return gemma4::config(g),
            "inkling2_loop" => return inkling::config(g),
            _ => {
                return Err(bad(format!(
                    "architecture {arch:?} is not supported (qwen4exp, gpt-oss, gemma4, inkling2_loop)"
                )));
            }
        }
        let u = |k: &str| g.meta_u64(&format!("qwen4exp.{k}")).map(|v| v as usize);
        let arr = |k: &str| g.meta_arr(&format!("qwen4exp.{k}"));
        let f = |k: &str| {
            g.meta
                .get(&format!("qwen4exp.{k}"))
                .and_then(Value::as_f64)
                .ok_or_else(|| bad(format!("missing {k}")))
        };
        let layers = u("block_count")? - u("nextn_predict_layers").unwrap_or(0);
        // Without `recurrent_layers`, every `full_attention_interval`-th layer
        // (default 4) is full attention.
        let is_linear: Vec<bool> = match g
            .meta
            .get("qwen4exp.attention.recurrent_layers")
            .and_then(Value::as_array)
        {
            Some(a) => a.iter().map(|v| v.as_bool().unwrap_or(false)).collect(),
            None => {
                let n = u("full_attention_interval").unwrap_or(4).max(1);
                (0..layers).map(|i| (i + 1) % n != 0).collect()
            }
        };
        Ok(Self {
            arch: Arch::Qwen4,
            hidden: u("embedding_length")?,
            layers,
            vocab: g.get("token_embd.weight")?.dims[1] as usize,
            eps: f("attention.layer_norm_rms_epsilon")? as f32,
            is_linear,
            n_heads: u("attention.head_count")?,
            n_kv: u("attention.head_count_kv")?,
            head_dim: u("attention.key_length")?,
            rope_dim: u("rope.dimension_count")?,
            rope_theta: f("rope.freq_base")? as f32,
            lin_nk: u("ssm.group_count")?,
            lin_nv: u("ssm.time_step_rank")?,
            lin_dk: u("ssm.state_size")?,
            lin_dv: u("ssm.state_size")?,
            conv_k: u("ssm.conv_kernel")?,
            n_experts: u("expert_count")?,
            top_k: u("expert_used_count")?,
            hc: u("hyper_connection.count")?,
            lowrank: u("hyper_connection.low_rank")?,
            idx_heads: u("attention.indexer.head_count")?,
            idx_dim: u("attention.indexer.key_length")?,
            idx_budget: u("attention.indexer.top_k")?,
            idx_ratio: arr("attention.compress_ratios")?
                .into_iter()
                .map(|v| v as usize)
                .collect(),
            ngram: u("ple.ngram_size")?,
            heads_per_ngram: u("ple.heads_per_ngram")?,
            ple_head_dim: u("embedding_length_per_layer_input")?,
            ple_layers: arr("ple.layers")?.into_iter().map(|v| v as usize).collect(),
            ple_conv_k: u("ple.conv_kernel")?,
            ple_eos: u("ple.eos_token_id")? as u64,
            ple_sizes: arr("ple.head_vocab_sizes")?,
            ple_offsets: arr("ple.head_offsets")?,
            ple_mults: arr("ple.layer_multipliers")?,
            ..Default::default()
        })
    }
}

// ---------- profiling ----------

/// (label, wall seconds, calls) per step, kept when `THETASPOOL_PROFILE` is set; see `profile_take`.
static PROFILE: std::sync::Mutex<Vec<(&'static str, f64, u64)>> = std::sync::Mutex::new(Vec::new());

/// Runs `f`, adding its wall time to `label` when `THETASPOOL_PROFILE` is set (read once).
pub(crate) fn timed<T>(label: &'static str, f: impl FnOnce() -> T) -> T {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("THETASPOOL_PROFILE").is_some()) {
        return f();
    }
    let t = std::time::Instant::now();
    let r = f();
    tally(label, t.elapsed().as_secs_f64(), 1);
    r
}

/// Adds `dt` seconds and `n` calls to `label`, when profiling: for counts.
pub(crate) fn tally(label: &'static str, dt: f64, n: u64) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("THETASPOOL_PROFILE").is_some()) {
        return;
    }
    let mut p = PROFILE.lock().unwrap();
    match p.iter_mut().find(|e| e.0 == label) {
        Some(e) => {
            e.1 += dt;
            e.2 += n;
        }
        None => p.push((label, dt, n)),
    }
}

/// The profiled steps since the last call, as (label, seconds, calls), and
/// clears them. Labels starting with "." are parts of the step above them.
/// "expert wait" and "expert math" are timed on the caller in a one-token CPU
/// pass on the team; otherwise experts run in parallel, so their sums can
/// exceed the "experts" wall time.
pub fn profile_take() -> Vec<(&'static str, f64, u64)> {
    std::mem::take(&mut *PROFILE.lock().unwrap())
}

/// Say that architecture `name` does not use the GPU, when there is one that
/// it cannot use: CUDA, and Metal too when `metal`.
fn refuse_gpu(name: &str, metal: bool) {
    #[allow(unused_mut)]
    let mut found = false;
    #[cfg(target_os = "macos")]
    {
        found |= metal && crate::metal::Gpu::new().is_some();
    }
    #[cfg(not(target_os = "macos"))]
    let _ = metal;
    #[cfg(feature = "cuda")]
    {
        found |= crate::cuda::Cuda::present();
    }
    if found {
        eprintln!("{name} does not run on this GPU yet: using the CPU");
    }
}

/// `softcap * tanh(x / softcap)` on each value, when the cap is above 0.
fn softcap(y: &mut [Vec<f32>], cap: f32) {
    if cap > 0.0 {
        // The whole output matrix's rows: worth all threads.
        ops::each_part(y, 4096, |_, _, part| {
            part.iter_mut().for_each(|v| *v = cap * (*v / cap).tanh());
        });
    }
}

/// `(0..n).map(f)`, on all threads when there are several: a batch's tokens.
fn each_token<T: Send>(n: usize, f: impl Fn(usize) -> T + Sync + Send) -> Vec<T> {
    if n < 2 {
        (0..n).map(f).collect()
    } else if team::engaged() {
        team::map(n, f)
    } else {
        (0..n).into_par_iter().map(f).collect()
    }
}

// ---------- small numeric helpers ----------

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}
fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { x.exp().ln_1p() }
}
fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// [`dot8`] of `a` with each of 4 vectors, bit for bit. The 4 sums run side
/// by side, so they do not wait for each other's adds.
pub(crate) fn dot8x4(a: &[f32], b: [&[f32]; 4]) -> [f32; 4] {
    let n = a.len();
    let whole = n - n % 8;
    let b = b.map(|b| &b[..n]);
    let mut s = [[0.0f32; 8]; 4];
    for at in (0..whole).step_by(8) {
        let x: &[f32; 8] = a[at..at + 8].try_into().expect("8 values");
        for (s, b) in s.iter_mut().zip(b) {
            let y: &[f32; 8] = b[at..at + 8].try_into().expect("8 values");
            for i in 0..8 {
                s[i] += x[i] * y[i];
            }
        }
    }
    std::array::from_fn(|j| s[j].iter().sum::<f32>() + dot(&a[whole..], &b[j][whole..]))
}

/// `dot` in 8 lanes, so it vectorises (a different summation order).
fn dot8(a: &[f32], b: &[f32]) -> f32 {
    let mut s = [0.0f32; 8];
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let tail = dot(ca.remainder(), cb.remainder());
    for (x, y) in ca.zip(cb) {
        for i in 0..8 {
            s[i] += x[i] * y[i];
        }
    }
    s.iter().sum::<f32>() + tail
}

/// Rows of the SSM state updated at once, so that their dot products' adds
/// overlap instead of each waiting for the last.
const SSM_ROWS: usize = 8;

/// One token's step of one value head of DeltaNet, over its state `s` (one
/// row of `kh.len()` a value): decay by `g`, write `vh` under key `kh` by
/// `beta`, and read `qh` into `o`.
fn ssm_step(s: &mut [f32], g: f32, beta: f32, kh: &[f32], qh: &[f32], vh: &[f32], o: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the CPU has AVX2.
        return unsafe { ssm_avx2(s, g, beta, kh, qh, vh, o) };
    }
    ssm_body(s, g, beta, kh, qh, vh, o)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn ssm_avx2(s: &mut [f32], g: f32, beta: f32, kh: &[f32], qh: &[f32], vh: &[f32], o: &mut [f32]) {
    ssm_body(s, g, beta, kh, qh, vh, o)
}

#[inline(always)]
fn ssm_body(s: &mut [f32], g: f32, beta: f32, kh: &[f32], qh: &[f32], vh: &[f32], o: &mut [f32]) {
    let dk = kh.len();
    s.iter_mut().for_each(|x| *x *= g);
    let blocks = s.chunks_mut(SSM_ROWS * dk);
    for ((rows, vh), o) in blocks.zip(vh.chunks(SSM_ROWS)).zip(o.chunks_mut(SSM_ROWS)) {
        if o.len() < SSM_ROWS {
            for ((row, v), o) in rows.chunks_mut(dk).zip(vh).zip(o) {
                let delta = (v - dot(row, kh)) * beta;
                row.iter_mut().zip(kh).for_each(|(x, k)| *x += k * delta);
                *o = dot(row, qh);
            }
            continue;
        }
        let read = dot_rows(rows, kh);
        for ((row, v), read) in rows.chunks_mut(dk).zip(vh).zip(read) {
            let delta = (v - read) * beta;
            row.iter_mut().zip(kh).for_each(|(x, k)| *x += k * delta);
        }
        o.copy_from_slice(&dot_rows(rows, qh));
    }
}

/// [`dot`] of each of `SSM_ROWS` rows of `rows` with `x`.
#[inline(always)]
fn dot_rows(rows: &[f32], x: &[f32]) -> [f32; SSM_ROWS] {
    let n = x.len();
    let rows: [&[f32]; SSM_ROWS] = std::array::from_fn(|i| &rows[i * n..][..n]);
    // -0.0: what `Iterator::sum` starts from.
    let mut a = [-0.0f32; SSM_ROWS];
    for (k, x) in x.iter().enumerate() {
        for (a, row) in a.iter_mut().zip(&rows) {
            *a += row[k] * x;
        }
    }
    a
}

/// The batch from which turning the state twice pays.
const TURN_FROM: usize = 8;

/// The columns of the `rows` x `cols` matrix `a`, one after another.
fn transposed(a: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0; rows * cols];
    for (r, row) in a.chunks_exact(cols).enumerate() {
        for (c, &x) in row.iter().enumerate() {
            out[c * rows + r] = x;
        }
    }
    out
}

/// [`ssm_step`] on the state turned on its side: one column of `vh.len()`
/// values for each of `kh`'s. Every row sums its products in the same order.
fn ssm_step_side(
    s: &mut [f32],
    g: f32,
    beta: f32,
    kh: &[f32],
    qh: &[f32],
    vh: &[f32],
    o: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the CPU has AVX2.
        return unsafe { side_avx2(s, g, beta, kh, qh, vh, o) };
    }
    side_body(s, g, beta, kh, qh, vh, o)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn side_avx2(s: &mut [f32], g: f32, beta: f32, kh: &[f32], qh: &[f32], vh: &[f32], o: &mut [f32]) {
    side_body(s, g, beta, kh, qh, vh, o)
}

#[inline(always)]
fn side_body(s: &mut [f32], g: f32, beta: f32, kh: &[f32], qh: &[f32], vh: &[f32], o: &mut [f32]) {
    let dv = vh.len();
    // -0.0: what `Iterator::sum` starts from. `o` holds each row's read of
    // the key, then the step it takes.
    o.fill(-0.0);
    for (col, &k) in s.chunks_exact_mut(dv).zip(kh) {
        for (x, o) in col.iter_mut().zip(o.iter_mut()) {
            *x *= g;
            *o += *x * k;
        }
    }
    for (o, v) in o.iter_mut().zip(vh) {
        *o = (v - *o) * beta;
    }
    let mut read = [-0.0f32; 512];
    let read = &mut read[..dv];
    for ((col, &k), &q) in s.chunks_exact_mut(dv).zip(kh).zip(qh) {
        for ((x, delta), read) in col.iter_mut().zip(o.iter()).zip(read.iter_mut()) {
            *x += k * delta;
            *read += *x * q;
        }
    }
    o.copy_from_slice(read);
}

/// `x / sqrt(mean(x^2) + eps)`, in place.
fn rms(x: &mut [f32], eps: f32) {
    let s = 1.0 / (dot(x, x) / x.len() as f32 + eps).sqrt();
    x.iter_mut().for_each(|v| *v *= s);
}

/// RMSNorm over each `group` slice, then times `w` (same length as `x`).
fn rms_norm(x: &[f32], w: &[f32], group: usize, eps: f32) -> Vec<f32> {
    let mut out = x.to_vec();
    out.chunks_mut(group).for_each(|c| rms(c, eps));
    out.iter_mut().zip(w).for_each(|(o, w)| *o *= w);
    out
}

/// Non-interleaved RoPE on the first `dims` features of `x` at position `pos`.
fn rope(x: &mut [f32], dims: usize, theta: f32, pos: f32) {
    let half = dims / 2;
    for i in 0..half {
        let freq = theta.powf(-(2.0 * i as f32) / dims as f32);
        let (s, c) = (pos * freq).sin_cos();
        let (a, b) = (x[i], x[i + half]);
        x[i] = a * c - b * s;
        x[i + half] = a * s + b * c;
    }
}

// ---------- per-sequence state ----------

#[derive(Clone)]
enum LayerState {
    Linear {
        /// The last `conv_k - 1` conv inputs, oldest first, flat.
        conv: Store,
        ssm: Store,
    },
    Attn {
        k: Kv,
        v: Kv,
        idx_raw: Vec<Vec<f32>>,
        idx_blocks: Blocks,
    },
}

/// The indexer's pooled block keys, and on CUDA their copy in VRAM (filled
/// on use).
#[derive(Clone, Default)]
struct Blocks {
    keys: Vec<Vec<f32>>,
    #[cfg(feature = "cuda")]
    dev: Store,
}

impl Blocks {
    fn truncate(&mut self, n: usize) {
        self.keys.truncate(n);
        #[cfg(feature = "cuda")]
        self.dev.truncate(n * self.keys.first().map_or(0, Vec::len));
    }
}

impl std::ops::Deref for Blocks {
    type Target = Vec<Vec<f32>>;
    fn deref(&self) -> &Self::Target {
        &self.keys
    }
}

impl std::ops::DerefMut for Blocks {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.keys
    }
}

#[derive(Clone)]
struct PleState {
    history: Vec<u32>,
    conv: Vec<Vec<f32>>,
}

/// Everything a sequence carries between tokens. Cloning it snapshots the
/// prompt state (fixed size for DeltaNet layers, linear in length for attention).
#[derive(Clone)]
pub struct State {
    pub pos: usize,
    layers: Vec<LayerState>,
    ple: Vec<Option<PleState>>,
    /// Inkling: the rows before this token of the four short convolutions of
    /// each slot (keys, values, attention output, FFN output).
    short: Vec<Vec<f32>>,
    /// The draft block's attention cache (MTP or EAGLE-3): one entry per
    /// (trunk output, next token) pair.
    mtp: LayerState,
    /// EAGLE-3: the target streams of each token of the last pass, side by
    /// side, until the draft cache takes them.
    tapped: Vec<Vec<f32>>,
    /// The last trunk output, waiting for the token after it to pair with.
    pending: Option<Vec<f32>>,
    /// The token `draft` paired with `pending` in `mtp`, when its first step's
    /// entry is still there for `mtp_catch_up` to reuse.
    paired: Option<u32>,
    /// Which of the last 32 tokens had an id past DRAFT_ROWS, one bit each.
    high: u32,
    /// The last token's router inputs, kept for `early`'s guess.
    routed: early::Inputs,
}

/// A token's routed experts: ids, unnormalised weights, their sum.
type Route = (Vec<usize>, Vec<f32>, f32);

/// The attention of one layer, as a CPU pass runs it, for the benchmark: row
/// `t` of `q` attends at position `pos + t` to the last `window` positions of
/// the caches (all when 0), and past `top` of them to every other one of the
/// last `2 * top` (as many as QSA would choose).
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn bench_attention(
    (nkv, group, hd): (usize, usize, usize),
    q: &[&[f32]],
    kc: &[f32],
    vc: &[f32],
    pos: usize,
    window: usize,
    top: usize,
    sinks: Option<&[f32]>,
) -> Vec<Vec<f32>> {
    let lists: Vec<Vec<usize>> = (pos..pos + q.len())
        .map(|p| match p + 1 > top && top > 0 {
            true => ((p + 1).saturating_sub(2 * top)..=p)
                .rev()
                .step_by(2)
                .collect(),
            false => vec![],
        })
        .collect();
    let keys: Vec<Keys> = lists
        .iter()
        .zip(pos..)
        .map(|(l, p)| match l.as_slice() {
            [] if window > 0 => Keys::Span((p + 1).saturating_sub(window), p + 1),
            [] => Keys::Span(0, p + 1),
            l => Keys::List(l),
        })
        .collect();
    let heads = Heads {
        nkv,
        group,
        hd,
        scale: 1.0 / (hd as f32).sqrt(),
    };
    attend::attend(
        heads,
        q,
        KvRef::Full(kc),
        KvRef::Full(vc),
        &keys,
        sinks,
        None,
    )
}

/// The expert part of one gpt-oss layer for the tokens `xs`, as a reply runs
/// it on the CPU team: `users[i]` lists the tokens routed to `experts[i]`, and
/// each token's experts are weighted by `weights` in that order, with the
/// layer's gate, up and down biases. For `benches/reply.rs`.
#[doc(hidden)]
pub fn bench_moe(
    experts: &[Pending],
    xs: &[&[f32]],
    users: &[Vec<usize>],
    biases: [&[f32]; 3],
    weights: &[f32],
) -> io::Result<Vec<Vec<f32>>> {
    let ids: Vec<usize> = (0..experts.len()).collect();
    let act = ops::Act::SwiGluOai {
        alpha: 1.702,
        limit: 7.0,
    };
    let (ys, _) = ops::batch_experts(experts, xs, users, act, Some((biases, &ids)), None)?;
    let wsum = weights.iter().sum();
    Ok((0..xs.len())
        .map(|t| {
            let mine = users.iter().zip(&ys).filter_map(|(us, ys)| {
                let k = us.iter().position(|&u| u == t)?;
                Some(ys[k].clone())
            });
            let slots: Vec<_> = (0..weights.len()).map(|s| vec![(0, s)]).collect();
            let route = (vec![], weights.to_vec(), wsum);
            ops::weighted_sum(mine, &slots, &route, xs[t].len())
        })
        .collect())
}

/// CPU passes of up to this many tokens run on the thread team, as a pass of
/// one does; prompt batches run on rayon.
pub const SMALL_PASS: usize = 5;

/// A `verify` pass waiting for its picks.
struct Run {
    batch: Vec<u32>,
    /// Each token's output of the last layer.
    hs: Vec<Vec<f32>>,
    undo: Option<Undo>,
}

/// What greedy picks are made from.
enum PickFrom<'a> {
    Logits(Vec<Vec<f32>>),
    /// The split head, what it multiplies per row, and the picks its coarse
    /// sweep settled.
    Split(&'a SplitHead, Vec<Vec<f32>>, Vec<Option<u32>>),
}

struct Picks<'a> {
    banned: &'a [u32],
    head: PickFrom<'a>,
}

impl Picks<'_> {
    /// The pick of row `i`.
    fn pick(&mut self, i: usize) -> u32 {
        match &self.head {
            PickFrom::Logits(logits) => pick(&logits[i], self.banned),
            PickFrom::Split(head, xs, tops) => {
                tops[i].unwrap_or_else(|| timed("head", || pick(&head.full(&xs[i]), self.banned)))
            }
        }
    }
}

/// The picks of a pass that started with one token and then `drafts`: the
/// drafts as far as each is picked and none stops, and the pick after them.
fn accept(
    drafts: &[u32],
    stop: &dyn Fn(u32) -> bool,
    mut pick: impl FnMut(usize) -> u32,
) -> Vec<u32> {
    let mut out = Vec::with_capacity(drafts.len() + 1);
    for i in 0..=drafts.len() {
        let y = pick(i);
        out.push(y);
        if i == drafts.len() || y != drafts[i] || stop(y) {
            break;
        }
    }
    out
}

/// Stop drafting before a token that, with the drafts before it, the MTP head
/// gives less than this probability (their product): a further draft costs a
/// draft step and a verify row, and pays only if it and all before it are
/// right.
const DRAFT_MIN_P: f32 = 0.6;

/// Drafts come from the first rows of `output.weight` alone: token ids follow BPE
/// merge order, so common tokens are low. This only changes what is drafted,
/// never the output: `verify` uses the whole head.
const DRAFT_ROWS: usize = 98_304;

/// With this many high ids in the last 32 tokens (Hindi, Chinese), drafts use the whole head. Chat markers alone are fewer.
const DRAFT_HIGH: u32 = 6;

/// Fold `tokens` into `high`: one bit per token, set when its id is past DRAFT_ROWS.
fn note_high(high: u32, tokens: &[u32]) -> u32 {
    tokens
        .iter()
        .fold(high, |h, &t| (h << 1) | (t as usize >= DRAFT_ROWS) as u32)
}

/// Values `rewind` may read back: on the CPU, or in the Metal buffer the GPU
/// filled (kept whole, so only the slice a rewind needs is read).
#[derive(Clone)]
enum Saved {
    Cpu(Vec<f32>),
    #[cfg(target_os = "macos")]
    Gpu(crate::metal::Buf),
}

impl Default for Saved {
    fn default() -> Self {
        Self::Cpu(vec![])
    }
}

impl std::ops::Deref for Saved {
    type Target = [f32];
    fn deref(&self) -> &[f32] {
        match self {
            Self::Cpu(v) => v,
            #[cfg(target_os = "macos")]
            Self::Gpu(b) => b.f32s(),
        }
    }
}

/// DeltaNet conv rows after each token; SSM state after each token but the last.
type LinUndo = (Saved, Saved);
/// PLE (history, conv rows) after a token.
type PleUndo = (Vec<u32>, Vec<Vec<f32>>);
/// Histories after each token, and n-gram keys and values (or embeddings).
type PleKv = (Vec<Vec<u32>>, Vec<Vec<f32>>, Vec<Vec<f32>>);
type PleEmbs = (Vec<Vec<u32>>, Vec<Vec<f32>>);

/// The MTP block's output streams and, when asked, their draft logits.
type MtpOut = (Vec<Vec<f32>>, Option<Vec<Vec<f32>>>);

/// What `layers` needs to take back all but the first `keep` tokens of a batch.
#[derive(Default)]
struct Undo {
    pos: usize,
    t: usize,
    /// Per layer: DeltaNet conv rows after each token, and the SSM state after
    /// each token but the last, laid out `[head][token][state]`.
    lin: Vec<Option<LinUndo>>,
    /// Per PLE layer: (history, conv rows) after each token.
    ple: Vec<Option<Vec<PleUndo>>>,
    /// Per [`State::short`]: its rows before the batch, then the batch's.
    short: Vec<Vec<f32>>,
    /// Instead of `lin` on the CUDA GPU.
    #[cfg(feature = "cuda")]
    cuda: Vec<Option<cuda_layers::LinUndoCuda>>,
}

impl LayerState {
    /// An attention layer with nothing in it, its caches as `kv`.
    fn empty_attn(kv: &Kv) -> Self {
        Self::Attn {
            k: kv.clone(),
            v: kv.clone(),
            idx_raw: vec![],
            idx_blocks: Blocks::default(),
        }
    }

    /// Keep the first `n` positions of an attention cache.
    fn truncate(&mut self, n: usize, kvdim: usize, ratio: usize) {
        if let Self::Attn {
            k,
            v,
            idx_raw,
            idx_blocks,
        } = self
        {
            k.truncate(n * kvdim);
            v.truncate(n * kvdim);
            idx_raw.truncate(n);
            idx_blocks.truncate(n / ratio.max(1));
        }
    }

    fn walk(&mut self, c: &mut crate::saved::Codec) -> io::Result<()> {
        match self {
            Self::Linear { conv, ssm } => {
                c.store(conv)?;
                c.store(ssm)
            }
            Self::Attn {
                k,
                v,
                idx_raw,
                idx_blocks,
            } => {
                k.walk(c)?;
                v.walk(c)?;
                c.rows(idx_raw)?;
                c.rows(&mut idx_blocks.keys)
            }
        }
    }

    fn attn_len(&self, kvdim: usize) -> usize {
        match self {
            Self::Attn { k, .. } => k.len() / kvdim,
            Self::Linear { .. } => 0,
        }
    }
}

impl State {
    /// Saves every field to `c`, or loads them over those of a new state.
    pub(crate) fn walk(&mut self, c: &mut crate::saved::Codec) -> io::Result<()> {
        // Named one by one, so that a new field cannot be forgotten here.
        let Self {
            pos,
            layers,
            ple,
            short,
            mtp,
            tapped,
            pending,
            paired,
            high,
            routed: _, // only a guess for read-ahead; a new state has none
        } = self;
        let mut n = *pos as u32;
        c.number(&mut n)?;
        *pos = n as usize;
        layers.iter_mut().try_for_each(|l| l.walk(c))?;
        for p in ple.iter_mut().flatten() {
            c.vec(&mut p.history)?;
            c.rows(&mut p.conv)?;
        }
        c.rows(short)?;
        mtp.walk(c)?;
        c.rows(tapped)?;
        c.option(pending)?;
        let mut pair = paired.map(|t| vec![t]);
        c.option(&mut pair)?;
        *paired = pair.and_then(|p| p.first().copied());
        c.number(high)
    }

    /// Bytes held, for reporting.
    pub fn bytes(&self) -> usize {
        let f = |v: &Vec<Vec<f32>>| v.iter().map(|x| x.len() * 4).sum::<usize>();
        let l: usize = self
            .layers
            .iter()
            .map(|l| match l {
                LayerState::Linear { conv, ssm } => (conv.len() + ssm.len()) * 4,
                LayerState::Attn {
                    k,
                    v,
                    idx_raw,
                    idx_blocks,
                } => k.bytes() + v.bytes() + f(idx_raw) + f(idx_blocks),
            })
            .sum::<usize>()
            + match &self.mtp {
                LayerState::Attn { k, v, .. } => k.bytes() + v.bytes(),
                LayerState::Linear { .. } => 0,
            };
        l + self.short.iter().map(|x| x.len() * 4).sum::<usize>()
            + self
                .ple
                .iter()
                .flatten()
                .map(|p| f(&p.conv) + p.history.len() * 4)
                .sum::<usize>()
    }
}

// ---------- model ----------

/// Optional per-layer probe: called with (layer, hyper-state after the layer).
pub type Probe<'a> = &'a mut dyn FnMut(usize, &[f32]);

pub struct Model {
    /// The Metal GPU, when this Mac has one sharing memory with the CPU.
    /// Declared first so its buffers over the mmapped weights drop first.
    #[cfg(target_os = "macos")]
    gpu: Option<Arc<crate::metal::Gpu>>,
    /// The CUDA GPU, when an NVIDIA GPU, its driver and NVRTC are found.
    #[cfg(feature = "cuda")]
    cuda: Option<Arc<crate::cuda::Cuda>>,
    #[cfg(feature = "vulkan")]
    vulkan: Option<crate::vulkan::Vulkan>,
    pub cfg: Config,
    pub g: Gguf,
    pub experts: ExpertCache,
    /// A draft model is loaded: the MTP block (`blk.{layers}`), or `eagle`.
    pub mtp: bool,
    eagle: Option<eagle::Eagle>,
    /// `output.weight` in two planes, for the greedy pick on the CPU.
    split: Option<SplitHead>,
    /// Set by [`Model::keep_f32_kv`].
    f32_kv: bool,
    /// Expert reads ahead of the router (see `early.rs`).
    pub early: early::Early,
}

impl Model {
    /// `mtp`: the separate GGUF holding the draft model, if any: an MTP block
    /// (Qwen4) or an EAGLE-3 model (gpt-oss, on the CPU or Metal).
    pub fn open(
        path: &Path,
        mtp: Option<&Path>,
        expert_budget: usize,
        io_threads: usize,
    ) -> io::Result<Self> {
        Self::open_with(path, mtp, expert_budget, io_threads, true)
    }

    /// [`Self::open`] for the CPU: starts no GPU backend. CUDA keeps its pinned
    /// host memory until the process ends, so opening one only to drop it costs
    /// RAM.
    pub fn open_cpu(
        path: &Path,
        mtp: Option<&Path>,
        expert_budget: usize,
        io_threads: usize,
    ) -> io::Result<Self> {
        Self::open_with(path, mtp, expert_budget, io_threads, false)
    }

    fn open_with(
        path: &Path,
        mtp: Option<&Path>,
        expert_budget: usize,
        io_threads: usize,
        use_gpu: bool,
    ) -> io::Result<Self> {
        let mut g = Gguf::open(path)?;
        let mut cfg = Config::from_gguf(&g)?;
        let mut eagle = None;
        if let Some(m) = mtp {
            let meta = g.add(m)?;
            let arch = meta.get("general.architecture").and_then(Value::as_str);
            let wrong = |e: String| bad(format!("{}: {e}", m.display()));
            if arch == Some("eagle3") {
                eagle =
                    Some(eagle::Eagle::load(&g, &meta, &cfg).map_err(|e| wrong(e.to_string()))?);
            } else if cfg.arch == Arch::GptOss {
                return Err(wrong(
                    "gpt-oss drafts with an EAGLE-3 model (eagle3-*.gguf)".into(),
                ));
            } else if !g
                .tensors
                .contains_key(&format!("blk.{}.nextn.eh_proj.weight", cfg.layers))
            {
                return Err(wrong("no MTP block for this model".into()));
            }
            // The MTP file lists the per-layer arrays for all layers, its own included.
            if let Some(r) = meta
                .get("qwen4exp.attention.compress_ratios")
                .and_then(Value::as_array)
            {
                cfg.idx_ratio = r
                    .iter()
                    .filter_map(Value::as_u64)
                    .map(|v| v as usize)
                    .collect();
            }
        }
        // ponytail: CUDA has neither Gemma 4's nor Inkling's ops yet, Metal not
        // Inkling's: use the CPU. Vulkan runs matrices and experts under the CPU
        // ops, so it takes every architecture.
        let refused = match cfg.arch {
            Arch::Gemma4 => Some("gemma4"),
            Arch::Inkling => Some("inkling2_loop"),
            _ => None,
        };
        // Vulkan asked for on a Mac runs what Metal does not.
        let vulkan_instead = cfg!(all(target_os = "macos", feature = "vulkan"))
            && std::env::var_os("THETASPOOL_VULKAN").is_some();
        if use_gpu
            && !vulkan_instead
            && let Some(name) = refused
        {
            refuse_gpu(name, cfg.arch == Arch::Inkling);
        }
        #[cfg(feature = "cuda")]
        let cuda_takes = use_gpu && refused.is_none();
        let store = Arc::new(ExpertStore::open(&g, cfg.layers + mtp.is_some() as usize)?);
        // Matrices the GPU multiplies besides the experts; the embedding
        // tables are only read row by row, on the CPU.
        #[cfg(any(feature = "cuda", feature = "vulkan"))]
        let trunk: usize = g
            .tensors
            .iter()
            .filter(|(n, t)| t.dims.len() >= 2 && !n.contains("_exps") && !n.contains("token_embd"))
            .map(|(_, t)| t.nbytes as usize)
            .sum();
        // The trunk's largest expert, and the MTP block's when larger.
        #[cfg(feature = "cuda")]
        let (expert_bytes, big) = {
            let size = |l| store.layer_expert_bytes(l) as usize;
            let trunk = (0..cfg.layers).map(size).max().unwrap_or(0);
            let big = (mtp.is_some() && size(cfg.layers) > trunk)
                .then(|| (cfg.layers, size(cfg.layers), store.num_experts));
            (trunk, big)
        };
        let experts = ExpertCache::new(store, expert_budget, io_threads);
        let model = Self {
            #[cfg(target_os = "macos")]
            gpu: if use_gpu && cfg.arch != Arch::Inkling {
                crate::metal::Gpu::new()
                    .filter(|gpu| {
                        // Other architectures run on shared ops, which fall back to the
                        // CPU per op; Qwen4's own GPU path needs a kernel for every matrix.
                        cfg.arch != Arch::Qwen4
                            || g.tensors.iter().all(|(n, t)| {
                                t.dims.len() < 2
                                    || ["conv1d", "ple_", "token_embd"]
                                        .iter()
                                        .any(|s| n.contains(s))
                                    || gpu.fits(t.ty, t.dims[0] as usize)
                            })
                    })
                    .map(Arc::new)
            } else {
                None
            },
            #[cfg(feature = "cuda")]
            cuda: if cuda_takes {
                crate::cuda::Cuda::new(expert_bytes, big, trunk).map(Arc::new)
            } else {
                None
            },
            // A Mac starts Vulkan only when the variable asks for it.
            #[cfg(feature = "vulkan")]
            vulkan: if use_gpu
                && (!cfg!(target_os = "macos") || std::env::var_os("THETASPOOL_VULKAN").is_some())
            {
                crate::vulkan::Vulkan::new()
            } else {
                None
            },
            cfg,
            g,
            experts,
            early: early::Early::default(),
            mtp: mtp.is_some(),
            eagle,
            split: None,
            f32_kv: false,
        };
        #[cfg(feature = "vulkan")]
        let model = {
            #[cfg_attr(not(target_os = "macos"), allow(unused_mut))]
            let mut model = model;
            if let Some(v) = &model.vulkan {
                let biases: u64 = (model.g.tensors.iter())
                    .filter(|t| t.0.ends_with("_exps.bias"))
                    .map(|t| t.1.nbytes)
                    .sum();
                // Room for 4,096 positions of keys and values.
                let kv: usize = (0..model.cfg.layers)
                    .map(|l| {
                        let (nkv, hd, _) = model.attn_shape(l);
                        4096 * nkv * hd * 4
                    })
                    .sum();
                v.plan(
                    &model.experts,
                    model.cfg.layers,
                    trunk + biases as usize + kv,
                );
                // Asked for on a Mac: in place of Metal.
                #[cfg(target_os = "macos")]
                {
                    model.gpu = None;
                }
            }
            model
        };
        // ponytail: the CUDA and Vulkan passes do not copy out the streams
        // EAGLE-3 reads without a wait at each tapped layer.
        if model.eagle.is_some() && matches!(model.backend(), "cuda" | "vulkan") {
            return Err(bad(format!(
                "EAGLE-3 drafts do not run on {} yet: add --cpu, or leave out --mtp",
                model.backend()
            )));
        }
        Ok(model)
    }

    /// Drop the model files' maps where they slow expert reads and nothing
    /// needs them: see [`Gguf::unmap`]. For the CPU backend, after
    /// `g.copy_trunk`.
    pub fn unmap_files(&mut self) -> io::Result<bool> {
        let experts = &self.experts;
        self.g.unmap(|n| experts.streams(n))
    }

    /// Read every expert in the background (`ExpertCache::prefetch_all`). On
    /// Metal, then keep them resident, if they and the `trunk` bytes of the
    /// other weights fit the GPU (ADR 35).
    pub fn prefetch_all(&mut self, trunk: u64) {
        #[cfg(target_os = "macos")]
        if let Some(g) = self.gpu.clone() {
            let bytes = trunk + self.experts.total_bytes() as u64;
            self.experts.prefetch_all(move |experts| {
                g.keep_resident(experts, bytes);
            });
            return;
        }
        let _ = trunk;
        self.experts.prefetch_all(|_| {});
    }

    /// The rows that a CPU batch pass makes for each token.
    fn widths(&self) -> budget::Widths {
        let c = &self.cfg;
        // The widest tensor of that name in any layer.
        let inner = |name: &str| {
            (0..c.layers)
                .filter_map(|l| self.g.tensors.get(&format!("blk.{l}.{name}.weight")))
                .map(|t| t.dims[0])
                .max()
                .unwrap_or(0)
        };
        let attention = (0..c.layers)
            .map(|l| {
                let (nkv, hd, _) = self.attn_shape(l);
                (c.n_heads * hd + 2 * nkv * hd) as u64
            })
            .max()
            .unwrap_or(0);
        // A linear layer's queries, keys and values.
        let linear = (2 * c.lin_nk * c.lin_dk + c.lin_nv * c.lin_dv) as u64;
        // Inkling keeps each block's input, and the looped passes a second set.
        let blocks = c.inkling.map_or(0, |k| {
            let looped = (k.loop_end - k.loop_start) / k.block + 1;
            c.layers.div_ceil(k.block) + 1 + if k.passes > 1 { looped } else { 0 }
        });
        // EAGLE-3 keeps 3 streams and `g`.
        let drafts = 4 * self.eagle.is_some() as usize;
        budget::Widths {
            residual: (c.hc * c.hidden) as u64,
            qkv: attention.max(linear),
            top_k: c.top_k as u64,
            expert_ff: inner("ffn_down_exps"),
            hidden: c.hidden as u64,
            shared_ff: inner("ffn_down_shexp").max(inner("ffn_down")),
            kept: ((blocks + drafts) * c.hidden) as u64,
        }
    }

    /// What a request takes besides the experts, by its length.
    pub fn memory_shape(&self) -> budget::Shape {
        let c = &self.cfg;
        let linear = c.is_linear.iter().filter(|&&l| l).count() as u64;
        // Inkling's convolution state: keys, values and two hidden streams.
        let short = c.inkling.map_or(0, |k| {
            c.slots() * (k.conv_len - 1) * 2 * (self.kvdim() + c.hidden)
        });
        let kv: usize = (0..c.slots())
            .filter(|&l| c.is_linear.get(l) != Some(&true))
            .map(|l| self.layer_kvdim(l))
            .sum();
        let indexed = c.idx_ratio.iter().filter(|&&r| r > 0).count() as u64;
        let conv = 2 * c.lin_nk * c.lin_dk + c.lin_nv * c.lin_dv;
        let state = c.lin_nv * c.lin_dv * c.lin_dk + conv * c.conv_k.saturating_sub(1);
        budget::Shape {
            fixed: (linear * state as u64 + short as u64) * 4,
            // Keys and values, and the indexer's raw and pooled keys.
            per_position: kv as u64
                * if matches!(self.empty_kv(), Kv::Full(_)) {
                    8
                } else {
                    4
                }
                + indexed * (c.idx_heads * c.idx_dim * 4) as u64,
            per_batch_token: self.widths().batch_token_bytes(),
        }
    }

    /// A request is coming: `new` tokens, in batches of up to `batch`, to a
    /// sequence that will reach `positions`, with `kept` bytes of other state
    /// besides. On the CPU, allocate the attention caches of `st` once, at
    /// that length, and make room in a default expert budget.
    pub fn admit(
        &self,
        st: &mut State,
        new: usize,
        positions: usize,
        batch: usize,
        kept: u64,
    ) -> u64 {
        if self.backend() != "cpu" {
            return 0;
        }
        for (l, layer) in st.layers.iter_mut().enumerate() {
            if let LayerState::Attn { k, v, .. } = layer {
                k.reserve_total(positions * self.layer_kvdim(l));
                v.reserve_total(positions * self.layer_kvdim(l));
            }
        }
        // Not state, so not in the shape: a CPU batch copies the keys and
        // values of one layer at a time ([`attend::PACKED_BYTES`] a value).
        let widest = (0..st.layers.len())
            .filter(|&l| matches!(st.layers[l], LayerState::Attn { .. }))
            .map(|l| self.layer_kvdim(l))
            .max()
            .unwrap_or(0);
        let copy = (positions * widest * 2 * attend::PACKED_BYTES) as u64;
        let need = self.memory_shape().need(positions, batch.min(new)) + copy + kept;
        self.experts.reserve(need);
        need
    }

    /// Tokens in each batch of a `len`-token prompt run in batches of at most
    /// `cap`. On CUDA the batches are even: a small last one loads nearly the
    /// same experts for a few tokens.
    pub fn batch_len(&self, len: usize, cap: usize) -> usize {
        if self.backend() != "cuda" {
            return cap.max(1);
        }
        len.div_ceil(len.div_ceil(cap.max(1)).max(1)).max(1)
    }

    /// The GGUF's `general.name`, lower-cased with dashes.
    pub fn name(&self) -> String {
        let name = self.g.meta.get("general.name").and_then(|v| v.as_str());
        name.unwrap_or("model").to_lowercase().replace(' ', "-")
    }

    /// The compute backend in use: `"metal"`, `"cuda"`, `"vulkan"` or `"cpu"`.
    pub fn backend(&self) -> &'static str {
        #[cfg(target_os = "macos")]
        if self.gpu.is_some() {
            return "metal";
        }
        #[cfg(feature = "cuda")]
        if self.cuda.is_some() {
            return "cuda";
        }
        #[cfg(feature = "vulkan")]
        if self.vulkan.is_some() {
            return "vulkan";
        }
        "cpu"
    }

    /// Whether a CPU pass runs on the thread team.
    fn takes_team(&self) -> bool {
        self.backend() == "cpu"
    }

    /// What Metal recommends the GPU keeps resident, in bytes.
    pub fn gpu_working_set(&self) -> Option<u64> {
        #[cfg(target_os = "macos")]
        if let Some(g) = &self.gpu {
            return Some(g.recommended_working_set());
        }
        None
    }

    /// Maximum Vulkan weight-cache allocation backed by shared host RAM.
    pub fn shared_gpu_memory_budget(&self) -> usize {
        #[cfg(feature = "vulkan")]
        if self.backend() == "vulkan"
            && let Some(v) = &self.vulkan
        {
            return v.shared_memory_budget();
        }
        0
    }

    /// The Vulkan GPU, when it runs the experts of `layer` for `tokens`.
    #[cfg(feature = "vulkan")]
    pub(crate) fn vulkan_for(&self, layer: usize, tokens: usize) -> Option<&crate::vulkan::Vulkan> {
        self.vulkan
            .as_ref()
            .filter(|v| self.backend() == "vulkan" && v.takes_experts(&self.experts, layer, tokens))
    }

    /// Each token's experts on `v`, weighted and summed.
    #[cfg(feature = "vulkan")]
    fn vulkan_experts(
        &self,
        v: &crate::vulkan::Vulkan,
        layer: usize,
        routes: &[Route],
        xs: &[Vec<f32>],
        act: ops::Act,
        bias: Option<[&[f32]; 3]>,
    ) -> io::Result<Vec<Vec<f32>>> {
        let (ids, users) = route_users(routes);
        let users: Vec<Vec<(usize, f32)>> = users
            .into_iter()
            .map(|us| {
                us.into_iter()
                    .map(|(t, s)| (t, routes[t].1[s] / routes[t].2))
                    .collect()
            })
            .collect();
        let job = crate::vulkan::Moe {
            layer,
            ids: &ids,
            users: &users,
            xs,
            act,
            bias,
        };
        v.experts(&job, &self.experts)
    }

    /// Run one-token work on Vulkan even on an integrated GPU, with at most
    /// `slots` experts in its memory, buffers of at most `range` bytes and, if
    /// `staged`, weights copied as to a discrete GPU, for tests.
    #[cfg(feature = "vulkan")]
    #[doc(hidden)]
    pub fn force_vulkan(&mut self, slots: usize, range: usize, staged: bool) {
        if let Some(v) = &mut self.vulkan {
            v.force(slots, range, staged);
        }
    }

    /// The same `xs` times each of `ms` in one Vulkan submission; None when
    /// Vulkan is not in use or cannot take them.
    #[cfg(feature = "vulkan")]
    pub(crate) fn vulkan_each(
        &self,
        ms: &[QMatrix],
        xs: &[Vec<f32>],
    ) -> Option<Vec<Vec<Vec<f32>>>> {
        self.vulkan
            .as_ref()
            .filter(|_| self.backend() == "vulkan")?
            .matmul_each(ms, xs)
    }

    /// [`ops::Ops::attention`] on Vulkan, after `q`'s own keys and values are
    /// in the cache; None when it does not run there.
    #[cfg(feature = "vulkan")]
    fn vulkan_attention(
        &self,
        a: &ops::Attn,
        q: &[Vec<f32>],
        cache: (KvRef, KvRef),
        pos: usize,
        (nkv, hd): (usize, usize),
        sinks: Option<&[f32]>,
    ) -> Option<Vec<Vec<f32>>> {
        let v = self
            .vulkan
            .as_ref()
            .filter(|_| self.backend() == "vulkan")?;
        let (KvRef::Half(k), KvRef::Half(vals)) = cache else {
            return None;
        };
        let job = crate::vulkan::Attention {
            layer: a.layer,
            k,
            v: vals,
            pos,
            nh: self.cfg.n_heads,
            nkv,
            hd,
            window: a.window,
            sinks,
            scale: a.scale,
        };
        v.attention(&job, q)
    }

    /// Experts in the Vulkan GPU's memory.
    #[cfg(feature = "vulkan")]
    #[doc(hidden)]
    pub fn vulkan_experts_held(&self) -> usize {
        self.vulkan.as_ref().map_or(0, |v| v.held_experts())
    }

    /// The selected Vulkan device, if any.
    pub fn vulkan_device_name(&self) -> Option<&str> {
        #[cfg(feature = "vulkan")]
        if self.backend() == "vulkan" {
            return self.vulkan.as_ref().map(|v| v.name());
        }
        None
    }

    /// Run on the CPU even where a GPU was found.
    pub fn force_cpu(&mut self) {
        #[cfg(target_os = "macos")]
        {
            self.gpu = None;
        }
        #[cfg(feature = "cuda")]
        {
            self.cuda = None;
        }
        #[cfg(feature = "vulkan")]
        {
            self.vulkan = None;
        }
    }

    /// The CUDA GPU's expert cache: (hits, misses, resident experts).
    #[cfg(feature = "cuda")]
    pub fn cuda_expert_stats(&self) -> Option<(u64, u64, usize)> {
        self.cuda.as_ref().map(|c| c.expert_stats())
    }

    /// cuMemAlloc calls so far: steady decoding must not add to them.
    #[cfg(feature = "cuda")]
    pub fn cuda_allocations(&self) -> Option<usize> {
        self.cuda.as_ref().map(|c| c.allocations())
    }

    /// `name` times each of `xs`, on the GPU when it can.
    fn mm(&self, name: &str, xs: &[impl AsRef<[f32]> + Sync]) -> Vec<Vec<f32>> {
        if self.g.get(name).is_err()
            && let Some((a, b)) = split_fused(name)
        {
            let mut ya = self.mm(&a, xs);
            let yb = self.mm(&b, xs);
            for (a, b) in ya.iter_mut().zip(yb) {
                a.extend(b);
            }
            return ya;
        }
        self.mm_q(&self.m(name), xs)
    }

    /// `xs` times two matrices: on Vulkan in one submission.
    fn mm_pair(&self, names: [&str; 2], xs: &[Vec<f32>]) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
        #[cfg(feature = "vulkan")]
        if names.iter().all(|n| self.g.get(n).is_ok())
            && let Some(y) = self.vulkan_each(&names.map(|n| self.m(n)), xs)
            && let Ok([a, b]) = <[_; 2]>::try_from(y)
        {
            return (a, b);
        }
        (self.mm(names[0], xs), self.mm(names[1], xs))
    }

    fn mm_q(&self, m: &QMatrix, xs: &[impl AsRef<[f32]> + Sync]) -> Vec<Vec<f32>> {
        #[cfg(target_os = "macos")]
        if let Some(g) = self.gpu.as_ref().filter(|g| g.supports(m)) {
            return g.matmul(m, xs);
        }
        #[cfg(feature = "cuda")]
        if let Some(y) = self.cuda.as_ref().and_then(|c| c.matmul(m, xs)) {
            return y;
        }
        #[cfg(feature = "vulkan")]
        if let Some(y) = self.vulkan.as_ref().and_then(|v| v.matmul(m, xs)) {
            return y;
        }
        m.matmul(xs)
    }

    /// [`Self::mm`] of one token's `x` by each of `names` on the CPU, all in one
    /// [`QMatrix::matvecs`]; a split tensor's two parts join the same pass.
    fn mm_one<const N: usize>(&self, names: [&str; N], x: &[f32]) -> [Vec<f32>; N] {
        let mut jobs = vec![];
        let parts = names.map(|name| match split_fused(name) {
            Some((a, b)) if self.g.get(name).is_err() => {
                jobs.extend([a, b].map(|n| (self.m(&n), x)));
                2
            }
            _ => {
                jobs.push((self.m(name), x));
                1
            }
        });
        let mut ys = QMatrix::matvecs(&jobs).into_iter();
        parts.map(|n| ys.by_ref().take(n).flatten().collect())
    }

    /// Each expert's SwiGLU on its tokens: `users[i]` lists the rows of `xs`
    /// routed to `experts[i]`. Output per expert, per user.
    #[cfg(target_os = "macos")]
    fn run_experts(
        &self,
        experts: &[Arc<crate::experts::Expert>],
        users: &[Vec<usize>],
        xs: &[Vec<f32>],
    ) -> Vec<Vec<Vec<f32>>> {
        #[cfg(target_os = "macos")]
        if let Some(g) = self.gpu.as_ref()
            && experts
                .iter()
                .all(|e| (0..3).all(|i| g.supports(&e.proj(i))))
        {
            return gpu::experts_gpu(g, experts, users, xs);
        }
        experts
            .par_iter()
            .zip(users)
            .map(|(ex, us)| {
                let xe: Vec<&[f32]> = us.iter().map(|&t| xs[t].as_slice()).collect();
                ex.forward_batch(&xe)
            })
            .collect()
    }

    /// `run_experts` on the CPU, each expert computed as soon as its read
    /// completes instead of after the whole layer's.
    fn run_pending(
        &self,
        experts: &[crate::experts::Pending],
        users: &[Vec<usize>],
        xs: &[Vec<f32>],
    ) -> io::Result<Vec<Vec<Vec<f32>>>> {
        #[cfg(target_os = "macos")]
        if self.gpu.is_some() {
            let loaded = experts
                .iter()
                .map(|p| p.wait())
                .collect::<io::Result<Vec<_>>>()?;
            return Ok(self.run_experts(&loaded, users, xs));
        }
        if team::engaged() {
            let xs: Vec<&[f32]> = xs.iter().map(Vec::as_slice).collect();
            let act = ops::Act::SwiGlu;
            return Ok(ops::batch_experts(experts, &xs, users, act, None, None)?.0);
        }
        let serial = experts.len() >= rayon::current_num_threads();
        let one = |p: &crate::experts::Pending, us: &Vec<usize>| -> io::Result<Vec<Vec<f32>>> {
            // Experts run in parallel here: the labels' sums can exceed "experts" wall time.
            let ex = timed(". expert wait", || p.wait())?;
            let xe: Vec<&[f32]> = us.iter().map(|&t| xs[t].as_slice()).collect();
            Ok(timed(". expert math", || {
                if serial || (xe.len() <= 2 && ex.proj_elems() <= 1_048_576) {
                    ex.forward_batch_serial(&xe)
                } else {
                    ex.forward_batch(&xe)
                }
            }))
        };
        experts
            .par_iter()
            .zip(users)
            .map(|(p, us)| one(p, us))
            .collect()
    }

    /// For tests only: keep f32 keys and values on the CPU, to compare with an
    /// f32 reference. No effect on Metal or CUDA. Call before
    /// [`Self::new_state`].
    #[doc(hidden)]
    pub fn keep_f32_kv(&mut self) {
        self.f32_kv = true;
    }

    /// An empty key or value cache, as this backend keeps them.
    fn empty_kv(&self) -> Kv {
        match self.backend() {
            "metal" | "cuda" => Kv::Device(Store::default()),
            _ if self.f32_kv => Kv::Full(vec![]),
            _ => Kv::Half(vec![]),
        }
    }

    pub fn new_state(&self) -> State {
        let c = &self.cfg;
        let kv_cache = self.empty_kv();
        let conv_dim = 2 * c.lin_nk * c.lin_dk + c.lin_nv * c.lin_dv;
        let layers = (0..c.slots())
            .map(|l| {
                if c.is_linear.get(l) == Some(&true) {
                    LayerState::Linear {
                        conv: Store::zeros(conv_dim * (c.conv_k - 1)),
                        ssm: Store::zeros(c.lin_nv * c.lin_dv * c.lin_dk),
                    }
                } else {
                    LayerState::empty_attn(&kv_cache)
                }
            })
            .collect();
        let ple = (0..c.layers)
            .map(|l| {
                c.ple_layers.contains(&l).then(|| PleState {
                    history: vec![c.ple_eos as u32; c.ngram - 1],
                    conv: vec![vec![0.0; c.hc * c.hidden]; (c.ple_conv_k - 1) * c.ngram],
                })
            })
            .collect();
        State {
            pos: 0,
            layers,
            ple,
            short: c.inkling.map_or_else(Vec::new, |k| {
                let widths = [self.kvdim(), self.kvdim(), c.hidden, c.hidden];
                (0..c.slots())
                    .flat_map(|_| widths.map(|w| vec![0.0; (k.conv_len - 1) * w]))
                    .collect()
            }),
            mtp: LayerState::empty_attn(&kv_cache),
            tapped: vec![],
            pending: None,
            paired: None,
            high: 0,
            routed: Default::default(),
        }
    }

    /// Time the 256- and 512-bit CPU kernels that this model can use, and
    /// take the faster ones (ADR 46). Call after the thread pool is built.
    pub fn choose_simd(&self) -> Option<String> {
        let matrices = self.g.tensors.values().filter(|t| t.dims.len() >= 2);
        let head = self.g.tensors.get("output.weight");
        let q8_head = head.is_some_and(|t| t.ty == GgmlType::Q8_0);
        crate::quant::width::choose(matrices.map(|t| t.ty), q8_head)
    }

    /// Hold `output.weight` in the two planes of [`SplitHead`], so that
    /// [`Self::forward_top`] reads about half of it, and leave the file's copy
    /// out of the trunk. Returns the file bytes left out; none when the head
    /// stays as it is: not on the CPU, not Q8_0, on ARM (no coarse kernel
    /// there yet).
    pub fn split_head(&mut self) -> Option<u64> {
        // Inkling's head is padded and softcapped, which `SplitHead` is not.
        if !cfg!(target_arch = "x86_64")
            || self.backend() != "cpu"
            || self.cfg.arch == Arch::Inkling
        {
            return None;
        }
        let bytes = self.g.get("output.weight").ok()?.nbytes;
        let m = self.g.matrix("output.weight").ok()?;
        let done = |part| self.g.release("output.weight", part);
        self.split = Some(SplitHead::new_in_pieces(&m, gguf::PIECE, done)?);
        self.g.hold_elsewhere("output.weight");
        Some(bytes)
    }

    /// `output.weight` times each of `x`, when the head is split.
    fn split_output(&self, x: &[Vec<f32>]) -> Option<Vec<Vec<f32>>> {
        let head = self.split.as_ref()?;
        let x: Vec<&[f32]> = x.iter().map(Vec::as_slice).collect();
        Some(head.full_many(&x))
    }

    fn m(&self, name: &str) -> QMatrix<'_> {
        self.g.matrix(name).unwrap_or_else(|e| panic!("{e}"))
    }

    /// A small tensor as f32 (borrowed when stored as F32).
    fn vec(&self, name: &str) -> std::borrow::Cow<'_, [f32]> {
        let t = self.g.get(name).unwrap_or_else(|e| panic!("{e}"));
        if t.ty == GgmlType::F32 {
            let b = self.g.bytes(name).unwrap();
            // GGUF aligns tensor data to 32 bytes, so the cast is aligned.
            let (pre, v, post) = unsafe { b.align_to::<f32>() };
            if pre.is_empty() && post.is_empty() {
                return std::borrow::Cow::Borrowed(v);
            }
        }
        std::borrow::Cow::Owned(self.g.f32s(name).unwrap_or_else(|e| panic!("{e}")))
    }

    /// Run one token. Returns logits; `probe` sees each layer's output.
    pub fn forward(
        &self,
        st: &mut State,
        token: u32,
        probe: Option<Probe>,
    ) -> io::Result<Vec<f32>> {
        self.forward_batch(st, &[token], probe)
    }

    /// The final hyper-connection state of each of `tokens`.
    fn layers(
        &self,
        st: &mut State,
        tokens: &[u32],
        mut probe: Option<Probe>,
        mut undo: Option<&mut Undo>,
        // The caller reads the last row only: the others may be left out. Set
        // by `forward_batch` alone, not by verify or perplexity passes.
        last: bool,
    ) -> io::Result<Vec<Vec<f32>>> {
        let c = &self.cfg;
        // A big batch is a sweep: the experts that it loads are evicted first,
        // so it does not push out the experts that replies use. It does not
        // read the next layer ahead: on 8 and 16 GB that read 29-39 % unused
        // experts and made agent turns 19-30 % slower (ADR 0018).
        // On Metal every prompt pass is one, while not every expert stays: in a
        // replay of three traces that missed 6-16 % less in replies than LRU. A
        // pass with `undo` verifies drafts: a reply's.
        // Not on CUDA, where experts in VRAM are not read from RAM.
        let sweep = match self.backend() {
            "cpu" => tokens.len() * c.top_k >= 4 * c.n_experts,
            "metal" => tokens.len() > SMALL_PASS && undo.is_none() && !self.experts.holds_all(),
            _ => false,
        };
        let _sweep = sweep.then(|| self.experts.sweep());
        if c.arch == Arch::GptOss {
            return self.oss_layers(st, tokens, undo);
        }
        if c.arch == Arch::Gemma4 {
            return self.gemma4_layers(st, tokens, undo);
        }
        if c.arch == Arch::Inkling {
            return self.inkling_layers(st, tokens, probe, undo);
        }
        let mut hs: Vec<Vec<f32>> = tokens
            .iter()
            .map(|&t| {
                let e = self.g.row("token_embd.weight", t as usize)?;
                Ok((0..c.hc).flat_map(|_| e.iter().copied()).collect())
            })
            .collect::<io::Result<_>>()?;
        let pos = st.pos;
        if let Some(u) = undo.as_deref_mut() {
            u.pos = pos;
            u.t = tokens.len();
            u.lin = vec![None; c.layers];
            u.ple = vec![None; c.layers];
        }
        #[cfg(target_os = "macos")]
        if let Some(g) = &self.gpu {
            return self.layers_gpu(g, st, tokens, hs, probe, undo);
        }
        #[cfg(feature = "cuda")]
        if probe.is_none()
            && let Some(g) = &self.cuda
            && let Some(out) = self.layers_cuda(g, st, tokens, &hs, undo.as_deref_mut(), last)?
        {
            return Ok(out);
        }
        // Experts are read ahead of the router in one-token CPU passes only.
        let mut early = false;
        if self.early.on && self.backend() == "cpu" {
            self.experts.mark_pass();
            early = last && tokens.len() == 1;
        }
        // Every such pass keeps its last token's router inputs.
        let mut inputs: &mut [Vec<f32>] = &mut [];
        if self.early.on && self.backend() == "cpu" {
            inputs = st.routed.begin(pos, c.layers);
        }
        for l in 0..c.layers {
            let p = format!("blk.{l}");
            if let Some(ple) = st.ple[l].as_mut() {
                let rec = undo.as_deref_mut().map(|u| u.ple[l].insert(vec![]));
                let ys = timed("ple", || self.ple(&p, ple, &hs, tokens, rec))?;
                for (h, y) in hs.iter_mut().zip(&ys) {
                    h.iter_mut().zip(y).for_each(|(a, b)| *a += b);
                }
            }
            let lin = undo
                .as_deref_mut()
                .filter(|_| c.is_linear[l])
                .map(|u| u.lin[l].insert(Default::default()));
            let ls = &mut st.layers[l];
            self.block::<false>(l, &p, ls, &mut hs, pos, lin, early, inputs)?;
            if let Some(f) = probe.as_mut() {
                hs.iter().for_each(|h| f(l, h));
            }
        }
        st.pos += tokens.len();
        if self.early.on {
            st.routed.end(st.pos);
        }
        Ok(hs)
    }

    /// One block: hyper-connection, attention or DeltaNet, hyper-connection, MoE.
    /// MTP catch-up stops after writing keys, values and indexer keys.
    #[allow(clippy::too_many_arguments)]
    fn block<const CACHE_ONLY: bool>(
        &self,
        l: usize,
        p: &str,
        ls: &mut LayerState,
        hs: &mut [Vec<f32>],
        pos: usize,
        lin: Option<&mut LinUndo>,
        early: bool,
        inputs: &mut [Vec<f32>],
    ) -> io::Result<()> {
        let add = |hs: &mut [Vec<f32>], ys: &[Vec<f32>], inj: &[Vec<f32>]| {
            for ((h, y), w) in hs.iter_mut().zip(ys).zip(inj) {
                inject_streams(h, y, w);
            }
        };
        let (xs, inj) = timed("hyper", || {
            self.hyper(
                &format!("{p}.hc_attn_norm.weight"),
                &format!("{p}.hc_attn_down_inject.weight"),
                &format!("{p}.hc_attn_up.weight"),
                hs,
                !CACHE_ONLY,
            )
        });
        let ys = timed(
            if matches!(ls, LayerState::Linear { .. }) {
                "deltanet"
            } else {
                "attention"
            },
            || match ls {
                LayerState::Linear { conv, ssm } => self.deltanet(p, &xs, conv, ssm, lin),
                LayerState::Attn {
                    k,
                    v,
                    idx_raw,
                    idx_blocks,
                } => self.attention::<CACHE_ONLY>(p, l, &xs, pos, k, v, idx_raw, idx_blocks),
            },
        );
        if CACHE_ONLY {
            return Ok(());
        }
        add(hs, &ys, &inj);
        let (xs, inj) = timed("hyper", || {
            self.hyper(
                &format!("{p}.hc_ffn_norm.weight"),
                &format!("{p}.hc_ffn_down_inject.weight"),
                &format!("{p}.hc_ffn_up.weight"),
                hs,
                true,
            )
        });
        let ys = self.moe(l, p, &xs, early, inputs)?;
        add(hs, &ys, &inj);
        Ok(())
    }

    fn kvdim(&self) -> usize {
        self.cfg.n_kv * self.cfg.head_dim
    }

    /// (KV heads, head size, RoPE base) of the attention of layer `l`.
    fn attn_shape(&self, l: usize) -> (usize, usize, f32) {
        let c = &self.cfg;
        match c.global.filter(|_| !c.swa_layers[l]) {
            Some(g) => (g.n_kv, g.head_dim, g.rope_theta),
            None => (c.n_kv, c.head_dim, c.rope_theta),
        }
    }

    /// [`Self::kvdim`] of layer `l`.
    fn layer_kvdim(&self, l: usize) -> usize {
        let (nkv, hd, _) = self.attn_shape(l);
        nkv * hd
    }

    /// With `rows`, return the streams and logits needed for the next draft.
    /// Without it, only update the MTP cache for the completed pairs.
    fn mtp_block(
        &self,
        kv: &mut LayerState,
        hs: &[Vec<f32>],
        tokens: &[u32],
        rows: Option<usize>,
    ) -> io::Result<MtpOut> {
        if let Some(e) = &self.eagle {
            return self.eagle_block(e, kv, hs, tokens, rows.is_some());
        }
        let c = &self.cfg;
        let (d, hc, l) = (c.hidden, c.hc, c.layers);
        let p = format!("blk.{l}");
        let embs = tokens
            .iter()
            .map(|&t| self.g.row("token_embd.weight", t as usize))
            .collect::<io::Result<Vec<_>>>()?;
        let hn = self.vec(&format!("{p}.nextn.hnorm.weight"));
        let en = self.vec(&format!("{p}.nextn.enorm.weight"));
        // Per stream: [rms(embedding) ; that stream of rms(h)], one RMS over all streams of h.
        let ins: Vec<Vec<f32>> = hs
            .iter()
            .zip(&embs)
            .flat_map(|(h, e)| {
                let h = rms_norm(h, &hn, hc * d, c.eps);
                let e = rms_norm(e, &en, d, c.eps);
                (0..hc)
                    .map(|s| [&e[..], &h[s * d..(s + 1) * d]].concat())
                    .collect::<Vec<_>>()
            })
            .collect();
        #[cfg(target_os = "macos")]
        if let Some(g) = &self.gpu {
            return self.mtp_gpu(g, kv, &ins, rows);
        }
        let proj = self.mm(&format!("{p}.nextn.eh_proj.weight"), &ins);
        let mut res: Vec<Vec<f32>> = proj.chunks(hc).map(|s| s.concat()).collect();
        let pos = kv.attn_len(self.kvdim());
        #[cfg(feature = "cuda")]
        if let Some(g) = &self.cuda
            && let Some(res) = self.mtp_cuda(g, kv, &res, pos, rows.is_none())?
        {
            let logits = rows.map(|rows| self.mtp_head(&res, rows));
            return Ok((res, logits));
        }
        if rows.is_none() {
            self.block::<true>(l, &p, kv, &mut res, pos, None, false, &mut [])?;
            return Ok((vec![], None));
        }
        self.block::<false>(l, &p, kv, &mut res, pos, None, false, &mut [])?;
        let logits = rows.map(|rows| self.mtp_head(&res, rows));
        Ok((res, logits))
    }

    /// How many rows of `output.weight` the MTP head multiplies, given `State::high`.
    fn mtp_rows(&self, high: u32) -> usize {
        // Vulkan keys its weight copies by length: a prefix would be a second copy.
        if self.backend() == "vulkan" || high.count_ones() >= DRAFT_HIGH {
            usize::MAX
        } else {
            DRAFT_ROWS
        }
    }

    fn mtp_head(&self, hs: &[Vec<f32>], rows: usize) -> Vec<Vec<f32>> {
        let p = format!("blk.{}.nextn", self.cfg.layers);
        let names = ["norm", "down", "up"].map(|n| format!("{p}.hc_head_{n}.weight"));
        let [norm, down, up] = names.each_ref().map(String::as_str);
        // A draft may be wrong, so the coarse values of a split head do.
        if let Some(head) = &self.split {
            let (x, _) = self.hyper(norm, down, up, hs, false);
            return x.iter().map(|x| head.approximate(x, rows)).collect();
        }
        self.head_with(norm, down, up, hs, rows)
    }

    /// Logits through the hyper-connection head named by `norm`, `down`, `up`.
    /// The logits of the first `rows` tokens (all, in a smaller vocabulary).
    fn head_with(
        &self,
        norm: &str,
        down: &str,
        up: &str,
        hs: &[Vec<f32>],
        rows: usize,
    ) -> Vec<Vec<f32>> {
        #[cfg(target_os = "macos")]
        if let Some(g) = &self.gpu {
            return self.head_gpu(g, [norm, down, up], hs, rows);
        }
        #[cfg(feature = "cuda")]
        if let Some(g) = &self.cuda
            && let Some(y) = self.head_cuda(g, [norm, down, up], hs, rows)
        {
            return y;
        }
        let (x, _) = self.hyper(norm, down, up, hs, false);
        // A split head is asked for all rows here: drafts go through `mtp_head`.
        self.split_output(&x)
            .unwrap_or_else(|| self.mm_q(&self.m("output.weight").head_rows(rows), &x))
    }

    fn draft_kvdim(&self) -> usize {
        let eagle = self.eagle.as_ref().map(eagle::Eagle::kvdim);
        eagle.unwrap_or_else(|| self.kvdim())
    }

    /// Keep the first `n` entries of the MTP cache.
    fn mtp_truncate(&self, st: &mut State, n: usize) {
        let l = self.cfg.layers;
        let ratio = self.cfg.idx_ratio.get(l).copied().unwrap_or(0);
        st.mtp.truncate(n, self.draft_kvdim(), ratio);
    }

    /// Feed the MTP cache the pairs these tokens and their trunk outputs `hs`
    /// complete: (previous output, token). Every run of `layers` that keeps its
    /// tokens calls this.
    fn mtp_catch_up(&self, st: &mut State, hs: &[Vec<f32>], tokens: &[u32]) -> io::Result<()> {
        if !self.mtp {
            return Ok(());
        }
        // EAGLE-3 pairs a token with the projection of the streams it taps,
        // not with the last layer's output.
        let projected;
        let hs = match &self.eagle {
            Some(e) => {
                let mut taps = std::mem::take(&mut st.tapped);
                taps.truncate(tokens.len());
                projected = self.eagle_project(e, &taps);
                &projected[..]
            }
            None => hs,
        };
        // Fewer rows than tokens: `layers_cuda` ran the block on the rows
        // where it had them, and hands on the last one only.
        if hs.len() < tokens.len() {
            st.pending = hs.last().cloned();
            return Ok(());
        }
        let (lead, from, first) = self.mtp_begin(st, tokens);
        let prev: Vec<Vec<f32>> = lead
            .into_iter()
            .chain(hs[from..hs.len() - 1].iter().cloned())
            .collect();
        if !prev.is_empty() {
            self.mtp_block(&mut st.mtp, &prev, &tokens[first..], None)?;
        }
        st.pending = hs.last().cloned();
        Ok(())
    }

    /// Before a batch's catch-up: the row that waited for its token (unless
    /// `draft` used it), how many of the batch's rows it used, and the index
    /// of the token that goes with the first row left.
    fn mtp_begin(&self, st: &mut State, tokens: &[u32]) -> (Option<Vec<f32>>, usize, usize) {
        st.high = note_high(st.high, tokens);
        let mut lead = st.pending.take();
        let mut first = lead.is_none() as usize;
        let mut from = 0;
        if let Some(t) = st.paired.take() {
            if t == tokens[0] {
                from = lead.take().is_none() as usize;
                first = 1;
            } else {
                // Another token followed: `draft`'s entry is wrong.
                self.mtp_truncate(st, st.mtp.attn_len(self.draft_kvdim()) - 1);
            }
        }
        (lead, from, first)
    }

    /// Up to `n` greedy draft tokens to follow `last` (not yet run), from the
    /// draft model; none when it is unsure of the first.
    pub fn draft(&self, st: &mut State, last: u32, n: usize) -> io::Result<Vec<u32>> {
        let Some(mut h) = st.pending.clone().filter(|_| self.mtp) else {
            return Ok(vec![]);
        };
        // Steps of one token, as small as a pass of one.
        let _team = self.takes_team().then(team::enter);
        // Step 0 of this draft replaces one left by an earlier draft.
        if st.paired.take().is_some() {
            self.mtp_truncate(st, st.mtp.attn_len(self.draft_kvdim()) - 1);
        }
        let len = st.mtp.attn_len(self.draft_kvdim());
        let mut tok = last;
        let mut out = Vec::with_capacity(n);
        let mut all = 1.0; // probability that the drafts so far are all right
        for _ in 0..n {
            let rows = Some(self.mtp_rows(st.high));
            let (r, lg) = self.mtp_block(&mut st.mtp, &[h], &[tok], rows)?;
            let lg = &lg.expect("asked for the head")[0];
            let best = argmax(lg);
            let top = lg[best as usize];
            // EAGLE-3's head has a vocabulary of its own.
            tok = match &self.eagle {
                Some(e) => e.d2t[best as usize],
                None => best,
            };
            // Softmax probability of `tok`.
            all /= exp_sum(lg, top);
            if all < DRAFT_MIN_P {
                break;
            }
            out.push(tok);
            h = r.into_iter().next().unwrap();
        }
        // Keep step 0's entry, (`pending`, `last`): it is the real pair.
        if n > 0 {
            self.mtp_truncate(st, len + 1);
            st.paired = Some(last);
        }
        Ok(out)
    }

    /// Run `last` (not yet run) and `drafts` in one batch, and keep the drafts
    /// while `pick` agrees with them. Returns the picked tokens: the accepted
    /// drafts, then the trunk's own next token, which is not yet run. `stop`
    /// ends acceptance at a stop token.
    pub fn verify(
        &self,
        st: &mut State,
        last: u32,
        drafts: &[u32],
        pick: &mut dyn FnMut(&[f32]) -> u32,
        stop: &dyn Fn(u32) -> bool,
    ) -> io::Result<Vec<u32>> {
        let _team = self.team_for(1 + drafts.len());
        let run = self.verify_run(st, last, drafts)?;
        let logits = self.head(&run.hs);
        let out = accept(drafts, stop, |i| pick(&logits[i]));
        self.verify_end(st, run, out)
    }

    /// [`Self::verify`] for a greedy reply: [`pick`], never one of `banned`.
    pub fn verify_top(
        &self,
        st: &mut State,
        last: u32,
        drafts: &[u32],
        banned: &[u32],
        stop: &dyn Fn(u32) -> bool,
    ) -> io::Result<Vec<u32>> {
        let _team = self.team_for(1 + drafts.len());
        let run = self.verify_run(st, last, drafts)?;
        let mut picks = self.picks(&run.hs, banned);
        let out = accept(drafts, stop, |i| picks.pick(i));
        drop(picks);
        self.verify_end(st, run, out)
    }

    /// The pass of a `verify`, up to the head.
    fn verify_run(&self, st: &mut State, last: u32, drafts: &[u32]) -> io::Result<Run> {
        let mut batch = vec![last];
        batch.extend(drafts);
        // Without drafts there is nothing to take back.
        let mut undo = (!drafts.is_empty()).then(Undo::default);
        let hs = self.layers(st, &batch, None, undo.as_mut(), false)?;
        Ok(Run { batch, hs, undo })
    }

    /// Keep the tokens of `run` that gave `out`, and take back the others.
    fn verify_end(&self, st: &mut State, run: Run, out: Vec<u32>) -> io::Result<Vec<u32>> {
        if let Some(u) = run.undo {
            self.rewind(st, u, out.len());
        }
        // Only now: the MTP cache takes the accepted tokens alone.
        self.mtp_catch_up(st, &run.hs[..out.len()], &run.batch[..out.len()])?;
        Ok(out)
    }

    /// Keep the first `keep` tokens of the batch `u` recorded.
    fn rewind(&self, st: &mut State, u: Undo, keep: usize) {
        let c = &self.cfg;
        if keep < u.t {
            let ratio = |l: usize| c.idx_ratio.get(l).copied().unwrap_or(0);
            // The DeltaNet states are tens of MB: copy them on all cores.
            let mut copies: Vec<(&mut [f32], &[f32])> = vec![];
            for (l, ls) in st.layers.iter_mut().enumerate() {
                match ls {
                    LayerState::Linear { conv, ssm } => {
                        #[cfg(feature = "cuda")]
                        if let (Some(g), Some(Some(rec))) = (&self.cuda, u.cuda.get(l)) {
                            self.rewind_cuda(g, rec, conv, ssm, keep);
                            continue;
                        }
                        let (convs, hist) = u.lin[l].as_ref().unwrap();
                        let n = conv.len();
                        copies.push((conv, &convs[(keep - 1) * n..keep * n]));
                        let s = ssm.len() / c.lin_nv;
                        for (hv, dst) in ssm.chunks_mut(s).enumerate() {
                            let i = (hv * (u.t - 1) + keep - 1) * s;
                            copies.push((dst, &hist[i..i + s]));
                        }
                    }
                    LayerState::Attn { .. } => {
                        ls.truncate(u.pos + keep, self.layer_kvdim(l), ratio(l))
                    }
                }
            }
            if team::engaged() {
                team::for_each_chunk_mut(&mut copies, 1, |_, c| c[0].0.copy_from_slice(c[0].1));
            } else {
                copies
                    .into_par_iter()
                    .for_each(|(dst, src)| dst.copy_from_slice(src));
            }
            for (p, rec) in st.ple.iter_mut().zip(&u.ple) {
                if let (Some(p), Some(rec)) = (p, rec) {
                    (p.history, p.conv) = rec[keep - 1].clone();
                }
            }
            if let Some(k) = c.inkling {
                for (s, rows) in st.short.iter_mut().zip(&u.short) {
                    let width = s.len() / (k.conv_len - 1);
                    let n = s.len();
                    s.copy_from_slice(&rows[keep * width..][..n]);
                }
            }
            st.pos = u.pos + keep;
            // They were a rejected token's.
            st.routed = Default::default();
        }
    }

    /// Logits from final hyper-connection states.
    fn head(&self, hs: &[Vec<f32>]) -> Vec<Vec<f32>> {
        if self.cfg.arch == Arch::GptOss {
            return self.oss_head(hs);
        }
        if self.cfg.arch == Arch::Gemma4 {
            return timed("head", || self.gemma4_head(hs));
        }
        if self.cfg.arch == Arch::Inkling {
            return timed("head", || self.inkling_head(hs));
        }
        timed("head", || self.head_inner(hs))
    }

    fn head_inner(&self, hs: &[Vec<f32>]) -> Vec<Vec<f32>> {
        self.head_with(
            "output_hc_norm.weight",
            "output_hc_down.weight",
            "output_hc_up.weight",
            hs,
            usize::MAX,
        )
    }

    /// Run `tokens` in order, layer by layer, so each weight and expert is read
    /// once for the whole batch. Returns the last token's logits; `probe` sees
    /// each token's output of each layer.
    pub fn forward_batch(
        &self,
        st: &mut State,
        tokens: &[u32],
        probe: Option<Probe>,
    ) -> io::Result<Vec<f32>> {
        let _team = self.pass_team(tokens.len());
        let hs = self.layers(st, tokens, probe, None, true)?;
        self.mtp_catch_up(st, &hs, tokens)?;
        Ok(self.head(&hs[hs.len() - 1..]).remove(0))
    }

    /// [`Self::forward`] for a greedy reply: [`pick`] of the next logits, never
    /// one of `banned`. A split head finds it without computing them all.
    pub fn forward_top(&self, st: &mut State, token: u32, banned: &[u32]) -> io::Result<u32> {
        let _team = self.pass_team(1);
        let hs = self.layers(st, &[token], None, None, true)?;
        self.mtp_catch_up(st, &hs, &[token])?;
        Ok(self.picks(&hs, banned).pick(0))
    }

    /// The greedy picks of the rows `hs` after the last layer, never one of
    /// `banned`; see [`Picks::pick`].
    fn picks<'a>(&'a self, hs: &'a [Vec<f32>], banned: &'a [u32]) -> Picks<'a> {
        let Some(head) = self.split.as_ref().filter(|h| h.worth_trying()) else {
            return Picks {
                banned,
                head: PickFrom::Logits(self.head(hs)),
            };
        };
        // One sweep over the coarse plane finds most of them.
        let (xs, tops) = timed("head", || {
            let xs = self.head_inputs(hs);
            let refs: Vec<&[f32]> = xs.iter().map(Vec::as_slice).collect();
            let tops = head.top_many(&refs, banned);
            (xs, tops)
        });
        Picks {
            banned,
            head: PickFrom::Split(head, xs, tops),
        }
    }

    /// What `output.weight` multiplies, from the last layer's outputs `hs`.
    fn head_inputs(&self, hs: &[Vec<f32>]) -> Vec<Vec<f32>> {
        if self.cfg.arch == Arch::GptOss {
            let w = self.vec("output_norm.weight");
            return hs
                .iter()
                .map(|h| rms_norm(h, &w, h.len(), self.cfg.eps))
                .collect();
        }
        self.hyper(
            "output_hc_norm.weight",
            "output_hc_down.weight",
            "output_hc_up.weight",
            hs,
            false,
        )
        .0
    }

    /// A pass of a few tokens on the CPU is many tiny parallel steps: it runs
    /// them on the spinning team. GPU backends never take the guard. The
    /// threads change only here, between passes.
    fn team_for(&self, tokens: usize) -> Option<team::Guard> {
        (tokens <= SMALL_PASS && self.takes_team()).then(team::enter)
    }

    /// [`Self::team_for`] a `forward_batch`: a pass of one token reads ahead,
    /// and then computes on fewer threads.
    fn pass_team(&self, tokens: usize) -> Option<team::Guard> {
        match tokens {
            1 if self.takes_team() => Some(team::enter_sized(self.early.begin_pass())),
            _ => self.team_for(tokens),
        }
    }

    /// Like `forward_batch`, returning every token's logits (for perplexity).
    pub fn forward_all(&self, st: &mut State, tokens: &[u32]) -> io::Result<Vec<Vec<f32>>> {
        let hs = self.layers(st, tokens, None, None, false)?;
        self.mtp_catch_up(st, &hs, tokens)?;
        Ok(self.head(&hs))
    }

    /// Hyper-connection mix: grouped RMSNorm of the `hc` streams, a low-rank
    /// sigmoid gate, mean over streams. With `combine`, also the per-stream
    /// inject weights `2*sigmoid(.)` (the last `hc` rows of the down matrix).
    fn hyper(
        &self,
        norm: &str,
        down: &str,
        up: &str,
        hs: &[Vec<f32>],
        combine: bool,
    ) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
        #[cfg(feature = "cuda")]
        if let Some(g) = &self.cuda
            && let Some(r) = self.hyper_cuda(g, [norm, down, up], hs, combine)
        {
            return r;
        }
        let c = &self.cfg;
        let (d, hc) = (c.hidden, c.hc);
        let nw = self.vec(norm);
        let normed: Vec<Vec<f32>> = timed(". hyper norm", || {
            each_token(hs.len(), |t| rms_norm(&hs[t], &nw, d, c.eps))
        });
        let mut dn = timed(". hyper down", || self.mm(down, &normed));
        dn.iter_mut().flatten().for_each(|v| *v /= hc as f32);
        let w: Vec<Vec<f32>> = dn
            .iter()
            .map(|dn| dn[..c.lowrank].iter().map(|&v| silu(v)).collect())
            .collect();
        let w = timed(". hyper up", || self.mm(up, &w));
        let mixed: Vec<Vec<f32>> = timed(". hyper mix", || {
            // A lone token's chunks, or whole tokens, on all threads.
            let lone = hs.len() == 1;
            let mix = |t: usize| {
                let (normed, w) = (&normed[t], &w[t]);
                let mut mixed = vec![0.0; d];
                let mix_chunk = |(ci, out): (usize, &mut [f32])| {
                    let base = ci * 256;
                    for s in 0..hc {
                        let off = s * d + base;
                        for (j, o) in out.iter_mut().enumerate() {
                            *o += sigmoid(w[off + j]) * normed[off + j] / hc as f32;
                        }
                    }
                };
                // The team costs microseconds to join, so it takes even
                // small work; rayon does not.
                if !lone {
                    mixed.chunks_mut(256).enumerate().for_each(mix_chunk);
                } else if team::engaged() {
                    team::for_each_chunk_mut(&mut mixed, 256, |i, o| mix_chunk((i, o)));
                } else if d * hc <= 32_768 {
                    mixed.chunks_mut(256).enumerate().for_each(mix_chunk);
                } else {
                    mixed.par_chunks_mut(256).enumerate().for_each(mix_chunk);
                }
                mixed
            };
            each_token(hs.len(), mix)
        });
        let inject = dn
            .iter()
            .map(|dn| {
                if combine {
                    dn[c.lowrank..c.lowrank + hc]
                        .iter()
                        .map(|&v| 2.0 * sigmoid(v))
                        .collect()
                } else {
                    vec![]
                }
            })
            .collect();
        (mixed, inject)
    }

    fn deltanet(
        &self,
        p: &str,
        xs: &[Vec<f32>],
        conv: &mut Store,
        ssm: &mut Store,
        undo: Option<&mut LinUndo>,
    ) -> Vec<Vec<f32>> {
        #[cfg(feature = "cuda")]
        if let Some(g) = self.cuda.as_ref().filter(|_| undo.is_none())
            && let Some(y) = self.deltanet_cuda(g, p, xs, conv, ssm)
        {
            return y;
        }
        let c = &self.cfg;
        let (nk, nv, dk, dv) = (c.lin_nk, c.lin_nv, c.lin_dk, c.lin_dv);
        let key_dim = nk * dk;
        let qkv_len = 2 * key_dim + nv * dv;
        let qkv_name = format!("{p}.attn_qkv_gate.weight");
        let ba_name = format!("{p}.ssm_beta_alpha.weight");
        let (qkvz, ba) = if let [x] = xs
            && team::engaged()
        {
            let [qkvz, ba] = timed(". delta qkv+beta", || self.mm_one([&qkv_name, &ba_name], x));
            (vec![qkvz], vec![ba])
        } else {
            (
                timed(". delta qkv", || self.mm(&qkv_name, xs)),
                timed(". delta beta", || self.mm(&ba_name, xs)),
            )
        };

        // Depthwise causal conv over [state..., qkv]; ggml weight [K, C]. Sequential in tokens.
        let w = self.vec(&format!("{p}.ssm_conv1d.weight"));
        let k = c.conv_k;
        let inv = 1.0 / (dk as f32).sqrt();
        let mut convs = Vec::new();
        let cos: Vec<Vec<f32>> = timed(". delta conv", || {
            // The inputs in order: the `k - 1` kept, then one row a token.
            // Token `ti` convolves rows `ti..ti + k`.
            let t = qkvz.len();
            let kept: &[f32] = conv;
            let row = |i: usize| match i.checked_sub(k - 1) {
                Some(i) => &qkvz[i][..qkv_len],
                None => &kept[i * qkv_len..(i + 1) * qkv_len],
            };
            let cos = each_token(t, |ti| {
                let taps: Vec<&[f32]> = (ti..ti + k).map(row).collect();
                let mut co = vec![0.0; qkv_len];
                let conv_chunk = |(ci, out): (usize, &mut [f32])| {
                    let base = ci * 256;
                    for (j, o) in out.iter_mut().enumerate() {
                        let ch = base + j;
                        let wc = &w[ch * k..(ch + 1) * k];
                        let mut s = wc[k - 1] * taps[k - 1][ch];
                        for tap in 0..k - 1 {
                            s += wc[tap] * taps[tap][ch];
                        }
                        *o = silu(s);
                    }
                };
                if t > 1 {
                    co.chunks_mut(256).enumerate().for_each(conv_chunk);
                } else if team::engaged() {
                    team::for_each_chunk_mut(&mut co, 256, |i, o| conv_chunk((i, o)));
                } else if qkv_len * k <= 65_536 {
                    co.chunks_mut(256).enumerate().for_each(conv_chunk);
                } else {
                    co.par_chunks_mut(256).enumerate().for_each(conv_chunk);
                }
                // L2-normalise q and k; q also takes the 1/sqrt(dk) readout scale.
                let (q, rest) = co.split_at_mut(key_dim);
                for hh in 0..nk {
                    let qh = &mut q[hh * dk..(hh + 1) * dk];
                    l2norm(qh, c.eps);
                    qh.iter_mut().for_each(|v| *v *= inv);
                    l2norm(&mut rest[hh * dk..(hh + 1) * dk], c.eps);
                }
                co
            });
            // The rows kept after each token: all of them to undo a batch,
            // else the last.
            let after = |ti: usize| (ti + 1..ti + k).flat_map(&row).copied();
            if undo.is_some() {
                convs = (0..t).flat_map(after).collect();
            }
            let last: Vec<f32> = after(t - 1).collect();
            conv.copy_from_slice(&last);
            cos
        });
        let ssm_a = self.vec(&format!("{p}.ssm_a"));
        let dt_bias = self.vec(&format!("{p}.ssm_dt.bias"));
        let norm_w = self.vec(&format!("{p}.ssm_norm.weight"));
        let t = xs.len();
        // SSM state after each token but the last, per head, to undo a batch.
        let keep = if undo.is_some() { t - 1 } else { 0 };
        let mut hist = vec![0.0f32; nv * (keep * dv * dk).max(1)];
        // Parallel over value heads, sequential over tokens: [head][token][dv].
        let mut flat = vec![0.0f32; nv * t * dv];
        let head = |hv: usize, os: &mut [f32], s: &mut [f32], hist: &mut [f32]| {
            // Value heads are tiled over key heads in GGUF.
            let kh_i = hv % nk;
            // A prompt's tokens run on the state turned on its side, so that
            // the rows of a column fill a vector. Undo wants it upright.
            let turn = keep == 0 && t >= TURN_FROM;
            let mut side = turn.then(|| transposed(s, dv, dk));
            for (ti, o) in os.chunks_mut(dv).enumerate() {
                let co = &cos[ti];
                let (b, a) = ba[ti].split_at(nv);
                let g = (ssm_a[hv] * softplus(a[hv] + dt_bias[hv])).exp();
                let beta = sigmoid(b[hv]);
                let qh = &co[kh_i * dk..(kh_i + 1) * dk];
                let kh = &co[key_dim + kh_i * dk..key_dim + (kh_i + 1) * dk];
                let vh = &co[2 * key_dim + hv * dv..2 * key_dim + (hv + 1) * dv];
                match &mut side {
                    Some(side) => ssm_step_side(side, g, beta, kh, qh, vh, o),
                    None => ssm_step(s, g, beta, kh, qh, vh, o),
                }
                if ti < keep {
                    hist[ti * dv * dk..(ti + 1) * dv * dk].copy_from_slice(s);
                }
                rms(o, c.eps);
                let zh = &qkvz[ti][qkv_len + hv * dv..qkv_len + (hv + 1) * dv];
                for ((o, w), z) in o.iter_mut().zip(norm_w.iter()).zip(zh) {
                    *o *= w * sigmoid(*z);
                }
            }
            if let Some(side) = side {
                s.copy_from_slice(&transposed(&side, dk, dv));
            }
        };
        let hist_len = (keep * dv * dk).max(1);
        timed(". delta ssm", || {
            if team::engaged() {
                let mut heads: Vec<_> = flat
                    .chunks_mut(t * dv)
                    .zip(ssm.chunks_mut(dv * dk))
                    .zip(hist.chunks_mut(hist_len))
                    .collect();
                team::for_each_chunk_mut(&mut heads, 1, |hv, h| {
                    let ((os, s), hist) = &mut h[0];
                    head(hv, os, s, hist);
                });
            } else {
                flat.par_chunks_mut(t * dv)
                    .zip(ssm.par_chunks_mut(dv * dk))
                    .zip(hist.par_chunks_mut(hist_len))
                    .enumerate()
                    .for_each(|(hv, ((os, s), hist))| head(hv, os, s, hist));
            }
        });
        timed(". delta out", || {
            let outs: Vec<Vec<f32>> = each_token(t, |ti| {
                (0..nv)
                    .flat_map(|hv| &flat[(hv * t + ti) * dv..(hv * t + ti + 1) * dv])
                    .copied()
                    .collect()
            });
            if let Some(u) = undo {
                *u = (Saved::Cpu(convs), Saved::Cpu(hist));
            }
            self.mm(&format!("{p}.ssm_out.weight"), &outs)
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn attention<const CACHE_ONLY: bool>(
        &self,
        p: &str,
        layer: usize,
        xs: &[Vec<f32>],
        pos: usize,
        kc: &mut Kv,
        vc: &mut Kv,
        idx_raw: &mut Vec<Vec<f32>>,
        idx_blocks: &mut Vec<Vec<f32>>,
    ) -> Vec<Vec<f32>> {
        let c = &self.cfg;
        let (nh, nkv, hd) = (c.n_heads, c.n_kv, c.head_dim);
        let query = (!CACHE_ONLY).then(|| {
            let qgs = self.mm(&format!("{p}.attn_q.weight"), xs);
            let qn = self.vec(&format!("{p}.attn_q_norm.weight"));
            (qgs, qn)
        });
        let ks = self.mm(&format!("{p}.attn_k.weight"), xs);
        let vs = self.mm(&format!("{p}.attn_v.weight"), xs);
        let kn = self.vec(&format!("{p}.attn_k_norm.weight"));
        let ratio = c.idx_ratio.get(layer).copied().unwrap_or(0);
        let idx_k = (ratio > 0).then(|| self.mm(&format!("{p}.indexer.k_proj.weight"), xs));
        let idx_q = (!CACHE_ONLY && ratio > 0 && pos + xs.len() > c.idx_budget)
            .then(|| self.mm(&format!("{p}.indexer.q_proj.weight"), xs));
        let queries = if CACHE_ONLY { 0 } else { xs.len() };
        let mut qs = Vec::with_capacity(queries);
        let mut gates = Vec::with_capacity(queries);
        let prepared = each_token(xs.len(), |ti| {
            let (pos, mut k) = (pos + ti, ks[ti].clone());
            for kh in k.chunks_mut(hd) {
                let n = rms_norm(kh, &kn, hd, c.eps);
                kh.copy_from_slice(&n);
                rope(kh, c.rope_dim, c.rope_theta, pos as f32);
            }
            let Some((qgs, qn)) = &query else {
                return (vec![], vec![], k);
            };
            let qg = &qgs[ti];
            let mut q = vec![0.0; nh * hd];
            let mut gate = vec![0.0; nh * hd];
            for h in 0..nh {
                // Per head: [q | gate].
                let src = &qg[h * 2 * hd..(h + 1) * 2 * hd];
                let qh = &mut q[h * hd..(h + 1) * hd];
                qh.copy_from_slice(&rms_norm(&src[..hd], qn, hd, c.eps));
                rope(qh, c.rope_dim, c.rope_theta, pos as f32);
                gate[h * hd..(h + 1) * hd].copy_from_slice(&src[hd..]);
            }
            (q, gate, k)
        });
        for (ti, (q, gate, k)) in prepared.into_iter().enumerate() {
            kc.extend_from_slice(&k);
            vc.extend_from_slice(&vs[ti]);
            if !CACHE_ONLY {
                qs.push(q);
                gates.push(gate);
            }
            if let Some(ik) = &idx_k {
                self.index_push(p, ratio, ik[ti].clone(), idx_raw, idx_blocks);
            }
        }
        if CACHE_ONLY {
            return vec![];
        }
        // Each token's keys, from the blocks complete by its position. Past
        // the budget this scores every block, so tokens go in parallel.
        let blocks: &[Vec<f32>] = idx_blocks;
        let select = |ti: usize| {
            idx_k.as_ref().and_then(|_| {
                let (pos, iq) = (pos + ti, idx_q.as_ref().map(|q| q[ti].as_slice()));
                self.index_select(p, ratio, iq, pos, &blocks[..(pos + 1) / ratio])
            })
        };
        let lists: Vec<Option<Vec<usize>>> = if idx_q.is_none() || xs.len() == 1 {
            (0..xs.len()).map(select).collect()
        } else if team::engaged() {
            team::map(xs.len(), select)
        } else {
            (0..xs.len()).into_par_iter().map(select).collect()
        };
        // A token sees the keys its indexer chose, or all up to its own.
        let keys: Vec<Keys> = lists
            .iter()
            .enumerate()
            .map(|(ti, l)| match l {
                Some(l) => Keys::List(l),
                None => Keys::Span(0, pos + ti + 1),
            })
            .collect();
        let heads = Heads {
            nkv,
            group: nh / nkv,
            hd,
            scale: 1.0 / (hd as f32).sqrt(),
        };
        let q: Vec<&[f32]> = qs.iter().map(Vec::as_slice).collect();
        let mut outs = attend::attend(heads, &q, kc.view(), vc.view(), &keys, None, None);
        for (out, gate) in outs.iter_mut().zip(&gates) {
            out.iter_mut()
                .zip(gate)
                .for_each(|(o, g)| *o *= sigmoid(*g));
        }
        self.mm(&format!("{p}.attn_output.weight"), &outs)
    }

    /// The indexer's bookkeeping for one more token's raw key: a new block
    /// every `r` tokens.
    fn index_push(
        &self,
        p: &str,
        r: usize,
        kraw: Vec<f32>,
        raw: &mut Vec<Vec<f32>>,
        blocks: &mut Vec<Vec<f32>>,
    ) {
        let c = &self.cfg;
        let hd = c.idx_dim;
        raw.push(kraw);
        let t = raw.len();
        if t.is_multiple_of(r) {
            // Block (t/r - 1): mean of its r raw keys, normed, RoPE at its first position.
            let mut m = vec![0.0f32; hd];
            for k in &raw[t - r..t] {
                m.iter_mut().zip(k).for_each(|(a, b)| *a += b / r as f32);
            }
            let mut m = rms_norm(
                &m,
                &self.vec(&format!("{p}.indexer.k_norm.weight")),
                hd,
                c.eps,
            );
            rope(&mut m, c.rope_dim, c.rope_theta, (t - r) as f32);
            blocks.push(m);
        }
    }

    /// Keys for the query at `pos`, given the blocks complete by then; None
    /// (every key) within the budget.
    fn index_select(
        &self,
        p: &str,
        r: usize,
        qraw: Option<&[f32]>,
        pos: usize,
        blocks: &[Vec<f32>],
    ) -> Option<Vec<usize>> {
        let chosen = self.index_blocks(p, r, qraw, pos, blocks)?;
        let mut toks: Vec<usize> = chosen.iter().flat_map(|&j| j * r..(j + 1) * r).collect();
        toks.extend(blocks.len() * r..pos + 1);
        Some(toks)
    }

    /// The blocks `index_select` chooses for the query at `pos`; it adds the
    /// keys past the last complete block.
    pub(super) fn index_blocks(
        &self,
        p: &str,
        r: usize,
        qraw: Option<&[f32]>,
        pos: usize,
        blocks: &[Vec<f32>],
    ) -> Option<Vec<usize>> {
        let c = &self.cfg;
        let (nh, hd) = (c.idx_heads, c.idx_dim);
        let t = pos + 1;
        if t <= c.idx_budget {
            return None;
        }
        let qk = qraw.expect("indexer query projection past the budget");
        let qn = self.vec(&format!("{p}.indexer.q_norm.weight"));
        let qs: Vec<Vec<f32>> = (0..nh)
            .map(|h| {
                let mut q = rms_norm(&qk[h * hd..(h + 1) * hd], &qn, hd, c.eps);
                rope(&mut q, c.rope_dim, c.rope_theta, pos as f32);
                q
            })
            .collect();
        let n_complete = blocks.len(); // == t / r
        let k = (c.idx_budget / r).min(n_complete);
        let mut scored: Vec<(f32, usize)> = blocks
            .iter()
            .enumerate()
            .map(|(j, b)| {
                (
                    qs.iter().map(|q| dot8(q, b).max(0.0)).sum::<f32>() / (hd as f32).sqrt(),
                    j,
                )
            })
            .collect();
        scored.select_nth_unstable_by(k - 1, |a, b| b.0.total_cmp(&a.0));
        Some(scored[..k].iter().map(|&(_, j)| j).collect())
    }

    /// Routed experts plus the gated shared expert. Each expert the batch routes
    /// to is loaded once and run on all of its tokens together.
    fn moe(
        &self,
        layer: usize,
        p: &str,
        xs: &[Vec<f32>],
        early: bool,
        inputs: &mut [Vec<f32>],
    ) -> io::Result<Vec<Vec<f32>>> {
        let c = &self.cfg;
        let logits = timed("router", || {
            self.mm(&format!("{p}.ffn_gate_inp.weight"), xs)
        });
        let routes = self.routes(logits.iter().map(Vec::as_slice));
        let (ids, users) = route_users(&routes);
        let toks: Vec<Vec<usize>> = users
            .iter()
            .map(|u| u.iter().map(|p| p.0).collect())
            .collect();
        // Start routed-expert reads before the shared expert. The shared
        // expert's three matmuls then overlap the routed experts' disk I/O
        // instead of running after every routed expert has arrived.
        // Vulkan takes the routed experts, and reads those it lacks itself.
        #[cfg(feature = "vulkan")]
        let vulkan = self.vulkan_for(layer, xs.len());
        #[cfg(feature = "vulkan")]
        let on_vulkan = vulkan.is_some();
        #[cfg(not(feature = "vulkan"))]
        let on_vulkan = false;
        let pending = (self.backend() != "cuda" && !on_vulkan).then(|| {
            if !early {
                let pending = self.experts.get_pending(layer, &ids);
                self.experts.chosen(layer, &ids, &users);
                return pending;
            }
            let (pending, slow) = self.experts.get_routed(layer, &ids);
            self.early.note(slow);
            pending
        });
        // After the requested reads, the guess for the next layer.
        if early && !on_vulkan && layer + 1 < c.layers && self.early.active() {
            self.read_ahead(layer + 1, || {
                Some(vec![early::drift(inputs, layer, &xs[0])?])
            });
        }
        // Only now: the guess above read the previous token's input here.
        if let (Some(kept), Some(x)) = (inputs.get_mut(layer), xs.last()) {
            kept.clone_from(x);
        }
        // Shared expert, gated per token. In a one-token pass on the team it
        // shares the routed experts' fork-joins.
        let merged = match (xs, &pending) {
            ([_], Some(_)) if team::engaged() => ["gate", "up", "down"]
                .map(|n| self.g.matrix(&format!("{p}.ffn_{n}_shexp.weight")).ok())
                .into_iter()
                .collect::<Option<Vec<_>>>()
                .and_then(|m| <[QMatrix; 3]>::try_from(m).ok()),
            _ => None,
        };
        let alone = merged.is_none().then(|| {
            timed("shared expert", || {
                let gate = format!("{p}.ffn_gate_shexp.weight");
                let up = format!("{p}.ffn_up_shexp.weight");
                let (g, u) = if let [x] = xs
                    && team::engaged()
                {
                    let [g, u] = self.mm_one([&gate, &up], x);
                    (vec![g], vec![u])
                } else {
                    self.mm_pair([&gate, &up], xs)
                };
                let hmid: Vec<Vec<f32>> = g
                    .iter()
                    .zip(&u)
                    .map(|(g, u)| g.iter().zip(u).map(|(g, u)| silu(*g) * u).collect())
                    .collect();
                self.mm(&format!("{p}.ffn_down_shexp.weight"), &hmid)
            })
        });
        let (outs, shared) = timed("experts", || match (&pending, merged, alone) {
            (Some(pending), Some(merged), _) => {
                let x: Vec<&[f32]> = xs.iter().map(Vec::as_slice).collect();
                let act = ops::Act::SwiGlu;
                ops::batch_experts(pending, &x, &toks, act, None, Some(merged))
            }
            (pending, _, alone) => {
                let outs = match pending {
                    Some(pending) => self.run_pending(pending, &toks, xs),
                    None if on_vulkan => Ok(vec![]),
                    None => self.expert_outputs(layer, &ids, &toks, xs),
                }?;
                Ok((outs, alone.expect("computed when not merged")))
            }
        })?;
        let per_expert = users
            .into_iter()
            .zip(outs)
            .map(|(us, os)| us.into_iter().zip(os).map(|((ti, s), o)| (ti, s, o)));
        let mut outs: Vec<Vec<Vec<f32>>> = vec![vec![vec![]; c.top_k]; xs.len()];
        for (ti, s, o) in per_expert.into_iter().flatten() {
            outs[ti][s] = o;
        }
        // Each token's routed experts, weighted and summed.
        let mut sums: Vec<Vec<f32>> = routes
            .iter()
            .zip(outs)
            .map(|((_, ws, wsum), outs)| {
                let mut y = vec![0.0f32; c.hidden];
                for (o, w) in outs.iter().zip(ws) {
                    y.iter_mut().zip(o).for_each(|(y, o)| *y += o * w / wsum);
                }
                y
            })
            .collect();
        #[cfg(feature = "vulkan")]
        if let Some(v) = vulkan {
            sums = timed("experts", || {
                self.vulkan_experts(v, layer, &routes, xs, ops::Act::SwiGlu, None)
            })?;
        }
        let sgw = self.vec(&format!("{p}.ffn_gate_inp_shexp.weight"));
        for ((y, x), s) in sums.iter_mut().zip(xs).zip(&shared) {
            let sg = sigmoid(dot(&sgw, x));
            y.iter_mut().zip(s).for_each(|(y, s)| *y += sg * s);
        }
        Ok(sums)
    }

    /// Per token: top-k expert ids and their softmax weights (unnormalised, sum).
    fn routes<'a>(&self, logits: impl Iterator<Item = &'a [f32]>) -> Vec<Route> {
        let c = &self.cfg;
        logits.map(|lg| route(lg, c.top_k)).collect()
    }

    /// Experts `ids` of `layer` on their users (`users[i]`: rows of `xs`):
    /// on the CUDA GPU when it can (reading only experts not in VRAM), else
    /// as `run_experts`.
    fn expert_outputs(
        &self,
        layer: usize,
        ids: &[usize],
        users: &[Vec<usize>],
        xs: &[Vec<f32>],
    ) -> io::Result<Vec<Vec<Vec<f32>>>> {
        #[cfg(feature = "cuda")]
        if let Some(c) = &self.cuda
            && let Some(y) = c.run_experts(layer, ids, &self.experts, users, xs)?
        {
            return Ok(y);
        }
        let pending = self.experts.get_pending(layer, ids);
        self.run_pending(&pending, users, xs)
    }

    /// The experts `routes` use, loaded, and for each its (token, slot) users.
    #[allow(clippy::type_complexity)]
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    fn route_experts(
        &self,
        layer: usize,
        routes: &[Route],
    ) -> io::Result<(Vec<Arc<crate::experts::Expert>>, Vec<Vec<(usize, usize)>>)> {
        let (pending, users) = self.route_experts_pending(layer, routes);
        Ok((wait_experts(pending)?, users))
    }

    /// Like `route_experts`, without waiting for the loads to finish.
    #[allow(clippy::type_complexity)]
    fn route_experts_pending(
        &self,
        layer: usize,
        routes: &[Route],
    ) -> (Vec<crate::experts::Pending>, Vec<Vec<(usize, usize)>>) {
        let (uniq, users) = route_users(routes);
        let pending = self.experts.get_pending(layer, &uniq);
        self.experts.chosen(layer, &uniq, &users);
        (pending, users)
    }

    /// The n-gram rows this token reads from `per_layer_token_embd`.
    pub fn ple_rows(&self, history: &[u32], token: u32) -> Vec<usize> {
        let c = &self.cfg;
        let (n, eos) = (c.ngram, c.ple_eos);
        // ctx[s] = x[t-s]; a missing predecessor or an EOS cuts everything before it.
        let mut ctx = vec![token as u64];
        let mut cut = false;
        for s in 1..n {
            let t = history[history.len() - s] as u64;
            cut = cut || t == eos;
            ctx.push(if cut { eos } else { t });
        }
        let mut rows = Vec::with_capacity(c.ple_sizes.len());
        for gram in 2..=n {
            let mixed = ctx[..gram]
                .iter()
                .zip(&c.ple_mults)
                .fold(0u64, |m, (t, k)| m ^ t.wrapping_mul(*k));
            for g in 0..c.heads_per_ngram {
                let h = (gram - 2) * c.heads_per_ngram + g;
                rows.push((mixed % c.ple_sizes[h] + c.ple_offsets[h]) as usize);
            }
        }
        rows
    }

    /// Per-layer n-gram embedding, gated per stream and smoothed by a dilated conv.
    fn ple(
        &self,
        p: &str,
        st: &mut PleState,
        hs: &[Vec<f32>],
        tokens: &[u32],
        undo: Option<&mut Vec<PleUndo>>,
    ) -> io::Result<Vec<Vec<f32>>> {
        let kv = self.ple_kv(p, &st.history, tokens)?;
        Ok(self.ple_mix(p, st, hs, kv, undo))
    }

    /// What a PLE layer takes from the tokens alone.
    fn ple_kv(&self, p: &str, history: &[u32], tokens: &[u32]) -> io::Result<PleKv> {
        let (hist, embs) = self.ple_embs(history, tokens)?;
        let keys = self.mm(&format!("{p}.ple_key.weight"), &embs);
        let values = self.mm(&format!("{p}.ple_value.weight"), &embs);
        Ok((hist, keys, values))
    }

    /// The reads of `ple`, from n-gram `history`: per token the history after
    /// it, and its n-gram embedding.
    fn ple_embs(&self, history: &[u32], tokens: &[u32]) -> io::Result<PleEmbs> {
        let c = &self.cfg;
        let mut history = history.to_vec();
        let mut hist = vec![];
        let rows: Vec<usize> = tokens
            .iter()
            .flat_map(|&token| {
                let rows = self.ple_rows(&history, token);
                history.push(token);
                history.remove(0);
                hist.push(history.clone());
                rows
            })
            .collect();
        // The table is bigger than the experts and each token reads a few
        // scattered rows: read them uncached, so the page cache stays small.
        let t = self.g.get("per_layer_token_embd.weight")?;
        let (ty, cols) = (t.ty, t.dims[0] as usize);
        let row_bytes = (t.nbytes / t.dims[1]) as usize;
        // Common n-grams repeat: read each row once, in file order.
        let mut uniq = rows.clone();
        uniq.sort_unstable();
        uniq.dedup();
        let vals = timed("ple reads", || {
            self.experts
                .read_rows(t.shard, t.offset, row_bytes, &uniq, |b| {
                    QMatrix::new(ty, 1, cols, b).row(0)
                })
        })?;
        let embs: Vec<Vec<f32>> = rows
            .chunks(c.ple_sizes.len().max(1))
            .map(|rs| {
                rs.iter()
                    .flat_map(|r| &vals[uniq.binary_search(r).unwrap()])
                    .copied()
                    .collect()
            })
            .collect();
        Ok((hist, embs))
    }

    /// `ple` from its n-gram keys and values.
    fn ple_mix(
        &self,
        p: &str,
        st: &mut PleState,
        hs: &[Vec<f32>],
        (hist, keys, values): PleKv,
        undo: Option<&mut Vec<PleUndo>>,
    ) -> Vec<Vec<f32>> {
        let c = &self.cfg;
        let (d, hc, n) = (c.hidden, c.hc, c.ngram);
        if let Some(h) = hist.last() {
            st.history.clone_from(h);
        }
        let nk = self.vec(&format!("{p}.ple_norm_key.weight"));
        let nq = self.vec(&format!("{p}.ple_norm_query.weight"));
        let nc = self.vec(&format!("{p}.ple_norm_conv.weight"));
        let w = self.vec(&format!("{p}.ple_conv1d.weight"));
        let k = c.ple_conv_k;
        // Gate each token, then the conv over the last (K-1)*n normed rows
        // and this one: out[c, t] = sum_k w[k, c] * x[c, t - (K-1-k)*n].
        let engaged = team::engaged();
        let gate = |h: &Vec<f32>, key: &Vec<f32>, value: &Vec<f32>| {
            let key = rms_norm(key, &nk, d, c.eps);
            let query = rms_norm(h, &nq, d, c.eps);
            let mut gated = vec![0.0f32; hc * d];
            for s in 0..hc {
                let g =
                    dot(&key[s * d..(s + 1) * d], &query[s * d..(s + 1) * d]) / (d as f32).sqrt();
                let g = sigmoid(g.abs().max(1e-6).sqrt() * g.signum());
                for i in 0..d {
                    gated[s * d + i] = g * value[i];
                }
            }
            gated
        };
        let gated: Vec<Vec<f32>> = if engaged {
            let len = hs.len().min(keys.len()).min(values.len());
            team::map(len, |t| gate(&hs[t], &keys[t], &values[t]))
        } else {
            hs.par_iter()
                .zip(keys.par_iter().zip(&values))
                .map(|(h, (key, value))| gate(h, key, value))
                .collect()
        };
        let past = st.conv.len();
        let mut rows = std::mem::take(&mut st.conv);
        if engaged {
            rows.extend(team::map(gated.len(), |t| {
                rms_norm(&gated[t], &nc, d, c.eps)
            }));
        } else {
            rows.par_extend(gated.par_iter().map(|g| rms_norm(g, &nc, d, c.eps)));
        }
        let conv = |t: usize, gated: &Vec<f32>| -> Vec<f32> {
            let rows = &rows[t..];
            (0..hc * d)
                .map(|ch| {
                    let s: f32 = (0..k).map(|j| w[ch * k + j] * rows[j * n][ch]).sum();
                    gated[ch] + silu(s)
                })
                .collect()
        };
        let out = if engaged {
            team::map(gated.len(), |t| conv(t, &gated[t]))
        } else {
            gated
                .par_iter()
                .enumerate()
                .map(|(t, gated)| conv(t, gated))
                .collect()
        };
        if let Some(u) = undo {
            for t in 0..gated.len() {
                u.push((hist[u.len()].clone(), rows[t + 1..t + 1 + past].to_vec()));
            }
        }
        st.conv = rows.split_off(gated.len());
        out
    }
}

/// Top-k experts of router logits `lg`, with softmax weights over the chosen
/// ones (unnormalised) and their sum.
fn route(lg: &[f32], k: usize) -> (Vec<usize>, Vec<f32>, f32) {
    let mut ids: Vec<usize> = (0..lg.len()).collect();
    ids.select_nth_unstable_by(k - 1, |&a, &b| lg[b].total_cmp(&lg[a]));
    ids.truncate(k);
    let m = ids.iter().map(|&i| lg[i]).fold(f32::NEG_INFINITY, f32::max);
    let ws: Vec<f32> = ids.iter().map(|&i| (lg[i] - m).exp()).collect();
    let wsum = ws.iter().sum();
    (ids, ws, wsum)
}

/// The experts of `pending`, once all are loaded.
fn wait_experts(
    pending: Vec<crate::experts::Pending>,
) -> io::Result<Vec<Arc<crate::experts::Expert>>> {
    timed("expert io wait", || {
        pending.into_iter().map(|p| p.wait()).collect()
    })
}

/// The expert ids `routes` use, ascending, and for each its (token, slot) users.
#[allow(clippy::type_complexity)]
fn route_users(routes: &[Route]) -> (Vec<usize>, Vec<Vec<(usize, usize)>>) {
    // One pass over the routes: a long prompt has thousands of them.
    let n = routes.iter().flat_map(|r| &r.0).max().map_or(0, |&e| e + 1);
    let mut users = vec![Vec::new(); n];
    for (ti, r) in routes.iter().enumerate() {
        for (slot, &e) in r.0.iter().enumerate() {
            users[e].push((ti, slot));
        }
    }
    users
        .into_iter()
        .enumerate()
        .filter(|(_, u): &(usize, Vec<_>)| !u.is_empty())
        .unzip()
}

pub fn argmax(x: &[f32]) -> u32 {
    // A vocabulary of logits is a fair part of a MiB: in parts, on all threads.
    // The last of equal values wins, as `max_by` picks it.
    let best = |(p, part): (usize, &[f32])| {
        let m = part.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1));
        m.map_or((0, f32::NEG_INFINITY), |(i, &v)| (p * LOGIT_PART + i, v))
    };
    let later = |a: (usize, f32), b: (usize, f32)| {
        if b.1.total_cmp(&a.1).is_ge() { b } else { a }
    };
    let top = if team::engaged() {
        let part = |p: usize| {
            let end = x.len().min((p + 1) * LOGIT_PART);
            best((p, &x[p * LOGIT_PART..end]))
        };
        team::map(x.len().div_ceil(LOGIT_PART), part)
            .into_iter()
            .reduce(later)
    } else {
        x.par_chunks(LOGIT_PART)
            .enumerate()
            .map(best)
            .reduce_with(later)
    };
    top.map_or(0, |(i, _)| i as u32)
}

/// The greedy next token of `logits`, never one of `banned` (`--ignore-eos`,
/// as llama.cpp: their logits count as minus infinity).
pub fn pick(logits: &[f32], banned: &[u32]) -> u32 {
    let t = argmax(logits);
    if !banned.contains(&t) {
        return t;
    }
    let mut logits = logits.to_vec();
    for &b in banned {
        if let Some(v) = logits.get_mut(b as usize) {
            *v = f32::NEG_INFINITY;
        }
    }
    argmax(&logits)
}

/// Logits a thread takes at a time.
const LOGIT_PART: usize = 8 << 10;

/// `sum(exp(x - top))`, the softmax denominator of the logit `top`, in parts on
/// all threads and added in order.
fn exp_sum(x: &[f32], top: f32) -> f32 {
    let sum = |p: &[f32]| p.iter().map(|x| (x - top).exp()).sum::<f32>();
    let parts: Vec<f32> = if team::engaged() {
        let part = |p: usize| sum(&x[p * LOGIT_PART..x.len().min((p + 1) * LOGIT_PART)]);
        team::map(x.len().div_ceil(LOGIT_PART), part)
    } else {
        x.par_chunks(LOGIT_PART).map(sum).collect()
    };
    parts.iter().sum()
}

/// `x / sqrt(sum(x^2) + eps)`, in place.
fn l2norm(x: &mut [f32], eps: f32) {
    let s = 1.0 / (dot(x, x) + eps).sqrt();
    x.iter_mut().for_each(|v| *v *= s);
}

/// Add `y` to every stream of `h`, scaled per stream.
fn inject_streams(h: &mut [f32], y: &[f32], inject: &[f32]) {
    let d = y.len();
    for (s, w) in inject.iter().enumerate() {
        h[s * d..(s + 1) * d]
            .iter_mut()
            .zip(y)
            .for_each(|(a, b)| *a += b * w);
    }
}

/// Newer GGUF files split these fused matrices into two tensors whose rows
/// concatenate to the fused one (A then B).
pub(crate) fn split_fused(name: &str) -> Option<(String, String)> {
    const MAP: &[(&str, &str, &str)] = &[
        (
            ".attn_qkv_gate.weight",
            ".attn_qkv.weight",
            ".attn_gate.weight",
        ),
        (
            ".ssm_beta_alpha.weight",
            ".ssm_beta.weight",
            ".ssm_alpha.weight",
        ),
        ("_down_inject.weight", "_down.weight", "_inject.weight"),
    ];
    MAP.iter().find_map(|(fused, a, b)| {
        let p = name.strip_suffix(fused)?;
        Some((format!("{p}{a}"), format!("{p}{b}")))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn note_high_counts_recent_high_ids() {
        let low = 1u32;
        let high = DRAFT_ROWS as u32;
        assert_eq!(note_high(0, &[low; 10]), 0);
        let mixed: Vec<u32> = (0..6).flat_map(|_| [high, low]).collect();
        assert!(note_high(0, &mixed).count_ones() >= DRAFT_HIGH);
        let h = note_high(note_high(0, &mixed), &[low; 32]);
        assert_eq!(h, 0);
        let five: Vec<u32> = (0..5).flat_map(|_| [high, low]).collect();
        assert!(note_high(0, &five).count_ones() < DRAFT_HIGH);
    }

    #[test]
    fn rope_rotates_pairs() {
        let mut x = vec![1.0, 0.0, 0.0, 0.0, 5.0];
        rope(&mut x, 4, 10_000.0, 1.0);
        assert!((x[0] - 1f32.cos()).abs() < 1e-6 && (x[2] - 1f32.sin()).abs() < 1e-6);
        assert_eq!(x[4], 5.0);
    }

    #[test]
    fn split_fused_maps_known_suffixes() {
        assert_eq!(
            split_fused("blk.0.attn_qkv_gate.weight"),
            Some((
                "blk.0.attn_qkv.weight".into(),
                "blk.0.attn_gate.weight".into(),
            ))
        );
        assert_eq!(
            split_fused("blk.0.ssm_beta_alpha.weight"),
            Some((
                "blk.0.ssm_beta.weight".into(),
                "blk.0.ssm_alpha.weight".into(),
            ))
        );
        assert_eq!(
            split_fused("blk.3.hc_attn_down_inject.weight"),
            Some((
                "blk.3.hc_attn_down.weight".into(),
                "blk.3.hc_attn_inject.weight".into(),
            ))
        );
        assert_eq!(
            split_fused("blk.3.hc_ffn_down_inject.weight"),
            Some((
                "blk.3.hc_ffn_down.weight".into(),
                "blk.3.hc_ffn_inject.weight".into(),
            ))
        );
        assert_eq!(split_fused("blk.0.attn_q.weight"), None);
    }

    #[test]
    fn the_ssm_step_matches_row_by_row() {
        let v = |n: usize, f: f32| (0..n).map(|i| (i as f32 * f).sin()).collect::<Vec<_>>();
        for (dv, dk) in [(128, 128), (8, 5), (19, 12), (3, 4)] {
            let (kh, qh, vh) = (v(dk, 0.3), v(dk, 0.7), v(dv, 1.1));
            let mut s = v(dv * dk, 0.17);
            let mut want = s.clone();
            let mut out = vec![0.0; dv];
            ssm_step(&mut s, 0.9, 0.4, &kh, &qh, &vh, &mut out);
            for (i, row) in want.chunks_mut(dk).enumerate() {
                row.iter_mut().for_each(|x| *x *= 0.9);
                let delta = (vh[i] - dot(row, &kh)) * 0.4;
                row.iter_mut().zip(&kh).for_each(|(x, k)| *x += k * delta);
                assert_eq!(
                    out[i].to_bits(),
                    dot(row, &qh).to_bits(),
                    "{dv}x{dk} row {i}"
                );
            }
            assert_eq!(s, want);
            // And turned on its side, a second step.
            let mut side = transposed(&s, dv, dk);
            let mut turned = vec![0.0; dv];
            ssm_step(&mut s, 0.8, 0.3, &kh, &qh, &vh, &mut out);
            ssm_step_side(&mut side, 0.8, 0.3, &kh, &qh, &vh, &mut turned);
            assert_eq!(turned, out);
            assert_eq!(transposed(&side, dk, dv), s);
        }
    }
}
