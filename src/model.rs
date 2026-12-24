//! MoE text models from a GGUF file, f32 activations. The architecture comes
//! from `general.architecture`: Qwen4 (`qwen4exp`) here, gpt-oss in `oss.rs`.
//!
//! For GGUF architecture `qwen4exp`, the file stores the DeltaNet value heads
//! tiled (value head `j` reads key head `j % n_k`), `ssm_a` as `-exp(A_log)`,
//! and norm weights already folded to `1 + w`.
//! Routed experts stream through `ExpertCache`; everything else is read via mmap.

use crate::experts::{ExpertCache, ExpertStore};
use crate::gguf::{GgmlType, Gguf};
use crate::quant::QMatrix;
use crate::store::Store;

#[cfg(target_os = "macos")]
mod gpu;
use rayon::prelude::*;
use serde_json::Value;
use std::io;
use std::path::Path;
use std::sync::Arc;

#[cfg(feature = "cuda")]
mod cuda_layers;
#[cfg(feature = "cuda")]
mod cuda_ops;
mod ops;
mod oss;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Arch {
    #[default]
    Qwen4,
    GptOss,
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
}

fn bad(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

impl Config {
    pub fn from_gguf(g: &Gguf) -> io::Result<Self> {
        let arch = g
            .meta
            .get("general.architecture")
            .and_then(Value::as_str)
            .unwrap_or("");
        match arch {
            "qwen4exp" => {}
            "gpt-oss" => return oss::config(g),
            _ => {
                return Err(bad(format!(
                    "architecture {arch:?} is not supported (qwen4exp, gpt-oss)"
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

/// Wall time per step, kept when `THETASPOOL_PROFILE` is set; see `profile_report`.
static PROFILE: std::sync::Mutex<Vec<(&'static str, f64)>> = std::sync::Mutex::new(Vec::new());

fn timed<T>(label: &'static str, f: impl FnOnce() -> T) -> T {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("THETASPOOL_PROFILE").is_some()) {
        return f();
    }
    let t = std::time::Instant::now();
    let r = f();
    let dt = t.elapsed().as_secs_f64();
    let mut p = PROFILE.lock().unwrap();
    match p.iter_mut().find(|e| e.0 == label) {
        Some(e) => e.1 += dt,
        None => p.push((label, dt)),
    }
    r
}

/// Seconds per profiled step, if profiling is on.
pub fn profile_report() -> Vec<(&'static str, f64)> {
    PROFILE.lock().unwrap().clone()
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
        k: Store,
        v: Store,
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
    /// The MTP block's attention cache: one entry per (trunk output, next token) pair.
    mtp: LayerState,
    /// The last trunk output, waiting for the token after it to pair with.
    pending: Option<Vec<f32>>,
    /// The token `draft` paired with `pending` in `mtp`, when its first step's
    /// entry is still there for `mtp_catch_up` to reuse.
    paired: Option<u32>,
    /// Which of the last 32 tokens had an id past DRAFT_ROWS, one bit each.
    high: u32,
}

/// A token's routed experts: ids, unnormalised weights, their sum.
type Route = (Vec<usize>, Vec<f32>, f32);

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
    /// Instead of `lin` on the CUDA GPU.
    #[cfg(feature = "cuda")]
    cuda: Vec<Option<cuda_layers::LinUndoCuda>>,
}

impl LayerState {
    fn empty_attn() -> Self {
        Self::Attn {
            k: Store::default(),
            v: Store::default(),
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

    fn attn_len(&self, kvdim: usize) -> usize {
        match self {
            Self::Attn { k, .. } => k.len() / kvdim,
            Self::Linear { .. } => 0,
        }
    }
}

impl State {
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
                } => (k.len() + v.len()) * 4 + f(idx_raw) + f(idx_blocks),
            })
            .sum::<usize>()
            + match &self.mtp {
                LayerState::Attn { k, v, .. } => (k.len() + v.len()) * 4,
                LayerState::Linear { .. } => 0,
            };
        l + self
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
    gpu: Option<crate::metal::Gpu>,
    /// The CUDA GPU, when an NVIDIA GPU, its driver and NVRTC are found.
    #[cfg(feature = "cuda")]
    cuda: Option<Arc<crate::cuda::Cuda>>,
    #[cfg(feature = "vulkan")]
    vulkan: Option<crate::vulkan::Vulkan>,
    pub cfg: Config,
    pub g: Gguf,
    pub experts: ExpertCache,
    /// The MTP draft block (`blk.{layers}`) is loaded.
    pub mtp: bool,
}

impl Model {
    /// `mtp`: the separate GGUF holding the MTP draft block, if any.
    pub fn open(
        path: &Path,
        mtp: Option<&Path>,
        expert_budget: usize,
        io_threads: usize,
    ) -> io::Result<Self> {
        let mut g = Gguf::open(path)?;
        let mut cfg = Config::from_gguf(&g)?;
        if let Some(m) = mtp {
            let meta = g.add(m)?;
            if !g
                .tensors
                .contains_key(&format!("blk.{}.nextn.eh_proj.weight", cfg.layers))
            {
                return Err(bad(format!("{}: no MTP block", m.display())));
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
        let store = Arc::new(ExpertStore::open(&g, cfg.layers + mtp.is_some() as usize)?);
        // Matrices the GPU multiplies besides the experts; the embedding
        // tables are only read row by row, on the CPU.
        #[cfg(feature = "cuda")]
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
        Ok(Self {
            #[cfg(target_os = "macos")]
            gpu: crate::metal::Gpu::new().filter(|gpu| {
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
            }),
            #[cfg(feature = "cuda")]
            cuda: crate::cuda::Cuda::new(expert_bytes, big, trunk).map(Arc::new),
            #[cfg(feature = "vulkan")]
            vulkan: crate::vulkan::Vulkan::new(),
            cfg,
            g,
            experts,
            mtp: mtp.is_some(),
        })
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
        let serial = experts.len() >= rayon::current_num_threads();
        experts
            .par_iter()
            .zip(users)
            .map(|(p, us)| {
                let ex = p.wait()?;
                let xe: Vec<&[f32]> = us.iter().map(|&t| xs[t].as_slice()).collect();
                if serial || (xe.len() <= 2 && ex.proj_elems() <= 1_048_576) {
                    Ok(ex.forward_batch_serial(&xe))
                } else {
                    Ok(ex.forward_batch(&xe))
                }
            })
            .collect()
    }

    pub fn new_state(&self) -> State {
        let c = &self.cfg;
        let conv_dim = 2 * c.lin_nk * c.lin_dk + c.lin_nv * c.lin_dv;
        let layers = (0..c.layers)
            .map(|l| {
                if c.is_linear[l] {
                    LayerState::Linear {
                        conv: Store::zeros(conv_dim * (c.conv_k - 1)),
                        ssm: Store::zeros(c.lin_nv * c.lin_dv * c.lin_dk),
                    }
                } else {
                    LayerState::empty_attn()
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
            mtp: LayerState::empty_attn(),
            pending: None,
            paired: None,
            high: 0,
        }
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
        // The caller reads the last row only: the others may be left out.
        #[cfg_attr(not(feature = "cuda"), allow(unused_variables))] last: bool,
    ) -> io::Result<Vec<Vec<f32>>> {
        let c = &self.cfg;
        if c.arch == Arch::GptOss {
            return self.oss_layers(st, tokens, undo);
        }
        let emb = self.m("token_embd.weight");
        let mut hs: Vec<Vec<f32>> = tokens
            .iter()
            .map(|&t| {
                let e = emb.row(t as usize);
                (0..c.hc).flat_map(|_| e.iter().copied()).collect()
            })
            .collect();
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
        // A big batch is a sweep: the experts that it loads are evicted first,
        // so it does not push out the experts that replies use. It does not
        // read the next layer ahead: on 8 and 16 GB that read 29-39 % unused
        // experts and made agent turns 19-30 % slower (ADR 0018).
        // Not on CUDA, where experts in VRAM are not read from RAM.
        let sweep = tokens.len() * c.top_k >= 4 * c.n_experts && self.backend() == "cpu";
        let _sweep = sweep.then(|| self.experts.sweep());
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
            self.block(l, &p, &mut st.layers[l], &mut hs, pos, lin)?;
            if let Some(f) = probe.as_mut() {
                hs.iter().for_each(|h| f(l, h));
            }
        }
        st.pos += tokens.len();
        Ok(hs)
    }

    /// One block: hyper-connection, attention or DeltaNet, hyper-connection, MoE.
    fn block(
        &self,
        l: usize,
        p: &str,
        ls: &mut LayerState,
        hs: &mut [Vec<f32>],
        pos: usize,
        lin: Option<&mut LinUndo>,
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
                true,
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
                } => self.attention(p, l, &xs, pos, k, v, idx_raw, idx_blocks),
            },
        );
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
        let ys = self.moe(l, p, &xs)?;
        add(hs, &ys, &inj);
        Ok(())
    }

    fn kvdim(&self) -> usize {
        self.cfg.n_kv * self.cfg.head_dim
    }

    /// The MTP block on (trunk or MTP output, next token) pairs. Returns its
    /// output streams, which the next draft step reads as its input, and with
    /// `rows` (see `mtp_rows`) their draft logits.
    fn mtp_block(
        &self,
        kv: &mut LayerState,
        hs: &[Vec<f32>],
        tokens: &[u32],
        rows: Option<usize>,
    ) -> io::Result<MtpOut> {
        let c = &self.cfg;
        let (d, hc, l) = (c.hidden, c.hc, c.layers);
        let p = format!("blk.{l}");
        let emb = self.m("token_embd.weight");
        let hn = self.vec(&format!("{p}.nextn.hnorm.weight"));
        let en = self.vec(&format!("{p}.nextn.enorm.weight"));
        // Per stream: [rms(embedding) ; that stream of rms(h)], one RMS over all streams of h.
        let ins: Vec<Vec<f32>> = hs
            .iter()
            .zip(tokens)
            .flat_map(|(h, &t)| {
                let h = rms_norm(h, &hn, hc * d, c.eps);
                let e = rms_norm(&emb.row(t as usize), &en, d, c.eps);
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
            && let Some(res) = self.mtp_cuda(g, kv, &res, pos)?
        {
            let logits = rows.map(|rows| self.mtp_head(&res, rows));
            return Ok((res, logits));
        }
        self.block(l, &p, kv, &mut res, pos, None)?;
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
        self.head_with(
            &format!("{p}.hc_head_norm.weight"),
            &format!("{p}.hc_head_down.weight"),
            &format!("{p}.hc_head_up.weight"),
            hs,
            rows,
        )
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
        self.mm_q(&self.m("output.weight").head_rows(rows), &x)
    }

    /// Keep the first `n` entries of the MTP cache.
    fn mtp_truncate(&self, st: &mut State, n: usize) {
        let l = self.cfg.layers;
        let ratio = self.cfg.idx_ratio.get(l).copied().unwrap_or(0);
        st.mtp.truncate(n, self.kvdim(), ratio);
    }

    /// Feed the MTP cache the pairs these tokens and their trunk outputs `hs`
    /// complete: (previous output, token). Every run of `layers` that keeps its
    /// tokens calls this.
    fn mtp_catch_up(&self, st: &mut State, hs: &[Vec<f32>], tokens: &[u32]) -> io::Result<()> {
        if !self.mtp {
            return Ok(());
        }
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
                self.mtp_truncate(st, st.mtp.attn_len(self.kvdim()) - 1);
            }
        }
        (lead, from, first)
    }

    /// Up to `n` greedy draft tokens to follow `last` (not yet run), from the MTP
    /// block; none when it is unsure of the first.
    pub fn draft(&self, st: &mut State, last: u32, n: usize) -> io::Result<Vec<u32>> {
        let Some(mut h) = st.pending.clone().filter(|_| self.mtp) else {
            return Ok(vec![]);
        };
        // Step 0 of this draft replaces one left by an earlier draft.
        if st.paired.take().is_some() {
            self.mtp_truncate(st, st.mtp.attn_len(self.kvdim()) - 1);
        }
        let len = st.mtp.attn_len(self.kvdim());
        let mut tok = last;
        let mut out = Vec::with_capacity(n);
        let mut all = 1.0; // probability that the drafts so far are all right
        for _ in 0..n {
            let rows = Some(self.mtp_rows(st.high));
            let (r, lg) = self.mtp_block(&mut st.mtp, &[h], &[tok], rows)?;
            let lg = &lg.expect("asked for the head")[0];
            tok = argmax(lg);
            let top = lg[tok as usize];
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
        let mut batch = vec![last];
        batch.extend(drafts);
        // Without drafts there is nothing to take back.
        let mut undo = (!drafts.is_empty()).then(Undo::default);
        let hs = self.layers(st, &batch, None, undo.as_mut(), false)?;
        let mut out = Vec::with_capacity(batch.len());
        for (i, lg) in self.head(&hs).iter().enumerate() {
            let y = pick(lg);
            out.push(y);
            if i == drafts.len() || y != drafts[i] || stop(y) {
                break;
            }
        }
        if let Some(u) = undo {
            self.rewind(st, u, out.len());
        }
        // Only now: the MTP cache takes the accepted tokens alone.
        self.mtp_catch_up(st, &hs[..out.len()], &batch[..out.len()])?;
        Ok(out)
    }

    /// Keep the first `keep` tokens of the batch `u` recorded.
    fn rewind(&self, st: &mut State, u: Undo, keep: usize) {
        let c = &self.cfg;
        let kvdim = self.kvdim();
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
                    LayerState::Attn { .. } => ls.truncate(u.pos + keep, kvdim, ratio(l)),
                }
            }
            copies
                .into_par_iter()
                .for_each(|(dst, src)| dst.copy_from_slice(src));
            for (p, rec) in st.ple.iter_mut().zip(&u.ple) {
                if let (Some(p), Some(rec)) = (p, rec) {
                    (p.history, p.conv) = rec[keep - 1].clone();
                }
            }
            st.pos = u.pos + keep;
        }
    }

    /// Logits from final hyper-connection states.
    fn head(&self, hs: &[Vec<f32>]) -> Vec<Vec<f32>> {
        if self.cfg.arch == Arch::GptOss {
            return self.oss_head(hs);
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
        let hs = self.layers(st, tokens, probe, None, true)?;
        self.mtp_catch_up(st, &hs, tokens)?;
        Ok(self.head(&hs[hs.len() - 1..]).remove(0))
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
        let normed: Vec<Vec<f32>> = hs.iter().map(|h| rms_norm(h, &nw, d, c.eps)).collect();
        let mut dn = self.mm(down, &normed);
        dn.iter_mut().flatten().for_each(|v| *v /= hc as f32);
        let w: Vec<Vec<f32>> = dn
            .iter()
            .map(|dn| dn[..c.lowrank].iter().map(|&v| silu(v)).collect())
            .collect();
        let w = self.mm(up, &w);
        let mixed = normed
            .iter()
            .zip(&w)
            .map(|(normed, w)| {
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
                if d * hc <= 32_768 {
                    mixed.chunks_mut(256).enumerate().for_each(mix_chunk);
                } else {
                    mixed.par_chunks_mut(256).enumerate().for_each(mix_chunk);
                }
                mixed
            })
            .collect();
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
        let qkvz = self.mm(&format!("{p}.attn_qkv_gate.weight"), xs);
        let ba = self.mm(&format!("{p}.ssm_beta_alpha.weight"), xs);

        // Depthwise causal conv over [state..., qkv]; ggml weight [K, C]. Sequential in tokens.
        let w = self.vec(&format!("{p}.ssm_conv1d.weight"));
        let k = c.conv_k;
        let inv = 1.0 / (dk as f32).sqrt();
        let mut convs = Vec::new();
        let cos: Vec<Vec<f32>> = qkvz
            .iter()
            .map(|qkvz| {
                let qkv = &qkvz[..qkv_len];
                let mut co = vec![0.0; qkv_len];
                let state: &[f32] = conv;
                let conv_chunk = |(ci, out): (usize, &mut [f32])| {
                    let base = ci * 256;
                    for (j, o) in out.iter_mut().enumerate() {
                        let ch = base + j;
                        let wc = &w[ch * k..(ch + 1) * k];
                        let mut s = wc[k - 1] * qkv[ch];
                        for tap in 0..k - 1 {
                            s += wc[tap] * state[tap * qkv_len + ch];
                        }
                        *o = silu(s);
                    }
                };
                if qkv_len * k <= 65_536 {
                    co.chunks_mut(256).enumerate().for_each(conv_chunk);
                } else {
                    co.par_chunks_mut(256).enumerate().for_each(conv_chunk);
                }
                conv.copy_within(qkv_len.., 0);
                let n = conv.len();
                conv[n - qkv_len..].copy_from_slice(qkv);
                if undo.is_some() {
                    convs.extend_from_slice(conv);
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
            })
            .collect();
        let ssm_a = self.vec(&format!("{p}.ssm_a"));
        let dt_bias = self.vec(&format!("{p}.ssm_dt.bias"));
        let norm_w = self.vec(&format!("{p}.ssm_norm.weight"));
        let t = xs.len();
        // SSM state after each token but the last, per head, to undo a batch.
        let keep = if undo.is_some() { t - 1 } else { 0 };
        let mut hist = vec![0.0f32; nv * (keep * dv * dk).max(1)];
        // Parallel over value heads, sequential over tokens: [head][token][dv].
        let mut flat = vec![0.0f32; nv * t * dv];
        flat.par_chunks_mut(t * dv)
            .zip(ssm.par_chunks_mut(dv * dk))
            .zip(hist.par_chunks_mut((keep * dv * dk).max(1)))
            .enumerate()
            .for_each(|(hv, ((os, s), hist))| {
                // Value heads are tiled over key heads in GGUF.
                let kh_i = hv % nk;
                for (ti, o) in os.chunks_mut(dv).enumerate() {
                    let co = &cos[ti];
                    let (b, a) = ba[ti].split_at(nv);
                    let g = (ssm_a[hv] * softplus(a[hv] + dt_bias[hv])).exp();
                    let beta = sigmoid(b[hv]);
                    let qh = &co[kh_i * dk..(kh_i + 1) * dk];
                    let kh = &co[key_dim + kh_i * dk..key_dim + (kh_i + 1) * dk];
                    let vh = &co[2 * key_dim + hv * dv..2 * key_dim + (hv + 1) * dv];
                    for (i, row) in s.chunks_mut(dk).enumerate() {
                        row.iter_mut().for_each(|x| *x *= g);
                        let delta = (vh[i] - dot(row, kh)) * beta;
                        row.iter_mut().zip(kh).for_each(|(x, k)| *x += k * delta);
                        o[i] = dot(row, qh);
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
            });
        let outs: Vec<Vec<f32>> = (0..t)
            .map(|ti| {
                (0..nv)
                    .flat_map(|hv| &flat[(hv * t + ti) * dv..(hv * t + ti + 1) * dv])
                    .copied()
                    .collect()
            })
            .collect();
        if let Some(u) = undo {
            *u = (Saved::Cpu(convs), Saved::Cpu(hist));
        }
        self.mm(&format!("{p}.ssm_out.weight"), &outs)
    }

    #[allow(clippy::too_many_arguments)]
    fn attention(
        &self,
        p: &str,
        layer: usize,
        xs: &[Vec<f32>],
        pos: usize,
        kc: &mut Store,
        vc: &mut Store,
        idx_raw: &mut Vec<Vec<f32>>,
        idx_blocks: &mut Vec<Vec<f32>>,
    ) -> Vec<Vec<f32>> {
        let c = &self.cfg;
        let (nh, nkv, hd) = (c.n_heads, c.n_kv, c.head_dim);
        let qgs = self.mm(&format!("{p}.attn_q.weight"), xs);
        let ks = self.mm(&format!("{p}.attn_k.weight"), xs);
        let vs = self.mm(&format!("{p}.attn_v.weight"), xs);
        let qn = self.vec(&format!("{p}.attn_q_norm.weight"));
        let kn = self.vec(&format!("{p}.attn_k_norm.weight"));
        let ratio = c.idx_ratio.get(layer).copied().unwrap_or(0);
        let idx_k = (ratio > 0).then(|| self.mm(&format!("{p}.indexer.k_proj.weight"), xs));
        let idx_q = (ratio > 0 && pos + xs.len() > c.idx_budget)
            .then(|| self.mm(&format!("{p}.indexer.q_proj.weight"), xs));
        let scale = 1.0 / (hd as f32).sqrt();
        let group = nh / nkv;
        let mut outs = Vec::with_capacity(xs.len());
        for (ti, (qg, mut k)) in qgs.iter().zip(ks).enumerate() {
            let pos = pos + ti;
            let mut q = vec![0.0; nh * hd];
            let mut gate = vec![0.0; nh * hd];
            for h in 0..nh {
                // Per head: [q | gate].
                let src = &qg[h * 2 * hd..(h + 1) * 2 * hd];
                let qh = &mut q[h * hd..(h + 1) * hd];
                qh.copy_from_slice(&rms_norm(&src[..hd], &qn, hd, c.eps));
                rope(qh, c.rope_dim, c.rope_theta, pos as f32);
                gate[h * hd..(h + 1) * hd].copy_from_slice(&src[hd..]);
            }
            for kh in k.chunks_mut(hd) {
                let n = rms_norm(kh, &kn, hd, c.eps);
                kh.copy_from_slice(&n);
                rope(kh, c.rope_dim, c.rope_theta, pos as f32);
            }
            kc.extend_from_slice(&k);
            vc.extend_from_slice(&vs[ti]);
            let t = pos + 1; // keys visible
            let sel = idx_k.as_ref().and_then(|ik| {
                let iq = idx_q.as_ref().map(|q| q[ti].as_slice());
                self.indexer(p, ratio, ik[ti].clone(), iq, pos, idx_raw, idx_blocks)
            });
            let idx: Vec<usize> = sel.unwrap_or_else(|| (0..t).collect());
            let mut out = vec![0.0f32; nh * hd];
            let attn_head = |(h, o): (usize, &mut [f32])| {
                let g = h / group;
                let qh = &q[h * hd..(h + 1) * hd];
                let key = |j: usize| &kc[(j * nkv + g) * hd..(j * nkv + g + 1) * hd];
                let val = |j: usize| &vc[(j * nkv + g) * hd..(j * nkv + g + 1) * hd];
                let mut sc: Vec<f32> = idx.iter().map(|&j| dot(qh, key(j)) * scale).collect();
                let m = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0;
                sc.iter_mut().for_each(|s| {
                    *s = (*s - m).exp();
                    sum += *s;
                });
                for (&j, s) in idx.iter().zip(&sc) {
                    let w = s / sum;
                    o.iter_mut().zip(val(j)).for_each(|(o, v)| *o += w * v);
                }
            };
            if idx.len() < 128 {
                out.chunks_mut(hd).enumerate().for_each(attn_head);
            } else {
                out.par_chunks_mut(hd).enumerate().for_each(attn_head);
            }
            out.iter_mut()
                .zip(&gate)
                .for_each(|(o, g)| *o *= sigmoid(*g));
            outs.push(out);
        }
        self.mm(&format!("{p}.attn_output.weight"), &outs)
    }

    /// QSA indexer for one token: cache its key projection `kraw`; past the
    /// budget, pick the top blocks of pooled keys plus the query's own partial
    /// block. `qraw` (the query projection) is needed only past the budget.
    #[allow(clippy::too_many_arguments)]
    fn indexer(
        &self,
        p: &str,
        r: usize,
        kraw: Vec<f32>,
        qraw: Option<&[f32]>,
        pos: usize,
        raw: &mut Vec<Vec<f32>>,
        blocks: &mut Vec<Vec<f32>>,
    ) -> Option<Vec<usize>> {
        self.index_push(p, r, kraw, raw, blocks);
        self.index_select(p, r, qraw, pos, blocks)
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
    fn moe(&self, layer: usize, p: &str, xs: &[Vec<f32>]) -> io::Result<Vec<Vec<f32>>> {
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
        let pending = (self.backend() != "cuda").then(|| self.experts.get_pending(layer, &ids));
        // Shared expert, gated per token.
        let shared = timed("shared expert", || {
            let g = self.mm(&format!("{p}.ffn_gate_shexp.weight"), xs);
            let u = self.mm(&format!("{p}.ffn_up_shexp.weight"), xs);
            let hmid: Vec<Vec<f32>> = g
                .iter()
                .zip(&u)
                .map(|(g, u)| g.iter().zip(u).map(|(g, u)| silu(*g) * u).collect())
                .collect();
            self.mm(&format!("{p}.ffn_down_shexp.weight"), &hmid)
        });
        let outs = timed("experts", || match &pending {
            Some(pending) => self.run_pending(pending, &toks, xs),
            None => self.expert_outputs(layer, &ids, &toks, xs),
        })?;
        let per_expert = users
            .into_iter()
            .zip(outs)
            .map(|(us, os)| us.into_iter().zip(os).map(|((ti, s), o)| (ti, s, o)));
        let mut outs: Vec<Vec<Vec<f32>>> = vec![vec![vec![]; c.top_k]; xs.len()];
        for (ti, s, o) in per_expert.into_iter().flatten() {
            outs[ti][s] = o;
        }
        let sgw = self.vec(&format!("{p}.ffn_gate_inp_shexp.weight"));
        Ok(xs
            .iter()
            .zip(&routes)
            .zip(outs)
            .zip(&shared)
            .map(|(((x, (_, ws, wsum)), outs), s)| {
                let mut y = vec![0.0f32; c.hidden];
                for (o, w) in outs.iter().zip(ws) {
                    y.iter_mut().zip(o).for_each(|(y, o)| *y += o * w / wsum);
                }
                let sg = sigmoid(dot(&sgw, x));
                y.iter_mut().zip(s).for_each(|(y, s)| *y += sg * s);
                y
            })
            .collect())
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
        let experts = timed("expert io wait", || {
            pending
                .into_iter()
                .map(|p| p.wait())
                .collect::<io::Result<Vec<_>>>()
        })?;
        Ok((experts, users))
    }

    /// Like `route_experts`, without waiting for the loads to finish.
    #[allow(clippy::type_complexity)]
    fn route_experts_pending(
        &self,
        layer: usize,
        routes: &[Route],
    ) -> (Vec<crate::experts::Pending>, Vec<Vec<(usize, usize)>>) {
        let (uniq, users) = route_users(routes);
        (self.experts.get_pending(layer, &uniq), users)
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
        let gated: Vec<Vec<f32>> = hs
            .par_iter()
            .zip(keys.par_iter().zip(&values))
            .map(|(h, (key, value))| {
                let key = rms_norm(key, &nk, d, c.eps);
                let query = rms_norm(h, &nq, d, c.eps);
                let mut gated = vec![0.0f32; hc * d];
                for s in 0..hc {
                    let g = dot(&key[s * d..(s + 1) * d], &query[s * d..(s + 1) * d])
                        / (d as f32).sqrt();
                    let g = sigmoid(g.abs().max(1e-6).sqrt() * g.signum());
                    for i in 0..d {
                        gated[s * d + i] = g * value[i];
                    }
                }
                gated
            })
            .collect();
        let past = st.conv.len();
        let mut rows = std::mem::take(&mut st.conv);
        rows.par_extend(gated.par_iter().map(|g| rms_norm(g, &nc, d, c.eps)));
        let out = gated
            .par_iter()
            .enumerate()
            .map(|(t, gated)| {
                let rows = &rows[t..];
                (0..hc * d)
                    .map(|ch| {
                        let s: f32 = (0..k).map(|j| w[ch * k + j] * rows[j * n][ch]).sum();
                        gated[ch] + silu(s)
                    })
                    .collect()
            })
            .collect();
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
    x.par_chunks(LOGIT_PART)
        .enumerate()
        .map(best)
        .reduce_with(|a, b| if b.1.total_cmp(&a.1).is_ge() { b } else { a })
        .map_or(0, |(i, _)| i as u32)
}

/// Logits a thread takes at a time.
const LOGIT_PART: usize = 8 << 10;

/// `sum(exp(x - top))`, the softmax denominator of the logit `top`, in parts on
/// all threads and added in order.
fn exp_sum(x: &[f32], top: f32) -> f32 {
    let parts: Vec<f32> = x
        .par_chunks(LOGIT_PART)
        .map(|p| p.iter().map(|x| (x - top).exp()).sum())
        .collect();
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
}
