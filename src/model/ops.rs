//! Model-independent ops. An architecture's layer code is written once against
//! `Ops`, and runs on whichever backend is active: `CpuOps` (SIMD matrix
//! products, rayon) or, on Apple silicon, `GpuOps` (Metal). A GPU op without a
//! kernel for some weight type falls back to the CPU for that op.
//!
//! Activations are token-major: `t` rows of `n` values.

use super::attend::{Heads, Keys, attend};
use super::{Model, Route, Yarn, rms_norm, route, timed};
use crate::experts::{Expert, Pending};
use crate::kv::Kv;
use crate::quant::QMatrix;
use crate::team;
use rayon::prelude::*;
use std::io;

/// An expert's activation between its gate and up products.
#[derive(Clone, Copy)]
pub(crate) enum Act {
    /// `silu(gate) * up`.
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    SwiGlu,
    /// gpt-oss: gate clamped above, up clamped both ways (`swiglu_oai`).
    SwiGluOai { alpha: f32, limit: f32 },
    /// `gelu(gate) * up` (Gemma 4).
    Gelu,
    /// `beta * tanh(gate / beta) * sigmoid(gate) * linear * tanh(up / linear)`
    /// (Inkling's SiTU).
    Situ { beta: f32, linear: f32 },
}

/// GELU by its tanh approximation, as ggml's.
fn gelu(x: f32) -> f32 {
    let s = std::f32::consts::FRAC_2_SQRT_PI * std::f32::consts::FRAC_1_SQRT_2;
    0.5 * x * (1.0 + (s * x * (1.0 + 0.044715 * x * x)).tanh())
}

impl Act {
    pub(crate) fn apply(self, g: &mut [f32], u: &[f32]) {
        match self {
            Act::SwiGlu => g
                .iter_mut()
                .zip(u)
                .for_each(|(g, u)| *g = *g / (1.0 + (-*g).exp()) * u),
            Act::SwiGluOai { alpha, limit } => g.iter_mut().zip(u).for_each(|(g, u)| {
                let x = g.min(limit);
                *g = x / (1.0 + (-alpha * x).exp()) * (u.clamp(-limit, limit) + 1.0);
            }),
            Act::Gelu => g.iter_mut().zip(u).for_each(|(g, u)| *g = gelu(*g) * u),
            Act::Situ { beta, linear } => g.iter_mut().zip(u).for_each(|(g, u)| {
                let gate = beta * (*g / beta).tanh() / (1.0 + (-*g).exp());
                *g = gate * linear * (u / linear).tanh();
            }),
        }
    }
}

/// Routed experts of one layer: tensors `{p}.ffn_{gate,up,down}_exps.bias`
/// when `bias`, then `act`.
pub(super) struct Ffn<'a> {
    pub p: &'a str,
    pub bias: bool,
    pub act: Act,
    /// Tensor with one factor per expert, on its output (Gemma 4).
    pub scale: Option<&'a str>,
}

/// One attention call: keys from position `pos - window + 1` (all when 0),
/// learned per-head sink logits from tensor `sinks` if any.
pub(super) struct Attn<'a> {
    /// The layer whose caches these are.
    #[cfg_attr(not(feature = "vulkan"), allow(dead_code))]
    pub layer: usize,
    pub window: usize,
    pub sinks: Option<&'a str>,
    pub scale: f32,
    /// (KV heads, head size) when not the model's `n_kv` and `head_dim`.
    /// `CudaOps` does not read it: no model that sets it runs there.
    pub kv: Option<(usize, usize)>,
}

pub(super) trait Ops {
    type A;
    /// Rows from the CPU.
    fn load(&mut self, rows: &[Vec<f32>]) -> Self::A;
    /// [`Ops::load`] of rows the caller is done with.
    fn take(&mut self, rows: Vec<Vec<f32>>) -> Self::A {
        self.load(&rows)
    }
    /// Rows to the CPU (on the GPU, waits for the work so far).
    fn read(&mut self, x: &Self::A) -> Vec<Vec<f32>>;
    /// `x` as it is here, whatever later ops write to it.
    fn copy(&mut self, x: &Self::A) -> Self::A {
        let rows = self.read(x);
        self.load(&rows)
    }
    /// RMSNorm over each row, times tensor `w`.
    fn norm(&mut self, x: &Self::A, w: &str) -> Self::A;
    /// `x` times matrix `w`, plus tensor `bias` if any.
    fn linear(&mut self, w: &str, bias: Option<&str>, x: &Self::A) -> Self::A;
    /// `linear` of the same `x` by each `(w, bias)`.
    fn linears(&mut self, ws: &[(&str, &str)], x: &Self::A) -> Vec<Self::A> {
        ws.iter().map(|(w, b)| self.linear(w, Some(b), x)).collect()
    }
    /// `h += y`.
    fn add(&mut self, h: &mut Self::A, y: &Self::A);
    /// RoPE (NEOX order, YaRN if `yarn`) on each `hd`-wide head of each row;
    /// row `t` is at position `pos + t`.
    fn rope(&mut self, x: &mut Self::A, hd: usize, pos: usize, yarn: Option<&Yarn>);
    /// Append `k`, `v` to the caches, then attend causally: `q` has `nh` heads,
    /// the caches `nkv`, all `hd` wide; row `t` is at position `pos + t`.
    #[allow(clippy::too_many_arguments)]
    fn attention(
        &mut self,
        q: &Self::A,
        k: &Self::A,
        v: &Self::A,
        kc: &mut Kv,
        vc: &mut Kv,
        pos: usize,
        a: &Attn,
    ) -> Self::A;
    // The four below are Gemma 4's. They run on the CPU rows; a GPU backend
    // that wants the speed gives its own, as `GpuOps` does.
    /// RMSNorm over each `group` values of each row, then times `w` (`group`
    /// long) if any.
    fn group_norm(&mut self, x: &Self::A, group: usize, w: Option<&[f32]>, eps: f32) -> Self::A {
        let mut rows = self.read(x);
        // Whole groups, at least `PIECE` values a part.
        each_part(&mut rows, group * PIECE.div_ceil(group), |_, _, part| {
            for c in part.chunks_mut(group) {
                super::rms(c, eps);
                if let Some(w) = w {
                    c.iter_mut().zip(w).for_each(|(v, w)| *v *= w);
                }
            }
        });
        self.take(rows)
    }
    /// RoPE (NEOX order) over the whole of each `hd`-wide head, with base
    /// `theta`; pair `i`'s angle is divided by `factors[i]`. Row `t` is at
    /// position `pos + t`.
    fn rope_scaled(
        &mut self,
        x: &mut Self::A,
        hd: usize,
        pos: usize,
        theta: f32,
        factors: Option<&[f32]>,
    ) {
        let mut rows = self.read(x);
        each_part(&mut rows, usize::MAX, |t, _, row| {
            let angles = rope_angles(hd, theta, (pos + t) as f32, factors);
            row.chunks_mut(hd).for_each(|h| rotate(h, &angles));
        });
        *x = self.take(rows);
    }
    /// `gelu(g) * u`.
    fn gated_gelu(&mut self, g: &Self::A, u: &Self::A) -> Self::A {
        let (mut g, u) = (self.read(g), self.read(u));
        each_part(&mut g, PIECE, |t, at, g| {
            Act::Gelu.apply(g, &u[t][at..at + g.len()]);
        });
        self.take(g)
    }
    /// `x *= s`.
    fn scale(&mut self, x: &mut Self::A, s: f32) {
        let mut rows = self.read(x);
        each_part(&mut rows, usize::MAX, |_, _, r| {
            r.iter_mut().for_each(|v| *v *= s)
        });
        *x = self.take(rows);
    }
    /// The top-k experts of each row by router `logits`, their outputs
    /// summed by routing weights (softmax over the chosen logits).
    fn moe(&mut self, layer: usize, x: &Self::A, logits: &Self::A, f: &Ffn) -> io::Result<Self::A>;
}

/// The fewest values worth a thread of their own in [`each_part`].
const PIECE: usize = 512;

/// `f(row, offset, part)` on parts of `piece` values of every row, on all
/// threads when there are several. The parts do not depend on each other.
pub(super) fn each_part(
    rows: &mut [Vec<f32>],
    piece: usize,
    f: impl Fn(usize, usize, &mut [f32]) + Sync,
) {
    let mut parts: Vec<(usize, usize, &mut [f32])> = rows
        .iter_mut()
        .enumerate()
        .flat_map(|(t, r)| {
            let piece = piece.min(r.len()).max(1);
            r.chunks_mut(piece)
                .enumerate()
                .map(move |(i, p)| (t, i * piece, p))
        })
        .collect();
    let one = |(t, at, p): &mut (usize, usize, &mut [f32])| f(*t, *at, p);
    if parts.len() < 2 {
        parts.iter_mut().for_each(one);
    } else if team::engaged() {
        team::for_each_chunk_mut(&mut parts, 1, |_, p| one(&mut p[0]));
    } else {
        parts.par_iter_mut().for_each(one);
    }
}

/// Router: `logits` -> top-k routes, picked on the CPU.
fn routes<O: Ops>(o: &mut O, logits: &O::A, k: usize) -> Vec<Route> {
    o.read(logits).iter().map(|l| route(l, k)).collect()
}

/// Routed expert `ex` on its tokens `xe`; `bias` holds the layer's gate, up
/// and down biases and the expert's id.
pub(crate) fn expert_on(
    ex: &Expert,
    xe: &[&[f32]],
    act: Act,
    bias: Option<([&[f32]; 3], usize)>,
) -> Vec<Vec<f32>> {
    let ff = ex.proj(0).rows;
    let mut g = ex.proj(0).matmul(xe);
    let mut u = ex.proj(1).matmul(xe);
    if let Some(([bg, bu, _], e)) = bias {
        add_bias(&mut g, &bg[e * ff..(e + 1) * ff]);
        add_bias(&mut u, &bu[e * ff..(e + 1) * ff]);
    }
    for (g, u) in g.iter_mut().zip(&u) {
        act.apply(g, u);
    }
    let mut y = ex.proj(2).matmul(&g);
    if let Some(([_, _, bd], e)) = bias {
        let d = ex.proj(2).rows;
        add_bias(&mut y, &bd[e * d..(e + 1) * d]);
    }
    y
}

/// The routed experts of one token `x` on the CPU team, each like
/// [`expert_on`]. Those already read are computed together, so their matrix
/// rows are split over all cores while the others load; this thread does the
/// waiting. `biases` holds the layer's gate, up and down biases and the id of
/// each of `experts`. Outputs are in the order of `experts`.
pub(super) fn one_token_experts(
    experts: &[Pending],
    x: &[f32],
    act: Act,
    biases: Option<([&[f32]; 3], &[usize])>,
) -> io::Result<Vec<Vec<f32>>> {
    let users = vec![vec![0]; experts.len()];
    let (outs, _) = batch_experts(experts, &[x], &users, act, biases, None)?;
    Ok(outs.into_iter().map(|mut o| o.remove(0)).collect())
}

/// [`one_token_experts`] for a few tokens: `users[i]` lists the tokens of
/// `xs` routed to `experts[i]`, whose weights are read once for all of them.
/// Outputs are per expert, per user.
///
/// `shared` (gate, up, down) is one more SwiGLU, without biases, on every token
/// of `xs`, computed in the same fork-joins and returned second. It does not
/// wait for any expert, so it runs while they load.
#[allow(clippy::type_complexity)]
pub(super) fn batch_experts(
    experts: &[Pending],
    xs: &[&[f32]],
    users: &[Vec<usize>],
    act: Act,
    biases: Option<([&[f32]; 3], &[usize])>,
    mut shared: Option<[QMatrix; 3]>,
) -> io::Result<(Vec<Vec<Vec<f32>>>, Vec<Vec<f32>>)> {
    let mut outs = vec![vec![]; experts.len()];
    let mut shared_out = vec![];
    let mut left: Vec<usize> = (0..experts.len()).collect();
    while !left.is_empty() || shared.is_some() {
        let (ids, exs) = timed(". expert wait", || {
            if shared.is_none() && !left.iter().any(|&i| experts[i].ready()) {
                experts[left[0]].wait()?;
            }
            let (ready, rest): (Vec<usize>, _) = left.iter().partition(|&&i| experts[i].ready());
            left = rest;
            let exs = ready
                .iter()
                .map(|&i| experts[i].wait())
                .collect::<io::Result<Vec<_>>>()?;
            io::Result::Ok((ready, exs))
        })?;
        timed(". expert math", || {
            let shared = shared.take();
            // The shared expert, when it is here, comes after the routed ones.
            let theirs: Vec<Vec<&[f32]>> = ids
                .iter()
                .map(|&i| users[i].iter().map(|&t| xs[t]).collect())
                .chain(shared.is_some().then(|| xs.to_vec()))
                .collect();
            let (shared_in, shared_down) = match shared {
                Some([g, u, d]) => (Some([g, u]), Some(d)),
                None => (None, None),
            };
            let jobs: Vec<(QMatrix, &[&[f32]])> = exs
                .iter()
                .map(|ex| [0, 1].map(|i| ex.proj(i)))
                .chain(shared_in)
                .zip(&theirs)
                .flat_map(|(m, x)| m.map(|m| (m, x.as_slice())))
                .collect();
            // Per expert and token: its gate and up side by side.
            let mut gu: Vec<Vec<f32>> = vec![];
            let mut of: Vec<usize> = vec![];
            let mut pairs = QMatrix::matmuls(&jobs).into_iter();
            for (k, x) in theirs.iter().enumerate() {
                let (g, u) = (pairs.next().unwrap(), pairs.next().unwrap());
                gu.extend(g.into_iter().zip(u).flat_map(|(g, u)| [g, u]));
                of.extend(std::iter::repeat_n(k, x.len()));
            }
            // The gate becomes the activation.
            team::for_each_chunk_mut(&mut gu, 2, |p, gu| {
                let (g, u) = gu.split_at_mut(1);
                if of[p] == ids.len() {
                    return Act::SwiGlu.apply(&mut g[0], &u[0]);
                }
                if let Some(([bg, bu, _], es)) = biases {
                    let (e, ff) = (es[ids[of[p]]], g[0].len());
                    add_bias(g, &bg[e * ff..(e + 1) * ff]);
                    add_bias(u, &bu[e * ff..(e + 1) * ff]);
                }
                act.apply(&mut g[0], &u[0]);
            });
            let mut gates = gu.chunks(2).map(|c| c[0].as_slice());
            let gates: Vec<Vec<&[f32]>> = theirs
                .iter()
                .map(|x| gates.by_ref().take(x.len()).collect())
                .collect();
            let jobs: Vec<(QMatrix, &[&[f32]])> = exs
                .iter()
                .map(|ex| ex.proj(2))
                .chain(shared_down)
                .zip(&gates)
                .map(|(m, g)| (m, g.as_slice()))
                .collect();
            let mut down = QMatrix::matmuls(&jobs);
            if down.len() > ids.len() {
                shared_out = down.pop().expect("the shared expert's");
            }
            for (mut ys, &i) in down.into_iter().zip(&ids) {
                if let Some(([_, _, bd], es)) = biases {
                    for y in &mut ys {
                        let (e, d) = (es[i], y.len());
                        add_bias(std::slice::from_mut(y), &bd[e * d..(e + 1) * d]);
                    }
                }
                outs[i] = ys;
            }
        });
    }
    Ok((outs, shared_out))
}

/// One token's expert outputs, expert `i` in slot `users[i]`, summed by the
/// routing weights in slot order.
pub(super) fn weighted_sum(
    ys: impl IntoIterator<Item = Vec<f32>>,
    users: &[Vec<(usize, usize)>],
    (_, ws, wsum): &Route,
    d: usize,
) -> Vec<f32> {
    let mut outs = vec![vec![]; ws.len()];
    for (y, us) in ys.into_iter().zip(users) {
        outs[us[0].1] = y;
    }
    let mut y = vec![0.0f32; d];
    for (o, w) in outs.iter().zip(ws) {
        y.iter_mut().zip(o).for_each(|(y, o)| *y += o * w / wsum);
    }
    y
}

pub(super) struct CpuOps<'m>(pub &'m Model);

fn add_bias(ys: &mut [Vec<f32>], b: &[f32]) {
    ys.iter_mut()
        .for_each(|y| y.iter_mut().zip(b).for_each(|(y, b)| *y += b));
}

/// Scaled `(sin, cos)` per pair for NEOX RoPE with YaRN at `pos`, as ggml's
/// `rope_yarn` with `ext_factor` 1. Every head of a row shares them.
fn yarn_angles(dims: usize, base: f32, pos: f32, y: &Yarn) -> Vec<(f32, f32)> {
    let half = dims / 2;
    let fs = 1.0 / y.factor;
    let corr = |beta: f32| {
        dims as f32 * (y.orig_ctx / (beta * 2.0 * std::f32::consts::PI)).ln() / (2.0 * base.ln())
    };
    let lo = corr(y.beta_fast).floor().max(0.0);
    let hi = corr(y.beta_slow).ceil().min(dims as f32 - 1.0);
    let mscale = 1.0 + 0.1 * (1.0 / fs).ln();
    (0..half)
        .map(|i| {
            let ext = pos * base.powf(-(2.0 * i as f32) / dims as f32);
            let ramp = 1.0 - ((i as f32 - lo) / (hi - lo).max(0.001)).clamp(0.0, 1.0);
            let theta = fs * ext * (1.0 - ramp) + ext * ramp;
            let (s, c) = theta.sin_cos();
            (s * mscale, c * mscale)
        })
        .collect()
}

/// `(sin, cos)` per pair for [`Ops::rope_scaled`] at position `pos`.
fn rope_angles(hd: usize, theta: f32, pos: f32, factors: Option<&[f32]>) -> Vec<(f32, f32)> {
    (0..hd / 2)
        .map(|i| {
            let freq = theta.powf(-(2.0 * i as f32) / hd as f32);
            (pos * freq / factors.map_or(1.0, |f| f[i])).sin_cos()
        })
        .collect()
}

/// Rotate one head by its row's angles.
fn rotate(x: &mut [f32], angles: &[(f32, f32)]) {
    let half = angles.len();
    for (i, &(s, c)) in angles.iter().enumerate() {
        let (a, b) = (x[i], x[i + half]);
        x[i] = a * c - b * s;
        x[i + half] = a * s + b * c;
    }
}

impl Ops for CpuOps<'_> {
    type A = Vec<Vec<f32>>;

    fn load(&mut self, rows: &[Vec<f32>]) -> Self::A {
        rows.to_vec()
    }

    fn read(&mut self, x: &Self::A) -> Vec<Vec<f32>> {
        x.clone()
    }

    fn take(&mut self, rows: Vec<Vec<f32>>) -> Self::A {
        rows
    }

    fn norm(&mut self, x: &Self::A, w: &str) -> Self::A {
        let (w, eps) = (self.0.vec(w), self.0.cfg.eps);
        x.iter().map(|h| rms_norm(h, &w, h.len(), eps)).collect()
    }

    fn linear(&mut self, w: &str, bias: Option<&str>, x: &Self::A) -> Self::A {
        let split = (w == "output.weight").then(|| self.0.split_output(x));
        let mut ys = split.flatten().unwrap_or_else(|| {
            let m = self.0.m(w);
            // The head too: the split head is only built for the CPU backend.
            #[cfg(feature = "vulkan")]
            if let Some(y) = self.0.vulkan_each(&[m], x) {
                return y.into_iter().flatten().collect();
            }
            m.matmul(x)
        });
        if let Some(b) = bias {
            add_bias(&mut ys, &self.0.vec(b));
        }
        ys
    }

    fn linears(&mut self, ws: &[(&str, &str)], x: &Self::A) -> Vec<Self::A> {
        // One submission for all of them.
        #[cfg(feature = "vulkan")]
        if let Some(mut ys) = self
            .0
            .vulkan_each(&ws.iter().map(|w| self.0.m(w.0)).collect::<Vec<_>>(), x)
        {
            for (ys, (_, b)) in ys.iter_mut().zip(ws) {
                add_bias(ys, &self.0.vec(b));
            }
            return ys;
        }
        if x.len() > 1 && !team::engaged() {
            return ws.iter().map(|(w, b)| self.linear(w, Some(b), x)).collect();
        }
        // All matrices in one pass, each read once for every row.
        let x: Vec<&[f32]> = x.iter().map(Vec::as_slice).collect();
        let jobs: Vec<(QMatrix, &[&[f32]])> = ws
            .iter()
            .map(|(w, _)| (self.0.m(w), x.as_slice()))
            .collect();
        QMatrix::matmuls(&jobs)
            .into_iter()
            .zip(ws)
            .map(|(mut ys, (_, b))| {
                add_bias(&mut ys, &self.0.vec(b));
                ys
            })
            .collect()
    }

    fn add(&mut self, h: &mut Self::A, y: &Self::A) {
        for (h, y) in h.iter_mut().zip(y) {
            h.iter_mut().zip(y).for_each(|(a, b)| *a += b);
        }
    }

    fn rope(&mut self, x: &mut Self::A, hd: usize, pos: usize, yarn: Option<&Yarn>) {
        let c = &self.0.cfg;
        for (t, row) in x.iter_mut().enumerate() {
            let p = (pos + t) as f32;
            match yarn {
                Some(y) => {
                    let angles = yarn_angles(c.rope_dim, c.rope_theta, p, y);
                    row.chunks_mut(hd).for_each(|h| rotate(h, &angles));
                }
                None => row
                    .chunks_mut(hd)
                    .for_each(|h| super::rope(h, c.rope_dim, c.rope_theta, p)),
            }
        }
    }

    fn attention(
        &mut self,
        q: &Self::A,
        k: &Self::A,
        v: &Self::A,
        kc: &mut Kv,
        vc: &mut Kv,
        pos: usize,
        a: &Attn,
    ) -> Self::A {
        let c = &self.0.cfg;
        let nh = c.n_heads;
        let (nkv, hd) = a.kv.unwrap_or((c.n_kv, c.head_dim));
        let sinks = a.sinks.map(|s| self.0.vec(s));
        for (k, v) in k.iter().zip(v) {
            kc.extend_from_slice(k);
            vc.extend_from_slice(v);
        }
        #[cfg(feature = "vulkan")]
        if let Some(y) = self.0.vulkan_attention(
            a,
            q,
            (kc.view(), vc.view()),
            pos,
            (nkv, hd),
            sinks.as_deref(),
        ) {
            return y;
        }
        // ponytail: sliding-window layers keep their whole cache; trim it if memory matters.
        let keys: Vec<Keys> = (pos..pos + q.len())
            .map(|p| {
                let lo = if a.window > 0 {
                    (p + 1).saturating_sub(a.window)
                } else {
                    0
                };
                Keys::Span(lo, p + 1)
            })
            .collect();
        let heads = Heads {
            nkv,
            group: nh / nkv,
            hd,
            scale: a.scale,
        };
        let q: Vec<&[f32]> = q.iter().map(Vec::as_slice).collect();
        attend(
            heads,
            &q,
            kc.view(),
            vc.view(),
            &keys,
            sinks.as_deref(),
            None,
        )
    }

    fn moe(
        &mut self,
        layer: usize,
        xs: &Self::A,
        logits: &Self::A,
        f: &Ffn,
    ) -> io::Result<Self::A> {
        let m = self.0;
        let mut routes = routes(self, logits, m.cfg.top_k);
        if let Some(s) = f.scale {
            scale_routes(&mut routes, &m.vec(s));
        }
        self.moe_routed(layer, xs, &routes, f)
    }
}

impl CpuOps<'_> {
    /// [`Ops::linear`], without bias, for each `(w, x)`. One token's products
    /// share one fork-join, so small matrices do not each leave threads idle.
    /// Not for `output.weight`.
    pub(super) fn linear_each<const N: usize>(
        &mut self,
        jobs: [(&str, &Vec<Vec<f32>>); N],
    ) -> [Vec<Vec<f32>>; N] {
        // Vulkan takes each product by itself.
        #[cfg(feature = "vulkan")]
        let on_gpu = self.0.backend() == "vulkan";
        #[cfg(not(feature = "vulkan"))]
        let on_gpu = false;
        if on_gpu || jobs.iter().any(|(_, x)| x.len() != 1) {
            return jobs.map(|(w, x)| self.linear(w, None, x));
        }
        let jobs = jobs.map(|(w, x)| (self.0.m(w), x[0].as_slice()));
        let mut ys = QMatrix::matvecs(&jobs).into_iter();
        std::array::from_fn(|_| vec![ys.next().expect("one output per job")])
    }

    /// [`Ops::moe`] with the routes picked: each row's experts and weights,
    /// and what their weighted sum is divided by.
    pub(super) fn moe_routed(
        &mut self,
        layer: usize,
        xs: &[Vec<f32>],
        routes: &[Route],
        f: &Ffn,
    ) -> io::Result<Vec<Vec<f32>>> {
        let m = self.0;
        let (d, top_k) = (m.cfg.hidden, m.cfg.top_k);
        #[cfg(feature = "vulkan")]
        if let Some(v) = m.vulkan_for(layer, xs.len()) {
            let bias = |n: &str| m.vec(&format!("{}.ffn_{n}_exps.bias", f.p));
            let biases = f.bias.then(|| (bias("gate"), bias("up"), bias("down")));
            let slices = biases
                .as_ref()
                .map(|(g, u, d)| [g, u, d].map(|b| b.as_ref()));
            return m.vulkan_experts(v, layer, routes, xs, f.act, slices);
        }
        let (experts, users) = m.route_experts_pending(layer, routes);
        let ids = expert_ids(routes);
        let bias = |n: &str| m.vec(&format!("{}.ffn_{n}_exps.bias", f.p));
        let biases = f.bias.then(|| (bias("gate"), bias("up"), bias("down")));
        let slices = biases
            .as_ref()
            .map(|(g, u, d)| [g, u, d].map(|b| b.as_ref()));
        if let [x] = xs
            && team::engaged()
        {
            let biases = slices.map(|b| (b, ids.as_slice()));
            let ys = one_token_experts(&experts, x, f.act, biases)?;
            return Ok(vec![weighted_sum(ys, &users, &routes[0], d)]);
        }
        // One token with every expert in RAM: all gate and up products in one
        // parallel pass, all down products in a second. Otherwise compute each
        // expert as soon as its own read finishes.
        if let [x] = xs
            && experts.iter().all(|p| p.ready())
        {
            let exs = experts
                .iter()
                .map(|p| p.wait())
                .collect::<io::Result<Vec<_>>>()?;
            let jobs: Vec<_> = exs
                .iter()
                .flat_map(|ex| [0, 1].map(|i| (ex.proj(i), x.as_slice())))
                .collect();
            let mut gu = QMatrix::matvecs(&jobs).into_iter();
            let gs: Vec<Vec<f32>> = ids
                .iter()
                .map(|&e| {
                    let (mut g, mut u) = (gu.next().unwrap(), gu.next().unwrap());
                    if let Some((bg, bu, _)) = &biases {
                        let ff = g.len();
                        add_bias(std::slice::from_mut(&mut g), &bg[e * ff..(e + 1) * ff]);
                        add_bias(std::slice::from_mut(&mut u), &bu[e * ff..(e + 1) * ff]);
                    }
                    f.act.apply(&mut g, &u);
                    g
                })
                .collect();
            let jobs: Vec<_> = exs
                .iter()
                .zip(&gs)
                .map(|(ex, g)| (ex.proj(2), g.as_slice()))
                .collect();
            let mut ys = QMatrix::matvecs(&jobs);
            if let Some((_, _, bd)) = &biases {
                for (y, &e) in ys.iter_mut().zip(&ids) {
                    add_bias(std::slice::from_mut(y), &bd[e * d..(e + 1) * d]);
                }
            }
            return Ok(vec![weighted_sum(ys, &users, &routes[0], d)]);
        }
        let slot = |us: &[(usize, usize)], y: Vec<Vec<f32>>| -> Vec<(usize, usize, Vec<f32>)> {
            us.iter().zip(y).map(|(&(ti, s), o)| (ti, s, o)).collect()
        };
        let per_expert: Vec<Vec<(usize, usize, Vec<f32>)>> = if team::engaged() {
            let toks: Vec<Vec<usize>> = users
                .iter()
                .map(|us| us.iter().map(|u| u.0).collect())
                .collect();
            let xs: Vec<&[f32]> = xs.iter().map(Vec::as_slice).collect();
            let biases = slices.map(|b| (b, ids.as_slice()));
            let (ys, _) = batch_experts(&experts, &xs, &toks, f.act, biases, None)?;
            users.iter().zip(ys).map(|(us, y)| slot(us, y)).collect()
        } else {
            experts
                .par_iter()
                .zip(&users)
                .zip(&ids)
                .map(|((p, us), &e)| {
                    let ex = p.wait()?;
                    let xe: Vec<&[f32]> = us.iter().map(|&(ti, _)| xs[ti].as_slice()).collect();
                    let y = expert_on(&ex, &xe, f.act, slices.map(|b| (b, e)));
                    Ok(slot(us, y))
                })
                .collect::<io::Result<_>>()?
        };
        let mut outs: Vec<Vec<Vec<f32>>> = vec![vec![vec![]; top_k]; xs.len()];
        for (ti, s, o) in per_expert.into_iter().flatten() {
            outs[ti][s] = o;
        }
        Ok(routes
            .iter()
            .zip(outs)
            .map(|((_, ws, wsum), outs)| {
                let mut y = vec![0.0f32; d];
                for (o, w) in outs.iter().zip(ws) {
                    y.iter_mut().zip(o).for_each(|(y, o)| *y += o * w / wsum);
                }
                y
            })
            .collect())
    }
}

/// Each routed weight times its expert's factor in `s`. The sum stays that of
/// the unscaled weights.
fn scale_routes(routes: &mut [Route], s: &[f32]) {
    for (ids, ws, _) in routes {
        ws.iter_mut().zip(ids).for_each(|(w, &mut e)| *w *= s[e]);
    }
}

/// The expert ids `routes` use, in `route_experts` order.
fn expert_ids(routes: &[Route]) -> Vec<usize> {
    let mut uniq: Vec<usize> = routes.iter().flat_map(|r| r.0.iter().copied()).collect();
    uniq.sort_unstable();
    uniq.dedup();
    uniq
}

#[cfg(target_os = "macos")]
pub(super) use gpu_ops::GpuOps;

#[cfg(target_os = "macos")]
mod gpu_ops {
    use super::*;
    use crate::metal::{Arg, Batch, Buf, Gpu, Ref};

    /// `t` rows of `n` values in a GPU buffer.
    pub struct G {
        buf: Buf,
        t: usize,
        n: usize,
    }

    pub struct GpuOps<'g> {
        pub m: &'g Model,
        pub g: &'g Gpu,
        pub b: Batch<'g>,
        /// Buffers read and written since the last barrier: dispatches in
        /// between may run at once.
        read: Vec<usize>,
        written: Vec<usize>,
    }

    impl<'g> GpuOps<'g> {
        pub fn new(m: &'g Model, g: &'g Gpu) -> Self {
            Self {
                m,
                g,
                b: g.batch(),
                read: vec![],
                written: vec![],
            }
        }

        /// Barrier before a dispatch that reads or writes what an earlier
        /// one since the last barrier wrote, or writes what one read.
        fn dep(&mut self, reads: &[Ref], writes: &[Ref]) {
            let (r, w): (Vec<usize>, Vec<usize>) = (
                reads.iter().map(Ref::buffer).collect(),
                writes.iter().map(Ref::buffer).collect(),
            );
            let hazard = r.iter().any(|x| self.written.contains(x))
                || w.iter()
                    .any(|x| self.written.contains(x) || self.read.contains(x));
            if hazard {
                self.barrier();
            }
            self.read.extend(r);
            self.written.extend(w);
        }

        fn barrier(&mut self) {
            self.b.barrier();
            self.read.clear();
            self.written.clear();
        }

        /// `moe` with top-k picked on the GPU (see `experts_resident`).
        fn moe_resident(&mut self, layer: usize, x: &G, lg: &G, f: &Ffn) -> io::Result<Option<G>> {
            let (m, g) = (self.m, self.g);
            let (k, t, d) = (m.cfg.top_k, x.t, m.cfg.hidden);
            let bias = f.bias.then(|| {
                let b = |n: &str| m.gv(g, &format!("{}.ffn_{n}_exps.bias", f.p));
                [b("gate"), b("up"), b("down")]
            });
            let scale = f.scale.map(|s| m.gv(g, s));
            self.barrier();
            let Some((yb, rows, wt)) = m.experts_resident(
                g,
                &mut self.b,
                layer,
                &x.buf,
                &lg.buf,
                t,
                f.act,
                bias.as_ref(),
                scale.as_ref(),
                &mut |_, _| {},
            )?
            else {
                return Ok(None);
            };
            let y = self.new_act(t, d);
            self.b.call(
                "moe_sum",
                &[
                    y.buf.at(0).into(),
                    yb.at(0).into(),
                    rows.at(0).into(),
                    wt.at(0).into(),
                    d.into(),
                    k.into(),
                ],
                Self::grid(d, t),
                256,
            );
            self.dep(&[], &[y.buf.at(0)]);
            self.b.keep(Box::new((yb, rows, wt)));
            // A batch: start this layer while the CPU records the next.
            if t > 4 {
                self.b.flush();
            }
            Ok(Some(y))
        }

        fn new_act(&self, t: usize, n: usize) -> G {
            G {
                buf: self.g.buf(t * n * 4),
                t,
                n,
            }
        }

        fn grid(n: usize, t: usize) -> [usize; 3] {
            [n.div_ceil(256), t, 1]
        }

        /// `y[t] += x[sel[t] or t]`, or a broadcast row when `xs` is 0.
        fn add_rows(&mut self, y: Ref, x: Ref, sel: Option<Ref>, n: usize, xs: usize, t: usize) {
            self.dep(&[x], &[y]);
            let dummy = x;
            self.b.call(
                "add_rows",
                &[
                    y.into(),
                    x.into(),
                    sel.unwrap_or(dummy).into(),
                    n.into(),
                    xs.into(),
                    (sel.is_some() as u32).into(),
                ],
                Self::grid(n, t),
                256,
            );
        }
    }

    impl Ops for GpuOps<'_> {
        type A = G;

        fn load(&mut self, rows: &[Vec<f32>]) -> G {
            G {
                buf: self.g.upload(rows),
                t: rows.len(),
                n: rows.first().map_or(0, Vec::len),
            }
        }

        fn read(&mut self, x: &G) -> Vec<Vec<f32>> {
            super::super::timed("gpu wait", || self.b.sync());
            self.read.clear();
            self.written.clear();
            x.buf.f32s()[..x.t * x.n]
                .chunks(x.n.max(1))
                .map(<[f32]>::to_vec)
                .collect()
        }

        fn copy(&mut self, x: &G) -> G {
            // `new_act` is zeroed: the sum is a copy, with no wait.
            let y = self.new_act(x.t, x.n);
            self.add_rows(y.buf.at(0), x.buf.at(0), None, x.n, x.n, x.t);
            y
        }

        fn norm(&mut self, x: &G, w: &str) -> G {
            let y = self.new_act(x.t, x.n);
            let wv = self.m.gv(self.g, w);
            self.dep(&[x.buf.at(0)], &[y.buf.at(0)]);
            let nt = x.n.next_power_of_two().clamp(32, 1024);
            self.b.call(
                "rms_norm",
                &[
                    x.buf.at(0).into(),
                    y.buf.at(0).into(),
                    wv.at(0).into(),
                    x.n.into(),
                    x.n.into(),
                    0u32.into(),
                    x.n.into(),
                    0u32.into(),
                    x.n.into(),
                    self.m.cfg.eps.into(),
                ],
                [1, x.t, 1],
                nt,
            );
            y
        }

        fn group_norm(&mut self, x: &G, group: usize, w: Option<&[f32]>, eps: f32) -> G {
            let y = self.new_act(x.t, x.n);
            // Without weights, one 1.0 that every value takes.
            let w = w.unwrap_or(&[1.0]);
            let wl = w.len();
            // Not the buffer's length, which is at least 4.
            let w = self.g.upload(&[w]);
            self.dep(&[x.buf.at(0)], &[y.buf.at(0)]);
            self.b.call(
                "rms_norm",
                &[
                    x.buf.at(0).into(),
                    y.buf.at(0).into(),
                    w.at(0).into(),
                    group.into(),
                    x.n.into(),
                    group.into(),
                    x.n.into(),
                    group.into(),
                    wl.into(),
                    eps.into(),
                ],
                [x.n / group, x.t, 1],
                group.next_power_of_two().clamp(32, 1024),
            );
            y
        }

        fn rope_scaled(
            &mut self,
            x: &mut G,
            hd: usize,
            pos: usize,
            theta: f32,
            factors: Option<&[f32]>,
        ) {
            let angles: Vec<Vec<f32>> = (0..x.t)
                .map(|t| {
                    rope_angles(hd, theta, (pos + t) as f32, factors)
                        .into_iter()
                        .flat_map(|(s, c)| [s, c])
                        .collect()
                })
                .collect();
            let sc = self.g.upload(&angles);
            self.dep(&[x.buf.at(0)], &[x.buf.at(0)]);
            self.b.call(
                "rotate_rows",
                &[x.buf.at(0).into(), sc.at(0).into(), hd.into(), x.n.into()],
                [hd / 2, x.n / hd, x.t],
                (hd / 2).min(256),
            );
        }

        fn gated_gelu(&mut self, g: &G, u: &G) -> G {
            let y = self.copy(g);
            self.dep(&[u.buf.at(0)], &[y.buf.at(0)]);
            let n = y.t * y.n;
            super::super::gpu::activation(&mut self.b, Act::Gelu, &y.buf, &u.buf, n);
            y
        }

        fn scale(&mut self, x: &mut G, s: f32) {
            self.dep(&[x.buf.at(0)], &[x.buf.at(0)]);
            self.b.call(
                "scale_rows",
                &[x.buf.at(0).into(), s.into(), x.n.into()],
                Self::grid(x.n, x.t),
                256,
            );
        }

        fn linear(&mut self, w: &str, bias: Option<&str>, x: &G) -> G {
            let mat = self.m.m(w);
            let bv = bias.map(|b| self.m.gv(self.g, b));
            if self.g.supports(&mat) {
                let y = self.new_act(x.t, mat.rows);
                let wt = self.g.weight(&mat);
                self.dep(&[x.buf.at(0)], &[y.buf.at(0)]);
                let bref = bv.as_ref().map(|b| b.at(0));
                self.b
                    .matmul_bias(&mat, &wt, x.buf.at(0), None, x.t, y.buf.at(0), bref);
                y
            } else {
                // No kernel for this weight type: this product on the CPU.
                let xs = self.read(x);
                let y = self.load(&mat.matmul(&xs));
                if let Some(b) = &bv {
                    self.add_rows(y.buf.at(0), b.at(0), None, y.n, 0, y.t);
                }
                y
            }
        }

        fn add(&mut self, h: &mut G, y: &G) {
            self.add_rows(h.buf.at(0), y.buf.at(0), None, h.n, h.n, h.t);
        }

        fn rope(&mut self, x: &mut G, hd: usize, pos: usize, yarn: Option<&Yarn>) {
            let c = &self.m.cfg;
            let y = yarn.copied().unwrap_or(Yarn {
                factor: 0.0,
                orig_ctx: 0.0,
                beta_fast: 0.0,
                beta_slow: 0.0,
            });
            self.dep(&[x.buf.at(0)], &[x.buf.at(0)]);
            self.b.call(
                "rope",
                &[
                    x.buf.at(0).into(),
                    hd.into(),
                    x.n.into(),
                    c.rope_dim.into(),
                    c.rope_theta.into(),
                    pos.into(),
                    y.factor.into(),
                    y.orig_ctx.into(),
                    y.beta_fast.into(),
                    y.beta_slow.into(),
                ],
                [1, x.n / hd, x.t],
                c.rope_dim / 2,
            );
        }

        fn attention(
            &mut self,
            q: &G,
            k: &G,
            v: &G,
            kc: &mut Kv,
            vc: &mut Kv,
            pos: usize,
            a: &Attn,
        ) -> G {
            let c = &self.m.cfg;
            let nh = c.n_heads;
            let (nkv, hd) = a.kv.unwrap_or((c.n_kv, c.head_dim));
            assert!(hd <= 512 && hd.is_multiple_of(4));
            let (t, kvdim) = (q.t, nkv * hd);
            let (kc, vc) = (kc.device_mut(), vc.device_mut());
            kc.resize((pos + t) * kvdim);
            vc.resize((pos + t) * kvdim);
            let (kw, vw) = (kc.gpu(self.g), vc.gpu(self.g));
            for (x, y) in [(k, &kw), (v, &vw)] {
                let y = y.half(pos * kvdim);
                self.dep(&[x.buf.at(0)], &[y]);
                super::super::gpu::narrow(&mut self.b, x.buf.at(0), y, t * kvdim);
            }
            let out = self.new_act(t, nh * hd);
            let sinks = a.sinks.map(|s| self.m.gv(self.g, s));
            self.dep(&[q.buf.at(0), kw.at(0), vw.at(0)], &[out.buf.at(0)]);
            if t < 8
                && nh == 8 * nkv
                && [64, 128, 256].contains(&hd)
                && let Some(s) = &sinks
            {
                use super::super::gpu::{Few, attn_few};
                attn_few(
                    self.g,
                    &mut self.b,
                    [q.buf.at(0), kw.at(0), vw.at(0), out.buf.at(0)],
                    Few::Sinks {
                        sinks: s.at(0),
                        window: a.window,
                    },
                    hd,
                    nh,
                    nkv,
                    pos,
                    t,
                    a.scale,
                );
                return out;
            }
            if t >= 8 && [64, 128, 256, 512].contains(&hd) {
                let s = sinks.as_ref().map_or(q.buf.at(0), |s| s.at(0));
                let bufs = [
                    q.buf.at(0),
                    kw.at(0),
                    vw.at(0),
                    out.buf.at(0),
                    s,
                    q.buf.at(0),
                ];
                let flags = (sinks.is_some(), false);
                super::super::gpu::fattn(
                    &mut self.b,
                    bufs,
                    hd,
                    nh,
                    nkv,
                    pos,
                    t,
                    a.window,
                    flags,
                    a.scale,
                );
                return out;
            }
            let args: Vec<Arg> = vec![
                q.buf.at(0).into(),
                kw.at(0).into(),
                vw.at(0).into(),
                out.buf.at(0).into(),
                sinks.as_ref().map_or(q.buf.at(0), |s| s.at(0)).into(),
                hd.into(),
                nh.into(),
                nkv.into(),
                pos.into(),
                a.window.into(),
                (sinks.is_some() as u32).into(),
                a.scale.into(),
            ];
            self.b
                .call("attn", &args, [nh, t, 1], hd.next_multiple_of(32).min(1024));
            out
        }

        fn moe(&mut self, layer: usize, x: &G, logits: &G, f: &Ffn) -> io::Result<G> {
            let (m, g) = (self.m, self.g);
            let (d, top_k) = (m.cfg.hidden, m.cfg.top_k);
            // Every expert stays in the cache: route on the GPU, no wait.
            if let Some(y) = self.moe_resident(layer, x, logits, f)? {
                return Ok(y);
            }
            let mut routes = routes(self, logits, top_k);
            if let Some(s) = f.scale {
                scale_routes(&mut routes, &m.vec(s));
            }
            let routes = &routes;
            let (experts, users) = m.route_experts(layer, routes)?;
            let ids = expert_ids(routes);
            let toks: Vec<Vec<usize>> = users
                .iter()
                .map(|u| u.iter().map(|p| p.0).collect())
                .collect();
            let bias = f.bias.then(|| {
                let b = |n: &str| m.gv(g, &format!("{}.ffn_{n}_exps.bias", f.p));
                [b("gate"), b("up"), b("down")]
            });
            self.barrier();
            let yb = super::super::gpu::encode_experts(
                g,
                &mut self.b,
                &experts,
                &toks,
                &x.buf,
                f.act,
                bias.as_ref().map(|b| (&ids[..], b)),
            );
            // Output row of each (token, slot), and its weight.
            let mut rows = g.buf(x.t * top_k * 4);
            let mut wts = g.buf(x.t * top_k * 4);
            let mut o = 0u32;
            for us in &users {
                for &(ti, s) in us {
                    rows.u32s_mut()[ti * top_k + s] = o;
                    o += 1;
                }
            }
            for (ti, (_, ws, wsum)) in routes.iter().enumerate() {
                for (s, w) in ws.iter().enumerate() {
                    wts.f32s_mut()[ti * top_k + s] = w / wsum;
                }
            }
            let y = self.new_act(x.t, d);
            self.barrier();
            self.dep(&[], &[y.buf.at(0)]);
            self.b.call(
                "moe_sum",
                &[
                    y.buf.at(0).into(),
                    yb.at(0).into(),
                    rows.at(0).into(),
                    wts.at(0).into(),
                    d.into(),
                    top_k.into(),
                ],
                Self::grid(d, x.t),
                256,
            );
            // Start the experts while the CPU records what follows.
            self.b.flush();
            Ok(y)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::GgmlType;
    use std::time::Duration;

    const D: usize = 256;
    const FF: usize = 320;
    const N: usize = 5;

    fn expert(seed: usize) -> Expert {
        let ty = GgmlType::Q8_0;
        let (be, bb) = ty.block().unwrap();
        let shapes = [(FF, D), (FF, D), (D, FF)];
        let parts = [0, 1, 2].map(|i| {
            let (rows, cols) = shapes[i];
            // Small byte values keep the scales finite.
            (0..rows * cols / be * bb)
                .map(|j| ((j * 37 + seed * 11 + i * 5) % 59) as u8)
                .collect()
        });
        Expert::in_memory(ty, shapes, parts)
    }

    /// `N` loads; those not in `ready` finish later on another thread, the
    /// second of them before the first, so groups form in several shapes.
    fn loads(ready: &[usize]) -> (Vec<Pending>, std::thread::JoinHandle<()>) {
        let (mut pending, mut late) = (vec![], vec![]);
        for i in 0..N {
            let (p, finish) = Pending::in_flight();
            pending.push(p);
            if ready.contains(&i) {
                finish(Ok(expert(i)));
            } else {
                late.push((i, finish));
            }
        }
        if late.len() > 1 {
            late.swap(0, 1);
        }
        let h = std::thread::spawn(move || {
            for (i, finish) in late {
                std::thread::sleep(Duration::from_millis(3));
                finish(Ok(expert(i)));
            }
        });
        (pending, h)
    }

    fn bits(v: &[Vec<f32>]) -> Vec<u32> {
        v.iter().flatten().map(|x| x.to_bits()).collect()
    }

    #[test]
    fn one_token_experts_match_each_expert_alone() {
        let x: Vec<f32> = (0..D).map(|i| (i as f32 * 0.37).sin()).collect();
        let ids = [6, 0, 3, 1, 4];
        let bias = |len: usize, k: f32| -> Vec<f32> {
            (0..7 * len).map(|i| (i as f32 * k).sin()).collect()
        };
        let (bg, bu, bd) = (bias(FF, 0.11), bias(FF, 0.23), bias(D, 0.31));
        let b = [bg.as_slice(), &bu, &bd];
        let oai = Act::SwiGluOai {
            alpha: 1.702,
            limit: 7.0,
        };
        for (act, biased) in [
            (Act::SwiGlu, false),
            (Act::SwiGlu, true),
            (oai, false),
            (oai, true),
        ] {
            let want: Vec<Vec<f32>> = (0..N)
                .map(|i| {
                    let bias = biased.then_some((b, ids[i]));
                    expert_on(&expert(i), &[&x], act, bias).remove(0)
                })
                .collect();
            // Qwen4's per-expert path.
            if matches!(act, Act::SwiGlu) && !biased {
                for (i, w) in want.iter().enumerate() {
                    let serial = expert(i).forward_batch_serial(&[&x]);
                    assert_eq!(bits(&serial), bits(std::slice::from_ref(w)));
                }
            }
            let _team = team::enter();
            for ready in [&[0, 1, 2, 3, 4][..], &[1, 3], &[]] {
                let (pending, loader) = loads(ready);
                let biases = biased.then_some((b, &ids[..]));
                let got = one_token_experts(&pending, &x, act, biases).unwrap();
                loader.join().unwrap();
                assert!(bits(&got) == bits(&want), "ready {ready:?} biased {biased}");
            }
        }
    }

    #[test]
    fn a_shared_expert_in_the_same_fork_joins_changes_nothing() {
        let x: Vec<f32> = (0..D).map(|i| (i as f32 * 0.37).sin()).collect();
        let want: Vec<Vec<f32>> = (0..3)
            .map(|i| expert_on(&expert(i), &[&x], Act::SwiGlu, None).remove(0))
            .collect();
        let gated = expert(5);
        let shared_want = expert_on(&gated, &[&x], Act::SwiGlu, None);
        let _team = team::enter();
        for ready in [&[0, 1, 2][..], &[1], &[]] {
            let (pending, loader) = loads(ready);
            let shared = [0, 1, 2].map(|i| gated.proj(i));
            let users = vec![vec![0]; 3];
            let (got, shared_got) = batch_experts(
                &pending[..3],
                &[&x],
                &users,
                Act::SwiGlu,
                None,
                Some(shared),
            )
            .unwrap();
            loader.join().unwrap();
            let got: Vec<Vec<f32>> = got.into_iter().map(|mut o| o.remove(0)).collect();
            assert!(bits(&got) == bits(&want), "ready {ready:?}");
            assert!(bits(&shared_got) == bits(&shared_want), "ready {ready:?}");
        }
    }

    #[test]
    fn one_token_experts_return_a_failed_read() {
        let _team = team::enter();
        let x = vec![0.5f32; D];
        for late in [false, true] {
            let (ok, finish_ok) = Pending::in_flight();
            let (bad, finish_bad) = Pending::in_flight();
            finish_ok(Ok(expert(0)));
            let fail = move || finish_bad(Err("disk gone".into()));
            let loader = if late {
                Some(std::thread::spawn(move || {
                    std::thread::sleep(Duration::from_millis(3));
                    fail();
                }))
            } else {
                fail();
                None
            };
            let e = one_token_experts(&[ok, bad], &x, Act::SwiGlu, None).unwrap_err();
            assert!(e.to_string().contains("disk gone"));
            if let Some(h) = loader {
                h.join().unwrap();
            }
        }
    }
}

#[cfg(test)]
mod each_part_tests {
    use super::*;

    #[test]
    fn covers_every_value_once_at_its_offset() {
        let mut rows: Vec<Vec<f32>> = [0, 1, 700, 2048, 3]
            .map(|n| (0..n).map(|i| i as f32).collect())
            .to_vec();
        let want: Vec<Vec<f32>> = rows
            .iter()
            .enumerate()
            .map(|(t, r)| r.iter().map(|v| v + (t * 10_000) as f32 + v).collect())
            .collect();
        for team in [false, true] {
            let _team = team.then(crate::team::enter);
            let mut got = rows.clone();
            each_part(&mut got, PIECE, |t, at, part| {
                for (i, v) in part.iter_mut().enumerate() {
                    *v += (t * 10_000 + at + i) as f32;
                }
            });
            assert_eq!(got, want);
        }
        rows.clear();
        each_part(&mut rows, PIECE, |_, _, _| unreachable!("no rows"));
    }
}
