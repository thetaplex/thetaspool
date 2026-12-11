//! Model-independent ops. An architecture's layer code is written once against
//! `Ops`, and runs on whichever backend is active: `CpuOps` (SIMD matrix
//! products, rayon) or, on Apple silicon, `GpuOps` (Metal). A GPU op without a
//! kernel for some weight type falls back to the CPU for that op.
//!
//! Activations are token-major: `t` rows of `n` values.

use super::{Model, Route, Yarn, dot, rms_norm, route};
use crate::store::Store;
use rayon::prelude::*;
use std::io;

/// An expert's activation between its gate and up products.
#[derive(Clone, Copy)]
pub(super) enum Act {
    /// `silu(gate) * up`.
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    SwiGlu,
    /// gpt-oss: gate clamped above, up clamped both ways (`swiglu_oai`).
    SwiGluOai { alpha: f32, limit: f32 },
}

impl Act {
    fn apply(self, g: &mut [f32], u: &[f32]) {
        match self {
            Act::SwiGlu => g
                .iter_mut()
                .zip(u)
                .for_each(|(g, u)| *g = *g / (1.0 + (-*g).exp()) * u),
            Act::SwiGluOai { alpha, limit } => g.iter_mut().zip(u).for_each(|(g, u)| {
                let x = g.min(limit);
                *g = x / (1.0 + (-alpha * x).exp()) * (u.clamp(-limit, limit) + 1.0);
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
}

/// One attention call: keys from position `pos - window + 1` (all when 0),
/// learned per-head sink logits from tensor `sinks` if any.
pub(super) struct Attn<'a> {
    pub window: usize,
    pub sinks: Option<&'a str>,
    pub scale: f32,
}

pub(super) trait Ops {
    type A;
    /// Rows from the CPU.
    fn load(&mut self, rows: &[Vec<f32>]) -> Self::A;
    /// Rows to the CPU (on the GPU, waits for the work so far).
    fn read(&mut self, x: &Self::A) -> Vec<Vec<f32>>;
    /// RMSNorm over each row, times tensor `w`.
    fn norm(&mut self, x: &Self::A, w: &str) -> Self::A;
    /// `x` times matrix `w`, plus tensor `bias` if any.
    fn linear(&mut self, w: &str, bias: Option<&str>, x: &Self::A) -> Self::A;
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
        kc: &mut Store,
        vc: &mut Store,
        pos: usize,
        a: &Attn,
    ) -> Self::A;
    /// The top-k experts of each row by router `logits`, their outputs
    /// summed by routing weights (softmax over the chosen logits).
    fn moe(&mut self, layer: usize, x: &Self::A, logits: &Self::A, f: &Ffn) -> io::Result<Self::A>;
}

/// Router: `logits` -> top-k routes, picked on the CPU.
fn routes<O: Ops>(o: &mut O, logits: &O::A, k: usize) -> Vec<Route> {
    o.read(logits).iter().map(|l| route(l, k)).collect()
}

pub(super) struct CpuOps<'m>(pub &'m Model);

fn add_bias(ys: &mut [Vec<f32>], b: &[f32]) {
    ys.iter_mut()
        .for_each(|y| y.iter_mut().zip(b).for_each(|(y, b)| *y += b));
}

/// NEOX RoPE with YaRN, as ggml's `rope_yarn` with `ext_factor` 1.
pub(super) fn rope_yarn(x: &mut [f32], dims: usize, base: f32, pos: f32, y: &Yarn) {
    let half = dims / 2;
    let fs = 1.0 / y.factor;
    let corr = |beta: f32| {
        dims as f32 * (y.orig_ctx / (beta * 2.0 * std::f32::consts::PI)).ln() / (2.0 * base.ln())
    };
    let lo = corr(y.beta_fast).floor().max(0.0);
    let hi = corr(y.beta_slow).ceil().min(dims as f32 - 1.0);
    let mscale = 1.0 + 0.1 * (1.0 / fs).ln();
    for i in 0..half {
        let ext = pos * base.powf(-(2.0 * i as f32) / dims as f32);
        let ramp = 1.0 - ((i as f32 - lo) / (hi - lo).max(0.001)).clamp(0.0, 1.0);
        let theta = fs * ext * (1.0 - ramp) + ext * ramp;
        let (s, c) = theta.sin_cos();
        let (s, c) = (s * mscale, c * mscale);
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

    fn norm(&mut self, x: &Self::A, w: &str) -> Self::A {
        let (w, eps) = (self.0.vec(w), self.0.cfg.eps);
        x.iter().map(|h| rms_norm(h, &w, h.len(), eps)).collect()
    }

    fn linear(&mut self, w: &str, bias: Option<&str>, x: &Self::A) -> Self::A {
        let mut ys = self.0.m(w).matmul(x);
        if let Some(b) = bias {
            add_bias(&mut ys, &self.0.vec(b));
        }
        ys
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
            row.chunks_mut(hd).for_each(|h| match yarn {
                Some(y) => rope_yarn(h, c.rope_dim, c.rope_theta, p, y),
                None => super::rope(h, c.rope_dim, c.rope_theta, p),
            });
        }
    }

    fn attention(
        &mut self,
        q: &Self::A,
        k: &Self::A,
        v: &Self::A,
        kc: &mut Store,
        vc: &mut Store,
        pos: usize,
        a: &Attn,
    ) -> Self::A {
        let c = &self.0.cfg;
        let (nh, nkv, hd) = (c.n_heads, c.n_kv, c.head_dim);
        let sinks = a.sinks.map(|s| self.0.vec(s));
        let group = nh / nkv;
        let mut outs = Vec::with_capacity(q.len());
        for (ti, q) in q.iter().enumerate() {
            let pos = pos + ti;
            kc.extend_from_slice(&k[ti]);
            vc.extend_from_slice(&v[ti]);
            // ponytail: sliding-window layers keep their whole cache; trim it if memory matters.
            let lo = if a.window > 0 {
                (pos + 1).saturating_sub(a.window)
            } else {
                0
            };
            let mut out = vec![0.0f32; nh * hd];
            out.par_chunks_mut(hd).enumerate().for_each(|(h, o)| {
                let g = h / group;
                let qh = &q[h * hd..(h + 1) * hd];
                let key = |j: usize| &kc[(j * nkv + g) * hd..(j * nkv + g + 1) * hd];
                let val = |j: usize| &vc[(j * nkv + g) * hd..(j * nkv + g + 1) * hd];
                let mut sc: Vec<f32> = (lo..=pos).map(|j| dot(qh, key(j)) * a.scale).collect();
                // A sink is one more logit with no value behind it.
                let sink = sinks.as_ref().map_or(f32::NEG_INFINITY, |s| s[h]);
                let m = sc.iter().cloned().fold(sink, f32::max);
                let mut sum = if sinks.is_some() {
                    (sink - m).exp()
                } else {
                    0.0
                };
                sc.iter_mut().for_each(|s| {
                    *s = (*s - m).exp();
                    sum += *s;
                });
                for (j, s) in (lo..=pos).zip(&sc) {
                    let w = s / sum;
                    o.iter_mut().zip(val(j)).for_each(|(o, v)| *o += w * v);
                }
            });
            outs.push(out);
        }
        outs
    }

    fn moe(
        &mut self,
        layer: usize,
        xs: &Self::A,
        logits: &Self::A,
        f: &Ffn,
    ) -> io::Result<Self::A> {
        let m = self.0;
        let (d, top_k) = (m.cfg.hidden, m.cfg.top_k);
        let routes = &routes(self, logits, top_k);
        let (experts, users) = m.route_experts_pending(layer, routes);
        let ids = expert_ids(routes);
        let bias = |n: &str| m.vec(&format!("{}.ffn_{n}_exps.bias", f.p));
        let biases = f.bias.then(|| (bias("gate"), bias("up"), bias("down")));
        let per_expert: Vec<Vec<(usize, usize, Vec<f32>)>> = experts
            .par_iter()
            .zip(&users)
            .zip(&ids)
            .map(|((p, us), &e)| {
                let ex = p.wait()?;
                let xe: Vec<&[f32]> = us.iter().map(|&(ti, _)| xs[ti].as_slice()).collect();
                let ff = ex.proj(0).rows;
                let mut g = ex.proj(0).matmul(&xe);
                let mut u = ex.proj(1).matmul(&xe);
                if let Some((bg, bu, _)) = &biases {
                    add_bias(&mut g, &bg[e * ff..(e + 1) * ff]);
                    add_bias(&mut u, &bu[e * ff..(e + 1) * ff]);
                }
                for (g, u) in g.iter_mut().zip(&u) {
                    f.act.apply(g, u);
                }
                let mut y = ex.proj(2).matmul(&g);
                if let Some((_, _, bd)) = &biases {
                    add_bias(&mut y, &bd[e * d..(e + 1) * d]);
                }
                Ok(us.iter().zip(y).map(|(&(ti, s), o)| (ti, s, o)).collect())
            })
            .collect::<io::Result<_>>()?;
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
            kc: &mut Store,
            vc: &mut Store,
            pos: usize,
            a: &Attn,
        ) -> G {
            let c = &self.m.cfg;
            let (nh, nkv, hd) = (c.n_heads, c.n_kv, c.head_dim);
            assert!(hd <= 256 && hd.is_multiple_of(4));
            let (t, kvdim) = (q.t, nkv * hd);
            kc.resize((pos + t) * kvdim);
            vc.resize((pos + t) * kvdim);
            let (kw, vw) = (kc.gpu(self.g), vc.gpu(self.g));
            self.add_rows(kw.at(pos * kvdim), k.buf.at(0), None, kvdim, kvdim, t);
            self.add_rows(vw.at(pos * kvdim), v.buf.at(0), None, kvdim, kvdim, t);
            let out = self.new_act(t, nh * hd);
            let sinks = a.sinks.map(|s| self.m.gv(self.g, s));
            self.dep(&[q.buf.at(0), kw.at(0), vw.at(0)], &[out.buf.at(0)]);
            if t >= 8 && [64, 128, 256].contains(&hd) {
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
            let routes = &routes(self, logits, top_k);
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
