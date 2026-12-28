//! `Ops` on the CUDA GPU (ADR 7). Activations stay in VRAM between ops; an op
//! without a kernel for its weights runs on the CPU (`CpuOps`) and its result
//! goes back to the GPU. Routing (top-k) runs on the CPU, so each MoE layer
//! waits for the GPU once.

use super::ops::{Act, Attn, CpuOps, Ffn, Ops};
use super::{Model, Yarn, route};
use crate::cuda::{Cuda, DevBuf, Glu};
use crate::kv::Kv;
use crate::store::Store;
use std::io;
use std::sync::Arc;

/// `t` rows of `n` values on the GPU.
pub struct D {
    buf: DevBuf,
    t: usize,
    n: usize,
}

pub(super) struct CudaOps<'g> {
    pub m: &'g Model,
    pub g: &'g Arc<Cuda>,
}

impl CudaOps<'_> {
    fn new_act(&self, t: usize, n: usize) -> D {
        D {
            buf: self.g.buf(t * n * 4),
            t,
            n,
        }
    }

    /// A small f32 tensor of the model on the GPU.
    fn v(&self, name: &str) -> u64 {
        self.g.consts(name, || self.m.vec(name).into_owned())
    }

    /// `y[t] += x` (a row when `xs` is 0, else row `t` of `x`).
    fn add_rows(&self, y: u64, x: u64, n: usize, xs: usize, t: usize) {
        self.g.launch(
            "add_rows",
            [n.div_ceil(256), t, 1],
            256,
            &[
                y.into(),
                x.into(),
                0u64.into(),
                n.into(),
                xs.into(),
                0u32.into(),
            ],
        );
    }
}

impl Ops for CudaOps<'_> {
    type A = D;

    fn load(&mut self, rows: &[Vec<f32>]) -> D {
        D {
            buf: self.g.upload_rows(rows),
            t: rows.len(),
            n: rows.first().map_or(0, Vec::len),
        }
    }

    fn read(&mut self, x: &D) -> Vec<Vec<f32>> {
        let v = super::timed("gpu wait", || self.g.read(x.buf.ptr(), x.t * x.n));
        v.chunks(x.n.max(1)).map(<[f32]>::to_vec).collect()
    }

    fn norm(&mut self, x: &D, w: &str) -> D {
        let y = self.new_act(x.t, x.n);
        let n = x.n;
        self.g.launch(
            "rms_norm",
            [1, x.t, 1],
            n.next_power_of_two().clamp(32, 1024),
            &[
                (&x.buf).into(),
                (&y.buf).into(),
                self.v(w).into(),
                n.into(),
                n.into(),
                0u32.into(),
                n.into(),
                0u32.into(),
                n.into(),
                self.m.cfg.eps.into(),
            ],
        );
        y
    }

    fn linear(&mut self, w: &str, bias: Option<&str>, x: &D) -> D {
        let mat = self.m.m(w);
        let b = bias.map(|b| self.v(b));
        let y = match self.g.weight(&mat) {
            Some(wp) => {
                let y = self.new_act(x.t, mat.rows);
                self.g.mm(&mat, wp, x.buf.ptr(), None, x.t, y.buf.ptr(), b);
                return y;
            }
            // No kernel or no room: this product on the CPU.
            None => {
                let xs = self.read(x);
                self.load(&mat.matmul(&xs))
            }
        };
        if let Some(b) = b {
            self.add_rows(y.buf.ptr(), b, y.n, 0, y.t);
        }
        y
    }

    fn add(&mut self, h: &mut D, y: &D) {
        self.add_rows(h.buf.ptr(), y.buf.ptr(), h.n, h.n, h.t);
    }

    fn rope(&mut self, x: &mut D, hd: usize, pos: usize, yarn: Option<&Yarn>) {
        let c = &self.m.cfg;
        let y = yarn.copied().unwrap_or(Yarn {
            factor: 0.0,
            orig_ctx: 0.0,
            beta_fast: 0.0,
            beta_slow: 0.0,
        });
        self.g.launch(
            "rope",
            [1, x.n / hd, x.t],
            c.rope_dim / 2,
            &[
                (&x.buf).into(),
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
        );
    }

    fn attention(
        &mut self,
        q: &D,
        k: &D,
        v: &D,
        kc: &mut Kv,
        vc: &mut Kv,
        pos: usize,
        a: &Attn,
    ) -> D {
        let c = &self.m.cfg;
        let (nh, nkv, hd) = (c.n_heads, c.n_kv, c.head_dim);
        assert!(hd <= 256);
        // Append on the attention stream. Store downloads changed rows only
        // when the CPU needs them, for example to take a snapshot.
        assert_eq!((k.t, k.n), (v.t, v.n));
        let (old, add) = (pos * k.n, k.t * k.n);
        let [kp, vp] = [kc, vc].map(|c| c.device_mut().cuda_append(self.g, old, add));
        let at = 2 * old as u64;
        self.g
            .kv_half([k.buf.ptr(), kp + at, v.buf.ptr(), vp + at], add);
        let out = self.new_act(q.t, nh * hd);
        let sinks = a.sinks.map(|s| self.v(s)).unwrap_or(0);
        if q.t > 16 && nh / nkv == 8 && hd.is_multiple_of(32) && self.g.tensor() {
            // A prompt: K and V are read once for a KV head's 8 query heads.
            self.g.launch(
                if hd == 64 {
                    "attention_oss8"
                } else {
                    "attention_oss"
                },
                [nkv, q.t.div_ceil(16), 1],
                256,
                &[
                    (&q.buf).into(),
                    kp.into(),
                    vp.into(),
                    (&out.buf).into(),
                    sinks.into(),
                    hd.into(),
                    nh.into(),
                    nkv.into(),
                    pos.into(),
                    q.t.into(),
                    a.window.into(),
                    a.scale.into(),
                ],
            );
        } else if q.t <= 16 && nh / nkv == 8 && hd.is_multiple_of(4) && hd <= 128 {
            // A reply: likewise, with the keys split between thread blocks.
            self.g.attention_oss_few(
                [q.buf.ptr(), kp, vp, out.buf.ptr(), sinks],
                [nh, nkv, hd],
                q.t,
                pos,
                a.window,
                a.scale,
            );
        } else {
            self.g.launch(
                "attn",
                [nh, q.t, 1],
                hd.next_multiple_of(32),
                &[
                    (&q.buf).into(),
                    kp.into(),
                    vp.into(),
                    (&out.buf).into(),
                    sinks.into(),
                    hd.into(),
                    nh.into(),
                    nkv.into(),
                    pos.into(),
                    a.window.into(),
                    (a.sinks.is_some() as u32).into(),
                    a.scale.into(),
                ],
            );
        }
        out
    }

    fn moe(&mut self, layer: usize, x: &D, logits: &D, f: &Ffn) -> io::Result<D> {
        let (m, g) = (self.m, self.g);
        let (d, k) = (m.cfg.hidden, m.cfg.top_k);
        let routes: Vec<_> = self.read(logits).iter().map(|l| route(l, k)).collect();
        let (ids, users) = super::route_users(&routes);
        let toks: Vec<Vec<usize>> = users
            .iter()
            .map(|u| u.iter().map(|p| p.0).collect())
            .collect();
        let bias = f
            .bias
            .then(|| ["gate", "up", "down"].map(|n| self.v(&format!("{}.ffn_{n}_exps.bias", f.p))));
        let act = match f.act {
            Act::SwiGlu => Glu::SwiGlu,
            Act::SwiGluOai { alpha, limit } => Glu::SwiGluOai { alpha, limit },
            Act::Gelu | Act::Situ { .. } => unreachable!("runs on the CPU"),
        };
        let Some(yb) = g.experts(layer, &ids, &m.experts, &toks, x.buf.ptr(), act, bias, 0)? else {
            // No kernel or no room for these experts: the layer's MoE on the CPU.
            let (xs, lg) = (self.read(x), self.read(logits));
            let y = CpuOps(m).moe(layer, &xs, &lg, f)?;
            return Ok(self.load(&y));
        };
        // Output row of each (token, slot), and its normalised weight.
        let (mut rows, mut wts) = (vec![0u32; x.t * k], vec![0f32; x.t * k]);
        let mut o = 0;
        for us in &users {
            for &(ti, s) in us {
                rows[ti * k + s] = o;
                let (_, ws, wsum) = &routes[ti];
                wts[ti * k + s] = ws[s] / wsum;
                o += 1;
            }
        }
        let (rows, wts) = (g.upload(&rows), g.upload(&wts));
        let y = self.new_act(x.t, d);
        g.launch(
            "moe_sum",
            [d.div_ceil(256), x.t, 1],
            256,
            &[
                (&y.buf).into(),
                (&yb).into(),
                (&rows).into(),
                (&wts).into(),
                d.into(),
                k.into(),
            ],
        );
        Ok(y)
    }
}

impl Model {
    /// `Model::deltanet` on the GPU, without undo history; None when a
    /// matrix has no kernel. The conv and SSM state keep a GPU copy; the
    /// kernels update it, and it is copied back to RAM.
    // ponytail: ~2 MB a layer back to RAM per call; keep RAM stale until
    // read if decode shows the copies.
    pub(super) fn deltanet_cuda(
        &self,
        g: &Arc<Cuda>,
        p: &str,
        xs: &[Vec<f32>],
        conv: &mut Store,
        ssm: &mut Store,
    ) -> Option<Vec<Vec<f32>>> {
        let c = &self.cfg;
        let (nk, nv, dk, dv, k) = (c.lin_nk, c.lin_nv, c.lin_dk, c.lin_dv, c.conv_k);
        let names =
            ["attn_qkv_gate", "ssm_beta_alpha", "ssm_out"].map(|n| format!("{p}.{n}.weight"));
        if names.iter().any(|n| self.g.get(n).is_err()) {
            return None;
        }
        let ms = names.each_ref().map(|n| self.m(n));
        let ws = [g.weight(&ms[0])?, g.weight(&ms[1])?, g.weight(&ms[2])?];
        if !dk.is_multiple_of(32) || dk > 256 || k > 9 {
            return None;
        }
        let t = xs.len();
        let cl = 2 * nk * dk + nv * dv;
        let x = g.upload_rows(xs);
        let mm = |i: usize, x: u64| {
            let y = g.buf(t * ms[i].rows * 4);
            g.mm(&ms[i], ws[i], x, None, t, y.ptr(), None);
            y
        };
        let (qkvz, ba) = {
            let _same = g.same_x(x.ptr());
            (mm(0, x.ptr()), mm(1, x.ptr()))
        };
        let zs = ms[0].rows;
        let co = g.buf(t * cl * 4);
        let (cs, ss) = (conv.cuda(g), ssm.cuda(g));
        let v = |n: &str| {
            let name = format!("{p}.{n}");
            g.consts(&name, || self.vec(&name).into_owned())
        };
        g.launch(
            "dn_conv",
            [cl.div_ceil(256), 1, 1],
            256,
            &[
                (&qkvz).into(),
                (&co).into(),
                cs.into(),
                v("ssm_conv1d.weight").into(),
                cl.into(),
                zs.into(),
                k.into(),
                t.into(),
            ],
        );
        let qscale = 1.0 / (dk as f32).sqrt();
        let a = [
            (&co).into(),
            nk.into(),
            dk.into(),
            cl.into(),
            qscale.into(),
            c.eps.into(),
        ];
        g.launch("dn_l2", [2 * nk, t, 1], dk, &a);
        let o = g.buf(t * nv * dv * 4);
        g.launch(
            "dn_rec",
            [(nv * dv).div_ceil(4), 1, 1],
            128,
            &[
                (&co).into(),
                (&ba).into(),
                ss.into(),
                (&o).into(),
                v("ssm_a").into(),
                v("ssm_dt.bias").into(),
                nk.into(),
                nv.into(),
                dk.into(),
                dv.into(),
                cl.into(),
                t.into(),
                0u64.into(),
            ],
        );
        g.launch(
            "dn_out",
            [nv, t, 1],
            dv,
            &[
                (&o).into(),
                qkvz.at(cl).into(),
                v("ssm_norm.weight").into(),
                dv.into(),
                nv.into(),
                zs.into(),
                c.eps.into(),
            ],
        );
        let y = mm(2, o.ptr());
        conv.from_cuda(g);
        ssm.from_cuda(g);
        let y = g.read(y.ptr(), t * ms[2].rows);
        Some(y.chunks(ms[2].rows).map(<[f32]>::to_vec).collect())
    }
}

impl Model {
    /// `Model::hyper` on the GPU; None when a matrix has no kernel.
    #[allow(clippy::type_complexity)]
    pub(super) fn hyper_cuda(
        &self,
        g: &Cuda,
        [norm, down, up]: [&str; 3],
        hs: &[Vec<f32>],
        combine: bool,
    ) -> Option<(Vec<Vec<f32>>, Vec<Vec<f32>>)> {
        let c = &self.cfg;
        let (d, hc, lr, t) = (c.hidden, c.hc, c.lowrank, hs.len());
        if [norm, down, up].iter().any(|&n| self.g.get(n).is_err()) {
            return None;
        }
        let (md, mu) = (self.m(down), self.m(up));
        let (wd, wu) = (g.weight(&md)?, g.weight(&mu)?);
        let w = hc * d;
        let h = g.upload_rows(hs);
        let nrm = g.buf(t * w * 4);
        let nw = g.consts(norm, || self.vec(norm).into_owned());
        g.launch(
            "rms_norm",
            [hc, t, 1],
            d.next_power_of_two().clamp(32, 1024),
            &[
                (&h).into(),
                (&nrm).into(),
                nw.into(),
                d.into(),
                w.into(),
                d.into(),
                w.into(),
                d.into(),
                w.into(),
                c.eps.into(),
            ],
        );
        let dn = g.buf(t * md.rows * 4);
        g.mm(&md, wd, nrm.ptr(), None, t, dn.ptr(), None);
        let s = g.buf(t * lr * 4);
        let a = [
            (&dn).into(),
            (&s).into(),
            lr.into(),
            md.rows.into(),
            (hc as f32).into(),
        ];
        g.launch("hyper_silu", [lr.div_ceil(256), t, 1], 256, &a);
        let wm = g.buf(t * mu.rows * 4);
        g.mm(&mu, wu, s.ptr(), None, t, wm.ptr(), None);
        let mixed = g.buf(t * d * 4);
        let a = [
            (&wm).into(),
            (&nrm).into(),
            (&mixed).into(),
            d.into(),
            hc.into(),
        ];
        g.launch("hyper_mix", [d.div_ceil(256), t, 1], 256, &a);
        let rows = |b: &crate::cuda::DevBuf, n: usize| -> Vec<Vec<f32>> {
            g.read(b.ptr(), t * n)
                .chunks(n)
                .map(<[f32]>::to_vec)
                .collect()
        };
        let inject = if combine {
            rows(&dn, md.rows)
                .iter()
                .map(|dn| {
                    dn[lr..lr + hc]
                        .iter()
                        .map(|&v| 2.0 * super::sigmoid(v / hc as f32))
                        .collect()
                })
                .collect()
        } else {
            vec![vec![]; t]
        };
        Some((rows(&mixed, d), inject))
    }
}
