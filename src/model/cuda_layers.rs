//! Qwen4 layers on the CUDA GPU: streams stay in VRAM across all layers, so a
//! decode token waits for the GPU once per layer at the router (plus PLE layers
//! and, past the QSA budget, the indexer). DeltaNet and KV state stay in their
//! `Store` GPU copies and are copied back to RAM only when read on the CPU.

use super::{LayerState, Model, State, route_users, split_fused, timed};
use crate::cuda::{Cuda, DevBuf, Glu};
use crate::store::Store;
use rayon::prelude::*;
use std::io;
use std::sync::Arc;

/// What `inject_norm_cuda` adds to the streams: a block's output `Y` (one row
/// per token), or the MoE sum plus gated shared expert.
enum InjectCuda<'a> {
    Y(&'a DevBuf),
    Moe {
        e: &'a DevBuf,
        row: &'a DevBuf,
        wt: &'a DevBuf,
        sg: &'a DevBuf,
        sh: &'a DevBuf,
    },
}

impl Model {
    /// A small f32 tensor of the model on the CUDA GPU, copied once.
    fn cuda_v(&self, g: &Cuda, name: &str) -> u64 {
        g.consts(name, || self.vec(name).into_owned())
    }

    /// Whether matrix `name` (or both halves when stored split) exists and
    /// fits in VRAM.
    fn cuda_has_weight(&self, g: &Cuda, name: &str) -> bool {
        if let Ok(m) = self.g.matrix(name) {
            return g.weight(&m).is_some();
        }
        split_fused(name)
            .is_some_and(|(a, b)| self.cuda_has_weight(g, &a) && self.cuda_has_weight(g, &b))
    }

    /// `y = m x` for `t` tokens into a new device buffer, returning `(y, rows)`.
    fn cuda_mm(&self, g: &Cuda, name: &str, x: &DevBuf, t: usize) -> (DevBuf, usize) {
        if self.g.get(name).is_err()
            && let Some((a, b)) = split_fused(name)
        {
            let (ya, ra) = self.cuda_mm(g, &a, x, t);
            let (yb, rb) = self.cuda_mm(g, &b, x, t);
            let y = g.buf(t * (ra + rb) * 4);
            g.launch(
                "cat_rows",
                [(ra + rb).div_ceil(256), t, 1],
                256,
                &[
                    (&ya).into(),
                    (&yb).into(),
                    (&y).into(),
                    ra.into(),
                    rb.into(),
                ],
            );
            return (y, ra + rb);
        }
        let m = self.m(name);
        let w = g.weight(&m).expect("checked in can_run_cuda");
        let y = g.buf(t * m.rows * 4);
        g.mm(&m, w, x.ptr(), None, t, y.ptr(), None);
        (y, m.rows)
    }

    /// Whether every trunk matrix and layer shape fits the CUDA layer kernels,
    /// loading trunk weights to VRAM before mutating any sequence state.
    fn can_run_cuda(&self, g: &Cuda, pos: usize, t: usize) -> bool {
        let c = &self.cfg;
        if c.hidden == 0 || c.hc == 0 || c.lowrank == 0 {
            return false;
        }
        let lin = &c.is_linear[..c.layers];
        if lin.iter().any(|&x| x)
            && (!c.lin_dk.is_multiple_of(32)
                || c.lin_dk > 256
                || c.lin_dv > 1024
                || !(2..=9).contains(&c.conv_k))
        {
            return false;
        }
        if lin.iter().any(|&x| !x)
            && (c.head_dim == 0
                || c.head_dim > 256
                || c.n_kv == 0
                || !c.n_heads.is_multiple_of(c.n_kv)
                || c.rope_dim > c.head_dim)
        {
            return false;
        }
        let ok = |name: &str| self.cuda_has_weight(g, name);
        for l in 0..c.layers {
            let p = format!("blk.{l}");
            for n in [
                "hc_attn_down_inject",
                "hc_attn_up",
                "hc_ffn_down_inject",
                "hc_ffn_up",
                "ffn_gate_inp",
                "ffn_gate_shexp",
                "ffn_up_shexp",
                "ffn_down_shexp",
            ] {
                if !ok(&format!("{p}.{n}.weight")) {
                    return false;
                }
            }
            if c.is_linear[l] {
                for n in ["attn_qkv_gate", "ssm_beta_alpha", "ssm_out"] {
                    if !ok(&format!("{p}.{n}.weight")) {
                        return false;
                    }
                }
            } else {
                for n in ["attn_q", "attn_k", "attn_v", "attn_output"] {
                    if !ok(&format!("{p}.{n}.weight")) {
                        return false;
                    }
                }
                let ratio = c.idx_ratio.get(l).copied().unwrap_or(0);
                if ratio > 0 {
                    if !ok(&format!("{p}.indexer.k_proj.weight")) {
                        return false;
                    }
                    if pos + t > c.idx_budget && !ok(&format!("{p}.indexer.q_proj.weight")) {
                        return false;
                    }
                }
            }
        }
        true
    }

    /// Qwen4 `layers` on the CUDA GPU (without probe or undo). Returns `Ok(None)`
    /// without mutating `st` when any trunk matrix has no kernel or VRAM is short.
    pub(super) fn layers_cuda(
        &self,
        g: &Arc<Cuda>,
        st: &mut State,
        tokens: &[u32],
        hs: &[Vec<f32>],
    ) -> io::Result<Option<Vec<Vec<f32>>>> {
        let t = tokens.len();
        if t == 0 {
            return Ok(Some(vec![]));
        }
        let pos = st.pos;
        if !self.can_run_cuda(g, pos, t) {
            return Ok(None);
        }
        let c = &self.cfg;
        let (d, w, k) = (c.hidden, c.hc * c.hidden, c.top_k);
        let h = g.upload_rows(hs);
        // The next block's normed streams, when the previous layer fused it.
        let mut pre: Option<DevBuf> = None;
        for l in 0..c.layers {
            let p = format!("blk.{l}");
            if let Some(ple) = st.ple[l].as_mut() {
                pre = None;
                let flat = timed("gpu before ple", || g.read(h.ptr(), t * w));
                let mut cur: Vec<Vec<f32>> = flat.chunks(w).map(<[f32]>::to_vec).collect();
                let ys = timed("ple", || self.ple(&p, ple, &cur, tokens, None))?;
                for (hrow, y) in cur.iter_mut().zip(&ys) {
                    hrow.iter_mut().zip(y).for_each(|(a, b)| *a += b);
                }
                let flat: Vec<f32> = cur.into_iter().flatten().collect();
                g.put(h.ptr(), &flat);
            }
            let (xa, dna, dns) = self.hyper_cuda_dev(
                g,
                [
                    &format!("{p}.hc_attn_norm.weight"),
                    &format!("{p}.hc_attn_down_inject.weight"),
                    &format!("{p}.hc_attn_up.weight"),
                ],
                &h,
                t,
                pre.take(),
            );
            let mut deferred_ik: Option<(DevBuf, usize)> = None;
            let y = match &mut st.layers[l] {
                LayerState::Linear { conv, ssm } => {
                    self.deltanet_cuda_dev(g, &p, &xa, t, conv, ssm)
                }
                LayerState::Attn {
                    k: kc,
                    v: vc,
                    idx_raw,
                    idx_blocks,
                } => self.attention_cuda_dev(
                    g,
                    &p,
                    l,
                    &xa,
                    t,
                    pos,
                    kc,
                    vc,
                    idx_raw,
                    idx_blocks,
                    &mut deferred_ik,
                ),
            };
            let normed = self.inject_norm_cuda(
                g,
                &h,
                t,
                InjectCuda::Y(&y),
                &dna,
                dns,
                &format!("{p}.hc_ffn_norm.weight"),
            );
            let (xf, dnf, dfs) = self.hyper_cuda_dev(
                g,
                [
                    &format!("{p}.hc_ffn_norm.weight"),
                    &format!("{p}.hc_ffn_down_inject.weight"),
                    &format!("{p}.hc_ffn_up.weight"),
                ],
                &h,
                t,
                Some(normed),
            );
            let (lg, ne) = self.cuda_mm(g, &format!("{p}.ffn_gate_inp.weight"), &xf, t);
            let lg_host = timed("gpu to router", || g.read(lg.ptr(), t * ne));
            if let Some((ik, ikn)) = deferred_ik.take() {
                self.record_keys_cuda(g, l, &p, &ik, ikn, t, &mut st.layers[l]);
            }
            // Start the shared expert on the GPU while the CPU routes and loads
            // any missing routed experts.
            let (sgate, sff) = self.cuda_mm(g, &format!("{p}.ffn_gate_shexp.weight"), &xf, t);
            let (sup, _) = self.cuda_mm(g, &format!("{p}.ffn_up_shexp.weight"), &xf, t);
            g.glu(Glu::SwiGlu, sgate.ptr(), sup.ptr(), t * sff);
            let (shared, _) = self.cuda_mm(g, &format!("{p}.ffn_down_shexp.weight"), &sgate, t);
            let sgw = self.cuda_v(g, &format!("{p}.ffn_gate_inp_shexp.weight"));
            let sg = g.buf(t * 4);
            g.launch(
                "row_dot",
                [1, t, 1],
                d.next_power_of_two().clamp(32, 1024),
                &[(&xf).into(), sgw.into(), (&sg).into(), d.into()],
            );
            let routes = self.routes(lg_host.chunks(ne));
            let (ids, users) = route_users(&routes);
            let toks: Vec<Vec<usize>> = users
                .iter()
                .map(|u| u.iter().map(|p| p.0).collect())
                .collect();
            let eo = match timed("experts", || {
                g.experts(l, &ids, &self.experts, &toks, xf.ptr(), Glu::SwiGlu, None)
            })? {
                Some(yb) => yb,
                None => {
                    // No kernel or no VRAM room for these experts: run them on the CPU.
                    let xflat = g.read(xf.ptr(), t * d);
                    let xv: Vec<Vec<f32>> = xflat.chunks(d).map(<[f32]>::to_vec).collect();
                    let pending = self.experts.get_pending(l, &ids);
                    let outs = self.run_pending(&pending, &toks, &xv)?;
                    let flat: Vec<f32> = outs.into_iter().flatten().flatten().collect();
                    g.upload(&flat)
                }
            };
            let (mut rows, mut wts) = (vec![0u32; t * k], vec![0.0f32; t * k]);
            let mut r = 0u32;
            for us in &users {
                for &(ti, s) in us {
                    rows[ti * k + s] = r;
                    let (_, ws, wsum) = &routes[ti];
                    wts[ti * k + s] = ws[s] / wsum;
                    r += 1;
                }
            }
            let (rows, wts) = (g.upload(&rows), g.upload(&wts));
            // Fuse the next block's norm, unless its PLE changes the streams first.
            let next = (l + 1 < c.layers && st.ple[l + 1].is_none())
                .then(|| format!("blk.{}.hc_attn_norm.weight", l + 1));
            if let Some(norm) = next {
                pre = Some(self.inject_norm_cuda(
                    g,
                    &h,
                    t,
                    InjectCuda::Moe {
                        e: &eo,
                        row: &rows,
                        wt: &wts,
                        sg: &sg,
                        sh: &shared,
                    },
                    &dnf,
                    dfs,
                    &norm,
                ));
            } else {
                g.launch(
                    "moe_inject",
                    [d.div_ceil(256), t, 1],
                    256,
                    &[
                        (&h).into(),
                        (&eo).into(),
                        (&rows).into(),
                        (&wts).into(),
                        (&sg).into(),
                        (&shared).into(),
                        (&dnf).into(),
                        d.into(),
                        c.hc.into(),
                        c.lowrank.into(),
                        dfs.into(),
                        k.into(),
                    ],
                );
            }
        }
        let flat = timed("gpu to end", || g.read(h.ptr(), t * w));
        let hs: Vec<Vec<f32>> = flat.chunks(w).map(<[f32]>::to_vec).collect();
        st.pos += t;
        Ok(Some(hs))
    }

    /// Logits for each of `hs` through the head named by `names` (norm, down, up);
    /// None when any matrix has no kernel or does not fit in VRAM.
    pub(super) fn head_cuda(
        &self,
        g: &Cuda,
        names: [&str; 3],
        hs: &[Vec<f32>],
        rows: usize,
    ) -> Option<Vec<Vec<f32>>> {
        let t = hs.len();
        if t == 0 {
            return Some(vec![]);
        }
        let c = &self.cfg;
        if c.hidden == 0 || c.hc == 0 || c.lowrank == 0 {
            return None;
        }
        if !self.cuda_has_weight(g, names[1])
            || !self.cuda_has_weight(g, names[2])
            || !self.cuda_has_weight(g, "output.weight")
        {
            return None;
        }
        let h = g.upload_rows(hs);
        let (x, _, _) = self.hyper_cuda_dev(g, names, &h, t, None);
        // A prefix of the rows reads the same VRAM copy of the whole matrix.
        let m = self.m("output.weight");
        let w = g.weight(&m)?;
        let m = m.head_rows(rows);
        let n = m.rows;
        let y = g.buf(t * n * 4);
        g.mm(&m, w, x.ptr(), None, t, y.ptr(), None);
        let flat = g.read(y.ptr(), t * n);
        Some(flat.chunks(n).map(<[f32]>::to_vec).collect())
    }

    /// Hyper-connection mix on device streams `h` (`names` = [norm, down, up]).
    /// Returns `(mixed, dn, dns)`.
    fn hyper_cuda_dev(
        &self,
        g: &Cuda,
        names: [&str; 3],
        h: &DevBuf,
        t: usize,
        pre: Option<DevBuf>,
    ) -> (DevBuf, DevBuf, usize) {
        let c = &self.cfg;
        let (d, hc, lr) = (c.hidden, c.hc, c.lowrank);
        let w = hc * d;
        let normed = pre.unwrap_or_else(|| {
            let nw = self.cuda_v(g, names[0]);
            let normed = g.buf(t * w * 4);
            g.launch(
                "rms_norm",
                [hc, t, 1],
                d.next_power_of_two().clamp(32, 1024),
                &[
                    h.into(),
                    (&normed).into(),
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
            normed
        });
        let (dn, dns) = self.cuda_mm(g, names[1], &normed, t);
        let win = g.buf(t * lr * 4);
        g.launch(
            "hyper_silu",
            [lr.div_ceil(256), t, 1],
            256,
            &[
                (&dn).into(),
                (&win).into(),
                lr.into(),
                dns.into(),
                (hc as f32).into(),
            ],
        );
        let (wm, _) = self.cuda_mm(g, names[2], &win, t);
        let mixed = g.buf(t * d * 4);
        g.launch(
            "hyper_mix",
            [d.div_ceil(256), t, 1],
            256,
            &[
                (&wm).into(),
                (&normed).into(),
                (&mixed).into(),
                d.into(),
                hc.into(),
            ],
        );
        (mixed, dn, dns)
    }

    /// Add a block's output to `h` and return the streams' RMSNorm by `norm`.
    #[allow(clippy::too_many_arguments)]
    fn inject_norm_cuda(
        &self,
        g: &Cuda,
        h: &DevBuf,
        t: usize,
        y: InjectCuda<'_>,
        dn: &DevBuf,
        dns: usize,
        norm: &str,
    ) -> DevBuf {
        let c = &self.cfg;
        let (d, hc) = (c.hidden, c.hc);
        let nw = self.cuda_v(g, norm);
        let normed = g.buf(t * hc * d * 4);
        let (moe, ys, row, wt, sg, sh) = match y {
            InjectCuda::Y(y) => (0u32, y.ptr(), 0u64, 0u64, 0u64, 0u64),
            InjectCuda::Moe { e, row, wt, sg, sh } => {
                (1, e.ptr(), row.ptr(), wt.ptr(), sg.ptr(), sh.ptr())
            }
        };
        g.launch(
            "inject_norm",
            [hc, t, 1],
            d.next_power_of_two().clamp(32, 1024),
            &[
                h.into(),
                ys.into(),
                dn.into(),
                d.into(),
                hc.into(),
                c.lowrank.into(),
                dns.into(),
                nw.into(),
                (&normed).into(),
                c.eps.into(),
                moe.into(),
                row.into(),
                wt.into(),
                sg.into(),
                sh.into(),
                c.top_k.into(),
            ],
        );
        normed
    }

    /// Gated DeltaNet on device input `x`; updates `conv` and `ssm` in VRAM.
    #[allow(clippy::too_many_arguments)]
    fn deltanet_cuda_dev(
        &self,
        g: &Arc<Cuda>,
        p: &str,
        x: &DevBuf,
        t: usize,
        conv: &mut Store,
        ssm: &mut Store,
    ) -> DevBuf {
        let c = &self.cfg;
        let (nk, nv, dk, dv, k) = (c.lin_nk, c.lin_nv, c.lin_dk, c.lin_dv, c.conv_k);
        let cl = 2 * nk * dk + nv * dv;
        let (qkvz, zs) = self.cuda_mm(g, &format!("{p}.attn_qkv_gate.weight"), x, t);
        let (ba, _) = self.cuda_mm(g, &format!("{p}.ssm_beta_alpha.weight"), x, t);
        let co = g.buf(t * cl * 4);
        let cs = conv.cuda_mut(g, 0);
        let ss = ssm.cuda_mut(g, 0);
        let v = |n: &str| self.cuda_v(g, &format!("{p}.{n}"));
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
        g.launch(
            "dn_l2",
            [2 * nk, t, 1],
            dk.next_power_of_two().clamp(32, 1024),
            &[
                (&co).into(),
                nk.into(),
                dk.into(),
                cl.into(),
                qscale.into(),
                c.eps.into(),
            ],
        );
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
            ],
        );
        g.launch(
            "dn_out",
            [nv, t, 1],
            dv.next_power_of_two().clamp(32, 1024),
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
        self.cuda_mm(g, &format!("{p}.ssm_out.weight"), &o, t).0
    }

    /// Record layer `l`'s deferred indexer keys (below the QSA budget) once the
    /// stream has synced at the router.
    #[allow(clippy::too_many_arguments)]
    fn record_keys_cuda(
        &self,
        g: &Cuda,
        l: usize,
        p: &str,
        ik: &DevBuf,
        ikn: usize,
        t: usize,
        ls: &mut LayerState,
    ) {
        if let LayerState::Attn {
            idx_raw,
            idx_blocks,
            ..
        } = ls
        {
            let ratio = self.cfg.idx_ratio.get(l).copied().unwrap_or(0);
            let ikv = g.read(ik.ptr(), t * ikn);
            for kraw in ikv.chunks_exact(ikn) {
                self.index_push(p, ratio, kraw.to_vec(), idx_raw, idx_blocks);
            }
        }
    }

    /// Gated attention with QK norms, partial RoPE and QSA key selection past
    /// the budget. Appends K and V in VRAM without round-tripping through RAM.
    #[allow(clippy::too_many_arguments)]
    fn attention_cuda_dev(
        &self,
        g: &Arc<Cuda>,
        p: &str,
        layer: usize,
        x: &DevBuf,
        t: usize,
        pos: usize,
        kc: &mut Store,
        vc: &mut Store,
        idx_raw: &mut Vec<Vec<f32>>,
        idx_blocks: &mut Vec<Vec<f32>>,
        deferred: &mut Option<(DevBuf, usize)>,
    ) -> DevBuf {
        let c = &self.cfg;
        let (nh, nkv, hd) = (c.n_heads, c.n_kv, c.head_dim);
        let kvdim = nkv * hd;
        let ratio = c.idx_ratio.get(layer).copied().unwrap_or(0);
        let mut sel: Option<(DevBuf, DevBuf)> = None;
        if ratio > 0 {
            if pos + t > c.idx_budget {
                let (ik, ikn) = self.cuda_mm(g, &format!("{p}.indexer.k_proj.weight"), x, t);
                let (iq, iqn) = self.cuda_mm(g, &format!("{p}.indexer.q_proj.weight"), x, t);
                let ikv = timed("gpu before indexer", || g.read(ik.ptr(), t * ikn));
                let iqv = g.read(iq.ptr(), t * iqn);
                let lists = timed("indexer (cpu)", || {
                    let done: Vec<usize> = ikv
                        .chunks_exact(ikn)
                        .map(|kraw| {
                            self.index_push(p, ratio, kraw.to_vec(), idx_raw, idx_blocks);
                            idx_blocks.len()
                        })
                        .collect();
                    let blocks = &*idx_blocks;
                    (0..t)
                        .into_par_iter()
                        .map(|ti| {
                            let q = &iqv[ti * iqn..(ti + 1) * iqn];
                            (
                                self.index_blocks(p, ratio, Some(q), pos + ti, &blocks[..done[ti]]),
                                done[ti],
                            )
                        })
                        .collect::<Vec<_>>()
                });
                let mut sel_v: Vec<u32> = vec![];
                let mut off_v: Vec<u32> = Vec::with_capacity(t + 1);
                for (ti, (chosen, done)) in lists.iter().enumerate() {
                    off_v.push(sel_v.len() as u32);
                    match chosen {
                        None => sel_v.extend(0..(pos + ti + 1) as u32),
                        Some(cs) => {
                            for &j in cs {
                                sel_v.extend((j * ratio) as u32..((j + 1) * ratio) as u32);
                            }
                            sel_v.extend((done * ratio) as u32..(pos + ti + 1) as u32);
                        }
                    }
                }
                off_v.push(sel_v.len() as u32);
                sel = Some((g.upload(&sel_v), g.upload(&off_v)));
            } else {
                // Below the budget the indexer only records keys; read at the router sync.
                *deferred = Some(self.cuda_mm(g, &format!("{p}.indexer.k_proj.weight"), x, t));
            }
        }
        let (qg, _) = self.cuda_mm(g, &format!("{p}.attn_q.weight"), x, t);
        let (ks, _) = self.cuda_mm(g, &format!("{p}.attn_k.weight"), x, t);
        let kp = kc.cuda_append(g, pos * kvdim, t * kvdim);
        let vp = vc.cuda_append(g, pos * kvdim, t * kvdim);
        let vm = self.m(&format!("{p}.attn_v.weight"));
        let vw = g.weight(&vm).expect("checked in can_run_cuda");
        g.mm(
            &vm,
            vw,
            x.ptr(),
            None,
            t,
            vp + 4 * (pos * kvdim) as u64,
            None,
        );
        let q = g.buf(t * nh * hd * 4);
        let qn = self.cuda_v(g, &format!("{p}.attn_q_norm.weight"));
        let kn = self.cuda_v(g, &format!("{p}.attn_k_norm.weight"));
        let rope_block = hd.next_power_of_two().clamp(32, 1024);
        let rope = |src: u64, dst: u64, w: u64, heads: usize, xs: usize, xh: usize, ys: usize| {
            g.launch(
                "norm_rope",
                [heads, t, 1],
                rope_block,
                &[
                    src.into(),
                    dst.into(),
                    w.into(),
                    hd.into(),
                    xs.into(),
                    xh.into(),
                    ys.into(),
                    hd.into(),
                    c.rope_dim.into(),
                    c.rope_theta.into(),
                    pos.into(),
                    c.eps.into(),
                ],
            );
        };
        rope(qg.ptr(), q.ptr(), qn, nh, nh * 2 * hd, 2 * hd, nh * hd);
        rope(
            ks.ptr(),
            kp + 4 * (pos * kvdim) as u64,
            kn,
            nkv,
            kvdim,
            hd,
            kvdim,
        );
        let out = g.buf(t * nh * hd * 4);
        let scale = 1.0 / (hd as f32).sqrt();
        let (sp, op, use_sel) = match &sel {
            Some((s, o)) => (s.ptr(), o.ptr(), 1u32),
            None => (0u64, 0u64, 0u32),
        };
        g.launch(
            "attention",
            [nh, t, 1],
            hd.next_multiple_of(32),
            &[
                (&q).into(),
                kp.into(),
                vp.into(),
                (&qg).into(),
                (&out).into(),
                sp.into(),
                op.into(),
                hd.into(),
                nh.into(),
                nkv.into(),
                pos.into(),
                use_sel.into(),
                scale.into(),
            ],
        );
        // ponytail: single-head-per-block attention; add a flash-attention kernel
        // for long prompt batches if prefill shows it in profiles.
        self.cuda_mm(g, &format!("{p}.attn_output.weight"), &out, t)
            .0
    }
}
