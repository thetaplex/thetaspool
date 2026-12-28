//! Qwen4 layers on the CUDA GPU: streams stay in VRAM across all layers, so a
//! decode token waits for the GPU once per layer at the router (plus PLE layers
//! and, past the QSA budget, the indexer). DeltaNet and KV state stay in their
//! `Store` GPU copies and are copied back to RAM only when read on the CPU.

use super::{
    Blocks, LayerState, Model, PleEmbs, PleState, State, Undo, rms_norm, route, route_users,
    split_fused, timed,
};
use crate::cuda::{Arg, Cuda, DevBuf, Glu};
use crate::kv::Kv;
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

/// Keys a thread block takes when attention splits them (`attention_part`).
const PART_KEYS: usize = 512;

/// What a PLE layer run on the GPU still has to put in the CPU's state: its
/// conv rows (device, after the earlier ones) and each token's history.
struct PleRows {
    rows: DevBuf,
    hist: Vec<Vec<u32>>,
}

/// What takes a CUDA DeltaNet layer back to after one of a batch's tokens: the
/// conv rows before the batch, the batch's inputs (`qkvz`, `zs` wide), and the
/// SSM state after each token but the last (`[token][head][state]`).
pub(super) struct LinUndoCuda {
    conv: DevBuf,
    qkvz: DevBuf,
    zs: usize,
    ssm: DevBuf,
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
            let y = g.scratch(t * (ra + rb) * 4);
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
        let y = g.scratch(t * m.rows * 4);
        g.mm(&m, w, x.ptr(), None, t, y.ptr(), None);
        (y, m.rows)
    }

    /// Whether every matrix and shape of layer `l` (attention, or DeltaNet when
    /// `lin`) fits the CUDA layer kernels, loading its weights to VRAM.
    fn can_run_cuda(&self, g: &Cuda, l: usize, lin: bool, end: usize) -> bool {
        // Asked for every layer of every batch, and the weight lookups add up.
        let key = (l, end <= self.cfg.idx_budget);
        if let Some(&yes) = g.runs.lock().unwrap().get(&key) {
            return yes;
        }
        let yes = self.has_cuda_kernels(g, l, lin, end);
        g.runs.lock().unwrap().insert(key, yes);
        yes
    }

    fn has_cuda_kernels(&self, g: &Cuda, l: usize, lin: bool, end: usize) -> bool {
        let c = &self.cfg;
        if c.hidden == 0 || c.hc == 0 || c.lowrank == 0 {
            return false;
        }
        if lin
            && (!c.lin_dk.is_multiple_of(32)
                || c.lin_dk > 256
                || c.lin_dv > 1024
                || !(2..=9).contains(&c.conv_k))
        {
            return false;
        }
        if !lin
            && (c.head_dim == 0
                || c.head_dim > 256
                || !c.head_dim.is_multiple_of(4)
                || c.n_kv == 0
                || !c.n_heads.is_multiple_of(c.n_kv)
                || c.rope_dim > c.head_dim)
        {
            return false;
        }
        let ok = |name: &str| self.cuda_has_weight(g, name);
        let p = format!("blk.{l}");
        let all = |names: &[&str]| names.iter().all(|n| ok(&format!("{p}.{n}.weight")));
        if !all(&[
            "hc_attn_down_inject",
            "hc_attn_up",
            "hc_ffn_down_inject",
            "hc_ffn_up",
            "ffn_gate_inp",
            "ffn_gate_shexp",
            "ffn_up_shexp",
            "ffn_down_shexp",
        ]) {
            return false;
        }
        if lin {
            return all(&["attn_qkv_gate", "ssm_beta_alpha", "ssm_out"]);
        }
        let ratio = c.idx_ratio.get(l).copied().unwrap_or(0);
        all(&["attn_q", "attn_k", "attn_v", "attn_output"])
            && (ratio == 0
                || all(&["indexer.k_proj"]) && (end <= c.idx_budget || all(&["indexer.q_proj"])))
    }

    /// Qwen4 `layers` on the CUDA GPU (without probe). Returns `Ok(None)`
    /// without mutating `st` when any trunk matrix has no kernel or VRAM is short.
    pub(super) fn layers_cuda(
        &self,
        g: &Arc<Cuda>,
        st: &mut State,
        tokens: &[u32],
        hs: &[Vec<f32>],
        mut undo: Option<&mut Undo>,
        // The caller reads the last token's row only.
        last: bool,
    ) -> io::Result<Option<Vec<Vec<f32>>>> {
        let t = tokens.len();
        if t == 0 {
            return Ok(Some(vec![]));
        }
        let pos = st.pos;
        let c = &self.cfg;
        if !(0..c.layers).all(|l| self.can_run_cuda(g, l, c.is_linear[l], pos + t)) {
            return Ok(None);
        }
        g.batch(t);
        let w = c.hc * c.hidden;
        let h = g.upload_rows(hs);
        if let Some(u) = undo.as_deref_mut() {
            u.cuda = (0..c.layers).map(|_| None).collect();
        }
        // The PLE layers run on the GPU: what they add to the CPU's state is
        // read back with the streams at the end.
        let mut after: Vec<(usize, PleRows)> = vec![];
        // The next block's normed streams, when the previous layer fused it.
        let mut pre: Option<DevBuf> = None;
        // A PLE layer's embeddings depend on the tokens only: all are read on
        // their own threads while the layers before them run.
        let ples: Vec<_> = (0..c.layers)
            .filter_map(|l| Some((l, st.ple[l].as_ref()?.history.clone())))
            .collect();
        std::thread::scope(|scope| -> io::Result<()> {
            let mut ahead: Vec<_> = ples
                .iter()
                .map(|(l, history)| (*l, scope.spawn(|| self.ple_embs(history, tokens))))
                .rev()
                .collect();
            for l in 0..c.layers {
                let p = format!("blk.{l}");
                if let Some(ple) = st.ple[l].as_mut() {
                    pre = None;
                    let rec = undo.as_deref_mut().map(|u| u.ple[l].insert(vec![]));
                    let (of, read) = ahead.pop().expect("one per PLE layer");
                    debug_assert_eq!(of, l);
                    let embs = read.join().expect("PLE thread")?;
                    match self.ple_cuda(g, &p, ple, &h, embs)? {
                        Some(rows) => after.push((l, rows)),
                        None => {
                            let flat = g.read(h.ptr(), t * w);
                            let mut cur: Vec<Vec<f32>> =
                                flat.chunks(w).map(<[f32]>::to_vec).collect();
                            let ys = timed("ple", || -> io::Result<_> {
                                let kv = self.ple_kv(&p, &ple.history, tokens)?;
                                Ok(self.ple_mix(&p, ple, &cur, kv, rec))
                            })?;
                            for (hrow, y) in cur.iter_mut().zip(&ys) {
                                hrow.iter_mut().zip(y).for_each(|(a, b)| *a += b);
                            }
                            let flat: Vec<f32> = cur.into_iter().flatten().collect();
                            g.put(h.ptr(), &flat);
                        }
                    }
                }
                // Fuse the next block's norm, unless its PLE changes the streams first.
                let next = (l + 1 < c.layers && st.ple[l + 1].is_none())
                    .then(|| format!("blk.{}.hc_attn_norm.weight", l + 1));
                let rec = undo.as_deref_mut().map(|u| &mut u.cuda[l]);
                pre = self.block_cuda(g, l, &mut st.layers[l], &h, t, pos, pre, next, rec)?;
            }
            Ok(())
        })?;
        // A long prompt's rows are tens of MB: all of them only for a caller
        // or an MTP block that reads them.
        // The MTP block's catch-up runs on the rows where they are.
        let done = last && self.mtp && t > 16 && self.mtp_catch_up_cuda(g, st, &h, tokens)?;
        let from = if last && (done || !self.mtp) {
            t - 1
        } else {
            0
        };
        let flat = timed("gpu to end", || {
            g.read(h.ptr() + 4 * (from * w) as u64, (t - from) * w)
        });
        let hs: Vec<Vec<f32>> = flat.chunks(w).map(<[f32]>::to_vec).collect();
        for (l, r) in after {
            let ple = st.ple[l].as_mut().expect("a PLE layer");
            let past = ple.conv.len();
            // The state keeps the last `past` rows; only a rewind needs more.
            let keep = if undo.is_some() { t } else { t.min(past) };
            let at = (past + t - keep) * w;
            let new = g.read(r.rows.ptr() + 4 * at as u64, keep * w);
            ple.conv.extend(new.chunks(w).map(<[f32]>::to_vec));
            if let Some(u) = undo.as_deref_mut()
                && let Some(u) = &mut u.ple[l]
            {
                for (i, hist) in r.hist.iter().enumerate() {
                    u.push((hist.clone(), ple.conv[i + 1..i + 1 + past].to_vec()));
                }
            }
            if let Some(h) = r.hist.last() {
                ple.history.clone_from(h);
            }
            ple.conv.drain(..keep);
        }
        st.pos += t;
        Ok(Some(hs))
    }

    /// `mtp_catch_up` for a prompt's rows `h`, without reading them: the MTP
    /// block's state grows in VRAM. False when it has no kernels.
    fn mtp_catch_up_cuda(
        &self,
        g: &Arc<Cuda>,
        st: &mut State,
        h: &DevBuf,
        tokens: &[u32],
    ) -> io::Result<bool> {
        let c = &self.cfg;
        let (l, t, d, w) = (c.layers, tokens.len(), c.hidden, c.hc * c.hidden);
        let p = format!("blk.{l}");
        let eh = format!("{p}.nextn.eh_proj.weight");
        let end = st.mtp.attn_len(self.kvdim()) + t;
        if !self.cuda_has_weight(g, &eh) || !self.can_run_cuda(g, l, false, end) {
            return Ok(false);
        }
        let (lead, from, first) = self.mtp_begin(st, tokens);
        let waited = lead.is_some() as usize;
        let n = (waited + (t - 1).saturating_sub(from)).min(t - first);
        if n == 0 {
            return Ok(true);
        }
        let rows = g.scratch(n * w * 4);
        if let Some(r) = &lead {
            g.put(rows.ptr(), r);
        }
        g.copy_d2d(rows.at(waited * w), h.at(from * w), (n - waited) * w * 4);
        let normed = g.scratch(n * w * 4);
        let name = format!("{p}.nextn.hnorm.weight");
        let hn = g.consts(&name, || self.vec(&name).into_owned());
        g.launch(
            "rms_norm",
            [1, n, 1],
            1024,
            &[
                (&rows).into(),
                (&normed).into(),
                hn.into(),
                w.into(),
                w.into(),
                0u32.into(),
                w.into(),
                0u32.into(),
                w.into(),
                c.eps.into(),
            ],
        );
        let emb = self.m("token_embd.weight");
        let en = self.vec(&format!("{p}.nextn.enorm.weight"));
        let es: Vec<f32> = tokens[first..first + n]
            .par_iter()
            .flat_map_iter(|&t| rms_norm(&emb.row(t as usize), &en, d, c.eps))
            .collect();
        let es = g.upload(&es);
        let ins = g.scratch(n * c.hc * 2 * d * 4);
        g.launch(
            "mtp_cat",
            [(2 * d).div_ceil(256), n * c.hc, 1],
            256,
            &[
                (&es).into(),
                (&normed).into(),
                (&ins).into(),
                d.into(),
                c.hc.into(),
            ],
        );
        // A row per stream in, the streams side by side out.
        let (res, _) = self.cuda_mm(g, &eh, &ins, n * c.hc);
        // Back to the pool before the block asks for its own: what does not
        // fit costs expert slots.
        drop((rows, normed, es, ins));
        let pos = st.mtp.attn_len(self.kvdim());
        self.mtp_cache_cuda(g, &mut st.mtp, &res, n, pos);
        Ok(true)
    }

    /// Both long prompts and accepted drafts need just the attention cache.
    fn mtp_cache_cuda(&self, g: &Arc<Cuda>, ls: &mut LayerState, h: &DevBuf, t: usize, pos: usize) {
        let LayerState::Attn { k, v, .. } = ls else {
            unreachable!()
        };
        let l = self.cfg.layers;
        let p = format!("blk.{l}");
        let (x, _, _) = self.attn_mix_cuda(g, &p, h, t, None);
        let _same = g.same_x(x.ptr());
        let ik = (self.cfg.idx_ratio.get(l).copied().unwrap_or(0) > 0)
            .then(|| self.cuda_mm(g, &format!("{p}.indexer.k_proj.weight"), &x, t));
        self.append_kv_cuda(g, &p, &x, t, pos, k, v);
        if let Some((ik, ikn)) = ik {
            self.record_keys_cuda(g, l, &p, &ik, ikn, t, ls);
        }
    }

    /// One block outside `layers` (the MTP block) on the CUDA GPU; None when it
    /// has no kernel.
    pub(super) fn mtp_cuda(
        &self,
        g: &Arc<Cuda>,
        ls: &mut LayerState,
        hs: &[Vec<f32>],
        pos: usize,
        cache_only: bool,
    ) -> io::Result<Option<Vec<Vec<f32>>>> {
        let (l, t, w) = (self.cfg.layers, hs.len(), self.cfg.hc * self.cfg.hidden);
        if !self.can_run_cuda(g, l, false, pos + t) {
            return Ok(None);
        }
        let h = g.upload_rows(hs);
        if cache_only {
            self.mtp_cache_cuda(g, ls, &h, t, pos);
            return Ok(Some(vec![]));
        }
        self.block_cuda(g, l, ls, &h, t, pos, None, None, None)?;
        let flat = g.read(h.ptr(), t * w);
        Ok(Some(flat.chunks(w).map(<[f32]>::to_vec).collect()))
    }

    /// Take a CUDA DeltaNet layer back to after token `keep - 1` of its batch.
    pub(super) fn rewind_cuda(
        &self,
        g: &Arc<Cuda>,
        u: &LinUndoCuda,
        conv: &mut Store,
        ssm: &mut Store,
        keep: usize,
    ) {
        let taps = self.cfg.conv_k - 1;
        let cl = conv.len() / taps;
        let cs = conv.cuda_mut(g, 0);
        // The conv rows are the last `taps` inputs: of the old rows, then the batch's.
        for j in 0..taps {
            let i = keep + j;
            let src = if i < taps {
                u.conv.at(i * cl)
            } else {
                u.qkvz.at((i - taps) * u.zs)
            };
            g.copy_d2d(cs + (4 * j * cl) as u64, src, cl * 4);
        }
        let n = ssm.len();
        g.copy_d2d(ssm.cuda_mut(g, 0), u.ssm.at((keep - 1) * n), n * 4);
    }

    fn attn_mix_cuda(
        &self,
        g: &Cuda,
        p: &str,
        h: &DevBuf,
        t: usize,
        pre: Option<DevBuf>,
    ) -> (DevBuf, DevBuf, usize) {
        self.hyper_cuda_dev(
            g,
            [
                &format!("{p}.hc_attn_norm.weight"),
                &format!("{p}.hc_attn_down_inject.weight"),
                &format!("{p}.hc_attn_up.weight"),
            ],
            h,
            t,
            pre,
        )
    }

    /// One block on device streams `h` (`t` rows), in place. `next` is the norm
    /// to fuse into the last step, returned as the following block's `pre`.
    #[allow(clippy::too_many_arguments)]
    fn block_cuda(
        &self,
        g: &Arc<Cuda>,
        l: usize,
        ls: &mut LayerState,
        h: &DevBuf,
        t: usize,
        pos: usize,
        pre: Option<DevBuf>,
        next: Option<String>,
        undo: Option<&mut Option<LinUndoCuda>>,
    ) -> io::Result<Option<DevBuf>> {
        let c = &self.cfg;
        let (d, k) = (c.hidden, c.top_k);
        let p = format!("blk.{l}");
        let (xa, dna, dns) = self.attn_mix_cuda(g, &p, h, t, pre);
        let mut deferred_ik: Option<(DevBuf, usize)> = None;
        let y = match ls {
            LayerState::Linear { conv, ssm } => {
                self.deltanet_cuda_dev(g, &p, &xa, t, conv, ssm, undo)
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
            h,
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
            h,
            t,
            Some(normed),
        );
        let (lg, ne) = self.cuda_mm(g, &format!("{p}.ffn_gate_inp.weight"), &xf, t);
        // The router's logits come back on a side stream, so the shared expert
        // runs on the GPU while the CPU waits for them, routes and loads.
        let ahead = g.start_read(lg.ptr(), t * ne);
        // The shared and routed experts all take `xf`.
        let _same = g.same_x(xf.ptr());
        let (sgate, sff) = self.cuda_mm(g, &format!("{p}.ffn_gate_shexp.weight"), &xf, t);
        let (sup, _) = self.cuda_mm(g, &format!("{p}.ffn_up_shexp.weight"), &xf, t);
        g.glu(Glu::SwiGlu, sgate.ptr(), sup.ptr(), t * sff);
        let (shared, _) = self.cuda_mm(g, &format!("{p}.ffn_down_shexp.weight"), &sgate, t);
        let sgw = self.cuda_v(g, &format!("{p}.ffn_gate_inp_shexp.weight"));
        let sg = g.scratch(t * 4);
        g.launch(
            "row_dot",
            [1, t, 1],
            d.next_power_of_two().clamp(32, 1024),
            &[(&xf).into(), sgw.into(), (&sg).into(), d.into()],
        );
        let lg_host = timed("gpu to router", || match ahead {
            true => g.finish_read(t * ne),
            false => g.read(lg.ptr(), t * ne),
        });
        // The routes are known: the copies ahead have had the time that would
        // have been idle. What they did not send follows the rule for misses.
        g.stop_prefetch();
        if let Some((ik, ikn)) = deferred_ik.take() {
            self.record_keys_cuda(g, l, &p, &ik, ikn, t, ls);
        }
        // As `routes`, on all threads for a chunk's many tokens.
        let routes: Vec<_> = lg_host
            .par_chunks(ne)
            .with_min_len(64)
            .map(|lg| route(lg, k))
            .collect();
        let (mut ids, mut users) = route_users(&routes);
        // A reply's CPU experts are copied up after: only when all stay in RAM.
        let split = crate::cuda::split::available()
            && self.experts.is_q4k(l)
            && (self.experts.stays() || t > 16);
        let mut cpu = g.plan_experts(l, &mut ids, &mut users, split);
        let toks: Vec<Vec<usize>> = users
            .iter()
            .map(|u| u.iter().map(|p| p.0).collect())
            .collect();
        // Uploaded before the experts run: a copy between two kernels costs
        // several microseconds of an idle GPU.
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
        let eo = match timed("experts", || {
            g.experts(
                l,
                &ids,
                &self.experts,
                &toks,
                xf.ptr(),
                Glu::SwiGlu,
                None,
                cpu,
            )
        })? {
            Some(yb) => yb,
            None => {
                // No kernel or no VRAM room for these experts: run them on the CPU.
                cpu = 0; // And none to copy up after.
                let xflat = g.read(xf.ptr(), t * d);
                let xv: Vec<Vec<f32>> = xflat.chunks(d).map(<[f32]>::to_vec).collect();
                let pending = self.experts.get_pending(l, &ids);
                let outs = self.run_pending(&pending, &toks, &xv)?;
                let flat: Vec<f32> = outs.into_iter().flatten().flatten().collect();
                g.upload(&flat)
            }
        };
        let out = if let Some(norm) = next {
            Some(self.inject_norm_cuda(
                g,
                h,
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
            ))
        } else {
            g.launch(
                "moe_inject",
                [d.div_ceil(256), t, 1],
                256,
                &[
                    h.into(),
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
            None
        };
        g.copy_later(l, &ids, &self.experts, &toks, cpu)?;
        // A long chunk uses most experts: copy the next layer's while this one
        // computes, until its routes are known.
        if l + 1 < c.layers && t > 16 {
            let split = crate::cuda::split::available() && self.experts.is_q4k(l + 1);
            g.prefetch(l + 1, &self.experts, ids.len(), t * k, split)?;
        }
        Ok(out)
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
        let y = g.scratch(t * n * 4);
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
            let normed = g.scratch(t * w * 4);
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
        let win = g.scratch(t * lr * 4);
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
        let mixed = g.scratch(t * d * 4);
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
        let normed = g.scratch(t * hc * d * 4);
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
        undo: Option<&mut Option<LinUndoCuda>>,
    ) -> DevBuf {
        let c = &self.cfg;
        let (nk, nv, dk, dv, k) = (c.lin_nk, c.lin_nv, c.lin_dk, c.lin_dv, c.conv_k);
        let cl = 2 * nk * dk + nv * dv;
        let (qkvz, zs) = self.cuda_mm(g, &format!("{p}.attn_qkv_gate.weight"), x, t);
        let (ba, _) = self.cuda_mm(g, &format!("{p}.ssm_beta_alpha.weight"), x, t);
        let co = g.scratch(t * cl * 4);
        let cs = conv.cuda_mut(g, 0);
        let ss = ssm.cuda_mut(g, 0);
        // To undo a batch: the conv rows before it, and room for the SSM states.
        let saved = undo.is_some().then(|| {
            let old = g.scratch(conv.len() * 4);
            g.copy_d2d(old.ptr(), cs, conv.len() * 4);
            (old, g.scratch((t - 1) * ssm.len() * 4))
        });
        let v = |n: &str| self.cuda_v(g, &format!("{p}.{n}"));
        // A long chunk (nothing to undo): every token at once, then the state.
        if saved.is_none() && t > 16 {
            g.launch(
                "dn_conv_long",
                [(t * cl).div_ceil(256), 1, 1],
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
            for j in 0..k - 1 {
                g.copy_d2d(
                    cs + (4 * j * cl) as u64,
                    qkvz.at((t + 1 + j - k) * zs),
                    cl * 4,
                );
            }
        } else {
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
        }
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
        let o = g.scratch(t * nv * dv * 4);
        // A long chunk: the rows run from shared memory.
        if saved.is_none() && t > 16 && dk == 128 && dv.is_multiple_of(64) {
            let gb = g.scratch(2 * t * nv * 4);
            g.launch(
                "dn_gates",
                [(t * nv).div_ceil(256), 1, 1],
                256,
                &[
                    (&ba).into(),
                    v("ssm_a").into(),
                    v("ssm_dt.bias").into(),
                    (&gb).into(),
                    nv.into(),
                    t.into(),
                ],
            );
            g.launch(
                "dn_rec_tile",
                [nv * dv / 64, 1, 1],
                256,
                &[
                    (&co).into(),
                    (&gb).into(),
                    ss.into(),
                    (&o).into(),
                    nk.into(),
                    nv.into(),
                    dv.into(),
                    cl.into(),
                    t.into(),
                ],
            );
        } else {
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
                    saved.as_ref().map_or(0, |s| s.1.ptr()).into(),
                ],
            );
        }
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
        let y = self.cuda_mm(g, &format!("{p}.ssm_out.weight"), &o, t).0;
        if let Some((u, (old, states))) = undo.zip(saved) {
            *u = Some(LinUndoCuda {
                conv: old,
                qkvz,
                zs,
                ssm: states,
            });
        }
        y
    }

    /// The PLE mix of `ple_mix` added to the streams `h` on the GPU, reading
    /// nothing back; None when a weight has no kernel.
    fn ple_cuda(
        &self,
        g: &Cuda,
        p: &str,
        st: &PleState,
        h: &DevBuf,
        (hist, embs): PleEmbs,
    ) -> io::Result<Option<PleRows>> {
        let c = &self.cfg;
        let (d, t) = (c.hidden, embs.len());
        let cl = c.hc * d;
        let (key, value) = (
            format!("{p}.ple_key.weight"),
            format!("{p}.ple_value.weight"),
        );
        if !d.is_multiple_of(32)
            || !self.cuda_has_weight(g, &key)
            || !self.cuda_has_weight(g, &value)
        {
            return Ok(None);
        }
        let norm = |name: &str| self.cuda_v(g, &format!("{p}.{name}.weight"));
        let x = g.upload_rows(&embs);
        let _same = g.same_x(x.ptr());
        let (keys, _) = self.cuda_mm(g, &key, &x, t);
        let (values, _) = self.cuda_mm(g, &value, &x, t);
        let past = st.conv.len();
        let gated = g.scratch(t * cl * 4);
        let rows = g.scratch((past + t) * cl * 4);
        let flat: Vec<f32> = st.conv.iter().flatten().copied().collect();
        g.put(rows.ptr(), &flat);
        g.launch(
            "ple_gate",
            [c.hc, t, 1],
            256,
            &[
                h.into(),
                (&keys).into(),
                (&values).into(),
                norm("ple_norm_key").into(),
                norm("ple_norm_query").into(),
                norm("ple_norm_conv").into(),
                (&gated).into(),
                (rows.ptr() + 4 * (past * cl) as u64).into(),
                d.into(),
                c.hc.into(),
                c.eps.into(),
            ],
        );
        g.launch(
            "ple_conv",
            [(t * cl).div_ceil(256), 1, 1],
            256,
            &[
                h.into(),
                (&gated).into(),
                (&rows).into(),
                norm("ple_conv1d").into(),
                cl.into(),
                c.ngram.into(),
                c.ple_conv_k.into(),
                (t * cl).into(),
            ],
        );
        Ok(Some(PleRows { rows, hist }))
    }

    /// Download the deferred indexer keys and finish newly complete blocks.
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

    /// `index_select` for `t` tokens from `pos`, on the GPU: the chosen keys'
    /// positions one token after another, and where each token's begin. How
    /// many there are does not depend on the scores, so nothing is read back.
    #[allow(clippy::too_many_arguments)]
    fn index_select_cuda(
        &self,
        g: &Arc<Cuda>,
        p: &str,
        r: usize,
        x: &DevBuf,
        t: usize,
        pos: usize,
        blocks: &mut Blocks,
    ) -> (DevBuf, DevBuf) {
        let c = &self.cfg;
        let (nh, hd) = (c.idx_heads, c.idx_dim);
        let (iq, _) = self.cuda_mm(g, &format!("{p}.indexer.q_proj.weight"), x, t);
        let q = g.scratch(t * nh * hd * 4);
        let qn = self.cuda_v(g, &format!("{p}.indexer.q_norm.weight"));
        g.launch(
            "norm_rope",
            [nh, t, 1],
            hd.next_power_of_two().clamp(32, 1024),
            &[
                (&iq).into(),
                (&q).into(),
                qn.into(),
                hd.into(),
                (nh * hd).into(),
                hd.into(),
                (nh * hd).into(),
                hd.into(),
                c.rope_dim.into(),
                c.rope_theta.into(),
                pos.into(),
                c.eps.into(),
            ],
        );
        for j in blocks.dev.len() / hd..blocks.keys.len() {
            blocks.dev.extend_from_slice(&blocks.keys[j]);
        }
        let keys = blocks.dev.cuda(g);
        // Per token: its offset, complete blocks, blocks to keep.
        let mut plan = Vec::with_capacity(3 * t);
        let mut off = vec![0u32];
        for ti in 0..t {
            let seen = pos + ti + 1;
            let done = seen / r;
            let k = if seen <= c.idx_budget {
                done
            } else {
                (c.idx_budget / r).min(done)
            };
            plan.extend([off[ti], done as u32, k as u32]);
            off.push(off[ti] + (k * r + seen - done * r) as u32);
        }
        let most = (pos + t) / r;
        let sel = g.scratch(off[t] as usize * 4);
        // Rows a multiple of 4 floats apart: `index_select` loads them by four.
        let most = most.next_multiple_of(4);
        let score = g.scratch(t * most * 4);
        let plan = g.upload(&plan);
        g.launch(
            "index_score",
            [t, most.div_ceil(32), 1],
            1024,
            &[
                (&q).into(),
                keys.into(),
                (&plan).into(),
                (&score).into(),
                nh.into(),
                hd.into(),
                most.into(),
            ],
        );
        g.launch(
            "index_select",
            // A block even with none complete: it lists the tail.
            [most.div_ceil(32).max(1), t, 1],
            32,
            &[
                (&plan).into(),
                (&score).into(),
                (&sel).into(),
                r.into(),
                pos.into(),
                most.into(),
            ],
        );
        (sel, g.upload(&off))
    }

    #[allow(clippy::too_many_arguments)]
    fn append_kv_cuda(
        &self,
        g: &Arc<Cuda>,
        p: &str,
        x: &DevBuf,
        t: usize,
        pos: usize,
        kc: &mut Kv,
        vc: &mut Kv,
    ) -> (u64, u64) {
        let kvdim = self.kvdim();
        let (ks, _) = self.cuda_mm(g, &format!("{p}.attn_k.weight"), x, t);
        let kp = kc.device_mut().cuda_append(g, pos * kvdim, t * kvdim);
        let vp = vc.device_mut().cuda_append(g, pos * kvdim, t * kvdim);
        let vm = self.m(&format!("{p}.attn_v.weight"));
        let vw = g.weight(&vm).expect("checked in can_run_cuda");
        let vs = g.scratch(t * kvdim * 4);
        g.mm(&vm, vw, x.ptr(), None, t, vs.ptr(), None);
        let normed = g.scratch(t * kvdim * 4);
        let kn = self.cuda_v(g, &format!("{p}.attn_k_norm.weight"));
        self.norm_rope_cuda(
            g,
            ks.ptr(),
            normed.ptr(),
            kn,
            self.cfg.n_kv,
            self.cfg.head_dim,
            t,
            pos,
        );
        let at = 2 * (pos * kvdim) as u64;
        g.kv_half([normed.ptr(), kp + at, vs.ptr(), vp + at], t * kvdim);
        (kp, vp)
    }

    #[allow(clippy::too_many_arguments)]
    fn norm_rope_cuda(
        &self,
        g: &Cuda,
        src: u64,
        dst: u64,
        w: u64,
        heads: usize,
        stride: usize,
        t: usize,
        pos: usize,
    ) {
        let c = &self.cfg;
        let hd = c.head_dim;
        g.launch(
            "norm_rope",
            [heads, t, 1],
            hd.next_power_of_two().clamp(32, 1024),
            &[
                src.into(),
                dst.into(),
                w.into(),
                hd.into(),
                (heads * stride).into(),
                stride.into(),
                (heads * hd).into(),
                hd.into(),
                c.rope_dim.into(),
                c.rope_theta.into(),
                pos.into(),
                c.eps.into(),
            ],
        );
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
        kc: &mut Kv,
        vc: &mut Kv,
        idx_raw: &mut Vec<Vec<f32>>,
        idx_blocks: &mut Blocks,
        deferred: &mut Option<(DevBuf, usize)>,
    ) -> DevBuf {
        let c = &self.cfg;
        let (nh, nkv, hd) = (c.n_heads, c.n_kv, c.head_dim);
        let ratio = c.idx_ratio.get(layer).copied().unwrap_or(0);
        let mut sel: Option<(DevBuf, DevBuf)> = None;
        // The indexer and q, k, v all take `x`.
        let _same = g.same_x(x.ptr());
        if ratio > 0 {
            let (ik, ikn) = self.cuda_mm(g, &format!("{p}.indexer.k_proj.weight"), x, t);
            if pos + t > c.idx_budget {
                // Only a token that completes a block changes what there is
                // to choose from: then its key is needed now, else at the
                // router sync.
                if pos % ratio + t >= ratio {
                    let ikv = timed("gpu before indexer", || g.read(ik.ptr(), t * ikn));
                    for kraw in ikv.chunks_exact(ikn) {
                        self.index_push(p, ratio, kraw.to_vec(), idx_raw, idx_blocks);
                    }
                } else {
                    *deferred = Some((ik, ikn));
                }
                sel = Some(self.index_select_cuda(g, p, ratio, x, t, pos, idx_blocks));
            } else {
                // Below the budget the indexer only records keys; read at the router sync.
                *deferred = Some((ik, ikn));
            }
        }

        let (qg, _) = self.cuda_mm(g, &format!("{p}.attn_q.weight"), x, t);
        let (kp, vp) = self.append_kv_cuda(g, p, x, t, pos, kc, vc);
        let q = g.scratch(t * nh * hd * 4);
        let qn = self.cuda_v(g, &format!("{p}.attn_q_norm.weight"));
        self.norm_rope_cuda(g, qg.ptr(), q.ptr(), qn, nh, 2 * hd, t, pos);
        let out = g.scratch(t * nh * hd * 4);
        let scale = 1.0 / (hd as f32).sqrt();
        let (sp, op, use_sel) = match &sel {
            Some((s, o)) => (s.ptr(), o.ptr(), 1u32),
            None => (0u64, 0u64, 0u32),
        };
        // Heads that share a KV head go several to a thread block, to read the
        // keys once for all of them.
        let group = nh / nkv;
        let block = 2 * hd.next_multiple_of(32);
        let mut args: Vec<Arg> = vec![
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
        ];
        // A few tokens (decode, verify) leave most of the GPU idle: split the
        // keys between thread blocks and join their softmaxes. The split
        // depends on the keys only, so verify equals decode.
        let keys = if use_sel == 1 {
            c.idx_budget + ratio
        } else {
            pos + t
        };
        let parts = keys.div_ceil(PART_KEYS);
        if t <= 16 && group.is_multiple_of(2) {
            let part = g.scratch(t * nh * parts * (hd + 2) * 4);
            args[4] = (&part).into();
            args.push(PART_KEYS.into());
            g.launch("attention_part", [nh / 2, t, parts], block, &args);
            g.launch(
                "attention_join",
                [nh, t, 1],
                hd.next_multiple_of(32),
                &[
                    (&part).into(),
                    (&qg).into(),
                    (&out).into(),
                    hd.into(),
                    nh.into(),
                    parts.into(),
                ],
            );
        } else if t > 16 && group == 8 && hd <= 256 && hd.is_multiple_of(32) && g.tensor() {
            // A prompt. With selected keys, a bit a key says which.
            let words = (pos + t).div_ceil(32);
            let mask = sel.as_ref().map(|(s, o)| {
                let mask = g.scratch(t * words * 4);
                g.launch(
                    "sel_mask",
                    [t, 1, 1],
                    256,
                    &[s.into(), o.into(), (&mask).into(), words.into()],
                );
                mask
            });
            g.launch(
                if hd == 256 {
                    "attention_h32"
                } else {
                    "attention_h"
                },
                [nkv, t.div_ceil(16), 1],
                256,
                &[
                    (&q).into(),
                    kp.into(),
                    vp.into(),
                    (&qg).into(),
                    (&out).into(),
                    mask.as_ref().map_or(0, DevBuf::ptr).into(),
                    words.into(),
                    hd.into(),
                    nh.into(),
                    nkv.into(),
                    pos.into(),
                    t.into(),
                    scale.into(),
                ],
            );
        } else {
            let (kernel, heads) = match group.is_multiple_of(4) {
                true => ("attention4", nh / 4),
                false => ("attention", nh),
            };
            g.launch(kernel, [heads, t, 1], block, &args);
        }
        self.cuda_mm(g, &format!("{p}.attn_output.weight"), &out, t)
            .0
    }
}
