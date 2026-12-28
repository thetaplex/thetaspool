//! One block on the Metal GPU. Same maths as the CPU `block`, in two GPU
//! submissions: everything up to the router logits, then (after the CPU picks
//! and loads the routed experts) the experts and their sum into the streams.
//! Attention layers with a QSA indexer wait once more, for the CPU to pick key
//! blocks. Sequence state (`Store`) is shared memory, so the GPU updates it in place.

use super::*;
use crate::kv::Kv;
use crate::metal::{Batch, Buf, Epilogue, Glu, Gpu, Ref, Wrapped};

/// State rows per simdgroup of `dn_rec` (`DN_R` in kernels.metal).
const DN_R: usize = 4;

/// What `inject_norm` adds to the streams: a block's output `Y` (one row per
/// token), or the MoE sum: expert rows `e[row[t*k+s]]` by weights `wt`, plus
/// the shared expert `sh` gated by `sigmoid(sg)`.
enum Inject<'a> {
    Y(&'a Buf),
    Moe {
        e: &'a Buf,
        row: &'a Buf,
        wt: &'a Buf,
        sg: &'a Buf,
        sh: &'a Buf,
    },
}

/// The epilogue form of `act`.
fn glu(act: ops::Act) -> Glu {
    match act {
        ops::Act::SwiGlu => Glu::SwiGlu,
        ops::Act::SwiGluOai { alpha, limit } => Glu::SwiGluOai { alpha, limit },
        ops::Act::Gelu => Glu::Gelu,
        ops::Act::Situ { .. } => unreachable!("runs on the CPU"),
    }
}

/// Causal attention of `t` queries on the GPU with matrix products (`fattn`
/// in kernels.metal): `bufs` are q, K, V, out, sinks, gate; `flags` are
/// (use sinks, use gate).
#[allow(clippy::too_many_arguments)]
pub(crate) fn fattn(
    b: &mut Batch,
    bufs: [crate::metal::Ref; 6],
    hd: usize,
    nh: usize,
    nkv: usize,
    pos: usize,
    t: usize,
    window: usize,
    flags: (bool, bool),
    scale: f32,
) {
    let name = match hd {
        64 => "fattn_64",
        128 => "fattn_128",
        256 => "fattn_256",
        _ => "fattn_512",
    };
    let [q, k, v, out, sinks, gate] = bufs;
    b.call(
        name,
        &[
            q.into(),
            k.into(),
            v.into(),
            out.into(),
            sinks.into(),
            gate.into(),
            nh.into(),
            nkv.into(),
            pos.into(),
            t.into(),
            window.into(),
            (flags.0 as u32).into(),
            (flags.1 as u32).into(),
            scale.into(),
        ],
        [nh, t.div_ceil(8), 1],
        hd / 2,
    );
}

pub(super) enum Few<'a> {
    Gated {
        gate: Ref<'a>,
        selection: Option<[Ref<'a>; 2]>,
    },
    Sinks {
        sinks: Ref<'a>,
        window: usize,
    },
}

/// Short batches with eight query heads per KV head. Split the visible keys
/// across threadgroups, then combine their unnormalised results.
#[allow(clippy::too_many_arguments)]
pub(super) fn attn_few(
    g: &Gpu,
    b: &mut Batch,
    [q, k, v, out]: [Ref; 4],
    mode: Few,
    hd: usize,
    nh: usize,
    nkv: usize,
    pos: usize,
    t: usize,
    scale: f32,
) {
    let (aux, sel, window, use_sink) = match mode {
        Few::Gated { gate, selection } => (gate, selection, 0, false),
        Few::Sinks { sinks, window } => (sinks, None, window, true),
    };
    let [sb, ob] = sel.unwrap_or([q, q]);
    let keys = if window == 0 {
        pos + t
    } else {
        (pos + t).min(window)
    };
    // Chunks of the keys, for enough threadgroups to fill the GPU.
    let chunks = keys.div_ceil(64).min(16);
    let name = match hd {
        64 => "attn_few_64",
        128 => "attn_few_128",
        _ => "attn_few_256",
    };
    let part = g.buf_dirty(t * nh * chunks * hd * 4);
    let ml = g.buf_dirty(t * nh * chunks * 8);
    b.call(
        name,
        &[
            q.into(),
            k.into(),
            v.into(),
            part.at(0).into(),
            ml.at(0).into(),
            sb.into(),
            ob.into(),
            nh.into(),
            nkv.into(),
            scale.into(),
            pos.into(),
            (sel.is_some() as u32).into(),
            chunks.into(),
            window.into(),
        ],
        [nkv, t, chunks],
        hd / 2,
    );
    b.barrier();
    b.call(
        "attn_join",
        &[
            part.at(0).into(),
            ml.at(0).into(),
            aux.into(),
            out.into(),
            hd.into(),
            nh.into(),
            chunks.into(),
            (use_sink as u32).into(),
        ],
        [nh, t, 1],
        hd,
    );
}

/// `y = x` as f16 over `n` values (`narrow` in kernels.metal).
pub(crate) fn narrow(b: &mut Batch, x: crate::metal::Ref, y: crate::metal::Ref, n: usize) {
    b.call(
        "narrow",
        &[x.into(), y.into(), n.into()],
        [n.div_ceil(256), 1, 1],
        256,
    );
}

/// `wt[i] *= s[id[i]]` over `n` slots.
fn scale_weights(b: &mut Batch, wt: &Buf, s: &Wrapped, id: &Buf, n: usize) {
    b.call(
        "scale_weights",
        &[wt.at(0).into(), s.at(0).into(), id.at(0).into(), n.into()],
        [n.div_ceil(256), 1, 1],
        256,
    );
}

/// `g = act(g, u)` over `n` values.
pub(super) fn activation(b: &mut Batch, act: ops::Act, g: &Buf, u: &Buf, n: usize) {
    match act {
        ops::Act::SwiGlu => b.swiglu(g.at(0), u.at(0), n),
        ops::Act::SwiGluOai { alpha, limit } => b.call(
            "swiglu_oai",
            &[
                g.at(0).into(),
                u.at(0).into(),
                n.into(),
                alpha.into(),
                limit.into(),
            ],
            [n.div_ceil(256), 1, 1],
            256,
        ),
        ops::Act::Gelu => b.call(
            "gelu_glu",
            &[g.at(0).into(), u.at(0).into(), n.into()],
            [n.div_ceil(256), 1, 1],
            256,
        ),
        ops::Act::Situ { .. } => unreachable!("runs on the CPU"),
    }
}

/// Experts on their tokens: gate and up products, then `act`, then down
/// products. `users[i]` lists the rows of `x` routed to `experts[i]`. With
/// `bias`, `(ids, [gate, up, down])`: expert `experts[i]` is number `ids[i]`
/// and adds row `ids[i]` of each bias table.
/// Returns the outputs, one row per (expert, user) in that order.
pub(super) fn encode_experts(
    g: &Gpu,
    b: &mut Batch,
    experts: &[Arc<crate::experts::Expert>],
    users: &[Vec<usize>],
    x: &Buf,
    act: ops::Act,
    bias: Option<(&[usize], &[Wrapped; 3])>,
) -> Buf {
    let total: usize = users.iter().map(Vec::len).sum();
    let ff = experts.iter().map(|e| e.proj(0).rows).max().unwrap_or(0);
    let d = experts.first().map_or(0, |e| e.proj(2).rows);
    let mut idx = g.buf(total * 4);
    for (o, &t) in idx.u32s_mut().iter_mut().zip(users.iter().flatten()) {
        *o = t as u32;
    }
    let (gb, ub, yb) = (
        g.buf(total * ff * 4),
        g.buf(total * ff * 4),
        g.buf(total * d * 4),
    );
    // The matrices of a fused dispatch: each expert once, or once per user. The
    // kernel computes as many users for each matrix as the busiest one has, so
    // a few tokens that share few experts cost less one by one.
    let most = users.iter().map(Vec::len).max().unwrap_or(0);
    let single = most <= 4 && total < experts.len() * most.next_power_of_two();
    let (mats, counts): (Vec<usize>, Vec<usize>) = if single {
        let each = users.iter().enumerate();
        each.flat_map(|(k, u)| u.iter().map(move |_| (k, 1)))
            .unzip()
    } else {
        users.iter().map(Vec::len).enumerate().unzip()
    };
    // Bias table rows: expert number per matrix (fused), as a GPU buffer.
    let bid = bias.map(|(ids, _)| {
        let mut s = g.buf(mats.len() * 4);
        s.u32s_mut()
            .iter_mut()
            .zip(&mats)
            .for_each(|(o, &k)| *o = ids[k] as u32);
        s
    });
    let activate = |b: &mut Batch| {
        b.barrier();
        activation(b, act, &gb, &ub, total * ff);
        b.barrier();
    };
    let ws: Vec<&[Wrapped; 3]> = experts
        .iter()
        .map(|e| timed("expert wrap", || g.wrap_expert(e)))
        .collect();
    // One dispatch per projection for all experts, which needs them to share
    // each projection's type and shape.
    let fused = (0..3).all(|i| {
        let m0 = experts[0].proj(i);
        experts.iter().all(|e| {
            let m = e.proj(i);
            (m.ty, m.rows, m.cols) == (m0.ty, m0.rows, m0.cols)
        })
    });
    if fused {
        let pick = |i: usize| mats.iter().map(|&k| &ws[k][i]).collect::<Vec<_>>();
        let m = |i: usize| experts[0].proj(i);
        let tb = |i: usize| bias.map(|(_, w)| (w[i].at(0), bid.as_ref().unwrap().at(0)));
        let xi = Some(idx.at(0));
        b.matmul_id_bias(&m(0), &pick(0), &counts, x.at(0), xi, gb.at(0), tb(0));
        b.matmul_id_bias(&m(1), &pick(1), &counts, x.at(0), xi, ub.at(0), tb(1));
        activate(b);
        b.matmul_id_bias(&m(2), &pick(2), &counts, gb.at(0), None, yb.at(0), tb(2));
        return yb;
    }
    // Expert `k`'s row of bias table `i` (`n` wide).
    let row = |i: usize, k: usize, n: usize| bias.map(|(ids, w)| w[i].at(ids[k] * n));
    let mut o = 0;
    for (k, ((e, w), us)) in experts.iter().zip(&ws).zip(users).enumerate() {
        let xi = Some(idx.at(o));
        let n = us.len();
        b.matmul_bias(
            &e.proj(0),
            &w[0],
            x.at(0),
            xi,
            n,
            gb.at(o * ff),
            row(0, k, ff),
        );
        b.matmul_bias(
            &e.proj(1),
            &w[1],
            x.at(0),
            xi,
            n,
            ub.at(o * ff),
            row(1, k, ff),
        );
        o += n;
    }
    activate(b);
    let mut o = 0;
    for (k, ((e, w), us)) in experts.iter().zip(&ws).zip(users).enumerate() {
        let n = us.len();
        b.matmul_bias(
            &e.proj(2),
            &w[2],
            gb.at(o * ff),
            None,
            n,
            yb.at(o * d),
            row(2, k, d),
        );
        o += n;
    }
    yb
}

/// `block_a`'s results that `block_b` needs.
struct Pending {
    t: usize,
    /// The QSA indexer's key projections, recorded after the sync.
    index_keys: Option<Buf>,
    lg: Buf,
    xf: Buf,
    dnf: Buf,
    dfs: usize,
    /// Shared expert: gate and up products (block_a), and the output buffer
    /// that `shared_swiglu` and `shared_down` fill.
    sgate: Buf,
    sup: Buf,
    shared: Buf,
    /// DeltaNet conv rows and SSM states per token, for undo.
    conv_hist: Option<(Buf, Buf)>,
}

fn groups(n: usize) -> usize {
    n.div_ceil(256)
}

impl Model {
    /// A matrix of the model and its GPU buffer.
    fn gm(&self, g: &Gpu, name: &str) -> (QMatrix<'_>, Wrapped) {
        let m = self.m(name);
        let w = g.weight(&m);
        (m, w)
    }

    /// A small f32 tensor on the GPU, copied once.
    pub(super) fn gv(&self, g: &Gpu, name: &str) -> Wrapped {
        g.consts(name, || self.vec(name).into_owned())
    }

    /// Row count of a matrix, summing its parts when stored split.
    fn mat_rows(&self, name: &str) -> usize {
        if self.g.get(name).is_err()
            && let Some((a, b)) = split_fused(name)
        {
            return self.mat_rows(&a) + self.mat_rows(&b);
        }
        self.m(name).rows
    }

    /// `y = m x` for `t` tokens into a new buffer.
    fn gmm(&self, g: &Gpu, b: &mut Batch, name: &str, x: &Buf, t: usize) -> Buf {
        if self.g.get(name).is_err()
            && let Some((a, b_name)) = split_fused(name)
        {
            let ya = self.gmm(g, b, &a, x, t);
            let yb = self.gmm(g, b, &b_name, x, t);
            let (ra, rb) = (self.mat_rows(&a), self.mat_rows(&b_name));
            let y = g.buf(t * (ra + rb) * 4);
            b.barrier();
            b.call(
                "cat_rows",
                &[
                    ya.at(0).into(),
                    yb.at(0).into(),
                    y.at(0).into(),
                    ra.into(),
                    rb.into(),
                ],
                [groups(ra + rb), t, 1],
                256,
            );
            return y;
        }
        let (m, w) = self.gm(g, name);
        let y = g.buf(t * m.rows * 4);
        if g.supports(&m) {
            b.matmul(&m, &w, x.at(0), None, t, y.at(0));
            y
        } else {
            panic!("{name}: {:?} has no GPU kernel", m.ty)
        }
    }

    /// Routed experts when every expert is resident and has a GPU kernel:
    /// top-k of router logits `lg` is picked on the GPU, so the CPU need not
    /// wait. Past 4 tokens the users are grouped by expert on the GPU and the
    /// experts run as tiled products. Returns the outputs (one row per (token,
    /// slot)), their rows (`t*k + s`) and routing weights; else None. With
    /// `scale` (one f32 per expert), each weight is times its expert's.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn experts_resident(
        &self,
        g: &Gpu,
        b: &mut Batch,
        layer: usize,
        x: &Buf,
        lg: &Buf,
        t: usize,
        act: ops::Act,
        bias: Option<&[Wrapped; 3]>,
        scale: Option<&Wrapped>,
        side: &mut dyn FnMut(&mut Batch, usize),
    ) -> io::Result<Option<(Buf, Buf, Buf)>> {
        let c = &self.cfg;
        let (e_n, k) = (c.n_experts, c.top_k);
        // While `layer` loads, the routed path waits only for the experts chosen.
        if k > 16 || e_n > 512 || !self.experts.holds_all() || self.experts.loading(layer) {
            return Ok(None);
        }
        let all: Vec<usize> = (0..e_n).collect();
        let experts = self.experts.get(layer, &all)?;
        if !experts
            .iter()
            .all(|e| (0..3).all(|i| g.supports(&e.proj(i))))
        {
            return Ok(None);
        }
        let ws: Vec<&[Wrapped; 3]> = experts.iter().map(|e| g.wrap_expert(e)).collect();
        let tabs = g.expert_tables(layer, &ws);
        for w in ws.iter().flat_map(|w| w.iter()) {
            b.reads(w);
        }
        let n = t * k;
        if t > 4 {
            let r = self.experts_grouped(g, b, &experts, &tabs, x, lg, t, act, bias, scale, side);
            b.keep(Box::new((experts, tabs)));
            return Ok(Some(r));
        }
        let sel = [g.buf(n * 8), g.buf(n * 8), g.buf(n * 8)];
        let (bid, idx, off, wt) = (g.buf(n * 4), g.buf(n * 4), g.buf(n * 4 + 4), g.buf(n * 4));
        b.call(
            "route_topk",
            &[
                lg.at(0).into(),
                e_n.into(),
                k.into(),
                t.into(),
                tabs[0].at(0).into(),
                tabs[1].at(0).into(),
                tabs[2].at(0).into(),
                sel[0].at(0).into(),
                sel[1].at(0).into(),
                sel[2].at(0).into(),
                bid.at(0).into(),
                idx.at(0).into(),
                off.at(0).into(),
                wt.at(0).into(),
            ],
            [t, 1, 1],
            32,
        );
        side(b, 0);
        let p = |i: usize| experts[0].proj(i);
        let (ff, d) = (p(0).rows, p(2).rows);
        let tb = |i: usize| bias.map(|b| (b[i].at(0), bid.at(0)));
        let (gb, yb) = (g.buf(n * ff * 4), g.buf(n * d * 4));
        let (xi, o) = (Some(idx.at(0)), off.at(0));
        b.barrier();
        if let Some(s) = scale {
            scale_weights(b, &wt, s, &bid, n);
        }
        // Gate and up in one product, activated on the way out.
        let epi = Epilogue {
            glu: Some((sel[1].at(0), bias.map(|b| b[1].at(0)), glu(act))),
            ..Default::default()
        };
        b.matmul_id_tab(
            &p(0),
            sel[0].at(0),
            o,
            n,
            1,
            x.at(0),
            xi,
            gb.at(0),
            tb(0),
            epi,
        );
        side(b, 1);
        side(b, 2);
        b.barrier();
        let e = Epilogue::default();
        b.matmul_id_tab(
            &p(2),
            sel[2].at(0),
            o,
            n,
            1,
            gb.at(0),
            None,
            yb.at(0),
            tb(2),
            e,
        );
        side(b, 3);
        b.barrier();
        let mut rows = g.buf(n * 4);
        rows.u32s_mut()
            .iter_mut()
            .enumerate()
            .for_each(|(i, r)| *r = i as u32);
        b.keep(Box::new((experts, tabs, sel, (bid, idx, off), gb)));
        Ok(Some((yb, rows, wt)))
    }

    /// `experts_resident` for a batch: users grouped by expert on the GPU,
    /// then one tiled product per projection. `tabs` hold every expert's
    /// gate, up and down addresses.
    #[allow(clippy::too_many_arguments)]
    fn experts_grouped(
        &self,
        g: &Gpu,
        b: &mut Batch,
        experts: &[Arc<crate::experts::Expert>],
        tabs: &[Buf; 3],
        x: &Buf,
        lg: &Buf,
        t: usize,
        act: ops::Act,
        bias: Option<&[Wrapped; 3]>,
        scale: Option<&Wrapped>,
        side: &mut dyn FnMut(&mut Batch, usize),
    ) -> (Buf, Buf, Buf) {
        let c = &self.cfg;
        let (e_n, k, n) = (c.n_experts, c.top_k, t * c.top_k);
        // 32-user tiles; an expert's last 16 or fewer users take a 16-user tile.
        let nt = 32;
        let bound = n / nt + e_n;
        let (eid, wt, idx, rows) = (g.buf(n * 4), g.buf(n * 4), g.buf(n * 4), g.buf(n * 4));
        let mut cnt = g.buf(e_n * 4);
        cnt.u32s_mut()[..e_n].fill(0);
        let (off, cur, tiles) = (g.buf(e_n * 4 + 4), g.buf(e_n * 4), g.buf(bound * 8));
        let tiles16 = g.buf(e_n * 8);
        let mut bid = g.buf(e_n * 4);
        bid.u32s_mut()
            .iter_mut()
            .enumerate()
            .for_each(|(i, o)| *o = i as u32);
        b.call(
            "route_group",
            &[
                lg.at(0).into(),
                e_n.into(),
                k.into(),
                eid.at(0).into(),
                wt.at(0).into(),
                cnt.at(0).into(),
            ],
            [t, 1, 1],
            32,
        );
        side(b, 0);
        b.barrier();
        if let Some(s) = scale {
            scale_weights(b, &wt, s, &eid, n);
        }
        b.call(
            "route_scan",
            &[
                cnt.at(0).into(),
                e_n.into(),
                nt.into(),
                bound.into(),
                off.at(0).into(),
                cur.at(0).into(),
                tiles.at(0).into(),
                tiles16.at(0).into(),
            ],
            [1, 1, 1],
            1,
        );
        b.barrier();
        b.call(
            "route_scatter",
            &[
                eid.at(0).into(),
                k.into(),
                n.into(),
                cur.at(0).into(),
                idx.at(0).into(),
                rows.at(0).into(),
            ],
            [n.div_ceil(256), 1, 1],
            256,
        );
        b.barrier();
        let p = |i: usize| experts[0].proj(i);
        let (ff, d) = (p(0).rows, p(2).rows);
        let (gb, ub, yb) = (g.buf(n * ff * 4), g.buf(n * ff * 4), g.buf(n * d * 4));
        let tb = |i: usize| bias.map(|w| (w[i].at(0), bid.at(0)));
        // Each product over both tile lists.
        let mm = |b: &mut Batch, i: usize, x: &Buf, xi: Option<_>, y: &Buf| {
            let (o, t) = (off.at(0), tabs[i].at(0));
            b.matmul_tiles(
                &p(i),
                t,
                o,
                tiles.at(0),
                bound,
                nt,
                x.at(0),
                xi,
                y.at(0),
                tb(i),
            );
            b.matmul_tiles(
                &p(i),
                t,
                o,
                tiles16.at(0),
                e_n,
                16,
                x.at(0),
                xi,
                y.at(0),
                tb(i),
            );
        };
        let xi = Some(idx.at(0));
        mm(b, 0, x, xi, &gb);
        mm(b, 1, x, xi, &ub);
        side(b, 1);
        side(b, 2);
        b.barrier();
        activation(b, act, &gb, &ub, n * ff);
        b.barrier();
        mm(b, 2, &gb, None, &yb);
        side(b, 3);
        b.barrier();
        b.keep(Box::new((
            eid, idx, cnt, off, cur, tiles, tiles16, bid, gb, ub,
        )));
        (yb, rows, wt)
    }

    /// The MTP block: `eh_proj` of `ins` (one row per token and stream), the
    /// block, and with `rows` the draft logits of that many tokens. One
    /// submission when the block's experts are all resident.
    pub(super) fn mtp_gpu(
        &self,
        g: &Gpu,
        kv: &mut LayerState,
        ins: &[Vec<f32>],
        rows: Option<usize>,
    ) -> io::Result<MtpOut> {
        let c = &self.cfg;
        let (l, w, t) = (c.layers, c.hc * c.hidden, ins.len() / c.hc);
        let p = format!("blk.{l}");
        let pos = kv.attn_len(self.kvdim());
        let x = g.upload(ins);
        let mut b = g.batch();
        let name = format!("{p}.nextn.eh_proj.weight");
        let h = self.gmm(g, &mut b, &name, &x, ins.len());
        b.barrier();
        if rows.is_none() {
            // Catch-up needs only the cache. The next pair starts from a trunk
            // output, so neither attention scores nor expert outputs are used.
            let LayerState::Attn { k, v, .. } = kv else {
                unreachable!()
            };
            let (xa, _, _) = self.hyper_gpu(g, &mut b, &p, "attn", &h, t, None);
            b.barrier();
            let ik = (c.idx_ratio.get(l).copied().unwrap_or(0) > 0)
                .then(|| self.gmm(g, &mut b, &format!("{p}.indexer.k_proj.weight"), &xa, t));
            self.append_kv_gpu(g, &mut b, &p, &xa, t, pos, k, v);
            timed("mtp", || b.run());
            if let Some(ik) = ik {
                self.record_keys(l, &ik, t, kv);
            }
            return Ok((vec![], None));
        }
        let mut pend = self.block_a(g, &mut b, l, &p, kv, &h, t, pos, false, None);
        let resident = self
            .block_b_resident(g, &mut b, l, &p, &pend, &h, None)?
            .is_some();
        let mut keys = None;
        if resident {
            keys = pend.index_keys.take();
            b.keep(Box::new(pend));
        } else {
            b.sync();
            self.block_b(g, &mut b, l, &p, pend, kv, &h, None, None, false)?;
        }
        let y = rows.map(|rows| {
            let names = ["norm", "down", "up"].map(|n| format!("{p}.nextn.hc_head_{n}.weight"));
            let names = [&*names[0], &*names[1], &*names[2]];
            b.barrier();
            self.head_record(g, &mut b, names, &h, t, rows)
        });
        timed("mtp", || b.run());
        if let Some(ik) = keys {
            self.record_keys(l, &ik, t, kv);
        }
        let rows_of = |x: &Buf, n: usize| -> Vec<Vec<f32>> {
            x.f32s()[..t * n].chunks(n).map(<[f32]>::to_vec).collect()
        };
        let logits = y.map(|(y, n)| rows_of(&y, n));
        Ok((rows_of(&h, w), logits))
    }

    /// `layers` on the GPU: the streams stay in GPU memory, and each layer
    /// waits for the GPU once, at its router (plus the PLE layer and, past the
    /// QSA budget, the indexer). Returns the final streams.
    pub(super) fn layers_gpu(
        &self,
        g: &Gpu,
        st: &mut State,
        tokens: &[u32],
        hs: Vec<Vec<f32>>,
        mut probe: Option<Probe>,
        mut undo: Option<&mut Undo>,
    ) -> io::Result<Vec<Vec<f32>>> {
        let c = &self.cfg;
        let (t, w) = (tokens.len(), c.hc * c.hidden);
        let pos = st.pos;
        let mut h = g.upload(&hs);
        drop(hs);
        // Experts are read ahead of the router, when not all stay. Every such
        // pass keeps its last token's router inputs.
        let early = self.early.on && probe.is_none() && !self.experts.holds_all();
        let mut inputs: &mut [Vec<f32>] = &mut [];
        if early {
            self.experts.mark_pass();
            if t <= SMALL_PASS {
                // Its thread count is for the CPU path only.
                self.early.begin_pass();
            }
            inputs = st.routed.begin(pos, c.layers);
        }
        // A prompt's, not a pass that verifies drafts.
        let prompt = early && t > SMALL_PASS && undo.is_none();
        let mut b = g.batch();
        let (mut late, mut late_keys) = (vec![], vec![]);
        // The next block's normed streams, when the last step made them.
        let mut pre: Option<Buf> = None;
        std::thread::scope(|sc| -> io::Result<()> {
            // The n-gram reads of PLE layers run on the CPU while the GPU runs
            // the layers before them.
            let mut ple_embs: Vec<_> = st
                .ple
                .iter()
                .map(|s| {
                    s.as_ref().map(|s| {
                        let hist = s.history.clone();
                        sc.spawn(move || self.ple_embs(&hist, tokens))
                    })
                })
                .collect();
            for l in 0..c.layers {
                let p = format!("blk.{l}");
                if let Some(ple) = st.ple[l].as_mut() {
                    pre = None;
                    let (hist, embs) = timed("ple join", || {
                        ple_embs
                            .get_mut(l)
                            .and_then(Option::take)
                            .unwrap()
                            .join()
                            .unwrap()
                    })?;
                    // Keys and values on the GPU, with the layers before.
                    let e = g.upload(&embs);
                    let kb = self.gmm(g, &mut b, &format!("{p}.ple_key.weight"), &e, t);
                    let vb = self.gmm(g, &mut b, &format!("{p}.ple_value.weight"), &e, t);
                    timed("gpu before ple", || b.sync());
                    let rows = |x: &Buf| -> Vec<Vec<f32>> {
                        let n = x.f32s().len() / t;
                        x.f32s()[..t * n].chunks(n).map(<[f32]>::to_vec).collect()
                    };
                    let kv = (hist, rows(&kb), rows(&vb));
                    let rec = undo.as_deref_mut().map(|u| u.ple[l].insert(vec![]));
                    let cur: Vec<Vec<f32>> =
                        h.f32s()[..t * w].chunks(w).map(<[f32]>::to_vec).collect();
                    let ys = timed("ple", || self.ple_mix(&p, ple, &cur, kv, rec));
                    for (hrow, y) in h.f32s_mut().chunks_mut(w).zip(&ys) {
                        hrow.iter_mut().zip(y).for_each(|(a, b)| *a += b);
                    }
                }
                let want = undo.is_some() && c.is_linear[l];
                let pend = timed("block_a (cpu)", || {
                    self.block_a(
                        g,
                        &mut b,
                        l,
                        &p,
                        &mut st.layers[l],
                        &h,
                        t,
                        pos,
                        want,
                        pre.take(),
                    )
                });
                let mut pend = pend;
                // Fuse the next block's norm, unless its PLE changes the streams first.
                let next = (l + 1 < c.layers && st.ple[l + 1].is_none())
                    .then(|| format!("blk.{}.hc_attn_norm.weight", l + 1));
                let res = if probe.is_none() {
                    self.block_b_resident(g, &mut b, l, &p, &pend, &h, next.as_deref())?
                } else {
                    None
                };
                if let Some(normed) = res {
                    pre = normed;
                    // Conv history for undo and indexer keys are read once the
                    // batch has run.
                    if let Some(ch) = pend.conv_hist.take() {
                        late.push((l, ch));
                    }
                    if let Some(ik) = pend.index_keys.take() {
                        late_keys.push((l, ik));
                    }
                    b.keep(Box::new(pend));
                    b.flush();
                    continue;
                }
                timed("gpu to router", || b.sync());
                let lin = undo
                    .as_deref_mut()
                    .filter(|_| c.is_linear[l])
                    .map(|u| u.lin[l].insert(Default::default()));
                timed("block_b (cpu)", || {
                    let inputs = early.then_some(&mut *inputs);
                    let ls = &mut st.layers[l];
                    self.block_b(g, &mut b, l, &p, pend, ls, &h, lin, inputs, prompt)
                })?;
                // Let the GPU start on the experts while the next layer is recorded.
                b.flush();
                if let Some(f) = probe.as_mut() {
                    b.sync();
                    h.f32s()[..t * w].chunks(w).for_each(|r| f(l, r));
                }
            }
            Ok(())
        })?;
        timed("gpu to end", || b.run());
        for (l, ik) in late_keys {
            self.record_keys(l, &ik, t, &mut st.layers[l]);
        }
        if let Some(u) = undo {
            for (l, ch) in late {
                u.lin[l] = Some((Saved::Gpu(ch.0), Saved::Gpu(ch.1)));
            }
        }
        let hs: Vec<Vec<f32>> = h.f32s()[..t * w].chunks(w).map(<[f32]>::to_vec).collect();
        st.pos += t;
        if early {
            st.routed.end(st.pos);
        }
        Ok(hs)
    }

    /// A block up to its router logits.
    #[allow(clippy::too_many_arguments)]
    fn block_a(
        &self,
        g: &Gpu,
        b: &mut Batch,
        l: usize,
        p: &str,
        ls: &mut LayerState,
        h: &Buf,
        t: usize,
        pos: usize,
        want_undo: bool,
        pre: Option<Buf>,
    ) -> Pending {
        let (xa, dna, dns) = self.hyper_gpu(g, b, p, "attn", h, t, pre);
        b.flush();
        let mut conv_hist = None;
        let mut index_keys = None;
        let y = match ls {
            LayerState::Linear { conv, ssm } => {
                let (y, ch, hist) = self.deltanet_gpu(g, b, p, &xa, t, conv, ssm, want_undo);
                conv_hist = Some((ch, hist));
                y
            }
            LayerState::Attn {
                k,
                v,
                idx_raw,
                idx_blocks,
            } => self.attention_gpu(
                g,
                b,
                p,
                l,
                &xa,
                t,
                pos,
                k,
                v,
                idx_raw,
                idx_blocks,
                &mut index_keys,
            ),
        };
        b.flush();
        let normed = self.inject_norm(
            g,
            b,
            h,
            t,
            Inject::Y(&y),
            &dna,
            dns,
            &format!("{p}.hc_ffn_norm.weight"),
        );
        b.barrier();
        let (xf, dnf, dfs) = self.hyper_gpu(g, b, p, "ffn", h, t, Some(normed));
        b.barrier();
        let lg = self.gmm(g, b, &format!("{p}.ffn_gate_inp.weight"), &xf, t);
        let sgate = self.gmm(g, b, &format!("{p}.ffn_gate_shexp.weight"), &xf, t);
        let sup = self.gmm(g, b, &format!("{p}.ffn_up_shexp.weight"), &xf, t);
        let (dm, _) = self.gm(g, &format!("{p}.ffn_down_shexp.weight"));
        let shared = g.buf(t * dm.rows * 4);
        Pending {
            sgate,
            sup,
            t,
            index_keys,
            lg,
            xf,
            dnf,
            dfs,
            shared,
            conv_hist,
        }
    }

    /// After `block_a`'s work has run: route, load the experts, and record
    /// them and the sum into the streams `h`. `inputs` (router inputs per
    /// layer, see `early::Inputs`): in a pass that may read ahead. `prompt`: a
    /// prompt's, which guesses the next layer's experts from this one's inputs.
    #[allow(clippy::too_many_arguments)]
    fn block_b(
        &self,
        g: &Gpu,
        b: &mut Batch,
        l: usize,
        p: &str,
        mut pend: Pending,
        ls: &mut LayerState,
        h: &Buf,
        lin: Option<&mut LinUndo>,
        inputs: Option<&mut [Vec<f32>]>,
        prompt: bool,
    ) -> io::Result<()> {
        let c = &self.cfg;
        let (d, hc, lr, t) = (c.hidden, c.hc, c.lowrank, pend.t);
        if let Some(ik) = &pend.index_keys {
            self.record_keys(l, ik, t, ls);
        }
        if let (Some(u), Some(ch)) = (lin, pend.conv_hist.take()) {
            *u = (Saved::Gpu(ch.0), Saved::Gpu(ch.1));
        }
        self.shared_swiglu(b, &pend);
        b.barrier();
        self.shared_down(g, b, p, &pend);
        let ne = c.n_experts;
        let routes = self.routes(pend.lg.f32s()[..t * ne].chunks(ne));
        let xs = &pend.xf.f32s()[..t * d];
        let (experts, users) = match inputs {
            Some(inputs) if t <= SMALL_PASS || prompt => {
                let (uniq, users) = route_users(&routes);
                let (pending, slow) = self.experts.get_routed(l, &uniq);
                self.experts.chosen(l, &uniq, &users);
                // After the requested reads, the guess for the next layer.
                if prompt {
                    if l + 1 < c.layers {
                        self.guess_prompt(l + 1, xs);
                    }
                } else {
                    self.early.note(slow);
                }
                if !prompt && l + 1 < c.layers && self.early.active() {
                    self.read_ahead(l + 1, || {
                        xs.chunks(d).map(|x| early::drift(inputs, l, x)).collect()
                    });
                }
                // Only now: the guess read the previous token's input here.
                inputs[l] = xs[(t - 1) * d..].to_vec();
                (wait_experts(pending)?, users)
            }
            inputs => {
                if let Some(inputs) = inputs {
                    inputs[l] = xs[(t - 1) * d..].to_vec();
                }
                self.route_experts(l, &routes)?
            }
        };
        let sgw = self.vec(&format!("{p}.ffn_gate_inp_shexp.weight"));
        let mut sg = g.buf(t * 4);
        for (o, x) in sg.f32s_mut().iter_mut().zip(xs.chunks(d)) {
            *o = dot(&sgw, x);
        }
        // Row of each (token, slot) output, and its normalised weight.
        let k = c.top_k;
        let (mut rows, mut wt) = (g.buf(t * k * 4), g.buf(t * k * 4));
        let mut r = 0;
        for us in &users {
            for &(ti, s) in us {
                rows.u32s_mut()[ti * k + s] = r;
                let (_, ws, wsum) = &routes[ti];
                wt.f32s_mut()[ti * k + s] = ws[s] / wsum;
                r += 1;
            }
        }
        let toks: Vec<Vec<usize>> = users
            .iter()
            .map(|u| u.iter().map(|p| p.0).collect())
            .collect();
        let supported = experts
            .iter()
            .all(|e| (0..3).all(|i| g.supports(&e.proj(i))));
        let eo = if supported {
            encode_experts(g, b, &experts, &toks, &pend.xf, ops::Act::SwiGlu, None)
        } else {
            let xv: Vec<Vec<f32>> = xs.chunks(d).map(<[f32]>::to_vec).collect();
            let outs = self.run_experts(&experts, &toks, &xv);
            g.upload(&outs.into_iter().flatten().collect::<Vec<_>>())
        };
        b.barrier();
        b.call(
            "moe_inject",
            &[
                h.at(0).into(),
                eo.at(0).into(),
                rows.at(0).into(),
                wt.at(0).into(),
                sg.at(0).into(),
                pend.shared.at(0).into(),
                pend.dnf.at(0).into(),
                d.into(),
                hc.into(),
                lr.into(),
                pend.dfs.into(),
                k.into(),
            ],
            [groups(d), t, 1],
            256,
        );
        b.barrier();
        // Experts stay alive (and wrapped) until this batch has run.
        b.keep(Box::new(experts));
        Ok(())
    }

    /// Record deferred indexer keys after the GPU has run.
    fn record_keys(&self, l: usize, ik: &Buf, t: usize, ls: &mut LayerState) {
        if let LayerState::Attn {
            idx_raw,
            idx_blocks,
            ..
        } = ls
        {
            let ratio = self.cfg.idx_ratio.get(l).copied().unwrap_or(0);
            let p = format!("blk.{l}");
            // Catch-up only writes keys, even past the selection budget.
            for row in ik.f32s().chunks_exact(ik.f32s().len() / t) {
                self.index_push(&p, ratio, row.to_vec(), idx_raw, idx_blocks);
            }
        }
    }

    /// Add a block's output to the streams `h` (see `Inject`) and return the
    /// streams' RMSNorm by weights `norm`, in one dispatch. `dn`: the block's
    /// hyper-connection down projection, rows `dns` long.
    #[allow(clippy::too_many_arguments)]
    fn inject_norm(
        &self,
        g: &Gpu,
        b: &mut Batch,
        h: &Buf,
        t: usize,
        y: Inject,
        dn: &Buf,
        dns: usize,
        norm: &str,
    ) -> Buf {
        let c = &self.cfg;
        let (d, hc) = (c.hidden, c.hc);
        let nw = self.gv(g, norm);
        let normed = g.buf(t * hc * d * 4);
        let (moe, ys, row, wt, sg, sh) = match y {
            Inject::Y(y) => (0u32, y, y, y, y, y),
            Inject::Moe { e, row, wt, sg, sh } => (1, e, row, wt, sg, sh),
        };
        // Past a few tokens, one threadgroup per token reads the MoE sum once.
        let tok = t >= 8 && hc <= 8;
        b.call(
            if tok {
                "inject_norm_tok"
            } else {
                "inject_norm"
            },
            &[
                h.at(0).into(),
                ys.at(0).into(),
                dn.at(0).into(),
                d.into(),
                hc.into(),
                c.lowrank.into(),
                dns.into(),
                nw.at(0).into(),
                normed.at(0).into(),
                c.eps.into(),
                moe.into(),
                row.at(0).into(),
                wt.at(0).into(),
                sg.at(0).into(),
                sh.at(0).into(),
                c.top_k.into(),
            ],
            [if tok { 1 } else { hc }, t, 1],
            1024,
        );
        normed
    }

    /// Shared expert activation, in place in `sgate`.
    fn shared_swiglu(&self, b: &mut Batch, pend: &Pending) {
        b.swiglu(pend.sgate.at(0), pend.sup.at(0), pend.sgate.f32s().len());
    }

    /// Shared expert down product into `pend.shared`.
    fn shared_down(&self, g: &Gpu, b: &mut Batch, p: &str, pend: &Pending) {
        let (m, w) = self.gm(g, &format!("{p}.ffn_down_shexp.weight"));
        assert!(g.supports(&m));
        b.matmul(&m, &w, pend.sgate.at(0), None, pend.t, pend.shared.at(0));
    }

    /// `block_b` with routing on the GPU (`experts_resident`): no wait for
    /// the GPU. With `next_norm` (the next block's stream norm weights) it
    /// returns the next block's normed streams too. None when the experts
    /// are not all resident.
    #[allow(clippy::too_many_arguments)]
    fn block_b_resident(
        &self,
        g: &Gpu,
        b: &mut Batch,
        l: usize,
        p: &str,
        pend: &Pending,
        h: &Buf,
        next_norm: Option<&str>,
    ) -> io::Result<Option<Option<Buf>>> {
        let c = &self.cfg;
        let (d, t) = (c.hidden, pend.t);
        let sgw = self.gv(g, &format!("{p}.ffn_gate_inp_shexp.weight"));
        let sg = g.buf(t * 4);
        b.barrier();
        // The shared expert runs alongside the routed ones.
        let mut side = |b: &mut Batch, stage: usize| match stage {
            0 => {
                self.shared_swiglu(b, pend);
                b.call(
                    "row_dot",
                    &[
                        pend.xf.at(0).into(),
                        sgw.at(0).into(),
                        sg.at(0).into(),
                        d.into(),
                    ],
                    [1, t, 1],
                    256,
                );
            }
            1 => self.shared_down(g, b, p, pend),
            _ => {}
        };
        let Some((eo, rows, wt)) = self.experts_resident(
            g,
            b,
            l,
            &pend.xf,
            &pend.lg,
            t,
            ops::Act::SwiGlu,
            None,
            None,
            &mut side,
        )?
        else {
            return Ok(None);
        };
        if let Some(norm) = next_norm {
            let moe = Inject::Moe {
                e: &eo,
                row: &rows,
                wt: &wt,
                sg: &sg,
                sh: &pend.shared,
            };
            let normed = self.inject_norm(g, b, h, t, moe, &pend.dnf, pend.dfs, norm);
            b.barrier();
            b.keep(Box::new((eo, rows, wt, sg)));
            return Ok(Some(Some(normed)));
        }
        b.call(
            "moe_inject",
            &[
                h.at(0).into(),
                eo.at(0).into(),
                rows.at(0).into(),
                wt.at(0).into(),
                sg.at(0).into(),
                pend.shared.at(0).into(),
                pend.dnf.at(0).into(),
                d.into(),
                c.hc.into(),
                c.lowrank.into(),
                pend.dfs.into(),
                c.top_k.into(),
            ],
            [groups(d), t, 1],
            256,
        );
        b.barrier();
        b.keep(Box::new((eo, rows, wt, sg)));
        Ok(Some(None))
    }

    /// Hyper-connection mix of the streams in `h` (`which` = "attn" or "ffn").
    /// Returns the mixed input, the down projection and its row length.
    #[allow(clippy::too_many_arguments)]
    fn hyper_gpu(
        &self,
        g: &Gpu,
        b: &mut Batch,
        p: &str,
        which: &str,
        h: &Buf,
        t: usize,
        pre: Option<Buf>,
    ) -> (Buf, Buf, usize) {
        self.hyper_named(
            g,
            b,
            [
                &format!("{p}.hc_{which}_norm.weight"),
                &format!("{p}.hc_{which}_down_inject.weight"),
                &format!("{p}.hc_{which}_up.weight"),
            ],
            h,
            t,
            pre,
        )
    }

    /// Logits for each of `hs` through the head named by `names` (norm, down, up).
    pub(super) fn head_gpu(
        &self,
        g: &Gpu,
        names: [&str; 3],
        hs: &[Vec<f32>],
        rows: usize,
    ) -> Vec<Vec<f32>> {
        let t = hs.len();
        let h = g.upload(hs);
        let mut b = g.batch();
        let (y, n) = self.head_record(g, &mut b, names, &h, t, rows);
        b.run();
        y.f32s()[..t * n].chunks(n).map(<[f32]>::to_vec).collect()
    }

    /// Record `head_gpu`'s products on the streams `h`. Returns the logits and
    /// their row length.
    fn head_record(
        &self,
        g: &Gpu,
        b: &mut Batch,
        names: [&str; 3],
        h: &Buf,
        t: usize,
        rows: usize,
    ) -> (Buf, usize) {
        let (x, _, _) = self.hyper_named(g, b, names, h, t, None);
        // A prefix of the rows reads the same wrap of the whole matrix.
        let (m, w) = self.gm(g, "output.weight");
        let m = m.head_rows(rows);
        let y = g.buf(t * m.rows * 4);
        b.matmul(&m, &w, x.at(0), None, t, y.at(0));
        (y, m.rows)
    }

    /// The hyper-connection mix with tensors `names` (norm, down, up).
    fn hyper_named(
        &self,
        g: &Gpu,
        b: &mut Batch,
        names: [&str; 3],
        h: &Buf,
        t: usize,
        pre: Option<Buf>,
    ) -> (Buf, Buf, usize) {
        let c = &self.cfg;
        let (d, hc, lr) = (c.hidden, c.hc, c.lowrank);
        // The streams' RMSNorm, unless the step that last wrote `h` made it.
        let normed = pre.unwrap_or_else(|| {
            let nw = self.gv(g, names[0]);
            let normed = g.buf(t * hc * d * 4);
            b.call(
                "rms_norm",
                &[
                    h.at(0).into(),
                    normed.at(0).into(),
                    nw.at(0).into(),
                    d.into(),
                    (hc * d).into(),
                    d.into(),
                    (hc * d).into(),
                    d.into(),
                    (hc * d).into(),
                    c.eps.into(),
                ],
                [hc, t, 1],
                256,
            );
            b.barrier();
            normed
        });
        let win = g.buf(t * lr * 4);
        let (dn, dns, fused_silu) = if self.g.get(names[1]).is_ok() {
            let (m, wd) = self.gm(g, names[1]);
            let dns = m.rows;
            let dn = g.buf(t * dns * 4);
            if t < 8 {
                // The gate input `silu(dn / hc)` comes out of the product itself.
                let epi = Epilogue {
                    silu: Some((win.at(0), lr, 1.0 / hc as f32)),
                    ..Default::default()
                };
                b.matmul_ex(&m, &wd, normed.at(0), None, t, dn.at(0), None, epi);
            } else {
                b.matmul(&m, &wd, normed.at(0), None, t, dn.at(0));
            }
            (dn, dns, t < 8)
        } else {
            (
                self.gmm(g, b, names[1], &normed, t),
                self.mat_rows(names[1]),
                false,
            )
        };
        if !fused_silu {
            b.barrier();
            b.call(
                "hyper_silu",
                &[
                    dn.at(0).into(),
                    win.at(0).into(),
                    lr.into(),
                    dns.into(),
                    (hc as f32).into(),
                ],
                [groups(lr), t, 1],
                256,
            );
        }
        b.barrier();
        let w = self.gmm(g, b, names[2], &win, t);
        b.barrier();
        let mixed = g.buf(t * d * 4);
        b.call(
            "hyper_mix",
            &[
                w.at(0).into(),
                normed.at(0).into(),
                mixed.at(0).into(),
                d.into(),
                hc.into(),
            ],
            [groups(d), t, 1],
            256,
        );
        b.barrier();
        (mixed, dn, dns)
    }

    /// Gated DeltaNet. Returns the output, the conv rows after each token and
    /// the SSM state after each token but the last (both for undo, when asked).
    #[allow(clippy::too_many_arguments)]
    fn deltanet_gpu(
        &self,
        g: &Gpu,
        b: &mut Batch,
        p: &str,
        x: &Buf,
        t: usize,
        conv: &mut Store,
        ssm: &mut Store,
        undo: bool,
    ) -> (Buf, Buf, Buf) {
        let c = &self.cfg;
        let (nk, nv, dk, dv, k) = (c.lin_nk, c.lin_nv, c.lin_dk, c.lin_dv, c.conv_k);
        assert!([32, 64, 128, 256].contains(&dk) && k <= 9 && dv.is_multiple_of(DN_R));
        let cl = 2 * nk * dk + nv * dv;
        let qkv_name = format!("{p}.attn_qkv_gate.weight");
        let qkvz = self.gmm(g, b, &qkv_name, x, t);
        let zs = self.mat_rows(&qkv_name);
        let ba = self.gmm(g, b, &format!("{p}.ssm_beta_alpha.weight"), x, t);
        b.barrier();
        let co = g.buf(t * cl * 4);
        let ch = g.buf(if undo { t * (k - 1) * cl * 4 } else { 4 });
        let w = self.gv(g, &format!("{p}.ssm_conv1d.weight"));
        b.call(
            "dn_conv",
            &[
                qkvz.at(0).into(),
                co.at(0).into(),
                conv.gpu(g).at(0).into(),
                w.at(0).into(),
                ch.at(0).into(),
                cl.into(),
                zs.into(),
                k.into(),
                t.into(),
                (undo as u32).into(),
            ],
            [groups(cl), 1, 1],
            256,
        );
        b.barrier();
        b.call(
            "dn_l2",
            &[
                co.at(0).into(),
                nk.into(),
                dk.into(),
                cl.into(),
                (1.0 / (dk as f32).sqrt()).into(),
                c.eps.into(),
            ],
            [2 * nk, t, 1],
            dk,
        );
        b.barrier();
        let keep = if undo { t - 1 } else { 0 };
        // Not zeroed: `dn_rec` writes all `keep` states, and `rewind` reads no more.
        let hist = g.buf_dirty(nv * keep * dv * dk * 4);
        let o = g.buf(t * nv * dv * 4);
        // A kernel per dk / 32 (1, 2, 4, 8) keeps each lane's columns in registers.
        let rec =
            ["dn_rec_1", "dn_rec_2", "dn_rec_4", "dn_rec_8"][(dk / 32).trailing_zeros() as usize];
        b.call(
            rec,
            &[
                co.at(0).into(),
                ba.at(0).into(),
                ssm.gpu(g).at(0).into(),
                o.at(0).into(),
                self.gv(g, &format!("{p}.ssm_a")).at(0).into(),
                self.gv(g, &format!("{p}.ssm_dt.bias")).at(0).into(),
                hist.at(0).into(),
                nk.into(),
                nv.into(),
                dk.into(),
                dv.into(),
                cl.into(),
                t.into(),
                keep.into(),
            ],
            // 4 simdgroups of DN_R rows each per threadgroup.
            [(nv * dv).div_ceil(4 * DN_R), 1, 1],
            128,
        );
        b.barrier();
        b.call(
            "dn_out",
            &[
                o.at(0).into(),
                qkvz.at(cl).into(),
                self.gv(g, &format!("{p}.ssm_norm.weight")).at(0).into(),
                dv.into(),
                nv.into(),
                zs.into(),
                c.eps.into(),
            ],
            [nv, t, 1],
            dv,
        );
        b.barrier();
        (
            self.gmm(g, b, &format!("{p}.ssm_out.weight"), &o, t),
            ch,
            hist,
        )
    }

    /// The QSA indexer for each of `t` tokens, from their key (and, past the
    /// budget, query) projections.
    #[allow(clippy::too_many_arguments)]
    fn index_tokens(
        &self,
        p: &str,
        ratio: usize,
        ik: &Buf,
        iq: &Buf,
        t: usize,
        pos: usize,
        idx_raw: &mut Vec<Vec<f32>>,
        idx_blocks: &mut Vec<Vec<f32>>,
    ) -> Vec<(Option<Vec<usize>>, usize)> {
        let ikn = ik.f32s().len() / t;
        // Blocks complete by each token, then each token's selection in parallel.
        let done: Vec<usize> = (0..t)
            .map(|ti| {
                let kraw = ik.f32s()[ti * ikn..(ti + 1) * ikn].to_vec();
                self.index_push(p, ratio, kraw, idx_raw, idx_blocks);
                idx_blocks.len()
            })
            .collect();
        let blocks = &*idx_blocks;
        (0..t)
            .into_par_iter()
            .map(|ti| {
                let n = iq.f32s().len() / t;
                let q = &iq.f32s()[ti * n..(ti + 1) * n];
                (
                    self.index_blocks(p, ratio, Some(q), pos + ti, &blocks[..done[ti]]),
                    done[ti],
                )
            })
            .collect()
    }

    /// Append K and V in place, leaving the two buffers for attention.
    #[allow(clippy::too_many_arguments)]
    fn append_kv_gpu(
        &self,
        g: &Gpu,
        b: &mut Batch,
        p: &str,
        x: &Buf,
        t: usize,
        pos: usize,
        kc: &mut Kv,
        vc: &mut Kv,
    ) -> (Wrapped, Wrapped) {
        let kvdim = self.kvdim();
        let ks = self.gmm(g, b, &format!("{p}.attn_k.weight"), x, t);
        let (kc, vc) = (kc.device_mut(), vc.device_mut());
        kc.resize((pos + t) * kvdim);
        vc.resize((pos + t) * kvdim);
        let (kw, vw) = (kc.gpu(g), vc.gpu(g));
        // In f32 first: the products and `norm_rope` write no f16.
        let (kn32, vn32) = (g.buf_dirty(t * kvdim * 4), g.buf_dirty(t * kvdim * 4));
        let (vm, vwt) = self.gm(g, &format!("{p}.attn_v.weight"));
        b.matmul(&vm, &vwt, x.at(0), None, t, vn32.at(0));
        b.barrier();
        let kn = self.gv(g, &format!("{p}.attn_k_norm.weight"));
        self.norm_rope_gpu(
            b,
            &ks,
            kn32.at(0),
            &kn,
            self.cfg.n_kv,
            self.cfg.head_dim,
            t,
            pos,
        );
        narrow(b, vn32.at(0), vw.half(pos * kvdim), t * kvdim);
        b.barrier();
        narrow(b, kn32.at(0), kw.half(pos * kvdim), t * kvdim);
        (kw, vw)
    }

    /// Input heads are K or [Q | gate]. The output has one head of each.
    #[allow(clippy::too_many_arguments)]
    fn norm_rope_gpu(
        &self,
        b: &mut Batch,
        x: &Buf,
        y: crate::metal::Ref,
        w: &Wrapped,
        heads: usize,
        stride: usize,
        t: usize,
        pos: usize,
    ) {
        let c = &self.cfg;
        let hd = c.head_dim;
        b.call(
            "norm_rope",
            &[
                x.at(0).into(),
                y.into(),
                w.at(0).into(),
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
            [heads, t, 1],
            hd,
        );
    }

    /// Gated attention with the QSA indexer's key selection past its budget.
    /// Below the budget the indexer's key projection is left in `deferred`.
    #[allow(clippy::too_many_arguments)]
    fn attention_gpu(
        &self,
        g: &Gpu,
        b: &mut Batch,
        p: &str,
        layer: usize,
        x: &Buf,
        t: usize,
        pos: usize,
        kc: &mut Kv,
        vc: &mut Kv,
        idx_raw: &mut Vec<Vec<f32>>,
        idx_blocks: &mut Vec<Vec<f32>>,
        deferred: &mut Option<Buf>,
    ) -> Buf {
        let c = &self.cfg;
        let (nh, nkv, hd) = (c.n_heads, c.n_kv, c.head_dim);
        assert!(hd <= 256 && hd.is_multiple_of(4));
        let ratio = c.idx_ratio.get(layer).copied().unwrap_or(0);
        // Past the budget, the indexer projections go first in their own
        // command buffer, so the CPU picks keys while the GPU runs Q, K, V.
        let early = (ratio > 0 && pos + t > c.idx_budget).then(|| {
            let ik = self.gmm(g, b, &format!("{p}.indexer.k_proj.weight"), x, t);
            let iq = self.gmm(g, b, &format!("{p}.indexer.q_proj.weight"), x, t);
            b.flush();
            (ik, iq)
        });
        let qg = self.gmm(g, b, &format!("{p}.attn_q.weight"), x, t);
        let (kw, vw) = self.append_kv_gpu(g, b, p, x, t, pos, kc, vc);
        let mut sel: Option<(Buf, Buf)> = None;
        if ratio > 0 {
            if let Some((ik, iq)) = early {
                b.flush();
                timed("gpu before indexer", || b.wait_but_last());
                let lists = timed("indexer (cpu)", || {
                    self.index_tokens(p, ratio, &ik, &iq, t, pos, idx_raw, idx_blocks)
                });
                // Each token's keys: its chosen blocks (all keys within the
                // budget) and the keys past its last complete block. With 8
                // heads a group, runs of 8 tokens share one pass over the
                // union of their keys (key | token mask << 24).
                let keys = |ti: usize, mark: &mut dyn FnMut(std::ops::Range<usize>)| {
                    let (chosen, done) = &lists[ti];
                    match chosen {
                        None => mark(0..pos + ti + 1),
                        Some(c) => {
                            c.iter().for_each(|&j| mark(j * ratio..(j + 1) * ratio));
                            mark(done * ratio..pos + ti + 1);
                        }
                    }
                };
                let lists: Vec<Vec<u32>> = timed("key lists", || {
                    if t >= 8 && nh == 8 * nkv {
                        (0..t.div_ceil(8))
                            .into_par_iter()
                            .map(|run| {
                                let end = pos + (8 * run + 8).min(t);
                                let mut m = vec![0u8; end];
                                for s in 0..(t - 8 * run).min(8) {
                                    keys(8 * run + s, &mut |r| {
                                        m[r].iter_mut().for_each(|x| *x |= 1 << s)
                                    });
                                }
                                (0..end as u32)
                                    .zip(m)
                                    .filter(|&(_, b)| b != 0)
                                    .map(|(k, b)| k | (b as u32) << 24)
                                    .collect()
                            })
                            .collect()
                    } else {
                        (0..t)
                            .map(|ti| {
                                let mut l = vec![];
                                keys(ti, &mut |r| l.extend(r.map(|k| k as u32)));
                                l
                            })
                            .collect()
                    }
                });
                assert!(pos + t < 1 << 24);
                let n: usize = lists.iter().map(Vec::len).sum();
                let (mut sb, mut ob) = (g.buf(n * 4), g.buf((lists.len() + 1) * 4));
                let mut o = 0;
                for (ti, l) in lists.iter().enumerate() {
                    ob.u32s_mut()[ti] = o as u32;
                    sb.u32s_mut()[o..o + l.len()].copy_from_slice(l);
                    o += l.len();
                }
                ob.u32s_mut()[lists.len()] = o as u32;
                sel = Some((sb, ob));
            } else {
                // No key selection yet: the indexer only records keys, which
                // can wait for the router's sync.
                *deferred = Some(self.gmm(g, b, &format!("{p}.indexer.k_proj.weight"), x, t));
            }
        }
        let q = g.buf(t * nh * hd * 4);
        let qn = self.gv(g, &format!("{p}.attn_q_norm.weight"));
        self.norm_rope_gpu(b, &qg, q.at(0), &qn, nh, 2 * hd, t, pos);
        b.barrier();
        let out = g.buf(t * nh * hd * 4);
        let scale = 1.0 / (hd as f32).sqrt();
        let dummy = g.buf(4);
        let (sb, ob) = sel.as_ref().map_or((&dummy, &dummy), |(s, o)| (s, o));
        let union = match hd {
            64 => "fattn_union_64",
            128 => "fattn_union_128",
            _ => "fattn_union_256",
        };
        if t >= 8 && nh == 8 * nkv && [64, 128, 256].contains(&hd) && g.allows(union, 4 * hd) {
            let pos0 = if sel.is_some() { u32::MAX } else { pos as u32 };
            b.call(
                union,
                &[
                    q.at(0).into(),
                    kw.at(0).into(),
                    vw.at(0).into(),
                    qg.at(0).into(),
                    out.at(0).into(),
                    sb.at(0).into(),
                    ob.at(0).into(),
                    nh.into(),
                    nkv.into(),
                    scale.into(),
                    t.into(),
                    pos0.into(),
                ],
                [nkv, t.div_ceil(8), 1],
                4 * hd,
            );
            b.barrier();
            return self.gmm(g, b, &format!("{p}.attn_output.weight"), &out, t);
        }
        if sel.is_none() && t >= 8 && [64, 128, 256].contains(&hd) {
            fattn(
                b,
                [q.at(0), kw.at(0), vw.at(0), out.at(0), q.at(0), qg.at(0)],
                hd,
                nh,
                nkv,
                pos,
                t,
                0,
                (false, true),
                scale,
            );
            b.barrier();
            return self.gmm(g, b, &format!("{p}.attn_output.weight"), &out, t);
        }
        if t < 8 && nh == 8 * nkv && [64, 128, 256].contains(&hd) {
            attn_few(
                g,
                b,
                [q.at(0), kw.at(0), vw.at(0), out.at(0)],
                Few::Gated {
                    gate: qg.at(0),
                    selection: sel.as_ref().map(|(s, o)| [s.at(0), o.at(0)]),
                },
                hd,
                nh,
                nkv,
                pos,
                t,
                scale,
            );
            b.barrier();
            return self.gmm(g, b, &format!("{p}.attn_output.weight"), &out, t);
        }
        b.call(
            "attention",
            &[
                q.at(0).into(),
                kw.at(0).into(),
                vw.at(0).into(),
                qg.at(0).into(),
                out.at(0).into(),
                sb.at(0).into(),
                ob.at(0).into(),
                hd.into(),
                nh.into(),
                nkv.into(),
                pos.into(),
                (sel.is_some() as u32).into(),
                (1.0 / (hd as f32).sqrt()).into(),
            ],
            [nh, t, 1],
            hd,
        );
        b.barrier();
        self.gmm(g, b, &format!("{p}.attn_output.weight"), &out, t)
    }
}

/// `run_experts` on the GPU.
pub(super) fn experts_gpu(
    g: &crate::metal::Gpu,
    experts: &[Arc<crate::experts::Expert>],
    users: &[Vec<usize>],
    xs: &[Vec<f32>],
) -> Vec<Vec<Vec<f32>>> {
    let x = g.upload(xs);
    let mut b = g.batch();
    let yb = encode_experts(g, &mut b, experts, users, &x, ops::Act::SwiGlu, None);
    b.run();
    let d = experts.first().map_or(0, |e| e.proj(2).rows);
    let y = yb.f32s();
    let mut o = 0;
    users
        .iter()
        .map(|us| {
            let r = (o..o + us.len())
                .map(|i| y[i * d..(i + 1) * d].to_vec())
                .collect();
            o += us.len();
            r
        })
        .collect()
}
