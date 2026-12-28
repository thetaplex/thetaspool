//! Inkling 2 (GGUF architecture `inkling2_loop`), text only, as llama.cpp's
//! `models/inkling2.cpp` and `inkling2-loop.cpp`: a depth mix over the earlier
//! block outputs instead of a plain residual stream, short causal
//! convolutions, a relative-position bias with a sink per query, sliding
//! window attention with every `block`-th layer global, a sigmoid-routed MoE,
//! and a core of layers that runs several times with controllers fed by the
//! pass before.
//!
//! Weights are per layer; keys, values and convolution state are per slot, one
//! for every time a layer runs.

use super::ops::{Act, CpuOps, Ffn, Ops};
use super::{
    Arch, Config, Inkling, LayerState, Model, Probe, Route, State, Undo, bad, dot8, dot8x4,
    each_token, rms, sigmoid, softcap, timed,
};
use crate::gguf::Gguf;
use serde_json::Value;
use std::io;
use std::sync::Arc;

/// One row per token.
type Rows = Vec<Vec<f32>>;

/// Epsilon of the norms inside the depth mix and the controllers.
const MIX_EPS: f32 = 1e-6;
const ARCH: &str = "inkling2_loop";

pub(super) fn config(g: &Gguf) -> io::Result<Config> {
    let key = |k: &str| format!("{ARCH}.{k}");
    let u = |k: &str| g.meta_u64(&key(k)).map(|v| v as usize);
    let f = |k: &str| {
        g.meta
            .get(&key(k))
            .and_then(Value::as_f64)
            .map(|v| v as f32)
            .ok_or_else(|| bad(format!("missing {ARCH}.{k}")))
    };
    let positive = |k: &str| {
        let v = f(k)?;
        (v.is_finite() && v > 0.0)
            .then_some(v)
            .ok_or_else(|| bad(format!("{ARCH}.{k} must be above 0")))
    };
    let layers = u("block_count")?;
    // One value for every layer, given once or per layer.
    let same = |k: &str| -> io::Result<usize> {
        let Some(a) = g.meta.get(&key(k)).and_then(Value::as_array) else {
            return u(k);
        };
        match a.first().and_then(Value::as_u64) {
            Some(v) if a.len() == layers && a.iter().all(|x| x.as_u64() == Some(v)) => {
                Ok(v as usize)
            }
            _ => Err(bad(format!("{ARCH}.{k} differs between layers"))),
        }
    };
    let window: Vec<bool> = g
        .meta
        .get(&key("attention.sliding_window_pattern"))
        .and_then(Value::as_array)
        .ok_or_else(|| bad(format!("missing {ARCH}.attention.sliding_window_pattern")))?
        .iter()
        .map(|v| v.as_bool().unwrap_or(false))
        .collect();
    let hidden = u("embedding_length")?;
    let (heads, kv) = (
        same("attention.head_count")?,
        same("attention.head_count_kv")?,
    );
    let head_dim = u("attention.key_length")?;
    let (experts, top_k) = (u("expert_count")?, u("expert_used_count")?);
    let ff = same("expert_feed_forward_length")?;
    let k = Inkling {
        vocab_padded: u("vocab_size")?,
        ff,
        rel_buckets: u("attention.relative_length")?,
        rel_extent: u("attention.relative_extent")?,
        log_floor: u("attention.log_scale_floor")? as f32,
        log_alpha: f("attention.log_scale_alpha")?,
        qk_clip: positive("attention.qk_clip")?,
        rel_clip: positive("attention.relative_clip")?,
        conv_len: u("shortconv.l_cache")?,
        situ_beta: positive("activation.situ_beta")?,
        situ_linear: positive("activation.situ_linear_beta")?,
        weight_scale: match f("expert_weights_scale").unwrap_or(0.0) {
            0.0 => 1.0,
            s => s,
        },
        block: u("attn_res.block_size")?,
        loop_start: u("loop.start")?,
        loop_end: u("loop.end")?,
        passes: u("loop.count")?,
        rank: u("loop.gate_rank")?,
    };
    let vocab = u("vocab_size_unpadded")?;
    let swa = u("attention.sliding_window")?;
    if window.len() != layers
        || [k.rel_buckets, k.rel_extent, swa, k.block, k.rank].contains(&0)
        || k.log_floor == 0.0
        || !(2..=64).contains(&k.conv_len)
        || vocab == 0
        || vocab > k.vocab_padded
        || kv == 0
        || heads % kv != 0
        || u("attention.value_length")? != head_dim
        || top_k == 0
        || top_k > experts
    {
        return Err(bad(format!(
            "{ARCH}: invalid dimensions, vocabulary or layer pattern"
        )));
    }
    if k.passes < 2
        || k.loop_start == 0
        || k.loop_start >= k.loop_end
        || k.loop_end > layers
        || !k.loop_start.is_multiple_of(k.block)
        || !k.loop_end.is_multiple_of(k.block)
    {
        return Err(bad(format!(
            "{ARCH}: invalid loop [{}, {}) of {} passes with block size {}",
            k.loop_start, k.loop_end, k.passes, k.block
        )));
    }
    let tokens = g
        .meta
        .get("tokenizer.ggml.tokens")
        .and_then(Value::as_array);
    if tokens.is_some_and(|t| t.len() != vocab) {
        return Err(bad(format!(
            "{ARCH}: the tokenizer must have {vocab} tokens, the unpadded vocabulary"
        )));
    }
    let c = Config {
        arch: Arch::Inkling,
        hidden,
        layers,
        vocab,
        eps: positive("attention.layer_norm_rms_epsilon")?,
        is_linear: vec![false; layers],
        n_heads: heads,
        n_kv: kv,
        head_dim,
        n_experts: experts,
        top_k,
        hc: 1,
        swa,
        swa_layers: window,
        softcap: f("final_logit_softcapping").unwrap_or(0.0),
        inkling: Some(k),
        ..Default::default()
    };
    check_tensors(g, &c, &k)?;
    Ok(c)
}

/// Every tensor of every layer is there, in the shape llama.cpp gives it, so
/// that a bad file fails here and not in the middle of a reply.
fn check_tensors(g: &Gguf, c: &Config, k: &Inkling) -> io::Result<()> {
    let check = |name: &str, want: &[usize]| -> io::Result<()> {
        let t = g.get(name)?;
        // GGUF leaves out trailing dimensions of 1.
        let dim = |i: usize| t.dims.get(i).map_or(1, |&d| d as usize);
        if (0..t.dims.len().max(want.len())).any(|i| dim(i) != want.get(i).map_or(1, |&w| w)) {
            return Err(bad(format!("{name} has shape {:?}, not {want:?}", t.dims)));
        }
        Ok(())
    };
    let (d, hd, ff) = (c.hidden, c.head_dim, k.ff);
    let (nh, q, kv) = (c.n_heads, c.n_heads * hd, c.n_kv * hd);
    let (rel, n) = (k.rel_buckets, k.conv_len);
    check("token_embd.weight", &[d, k.vocab_padded])?;
    check("output.weight", &[d, k.vocab_padded])?;
    for name in ["token_embd_norm", "output_norm", "output_res_query"] {
        check(&format!("{name}.weight"), &[d])?;
    }
    for l in 0..c.layers {
        let w = |name: &str, dims: &[usize]| check(&format!("blk.{l}.{name}.weight"), dims);
        let global = !c.swa_layers[l];
        let extent = if global { k.rel_extent } else { c.swa };
        w("attn_q", &[d, q])?;
        w("attn_k", &[d, kv])?;
        w("attn_v", &[d, kv])?;
        w("attn_output", &[q, d])?;
        w("attn_gate", &[d, q])?;
        w("attn_q_clip", &[hd, nh])?;
        w("attn_sink_proj", &[d, nh])?;
        w("attn_rel", &[d, rel * nh])?;
        w("attn_rel_bias", &[rel, extent])?;
        w("attn_rel_clip", &[rel, nh])?;
        w("attn_k_conv", &[n, kv])?;
        w("attn_v_conv", &[n, kv])?;
        w("attn_post_conv", &[n, d])?;
        w("ffn_post_conv", &[n, d])?;
        if global {
            for name in ["attn_q_inp_norm", "attn_k_inp_norm", "attn_v_inp_norm"] {
                w(name, &[d])?;
            }
            w("attn_k_conv_proj", &[d, n * c.n_kv])?;
            w("attn_v_conv_proj", &[d, n * c.n_kv])?;
        } else {
            w("attn_norm", &[d])?;
        }
        if l > 0 {
            w("attn_res_query", &[d, if global { 3 } else { 1 }])?;
        }
        w("ffn_res_query", &[d])?;
        w("ffn_norm", &[d])?;
        w("ffn_gate_inp", &[d, c.n_experts])?;
        w("ffn_gate_up_exps", &[d, 2 * ff, c.n_experts])?;
        w("ffn_down_exps", &[ff, d, c.n_experts])?;
        // Optional, as in llama.cpp.
        let bias = format!("blk.{l}.exp_probs_b.bias");
        if g.tensors.contains_key(&bias) {
            check(&bias, &[c.n_experts])?;
        }
        if (k.loop_start..k.loop_end).contains(&l) {
            w("loop_msg_query", &[d, 4])?;
            for x in ["q", "k", "v", "ffn"] {
                w(&format!("loop_{x}_ctrl_down"), &[2 * d, k.rank])?;
                w(&format!("loop_{x}_ctrl_gain"), &[k.rank, d])?;
                w(&format!("loop_{x}_ctrl_forget"), &[k.rank, d])?;
            }
        }
    }
    Ok(())
}

/// Each row RMS-normalised for the depth mix.
fn normed(x: &Rows) -> Rows {
    each_token(x.len(), |t| {
        let mut r = x[t].clone();
        rms(&mut r, MIX_EPS);
        r
    })
}

/// Attention over the depth: for each query row of `queries`, each token's
/// softmax mix of its rows in the normalised `states`.
fn mix(states: &[Arc<Rows>], queries: &[f32]) -> Vec<Rows> {
    let d = states[0][0].len();
    let scale = 1.0 / (d as f32).sqrt();
    queries
        .chunks(d)
        .map(|q| {
            each_token(states[0].len(), |t| {
                let mut s: Vec<f32> = states.iter().map(|x| dot8(q, &x[t]) * scale).collect();
                softmax(&mut s, f32::NEG_INFINITY);
                let mut out = vec![0.0; d];
                for (x, p) in states.iter().zip(s) {
                    out.iter_mut().zip(&x[t]).for_each(|(o, v)| *o += p * v);
                }
                out
            })
        })
        .collect()
}

/// Softmax in place, with one more logit `sink` that is not kept (none when
/// it is minus infinity).
fn softmax(s: &mut [f32], sink: f32) {
    let max = s.iter().fold(sink, |a, &b| a.max(b));
    s.iter_mut().for_each(|x| *x = (*x - max).exp());
    let sum = s.iter().sum::<f32>() + (sink - max).exp();
    s.iter_mut().for_each(|x| *x /= sum);
}

/// Scale each `group` of each row by `w` (if any), then down to an L2 norm of
/// at most `limit`.
fn clip(x: &mut Rows, group: usize, w: Option<&[f32]>, limit: f32) {
    for r in x.iter_mut() {
        for (i, c) in r.chunks_mut(group).enumerate() {
            if let Some(w) = w {
                let w = &w[i * group..];
                c.iter_mut().zip(w).for_each(|(v, w)| *v *= w);
            }
            let norm = c.iter().map(|&v| v as f64 * v as f64).sum::<f64>().sqrt() as f32;
            let s = limit / norm.max(limit);
            c.iter_mut().for_each(|v| *v *= s);
        }
    }
}

/// Causal short convolution with a residual, in place. `w` holds `n` taps per
/// channel, oldest first. `taps` adds each token's own `n` per head, newest
/// first. `hist` holds the `n - 1` rows before `x`; `undo` gets them and the
/// rows of `x`.
fn convolve(
    x: &mut Rows,
    w: &[f32],
    n: usize,
    taps: Option<&Rows>,
    hist: &mut Vec<f32>,
    undo: Option<&mut Vec<f32>>,
) {
    let width = x[0].len();
    let mut all = std::mem::take(hist);
    x.iter().for_each(|r| all.extend_from_slice(r));
    let scale = 1.0 / (((1 + taps.is_some() as usize) * n + 1) as f32).sqrt();
    *x = each_token(x.len(), |t| {
        let seen = &all[t * width..][..n * width];
        (0..width)
            .map(|c| {
                let at = |i: usize| seen[i * width + c];
                let mut y = at(n - 1) + (0..n).map(|i| at(i) * w[c * n + i]).sum::<f32>();
                if let Some(taps) = taps {
                    let head = c / (width / (taps[t].len() / n));
                    let tap = &taps[t][head * n..][..n];
                    y += (0..n).map(|lag| tap[lag] * at(n - 1 - lag)).sum::<f32>();
                }
                y * scale
            })
            .collect()
    });
    hist.extend_from_slice(&all[x.len() * width..]);
    if let Some(u) = undo {
        *u = all;
    }
}

/// One layer's attention over the cache.
struct RelAttention<'a> {
    heads: usize,
    kv: usize,
    head_dim: usize,
    /// Keys of the last `window` positions; all when 0.
    window: usize,
    /// `[distance][bucket]`: the bias table, then 0 past its end.
    table: &'a [f32],
    buckets: usize,
}

impl RelAttention<'_> {
    /// Row `t` of `q` is at position `pos + t`; `rel` holds its `buckets`
    /// per head and `sinks` its sink logit per head.
    fn run(&self, q: &Rows, rel: &Rows, sinks: &Rows, k: &[f32], v: &[f32], pos: usize) -> Rows {
        let (nh, hd, rb) = (self.heads, self.head_dim, self.buckets);
        let (group, step) = (nh / self.kv, self.kv * hd);
        let scale = 1.0 / (hd as f32).sqrt();
        let heads = each_token(q.len() * nh, |i| {
            let (t, h) = (i / nh, i % nh);
            let p = pos + t;
            let lo = match self.window {
                0 => 0,
                w => (p + 1).saturating_sub(w),
            };
            let (qh, rh) = (&q[t][h * hd..][..hd], &rel[t][h * rb..][..rb]);
            let at = h / group * hd;
            let n = p + 1 - lo;
            let key = |j: usize| &k[j * step + at..][..hd];
            let logit = |j: usize, dot: f32| {
                let row = self.table.get((p - j) * rb..(p - j + 1) * rb);
                let bias = row.map_or(0.0, |r| dot8(r, rh));
                dot * scale + (bias - sinks[t][h])
            };
            // Keys go 4 at a time, then the rest one by one.
            let fours = lo + n / 4 * 4;
            let mut s: Vec<f32> = Vec::with_capacity(n);
            for j in (lo..fours).step_by(4) {
                let d = dot8x4(qh, [key(j), key(j + 1), key(j + 2), key(j + 3)]);
                s.extend(d.into_iter().enumerate().map(|(i, d)| logit(j + i, d)));
            }
            s.extend((fours..=p).map(|j| logit(j, dot8(qh, key(j)))));
            softmax(&mut s, 0.0);
            let value = |j: usize| &v[j * step + at..][..hd];
            let mut out = vec![0.0; hd];
            for j in (lo..fours).step_by(4) {
                let a: &[f32; 4] = s[j - lo..][..4].try_into().expect("4 weights");
                let [v0, v1, v2, v3] = [value(j), value(j + 1), value(j + 2), value(j + 3)];
                for (i, o) in out.iter_mut().enumerate() {
                    *o = *o + a[0] * v0[i] + a[1] * v1[i] + a[2] * v2[i] + a[3] * v3[i];
                }
            }
            for j in fours..=p {
                let a = s[j - lo];
                out.iter_mut().zip(value(j)).for_each(|(o, v)| *o += a * v);
            }
            out
        });
        heads.chunks(nh).map(<[Vec<f32>]>::concat).collect()
    }
}

/// What a pass of the loop hands a layer of the next one.
struct Messages<'a> {
    /// The mixes for the query, key, value and FFN controllers.
    mixed: &'a [Rows],
}

impl Model {
    /// The normalised output of each of `tokens`, for [`Self::inkling_head`].
    pub(super) fn inkling_layers(
        &self,
        st: &mut State,
        tokens: &[u32],
        mut probe: Option<Probe>,
        mut undo: Option<&mut Undo>,
    ) -> io::Result<Rows> {
        let c = &self.cfg;
        let k = c.inkling.expect("an Inkling config");
        if let Some(u) = undo.as_deref_mut() {
            u.pos = st.pos;
            u.t = tokens.len();
            u.short = vec![vec![]; st.short.len()];
        }
        let rows = tokens
            .iter()
            .map(|&t| self.g.row("token_embd.weight", t as usize))
            .collect::<io::Result<Vec<_>>>()?;
        let mut h = CpuOps(self).norm(&rows, "token_embd_norm.weight");
        // The normalised inputs of the blocks so far.
        let mut blocks: Vec<Arc<Rows>> = vec![];
        let mut run = |ip: usize,
                       slot: usize,
                       h: &mut Rows,
                       blocks: &mut Vec<Arc<Rows>>,
                       msg: Option<Messages>|
         -> io::Result<()> {
            self.inkling_layer(ip, slot, st, h, blocks, msg, undo.as_deref_mut())?;
            if let Some(f) = probe.as_mut() {
                h.iter().for_each(|h| f(ip, h));
            }
            Ok(())
        };
        for ip in 0..k.loop_start {
            run(ip, ip, &mut h, &mut blocks, None)?;
        }
        // Every pass starts from here.
        let (start_h, start_blocks) = (h.clone(), blocks.clone());
        let core = k.loop_end - k.loop_start;
        let mut bank: Vec<Arc<Rows>> = vec![];
        for pass in 0..k.passes {
            if pass > 0 {
                // The pass before: its blocks after its first, and its output.
                bank = blocks.split_off(start_blocks.len() + 1);
                bank.push(Arc::new(normed(&h)));
                h.clone_from(&start_h);
                blocks.clone_from(&start_blocks);
            }
            for ip in k.loop_start..k.loop_end {
                let (slot, mixed) = match pass {
                    0 => (ip, None),
                    _ => (
                        c.layers + (pass - 1) * core + ip - k.loop_start,
                        Some(timed("depth mix", || {
                            mix(&bank, &self.vec(&format!("blk.{ip}.loop_msg_query.weight")))
                        })),
                    ),
                };
                let msg = mixed.as_deref().map(|mixed| Messages { mixed });
                run(ip, slot, &mut h, &mut blocks, msg)?;
            }
        }
        for ip in k.loop_end..c.layers {
            run(ip, ip, &mut h, &mut blocks, None)?;
        }
        st.pos += tokens.len();
        blocks.push(Arc::new(normed(&h)));
        let x = mix(&blocks, &self.vec("output_res_query.weight")).remove(0);
        Ok(CpuOps(self).norm(&x, "output_norm.weight"))
    }

    /// `output.weight` without its padding rows, softcapped.
    pub(super) fn inkling_head(&self, hs: &[Vec<f32>]) -> Rows {
        let w = self.m("output.weight");
        let mut y = self.mm_q(&w.head_rows(self.cfg.vocab), hs);
        softcap(&mut y, self.cfg.softcap);
        y
    }

    /// A looped layer's controller `x`: mix the message into the input.
    fn inkling_control(&self, ip: usize, x: &str, cur: &mut Rows, msg: &Rows) {
        let mut o = CpuOps(self);
        let w = |n: &str| format!("blk.{ip}.loop_{x}_ctrl_{n}.weight");
        let both: Rows = normed(cur)
            .into_iter()
            .zip(normed(msg))
            .map(|(a, b)| [a, b].concat())
            .collect();
        let gate = o.linear(&w("down"), None, &both);
        let gain = o.linear(&w("gain"), None, &gate);
        let forget = o.linear(&w("forget"), None, &gate);
        for (t, r) in cur.iter_mut().enumerate() {
            for (i, v) in r.iter_mut().enumerate() {
                *v = *v - forget[t][i].tanh() * *v + gain[t][i].tanh() * msg[t][i];
            }
        }
    }

    /// Layer `ip` on the residual `h`, with the cache of `slot`.
    #[allow(clippy::too_many_arguments)]
    fn inkling_layer(
        &self,
        ip: usize,
        slot: usize,
        st: &mut State,
        h: &mut Rows,
        blocks: &mut Vec<Arc<Rows>>,
        msg: Option<Messages>,
        undo: Option<&mut Undo>,
    ) -> io::Result<()> {
        let c = &self.cfg;
        let k = c.inkling.expect("an Inkling config");
        let mut o = CpuOps(self);
        let p = format!("blk.{ip}");
        let w = |n: &str| format!("{p}.{n}.weight");
        let global = !c.swa_layers[ip];
        let pos = st.pos;
        let input = h.clone();

        // The query, key and value inputs: one mix of the depth on a sliding
        // layer, one each on a global layer.
        let mut inputs: [Rows; 3] = timed("depth mix", || {
            if ip == 0 {
                return std::array::from_fn(|_| h.clone());
            }
            let states: Vec<_> = blocks
                .iter()
                .cloned()
                .chain([Arc::new(normed(h))])
                .collect();
            let mixed = mix(&states, &self.vec(&w("attn_res_query")));
            std::array::from_fn(|j| mixed[j.min(mixed.len() - 1)].clone())
        });
        if let Some(m) = &msg {
            for (j, x) in ["q", "k", "v"].into_iter().enumerate() {
                self.inkling_control(ip, x, &mut inputs[j], &m.mixed[j]);
            }
        }
        let [xq, xk, xv] = &inputs;
        let (xq, xk, xv) = if global {
            (
                o.norm(xq, &w("attn_q_inp_norm")),
                o.norm(xk, &w("attn_k_inp_norm")),
                o.norm(xv, &w("attn_v_inp_norm")),
            )
        } else {
            let q = o.norm(xq, &w("attn_norm"));
            // Without messages the three inputs are one.
            let (k, v) = match msg {
                Some(_) => (o.norm(xk, &w("attn_norm")), o.norm(xv, &w("attn_norm"))),
                None => (q.clone(), q.clone()),
            };
            (q, k, v)
        };

        let [mut q, mut key, mut val, mut rel, sinks, gate] = timed("attn qkv", || {
            o.linear_each([
                (&w("attn_q"), &xq),
                (&w("attn_k"), &xk),
                (&w("attn_v"), &xv),
                (&w("attn_rel"), &xq),
                (&w("attn_sink_proj"), &xq),
                (&w("attn_gate"), &xq),
            ])
        });
        let n = k.conv_len;
        let short = &mut st.short[4 * slot..4 * slot + 4];
        let mut undo_short = undo.map(|u| &mut u.short[4 * slot..4 * slot + 4]);
        let mut conv = |i: usize, x: &mut Rows, name: &str, taps: Option<&Rows>| {
            let undo = undo_short.as_mut().map(|u| &mut u[i]);
            timed("conv", || {
                convolve(x, &self.vec(&w(name)), n, taps, &mut short[i], undo)
            });
        };
        let taps = global.then(|| {
            (
                o.linear(&w("attn_k_conv_proj"), None, &xk),
                o.linear(&w("attn_v_conv_proj"), None, &xv),
            )
        });
        conv(0, &mut key, "attn_k_conv", taps.as_ref().map(|t| &t.0));
        conv(1, &mut val, "attn_v_conv", taps.as_ref().map(|t| &t.1));
        let hd = c.head_dim;
        clip(&mut q, hd, Some(&self.vec(&w("attn_q_clip"))), k.qk_clip);
        clip(&mut key, hd, None, k.qk_clip);
        val.iter_mut()
            .flat_map(|r| r.chunks_mut(hd))
            .for_each(|h| rms(h, c.eps));
        clip(
            &mut rel,
            k.rel_buckets,
            Some(&self.vec(&w("attn_rel_clip"))),
            k.rel_clip,
        );
        // The positions of a global layer, scaled by their logarithm.
        if global {
            for (t, (q, rel)) in q.iter_mut().zip(&mut rel).enumerate() {
                let at = ((pos + t + 1) as f32 / k.log_floor).max(1.0);
                let tau = 1.0 + k.log_alpha * at.ln();
                q.iter_mut().chain(rel).for_each(|v| *v *= tau);
            }
        }
        let LayerState::Attn { k: kc, v: vc, .. } = &mut st.layers[slot] else {
            unreachable!("Inkling layers are all attention")
        };
        for (key, val) in key.iter().zip(&val) {
            kc.extend_from_slice(key);
            vc.extend_from_slice(val);
        }
        let attention = RelAttention {
            heads: c.n_heads,
            kv: c.n_kv,
            head_dim: hd,
            window: if global { 0 } else { c.swa },
            table: &self.vec(&w("attn_rel_bias")),
            buckets: k.rel_buckets,
        };
        let mut a = timed("attention", || attention.run(&q, &rel, &sinks, kc, vc, pos));
        for (a, g) in a.iter_mut().zip(&gate) {
            a.iter_mut().zip(g).for_each(|(a, &g)| *a *= sigmoid(g));
        }
        let mut y = timed("attn output", || o.linear(&w("attn_output"), None, &a));
        conv(2, &mut y, "attn_post_conv", None);

        // The first layer of a block starts a new residual stream.
        if ip.is_multiple_of(k.block) {
            blocks.push(Arc::new(normed(&input)));
        } else {
            o.add(&mut y, &input);
        }
        *h = y;

        let mut x = timed("depth mix", || {
            let states: Vec<_> = blocks
                .iter()
                .cloned()
                .chain([Arc::new(normed(h))])
                .collect();
            mix(&states, &self.vec(&w("ffn_res_query"))).remove(0)
        });
        if let Some(m) = &msg {
            self.inkling_control(ip, "ffn", &mut x, &m.mixed[3]);
        }
        let x = o.norm(&x, &w("ffn_norm"));

        let routes: Vec<Route> = timed("router", || {
            let bias = format!("{p}.exp_probs_b.bias");
            let bias = self.g.tensors.contains_key(&bias).then(|| self.vec(&bias));
            o.linear(&w("ffn_gate_inp"), None, &x)
                .iter()
                .map(|lg| route(lg, bias.as_deref(), c.top_k, k.weight_scale))
                .collect()
        });
        let ffn = Ffn {
            p: &p,
            bias: false,
            act: Act::Situ {
                beta: k.situ_beta,
                linear: k.situ_linear,
            },
            scale: None,
        };
        let mut e = timed("experts", || o.moe_routed(ip, &x, &routes, &ffn))?;
        conv(3, &mut e, "ffn_post_conv", None);
        o.add(h, &e);
        Ok(())
    }
}

/// The `k` experts of one token by sigmoid router logits `lg` plus the
/// selection `bias`; their weights are the sigmoids without it, summing to
/// `scale`.
fn route(lg: &[f32], bias: Option<&[f32]>, k: usize, scale: f32) -> Route {
    let probs: Vec<f32> = lg.iter().map(|&v| sigmoid(v)).collect();
    let score: Vec<f32> = match bias {
        Some(b) => probs.iter().zip(b).map(|(p, b)| p + b).collect(),
        None => probs.clone(),
    };
    let mut ids: Vec<usize> = (0..lg.len()).collect();
    ids.select_nth_unstable_by(k - 1, |&a, &b| score[b].total_cmp(&score[a]));
    ids.truncate(k);
    let ws: Vec<f32> = ids.iter().map(|&i| probs[i]).collect();
    // The outputs are divided by this.
    let sum = (ws.iter().sum::<f32>() + 1e-20) / scale;
    (ids, ws, sum)
}
