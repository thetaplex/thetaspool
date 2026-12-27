//! Gemma 4 (GGUF architecture `gemma4`), as llama.cpp's `models/gemma4.cpp`:
//! sliding-window attention on most layers and full attention, with wider
//! heads and its own RoPE, on the others; RMS norms on queries, keys and
//! values; a shared gated GELU beside a top-k MoE; and an output tied to the
//! token embedding.

#[cfg(target_os = "macos")]
use super::ops::GpuOps;
use super::ops::{Act, Attn, CpuOps, Ffn, Ops};
use super::{Arch, Config, Global, LayerState, Model, State, Undo, bad, timed};
use crate::gguf::Gguf;
use serde_json::Value;
use std::io;

/// Say that a CUDA or Vulkan GPU, when found, is not used: this model runs on
/// Metal or the CPU.
// ponytail: neither backend has Gemma 4's ops yet.
pub(super) fn refuse_gpu() {
    #[allow(unused_mut)]
    let mut found = false;
    #[cfg(feature = "cuda")]
    {
        found |= crate::cuda::Cuda::present();
    }
    #[cfg(feature = "vulkan")]
    {
        found |= crate::vulkan::Vulkan::new().is_some();
    }
    if found {
        eprintln!("gemma4 runs on the CPU only so far: not using the GPU");
    }
}

pub(super) fn config(g: &Gguf) -> io::Result<Config> {
    let u = |k: &str| g.meta_u64(&format!("gemma4.{k}")).map(|v| v as usize);
    let f = |k: &str| {
        g.meta
            .get(&format!("gemma4.{k}"))
            .and_then(Value::as_f64)
            .map(|v| v as f32)
            .ok_or_else(|| bad(format!("missing gemma4.{k}")))
    };
    let arr = |k: &str| {
        g.meta
            .get(&format!("gemma4.{k}"))
            .and_then(Value::as_array)
            .ok_or_else(|| bad(format!("missing gemma4.{k}")))
    };
    // The small models' per-layer embeddings and shared KV, and the dense
    // models, are other code.
    for k in [
        "embedding_length_per_layer_input",
        "attention.shared_kv_layers",
    ] {
        if u(k).unwrap_or(0) != 0 {
            return Err(bad(format!("gemma4 with {k} is not supported")));
        }
    }
    if u("expert_count").unwrap_or(0) == 0 {
        return Err(bad("gemma4 without experts is not supported"));
    }
    let layers = u("block_count")?;
    let window: Vec<bool> = arr("attention.sliding_window_pattern")?
        .iter()
        .map(|v| v.as_bool().unwrap_or(false))
        .collect();
    let kv: Vec<usize> = arr("attention.head_count_kv")?
        .iter()
        .map(|v| v.as_u64().unwrap_or(0) as usize)
        .collect();
    if window.len() != layers || kv.len() != layers {
        return Err(bad("gemma4 per-layer arrays do not cover every layer"));
    }
    // One KV head count for each kind of layer.
    let kv_of = |slides: bool| -> io::Result<usize> {
        let mut of = kv.iter().zip(&window).filter(|x| *x.1 == slides);
        let n = of.next().map_or(1, |x| *x.0);
        if n == 0 || of.any(|x| *x.0 != n) {
            return Err(bad("gemma4 head_count_kv differs between like layers"));
        }
        Ok(n)
    };
    let head_dim = u("attention.key_length_swa")?;
    let global = Global {
        n_kv: kv_of(false)?,
        head_dim: u("attention.key_length")?,
        rope_theta: f("rope.freq_base")?,
    };
    // Both kinds rotate whole heads; `rope_freqs` leaves some unrotated.
    if u("rope.dimension_count")? != global.head_dim || u("rope.dimension_count_swa")? != head_dim {
        return Err(bad("gemma4 with partial RoPE is not supported"));
    }
    let embd = g.get("token_embd.weight")?;
    Ok(Config {
        arch: Arch::Gemma4,
        hidden: u("embedding_length")?,
        layers,
        vocab: embd.dims[1] as usize,
        eps: f("attention.layer_norm_rms_epsilon")?,
        is_linear: vec![false; layers],
        n_heads: u("attention.head_count")?,
        n_kv: kv_of(true)?,
        head_dim,
        rope_dim: head_dim,
        rope_theta: f("rope.freq_base_swa")?,
        n_experts: u("expert_count")?,
        top_k: u("expert_used_count")?,
        hc: 1,
        swa: u("attention.sliding_window")?,
        swa_layers: window,
        global: Some(global),
        softcap: f("final_logit_softcapping").unwrap_or(0.0),
        ..Default::default()
    })
}

impl Model {
    pub(super) fn gemma4_layers(
        &self,
        st: &mut State,
        tokens: &[u32],
        undo: Option<&mut Undo>,
    ) -> io::Result<Vec<Vec<f32>>> {
        if let Some(u) = undo {
            u.pos = st.pos;
            u.t = tokens.len();
            u.lin = vec![None; self.cfg.layers];
            u.ple = vec![None; self.cfg.layers];
        }
        #[cfg(target_os = "macos")]
        if let Some(g) = &self.gpu {
            let mut o = GpuOps::new(self, g);
            let h = self.gemma4_forward(&mut o, st, tokens)?;
            return Ok(o.read(&h));
        }
        self.gemma4_forward(&mut CpuOps(self), st, tokens)
    }

    pub(super) fn gemma4_head(&self, hs: &[Vec<f32>]) -> Vec<Vec<f32>> {
        #[cfg(target_os = "macos")]
        if let Some(g) = &self.gpu {
            return self.gemma4_logits(&mut GpuOps::new(self, g), hs);
        }
        self.gemma4_logits(&mut CpuOps(self), hs)
    }

    fn gemma4_logits<O: Ops>(&self, o: &mut O, hs: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let h = o.load(hs);
        let x = o.norm(&h, "output_norm.weight");
        let y = o.linear("token_embd.weight", None, &x);
        let mut y = o.read(&y);
        let cap = self.cfg.softcap;
        if cap > 0.0 {
            y.iter_mut()
                .flatten()
                .for_each(|v| *v = cap * (*v / cap).tanh());
        }
        y
    }

    /// The residual stream of each of `tokens` after the last layer.
    fn gemma4_forward<O: Ops>(
        &self,
        o: &mut O,
        st: &mut State,
        tokens: &[u32],
    ) -> io::Result<O::A> {
        let c = &self.cfg;
        let embed = (c.hidden as f32).sqrt();
        let rows = tokens
            .iter()
            .map(|&t| {
                let mut r = self.g.row("token_embd.weight", t as usize)?;
                r.iter_mut().for_each(|v| *v *= embed);
                Ok(r)
            })
            .collect::<io::Result<Vec<_>>>()?;
        let mut h = o.load(&rows);
        let pos = st.pos;
        // The factors that leave most of a full layer's head unrotated.
        let factors = self.vec("rope_freqs.weight");
        for l in 0..c.layers {
            let p = format!("blk.{l}");
            let w = |n: &str| format!("{p}.{n}.weight");
            let (nkv, hd, theta) = self.attn_shape(l);
            let x = o.norm(&h, &w("attn_norm"));
            // 26B's full layers have no value matrix: the values are the keys.
            let own_v = self.g.get(&w("attn_v")).is_ok();
            let (q, k, v) = timed("attn qkv", || {
                (
                    o.linear(&w("attn_q"), None, &x),
                    o.linear(&w("attn_k"), None, &x),
                    own_v.then(|| o.linear(&w("attn_v"), None, &x)),
                )
            });
            let mut q = o.group_norm(&q, hd, Some(&self.vec(&w("attn_q_norm"))), c.eps);
            let v = o.group_norm(v.as_ref().unwrap_or(&k), hd, None, c.eps);
            let mut k = o.group_norm(&k, hd, Some(&self.vec(&w("attn_k_norm"))), c.eps);
            let factors = (!c.swa_layers[l]).then_some(&*factors);
            o.rope_scaled(&mut q, hd, pos, theta, factors);
            o.rope_scaled(&mut k, hd, pos, theta, factors);
            let LayerState::Attn { k: kc, v: vc, .. } = &mut st.layers[l] else {
                unreachable!("gemma4 layers are all attention")
            };
            let spec = Attn {
                window: if c.swa_layers[l] { c.swa } else { 0 },
                sinks: None,
                scale: 1.0,
                kv: Some((nkv, hd)),
            };
            let a = timed("attention", || o.attention(&q, &k, &v, kc, vc, pos, &spec));
            let y = timed("attn output", || o.linear(&w("attn_output"), None, &a));
            let y = o.norm(&y, &w("post_attention_norm"));
            o.add(&mut h, &y);

            // The shared FFN and the experts, side by side.
            let x = o.norm(&h, &w("ffn_norm"));
            let mut y = timed("shared ffn", || {
                let g = o.linear(&w("ffn_gate"), None, &x);
                let u = o.linear(&w("ffn_up"), None, &x);
                let z = o.gated_gelu(&g, &u);
                o.linear(&w("ffn_down"), None, &z)
            });
            y = o.norm(&y, &w("post_ffw_norm_1"));
            let x = o.norm(&h, &w("pre_ffw_norm_2"));
            let lg = timed("router", || {
                let mut s = self.vec(&format!("{p}.ffn_gate_inp.scale")).into_owned();
                s.iter_mut().for_each(|s| *s /= embed);
                let r = o.group_norm(&h, c.hidden, Some(&s), c.eps);
                o.linear(&w("ffn_gate_inp"), None, &r)
            });
            let ffn = Ffn {
                p: &p,
                bias: false,
                act: Act::Gelu,
                scale: Some(&format!("{p}.ffn_down_exps.scale")),
            };
            let e = timed("experts", || o.moe(l, &x, &lg, &ffn))?;
            let e = o.norm(&e, &w("post_ffw_norm_2"));
            o.add(&mut y, &e);
            let y = o.norm(&y, &w("post_ffw_norm"));
            o.add(&mut h, &y);
            o.scale(&mut h, self.vec(&w("layer_output_scale"))[0]);
        }
        st.pos += tokens.len();
        Ok(h)
    }
}
