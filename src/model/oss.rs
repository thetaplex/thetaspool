//! gpt-oss (GGUF architecture `gpt-oss`): pre-norm attention with learned sinks,
//! sliding-window attention on alternate layers, YaRN RoPE, biased projections,
//! and a top-4 MoE with a clamped SwiGLU.

#[cfg(target_os = "macos")]
use super::ops::GpuOps;
use super::ops::{Act, Attn, CpuOps, Ffn, Ops};
use super::{Arch, Config, LayerState, Model, State, Undo, Yarn, bad, timed};
use crate::gguf::Gguf;
use serde_json::Value;
use std::io;

/// SwiGLU variant (`swiglu_oai`): gate clamped above, up clamped both ways.
const ALPHA: f32 = 1.702;
const LIMIT: f32 = 7.0;

pub(super) fn config(g: &Gguf) -> io::Result<Config> {
    let u = |k: &str| g.meta_u64(&format!("gpt-oss.{k}")).map(|v| v as usize);
    let f = |k: &str| {
        g.meta
            .get(&format!("gpt-oss.{k}"))
            .and_then(Value::as_f64)
            .ok_or_else(|| bad(format!("missing gpt-oss.{k}")))
    };
    let layers = u("block_count")?;
    let head_dim = u("attention.key_length")?;
    let yarn = match g
        .meta
        .get("gpt-oss.rope.scaling.type")
        .and_then(Value::as_str)
    {
        Some("yarn") => Some(Yarn {
            factor: f("rope.scaling.factor")? as f32,
            orig_ctx: f("rope.scaling.original_context_length")? as f32,
            beta_fast: f("rope.scaling.yarn_beta_fast").unwrap_or(32.0) as f32,
            beta_slow: f("rope.scaling.yarn_beta_slow").unwrap_or(1.0) as f32,
        }),
        _ => None,
    };
    Ok(Config {
        arch: Arch::GptOss,
        hidden: u("embedding_length")?,
        layers,
        vocab: g.get("token_embd.weight")?.dims[1] as usize,
        eps: f("attention.layer_norm_rms_epsilon")? as f32,
        is_linear: vec![false; layers],
        n_heads: u("attention.head_count")?,
        n_kv: u("attention.head_count_kv")?,
        head_dim,
        rope_dim: head_dim,
        rope_theta: f("rope.freq_base")? as f32,
        n_experts: u("expert_count")?,
        top_k: u("expert_used_count")?,
        hc: 1,
        yarn,
        swa: u("attention.sliding_window")?,
        // Alternating pattern of 2: even layers slide, odd layers see everything.
        swa_layers: (0..layers).map(|l| l % 2 == 0).collect(),
        ..Default::default()
    })
}

impl Model {
    pub(super) fn oss_layers(
        &self,
        st: &mut State,
        tokens: &[u32],
        undo: Option<&mut Undo>,
    ) -> io::Result<Vec<Vec<f32>>> {
        #[cfg(target_os = "macos")]
        if let Some(g) = &self.gpu {
            let mut o = GpuOps::new(self, g);
            let h = self.oss_forward(&mut o, st, tokens, undo)?;
            return Ok(o.read(&h));
        }
        #[cfg(feature = "cuda")]
        if let Some(g) = &self.cuda {
            let mut o = super::cuda_ops::CudaOps { m: self, g };
            let h = self.oss_forward(&mut o, st, tokens, undo)?;
            return Ok(o.read(&h));
        }
        self.oss_forward(&mut CpuOps(self), st, tokens, undo)
    }

    pub(super) fn oss_head(&self, hs: &[Vec<f32>]) -> Vec<Vec<f32>> {
        #[cfg(target_os = "macos")]
        if let Some(g) = &self.gpu {
            return head(&mut GpuOps::new(self, g), hs);
        }
        #[cfg(feature = "cuda")]
        if let Some(g) = &self.cuda {
            return head(&mut super::cuda_ops::CudaOps { m: self, g }, hs);
        }
        timed("head", || head(&mut CpuOps(self), hs))
    }

    /// The residual stream of each of `tokens` after the last layer.
    fn oss_forward<O: Ops>(
        &self,
        o: &mut O,
        st: &mut State,
        tokens: &[u32],
        undo: Option<&mut Undo>,
    ) -> io::Result<O::A> {
        let c = &self.cfg;
        let rows = tokens
            .iter()
            .map(|&t| self.g.row("token_embd.weight", t as usize))
            .collect::<io::Result<Vec<_>>>()?;
        let mut h = o.load(&rows);
        let pos = st.pos;
        if let Some(u) = undo {
            u.pos = pos;
            u.t = tokens.len();
            u.lin = vec![None; c.layers];
            u.ple = vec![None; c.layers];
        }
        let hd = c.head_dim;
        let ffn_act = Act::SwiGluOai {
            alpha: ALPHA,
            limit: LIMIT,
        };
        let tap = self.eagle.as_ref().map(|e| e.layers);
        let mut tapped: [Option<O::A>; 3] = Default::default();
        for l in 0..c.layers {
            // A layer's input, as llama.cpp's `t_layer_inp`. A copy, so that
            // a GPU does not wait here.
            for (k, _) in tap.iter().flatten().enumerate().filter(|x| *x.1 == l) {
                tapped[k] = Some(o.copy(&h));
            }
            let p = format!("blk.{l}");
            let w = |n: &str| format!("{p}.{n}.weight");
            let b = |n: &str| format!("{p}.{n}.bias");
            let x = o.norm(&h, &w("attn_norm"));
            let qkv = ["attn_q", "attn_k", "attn_v"].map(|n| (w(n), b(n)));
            let mut qkv = timed("attn qkv", || {
                o.linears(&qkv.each_ref().map(|(w, b)| (w.as_str(), b.as_str())), &x)
            })
            .into_iter();
            let mut next = || qkv.next().expect("one output per matrix");
            let (mut q, mut k, v) = (next(), next(), next());
            o.rope(&mut q, hd, pos, c.yarn.as_ref());
            o.rope(&mut k, hd, pos, c.yarn.as_ref());
            let LayerState::Attn { k: kc, v: vc, .. } = &mut st.layers[l] else {
                unreachable!("gpt-oss layers are all attention")
            };
            let spec = Attn {
                layer: l,
                window: if c.swa_layers[l] { c.swa } else { 0 },
                sinks: Some(&w("attn_sinks")),
                scale: 1.0 / (hd as f32).sqrt(),
                kv: None,
            };
            let a = timed("attention", || o.attention(&q, &k, &v, kc, vc, pos, &spec));
            let y = timed("attn output", || {
                o.linear(&w("attn_output"), Some(&b("attn_output")), &a)
            });
            o.add(&mut h, &y);
            let x = o.norm(&h, &w("post_attention_norm"));
            let lg = timed("router", || {
                o.linear(&w("ffn_gate_inp"), Some(&b("ffn_gate_inp")), &x)
            });
            let ffn = Ffn {
                p: &p,
                bias: true,
                act: ffn_act,
                scale: None,
            };
            let y = timed("experts", || o.moe(l, &x, &lg, &ffn))?;
            o.add(&mut h, &y);
        }
        if tap.is_some() {
            // The first read waits for the whole pass; the others do not.
            let tapped = tapped.map(|x| o.read(&x.expect("a layer of this model")));
            st.tapped = (0..tokens.len())
                .map(|t| tapped.each_ref().map(|s| s[t].as_slice()).concat())
                .collect();
        }
        st.pos += tokens.len();
        Ok(h)
    }
}

fn head<O: Ops>(o: &mut O, hs: &[Vec<f32>]) -> Vec<Vec<f32>> {
    let h = o.load(hs);
    let x = o.norm(&h, "output_norm.weight");
    let y = o.linear("output.weight", None, &x);
    o.read(&y)
}
