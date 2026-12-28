//! EAGLE-3 draft model for gpt-oss (GGUF architecture `eagle3`), as llama.cpp's
//! `src/models/eagle3.cpp`: one dense attention block that takes a token and
//! `g`, a projection of three of the target's residual streams one position
//! before it. It drafts the token after, over its own small vocabulary.

use super::attend::{Heads, Keys, attend};
use super::{Arch, Config, LayerState, Model, MtpOut, SMALL_PASS, bad, rms_norm, silu};
use crate::gguf::{GgmlType, Gguf};
use serde_json::Value;
use std::collections::HashMap;
use std::io;

/// The prefix `Gguf::add` gives the draft model's tensors.
const P: &str = "eagle3.";

pub(super) struct Eagle {
    /// The target layers whose inputs feed the draft, in the order of `fc`.
    pub layers: [usize; 3],
    n_heads: usize,
    n_kv: usize,
    head_dim: usize,
    theta: f32,
    eps: f32,
    /// The target's token id of each of the draft head's.
    pub d2t: Vec<u32>,
}

impl Eagle {
    /// `meta`: the draft file's, after `g.add` of it.
    pub fn load(g: &Gguf, meta: &HashMap<String, Value>, c: &Config) -> io::Result<Self> {
        if c.arch != Arch::GptOss {
            return Err(bad("an EAGLE-3 draft model is for gpt-oss only"));
        }
        let get = |k: &str| {
            meta.get(&format!("eagle3.{k}"))
                .ok_or_else(|| bad(format!("missing eagle3.{k}")))
        };
        let u = |k: &str| {
            let v = get(k)?.as_u64().ok_or_else(|| bad(format!("eagle3.{k}")))?;
            Ok::<_, io::Error>(v as usize)
        };
        let f = |k: &str| {
            let v = get(k)?.as_f64().ok_or_else(|| bad(format!("eagle3.{k}")))?;
            Ok::<_, io::Error>(v as f32)
        };
        for k in ["norm_before_residual", "norm_before_fc"] {
            if get(k)?.as_bool() != Some(true) {
                return Err(bad(format!("eagle3.{k} = false is not supported")));
            }
        }
        if u("block_count")? != 1 {
            return Err(bad("an EAGLE-3 draft model with several blocks"));
        }
        let hidden = u("target_hidden_size")?;
        if hidden != c.hidden {
            return Err(bad(format!(
                "drafts for a hidden size of {hidden}, not this model's {}",
                c.hidden
            )));
        }
        let layers: Vec<usize> = get("target_layers")?
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_u64)
            .map(|l| l as usize)
            .collect();
        let layers: [usize; 3] = layers
            .try_into()
            .ok()
            .filter(|l: &[usize; 3]| l.iter().all(|&l| l < c.layers))
            .ok_or_else(|| {
                bad(format!(
                    "eagle3.target_layers: not 3 of {} layers",
                    c.layers
                ))
            })?;
        let d = u("embedding_length")?;
        let (n_heads, n_kv) = (u("attention.head_count")?, u("attention.head_count_kv")?);
        let head_dim = u("attention.key_length")?;
        let ff = u("feed_forward_length")?;
        let dims = |n: &str| g.get(&format!("{P}{n}.weight")).map(|t| t.dims.clone());
        let vocab = dims("token_embd")?.get(1).copied().unwrap_or(0) as usize;
        if vocab != c.vocab {
            return Err(bad(format!(
                "drafts for a vocabulary of {vocab}, not this model's {}",
                c.vocab
            )));
        }
        let map = g.get(&format!("{P}d2t"))?;
        let n = dims("output")?.get(1).copied().unwrap_or(0);
        let want = [
            ("token_embd", vec![d, vocab]),
            ("output", vec![d, n as usize]),
            ("output_norm", vec![d]),
            ("enc.output_norm", vec![3 * hidden]),
            ("fc", vec![3 * hidden, d]),
            ("blk.0.attn_norm", vec![d]),
            ("blk.0.attn_norm_2", vec![d]),
            ("blk.0.attn_q", vec![2 * d, n_heads * head_dim]),
            ("blk.0.attn_k", vec![2 * d, n_kv * head_dim]),
            ("blk.0.attn_v", vec![2 * d, n_kv * head_dim]),
            ("blk.0.attn_output", vec![n_heads * head_dim, d]),
            ("blk.0.ffn_norm", vec![d]),
            ("blk.0.ffn_gate", vec![d, ff]),
            ("blk.0.ffn_up", vec![d, ff]),
            ("blk.0.ffn_down", vec![ff, d]),
        ];
        for (name, want) in want {
            if !dims(name)?.iter().map(|&x| x as usize).eq(want) {
                return Err(bad(format!("wrong shape of {name}")));
            }
        }
        let d2t: Vec<u32> = (map.ty == GgmlType::Other(27) && map.dims == [n])
            .then(|| g.bytes(&format!("{P}d2t")))
            .transpose()?
            .into_iter()
            .flat_map(|b| b.chunks_exact(8))
            .map(|b| u64::from_le_bytes(b.try_into().expect("8 bytes")))
            .filter(|&t| t < c.vocab as u64)
            .map(|t| t as u32)
            .collect();
        if d2t.len() as u64 != n {
            return Err(bad("d2t does not map the draft's tokens to this model's"));
        }
        Ok(Self {
            layers,
            n_heads,
            n_kv,
            head_dim,
            theta: f("rope.freq_base")?,
            eps: f("attention.layer_norm_rms_epsilon")?,
            d2t,
        })
    }

    pub fn kvdim(&self) -> usize {
        self.n_kv * self.head_dim
    }
}

/// RoPE on pairs of neighbours (llama.cpp's `LLAMA_ROPE_TYPE_NORM`).
fn rope_pairs(x: &mut [f32], theta: f32, pos: f32) {
    let dims = x.len() as f32;
    for (i, p) in x.chunks_exact_mut(2).enumerate() {
        let (s, c) = (pos * theta.powf(-(2.0 * i as f32) / dims)).sin_cos();
        (p[0], p[1]) = (p[0] * c - p[1] * s, p[0] * s + p[1] * c);
    }
}

impl Model {
    /// A product of the draft model. Those of a draft step are small: one GPU
    /// submission and wait for each costs more than the CPU, so only a
    /// prompt's batches go to the GPU.
    fn eagle_mm(&self, name: &str, x: &[Vec<f32>]) -> Vec<Vec<f32>> {
        if x.len() > SMALL_PASS {
            self.mm(name, x)
        } else {
            self.m(name).matmul(x)
        }
    }

    /// `g` of each row of `taps` (the three target streams side by side).
    pub(super) fn eagle_project(&self, e: &Eagle, taps: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let w = self.vec(&format!("{P}enc.output_norm.weight"));
        let x: Vec<Vec<f32>> = taps
            .iter()
            .map(|t| rms_norm(t, &w, t.len(), e.eps))
            .collect();
        self.eagle_mm(&format!("{P}fc.weight"), &x)
    }

    /// [`Self::mtp_block`] for EAGLE-3: each `g` of `gs` with the token after
    /// it, at the positions from the end of `kv`. With `head`, also returns the
    /// outputs before the last norm (the next draft step's `g`) and the logits
    /// over the draft's vocabulary; without, only fills `kv`.
    pub(super) fn eagle_block(
        &self,
        e: &Eagle,
        kv: &mut LayerState,
        gs: &[Vec<f32>],
        tokens: &[u32],
        head: bool,
    ) -> io::Result<MtpOut> {
        let name = |n: &str| format!("{P}{n}.weight");
        let norm = |x: &[f32], w: &[f32]| rms_norm(x, w, x.len(), e.eps);
        let (ne, ng) = (
            self.vec(&name("blk.0.attn_norm")),
            self.vec(&name("blk.0.attn_norm_2")),
        );
        let gs: Vec<Vec<f32>> = gs.iter().map(|g| norm(g, &ng)).collect();
        let x = tokens
            .iter()
            .zip(&gs)
            .map(|(&t, g)| {
                let row = self.g.row(&name("token_embd"), t as usize)?;
                Ok([norm(&row, &ne), g.clone()].concat())
            })
            .collect::<io::Result<Vec<_>>>()?;
        let LayerState::Attn { k: kc, v: vc, .. } = kv else {
            unreachable!("the draft cache is an attention cache")
        };
        let pos = kc.len() / e.kvdim();
        let rope = |mut rows: Vec<Vec<f32>>| {
            for (t, row) in rows.iter_mut().enumerate() {
                let p = (pos + t) as f32;
                row.chunks_mut(e.head_dim)
                    .for_each(|h| rope_pairs(h, e.theta, p));
            }
            rows
        };
        let k = rope(self.eagle_mm(&name("blk.0.attn_k"), &x));
        for (k, v) in k.iter().zip(self.eagle_mm(&name("blk.0.attn_v"), &x)) {
            kc.extend_from_slice(k);
            vc.extend_from_slice(&v);
        }
        if !head {
            return Ok((vec![], None));
        }
        let q = rope(self.eagle_mm(&name("blk.0.attn_q"), &x));
        let q: Vec<&[f32]> = q.iter().map(Vec::as_slice).collect();
        let keys: Vec<Keys> = (0..q.len()).map(|t| Keys::Span(0, pos + t + 1)).collect();
        let heads = Heads {
            nkv: e.n_kv,
            group: e.n_heads / e.n_kv,
            hd: e.head_dim,
            scale: 1.0 / (e.head_dim as f32).sqrt(),
        };
        let a = attend(heads, &q, kc.view(), vc.view(), &keys, None, None);
        let add = |mut x: Vec<Vec<f32>>, y: &[Vec<f32>]| {
            for (x, y) in x.iter_mut().zip(y) {
                x.iter_mut().zip(y).for_each(|(x, y)| *x += y);
            }
            x
        };
        // The residual is the normed `g`.
        let h = add(self.eagle_mm(&name("blk.0.attn_output"), &a), &gs);
        let w = self.vec(&name("blk.0.ffn_norm"));
        let y: Vec<Vec<f32>> = h.iter().map(|h| norm(h, &w)).collect();
        let mut gate = self.eagle_mm(&name("blk.0.ffn_gate"), &y);
        for (g, u) in gate
            .iter_mut()
            .zip(self.eagle_mm(&name("blk.0.ffn_up"), &y))
        {
            g.iter_mut().zip(u).for_each(|(g, u)| *g = silu(*g) * u);
        }
        let out = add(self.eagle_mm(&name("blk.0.ffn_down"), &gate), &h);
        let w = self.vec(&name("output_norm"));
        let y: Vec<Vec<f32>> = out.iter().map(|o| norm(o, &w)).collect();
        let logits = self.eagle_mm(&name("output"), &y);
        Ok((out, Some(logits)))
    }
}
