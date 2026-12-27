# 39. Gemma 4 on the CPU first

Date: 2026-12-27

## Status

Proposed

## Context

Gemma 4 26B A4B (`gemma4`) is a MoE model with 128 experts a layer, 8 used.
Its layers differ from each other: most attend to a window with 8 KV heads of
256, every 6th attends to everything with 2 KV heads of 512, its own RoPE base
and most of each head unrotated. It also has RMS norms on queries, keys and
values, a shared FFN beside the experts, gate and up fused in one expert
tensor, and a factor per expert on the experts' output. No GPU backend has
these ops.

## Decision

- Follow llama.cpp's `models/gemma4.cpp`.
- Write the layers against `Ops` (ADR 6). The new ops have default versions
  on CPU rows, which a GPU backend can replace one by one.
- A `gemma4` model uses the CPU even when a GPU is found, and says so. We
  rejected a load error, which leaves nothing to run, and a GPU that falls
  back op by op, which the CUDA and Vulkan backends cannot do and which is not
  tested on Metal.
- The expert cache reads a fused `ffn_gate_up_exps` tensor as two halves of
  each expert, so the file stays as published.
- A layer without `attn_v` uses its keys, before their norm, as values. The full
  layers of 26B are like this.
- The tokenizer puts BOS before every text, as llama.cpp does.

We rejected the dense and small Gemma 4 models (per-layer embeddings, shared
KV): they are other code, and the loader refuses them.

## Consequences

- Gemma 4 replies are CPU speed until the GPU backends gain its ops.
- Sliding-window layers keep their whole KV cache, as gpt-oss's do.
- There is no draft model for it.
