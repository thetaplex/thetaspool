# 41. Gemma 4 on Metal

Date: 2026-12-27

## Status

Proposed

## Context

ADR 39 put Gemma 4 on the CPU. Its new ops run on CPU rows by default, which on
a GPU is a wait for each. Its full attention has heads of 512, its experts use
GELU and have a factor each, and its output matrix has 262,144 rows (Q6_K in
26B).

## Decision

- Metal takes `gemma4`. CUDA and Vulkan say so and use the CPU, as before.
- Metal has its own `group_norm` (the RMSNorm kernel), `rope_scaled` (angles
  made on the CPU), `gated_gelu` and `scale`.
- Attention reads the layer's KV shape. The attention kernels take heads of 512.
- An expert's factor multiplies its routing weight: on the CPU where the CPU
  routes, and in one small kernel where the GPU routes.
- The GELU kernel clamps the argument of `tanh`: under fast math a large one
  gave NaN.
- A single token uses the kernel with one threadgroup per head (`attn`). The
  matrix kernel (`fattn`) pads one query to eight: replies to a 987-token
  prompt ran at 13.7 tokens/s with it and 23.8 with `attn` (M3 Pro).

## Consequences

- Metal keeps activations in f32, while the CPU rounds them for quantised
  matrices, so their logits differ a little and a near tie may go another way.
- Replies are slower than llama.cpp on Metal (24 to 42 tokens/s, M3 Pro,
  987-token prompt). The largest GPU costs left are attention, the expert
  products and the output matrix.
- There is no draft model for it.
