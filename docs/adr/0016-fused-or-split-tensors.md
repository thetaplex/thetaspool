# 16. Fused or split tensors

Date: 2026-12-11

## Status

Accepted

## Context

Older GGUF files (such as the `ggml-org` Qwen4-35B GGUF) store `attn_qkv_gate`,
`ssm_beta_alpha`, and `hc_attn_down_inject` / `hc_ffn_down_inject` as fused
tensors. Files from newer GGUF converters (such as the `bartowski` and
`unsloth` Qwen3.8-Flash-Next GGUFs) store each as two tensors (`attn_qkv` +
`attn_gate`, `ssm_beta` + `ssm_alpha`, `hc_*_down` + `hc_*_inject`), sometimes
of different quant types (for example `Q6_K` for `attn_qkv` and `Q4_K` for
`attn_gate`), and omit `attention.recurrent_layers`.

## Decision

On the CPU path, when a fused tensor name is missing, `Model::mm` multiplies by
both part tensors and concatenates the results (A rows then B rows), using
`fn split_fused` in `src/model.rs`. Parts are not merged at load time because
they may differ in quant type.

When `attention.recurrent_layers` is absent, layer kinds default to every
`full_attention_interval`-th layer (default 4) being full attention.

## Consequences

Split files run two matrix products instead of one for these three projections.

Metal (`src/model/gpu.rs`) and the CUDA layer path (`src/model/cuda_layers.rs`)
concatenate the two parts on the GPU with a `cat_rows` kernel, and the CUDA
per-op path (`src/model/cuda_ops.rs`, ADR 7) falls back to the CPU for split
files.
