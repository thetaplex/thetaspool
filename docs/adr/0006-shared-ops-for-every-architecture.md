# 6. Shared ops for every architecture on the GPU

Date: 2026-12-09

## Status

Accepted. Supersedes the routing bullet of ADR 4.

## Context

ADR 4 put Qwen4 on the GPU with its own layer code. gpt-oss stayed on the CPU
(4.3 tokens/s). Writing every architecture twice, once per backend, does not
scale. ADR 5 keeps all experts in RAM when they fit, so the expert set of a
layer is known before routing.

## Decision

- Architectures other than Qwen4 are written once, against an `Ops` trait
  (`src/model/ops.rs`): norm, linear (with bias), add, RoPE (YaRN), attention
  (sliding window, sinks), MoE. `CpuOps` and `GpuOps` implement it.
- `GpuOps` runs an op on the CPU when the GPU has no kernel for its weight
  type, so every model runs on the GPU.
- GPU matrix kernels exist per quant type, MXFP4, Q4_0, Q5_0 and Q6_K included.
  Biases are added inside the matrix kernels.
- When every expert is in RAM and a batch has at most 4 tokens, top-k routing
  runs on the GPU and the layer does not wait for the CPU. Otherwise routing
  stays on the CPU, as in ADR 4.
- Qwen4 keeps its GPU layer code; it uses the GPU routing too.

## Consequences

- A new architecture needs only its layer code on `Ops`; a new op needs a CPU
  and a GPU version.
- With GPU routing the expert kernels sum in another order, so logits differ
  from the CPU-routed path by float rounding (below 1e-4 in the tests).
