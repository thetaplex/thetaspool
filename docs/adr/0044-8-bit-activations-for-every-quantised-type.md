# 44. Use 8-bit activations for every quantised weight type

Date: 2026-12-28

## Status

Accepted

## Context

Weights of some types were multiplied by 8-bit activations. Q5_K, Q4_1, Q5_1
and IQ4_XS were not: each row was decoded to f32 and multiplied with f32
activations. In Inkling 2 the Q5_K expert layers cost much more than the Q4_K
layers. llama.cpp quantises the activations for all these types.

## Decision

Every quantised type uses 8-bit activations in blocks of 32 (`quant::int_path`),
with the kernels of the other types. F32, F16 and BF16 stay in f32.

## Consequences

- Q5_K products are much faster on the CPU.
- A product differs from the f32 product by the rounding of the activations, in
  the same range as for Q4_K. Greedy text of a model with these types (Inkling 2,
  Qwen4 Flash) can differ from earlier versions.
- CUDA uses its integer kernels for these types. Metal and Vulkan do not change.
  On Metal, experts of a type without a Metal kernel still run on the CPU.
- No real model with Q4_1, Q5_1 or IQ4_XS tensors was run; tests use random
  blocks. The new CUDA kernels were not compiled or run on a GPU.
