# 15. Qwen4 layers on the CUDA GPU

Date: 2026-12-10

## Status

Accepted

## Context

ADR 7 ran Qwen4 on CUDA as the CPU layer code with GPU matrix products and
expert hooks. Each hook uploaded its input and read its result back, so a
decode token waited for the GPU about 400 times, and DeltaNet state and the
KV cache crossed PCIe every layer. On a T4 this gave about 7 to 13 tokens/s.
The Metal backend (ADR 4) already keeps the streams on the GPU with one wait
per layer.

## Decision

Qwen4's layers run on the CUDA GPU as Metal's do (`src/model/cuda_layers.rs`):
the streams stay in VRAM for the whole call; each layer waits once, to read the
router logits for CPU top-k (plus PLE layers, and the QSA indexer past its
budget). Hyper-connections, DeltaNet, attention, the shared expert, the MoE
sum and the next layer's norm are kernels on one stream. DeltaNet state and
the KV cache live in their `Store`'s GPU copy; the RAM copy is marked stale
and copied back only when the CPU reads it. A buffer that does not fit gives
up expert slots instead of failing.

The path is used without a probe or undo history (MTP drafts and verify keep
the ADR 7 path) and only when every trunk matrix has a CUDA kernel.

## Consequences

On a T4 with Qwen4-35B-A3B Q4_K_M: decode 18 tokens/s in a fresh process,
30.5 when the same prompt repeats (experts already in VRAM), up from 7 to 13
before. Prompts: 9 to 11 tokens/s cold, 109 warm (before: 9 and 53).

`Store` gains interior mutability for the lazy copy back, behind a mutex.
Attention is one head per block, not flash attention; long prompt batches may
want a better kernel.
