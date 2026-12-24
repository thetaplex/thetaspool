# 22. CUDA: experts on both processors, copies on their own stream

Date: 2026-12-24

## Status

Accepted

## Context

ADR 15 put Qwen4's layers on the CUDA GPU. On a T4 (16 GB) not all experts fit
in VRAM, and for a long prompt the GPU waited for copies and for one-token
kernels: 885 prompt tokens ran at about 90 tok/s.

A missing expert can be copied to VRAM or computed on the CPU. Which is faster
depends on the machine and on how many tokens use the expert. If the two gave
different bits, the text would depend on timing.

## Decision

1. **The CPU and the GPU give the same bits for an expert.** Q4_K products are
   integer sums per super-block with the same float operations in the same
   order (`src/cuda/split.rs`, `q4k_tile`). Expert outputs are added in an order
   that does not depend on where each ran. Tests compare them bit by bit.
2. **Measured rates decide the split.** The times of copies, CPU experts and GPU
   experts are measured while running; no constant belongs to one GPU.
3. **Copies use their own stream.** The next layer's likely experts are copied
   ahead and the copy stops when the real routes are known. In a reply, a
   missing expert that runs on the CPU is copied to VRAM afterwards.
4. **Prompts use tiled kernels.** Q4_K experts use integer tiles. Q8_0 and BF16
   matrices use half-precision tensor cores, with a power-of-two scale per
   matrix so that no weight overflows.
5. **Long prompts are cut into equal parts** of at most 4,096 tokens, on CUDA
   only.

## Consequences

- The same prompt gives the same text, with MTP on or off, whatever is in VRAM.
- Greedy text on CUDA can differ from 0.1.4: the new kernels round differently.
- Only Qwen4-type models use this path. gpt-oss keeps the per-operation path
  (ADR 7).
- GPUs without tensor cores use the older kernels for Q8_0 and BF16.
- `src/cuda/` is several times larger, with more kernels to maintain.
