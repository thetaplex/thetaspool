# 4. A Metal backend on Apple silicon

Date: 2026-12-09

## Status

Accepted

## Context

On an M3 Pro the CPU path decodes Qwen4-35B-A3B at about 9 tokens/s and an
agent turn takes 15–17 s. The GPU shares the same memory and has several times
the bandwidth the CPU cores can use. ADR 2 kept platform code to file I/O.

## Decision

On macOS, run whole layers on the GPU through Metal when the device has unified
memory and every matrix the GPU path multiplies has a kernel. Otherwise, and
with `--cpu`, use the CPU path unchanged.

- Shaders are Metal source compiled at start-up; Objective-C calls go through
  `objc2` only. No MLX, no Metal bindings crate.
- Weights stay in the memory-mapped GGUF and in the expert cache; the GPU reads
  them in place (no-copy buffers). Expert streaming and the cache budget work
  as on the CPU.
- Routing (top-k) and expert loads stay on the CPU: one GPU wait per layer.
- The expert cache defaults to half the RAM less 4 GB, within 3–24 GB, on every
  platform; `--budget-gb` overrides it.

## Consequences

- Platform code now also lives in `src/metal/` and `src/model/gpu.rs`, behind
  `cfg(target_os = "macos")`. Linux and Windows builds do not change.
- Every layer exists twice (CPU and GPU). `tests/synthetic.rs` checks that both
  give the same logits within 1e-3, and perplexity is checked on the real model.
- Output matches the CPU path closely but not bit for bit, so greedy replies can
  differ after some tokens.
