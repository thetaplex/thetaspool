# 45. Attention keys and values in f16

Date: 2026-12-28

## Status

Accepted

## Context

A reply token reads every key and value in its window. For Gemma 4 26B after
1,400 tokens that is about 480 MB in f32, and llama.cpp, which keeps them in
f16, loses 15 ms a token when told to use f32 (58 against 43 ms, M3 Pro).

## Decision

1. The CPU keeps attention keys and values as f16, for every architecture and
   the draft caches. Vulkan uses the CPU attention, so it does too.
2. Attention converts as it reads: `fcvtl` on ARM64, F16C on x86-64 when it
   is there, and a scalar path otherwise. There is no f32 copy of a cache.
3. A value outside the f16 range is kept as the largest f16 of its sign.
   llama.cpp makes it infinity, which spoils every later token.
4. Metal keeps f16 too. Its kernels read it and keep their sums in f32. A
   GPU pass computes new keys and values in f32, and a kernel narrows them
   into the cache; the CPU draft blocks narrow on the CPU.
   CUDA keeps f32: its kernels read and write the caches as f32.
   The type of a cache follows the backend, not the model.
5. Recurrent state (DeltaNet, Inkling's short convolutions) stays f32, as
   llama.cpp's does: its rounding errors would add up from token to token.
6. The indexer's keys stay f32. The CPU reads them only when a block fills, so
   f16 would save memory and no time. They take as much as one layer's f16
   keys and values, and llama.cpp keeps them in f16.

## Consequences

- Attention state is half the size on the CPU and Metal.
- CPU and Metal logits differ slightly from the f32 ones, and so can a reply's
  wording. The CPU's and Metal's still differ from each other: a sum that
  differs in its last bits can round to another f16.
- Two element types in the attention code, while CUDA keeps f32.
