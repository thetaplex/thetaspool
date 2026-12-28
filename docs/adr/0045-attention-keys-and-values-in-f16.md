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
   the draft caches. Vulkan keeps this cache too, and its attention (ADR 50)
   reads a copy of it on the GPU.
2. Attention converts as it reads: `fcvtl` on ARM64, F16C on x86-64 when it
   is there, and a scalar path otherwise. No f32 copy of a cache is
   kept. On x86-64 a batch converts one layer's keys and values to f32 once,
   for that call only: converting them again for every query made a 715-token
   gpt-oss prompt spend 21 % more time in attention than with f32 caches
   (i7-1265U). The memory budget counts this copy (ADR 43).
   ARM64 keeps the copy in f16: converting it once was slower there (M3 Pro).
3. A value outside the f16 range is kept as the largest f16 of its sign.
   llama.cpp makes it infinity, which spoils every later token.
4. Metal and CUDA keep f16 too.
   - The Metal kernels read it and keep their sums in f32. A GPU pass computes
     new keys and values in f32, and a kernel narrows them into the cache.
   - The CUDA kernels convert as they read, and the prompt attention gives the
     stored values to the tensor cores as they are. New keys and values are
     converted on the GPU, to the same bits as on the CPU.
   - What the CPU computes itself, such as a draft block on Metal, it narrows
     on the CPU.
5. Recurrent state (DeltaNet, Inkling's short convolutions) stays f32, as
   llama.cpp's does: its rounding errors would add up from token to token.
6. The indexer's keys stay f32. The CPU reads them only when a block fills, so
   f16 would save memory and no time. They take as much as one layer's f16
   keys and values, and llama.cpp keeps them in f16.

## Consequences

- Attention state is half the size on the CPU, Metal and CUDA. On Metal (M3
  Pro, a 256-token reply): gpt-oss-20b 153.1 to 76.5 MB after 1,302 prompt
  tokens and 652.8 to 326.4 MB after 6,386; Gemma 4 26B 741.2 to 370.6 MB
  after 1,390 and 3322.9 to 1661.4 MB after 7,120; Qwen4 35B 142.3 to 109.4 MB
  (its DeltaNet state and indexer keys stay f32). On CUDA (Tesla T4),
  gpt-oss-20b after 6,514 prompt tokens: 653 to 326 MB.
- Logits differ slightly from the f32 ones, and so can a reply's wording. The
  backends also differ from each other: a sum that differs in its last bits can
  round to another f16.
- The CPU keeps an f32 path, which only tests use: two reference tests compare
  the engine with a plain f32 implementation.
