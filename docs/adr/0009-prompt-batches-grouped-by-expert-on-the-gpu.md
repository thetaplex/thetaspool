# 9. Prompt batches grouped by expert on the GPU

Date: 2026-12-09

## Status

Accepted. Extends the routing bullet of ADR 6 to batches.

## Context

With every expert in RAM, Metal prompt processing on Apple silicon for
gpt-oss-20b and Qwen4-35B-A3B already shared each weight read across a
512-token batch, but:

- each routed expert was its own matrix product, and experts with 8 users or
  fewer used the matrix-vector kernel, so a layer was hundreds of small
  dispatches;
- past 4 tokens, top-k routing ran on the CPU, so the GPU waited once per
  layer, and buffers were only reused after such a wait;
- the DeltaNet recurrence and attention ran one query token at a time.

## Decision

- All routed experts of a layer run as one tiled product per projection
  (`mmtid`): one threadgroup row per tile of 32 users of one expert, or 16
  when experts have few users each (Qwen4's 256 experts).
- When every expert is in RAM, a batch past 4 tokens is routed on the GPU:
  top-k with a count per expert, offsets and tiles, then a place for each
  user (`route_group`, `route_scan`, `route_scatter`). The CPU records every
  layer without waiting.
- Dropped GPU buffers return to the pool once the command buffers that could
  use them have completed, not only at a wait; a batch keeps at most 2
  command buffers running, which bounds the memory in flight.
- Attention over 8 or more queries runs as 8x8 matrix products with an online
  softmax (`fattn`). QSA-selected keys keep the per-token kernel.
- Activations stay f32, so greedy output does not change.

## Consequences

- Greedy output matches the previous version token for token at 512 and 4k
  tokens for both models.
- Users of one expert are placed in any order (atomic counters); each user's
  output does not depend on the order.
- The tiled kernel runs near the matrix-product rate the GPU reaches at all
  with this tile shape (`cargo bench --bench mm_gpu`); half precision did not
  help.
- When experts stream from disk, routing stays on the CPU as before.
