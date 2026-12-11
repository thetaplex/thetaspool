# 10. Larger GPU batches and batched QSA attention

Date: 2026-12-10

## Status

Accepted. Amends the tile sizes of ADR 9.

## Context

After ADR 9, Qwen4-35B-A3B prompt processing on an M3 Pro ran at about 325
tokens/s for a 673-token prompt and 196 tokens/s for 4.6k tokens. Profiling
showed:

- Past 2,048 tokens, attention over the QSA-selected keys ran one (head,
  query) at a time: about 30% of the GPU time at 4.6k tokens.
- The CPU picked the QSA keys of a batch one token at a time, with a dot
  product that does not vectorise, while the GPU waited: about 4 s of 20 s.
- With 512-token batches, Qwen4's 256 experts get about 16 users each, so
  expert tiles ran in 16-user tiles about 70% full.
- The n-gram (PLE) rows were read with the GPU waiting.

The GPU is busy about 96% of each reply token, running a chain of about 700
dependent kernels near memory speed. One command buffer per token was slower
(the GPU waits for the CPU to record the whole token), and fusing small
kernels gave no measurable gain.

## Decision

- QSA attention for 8 or more queries runs as 8x8 matrix products
  (`fattn_sel`): a threadgroup takes one token and one KV group, whose 8 query
  heads share the token's key list. Needs `n_heads / n_kv == 8`; otherwise
  the per-token kernel stays.
- Attention kernels keep queries in registers and stage keys, then values,
  in one tile, so they use a third of the threadgroup memory.
- QSA key selection runs in parallel over a batch's tokens; block scores
  sum in 8 lanes.
- Prompt batches default to 2048 tokens on the GPU (512 on the CPU, where
  memory is tighter). Peak memory rises about 0.9 GB.
- Routed-expert tiles hold 32 users at every batch size; an expert's last
  16 or fewer users take a 16-user tile.
- PLE rows are read on another thread while the GPU runs the layers before;
  their products run in the layer batch. Only one thread records GPU work:
  the buffer pool assumes one sequence of command buffers.

## Consequences

- Greedy output is unchanged token for token at 673 and 4.6k tokens for
  Qwen4 and gpt-oss.
- M3 Pro, warm: Qwen4 prompt 323 → 376 tokens/s at 673 tokens and
  197 → 344 at 4.6k; gpt-oss 380 → 449 at 673.
- Reply speed is unchanged in kind (about 28 tokens/s).
- The remaining prompt overhead is mostly attention (K and V are re-read per
  head group and token) and expert tile padding.
