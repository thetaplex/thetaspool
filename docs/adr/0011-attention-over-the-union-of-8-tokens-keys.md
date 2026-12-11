# 11. Attention over the union of 8 tokens' keys

Date: 2026-12-10

## Status

Accepted. Supersedes the `fattn_sel` part of ADR 10.

## Context

After ADR 10, attention was the largest kernel left in Qwen4 prompts past
2,048 tokens: 2.2 s of 11.3 s of GPU time at 4.6k tokens on an M3 Pro.
`fattn_sel` read each token's selected keys and values once per KV group,
and `fattn` read them once per query head. Both ran at about 0.7 TFLOP/s,
held back by loads and barriers, not arithmetic.

The QSA key lists of neighbouring tokens mostly agree: the union of 8
consecutive tokens' lists is 1.3 to 1.6 times one list.

The CPU work around the GPU was also slow at 4.6k tokens: building the key
lists took 0.11 s and the n-gram (PLE) mix ran one token at a time (0.34 s),
both with the GPU idle.

## Decision

- Qwen4 attention for 8 or more tokens runs `fattn_union`: one threadgroup
  per (8 tokens, KV group), HD / 64 simdgroups per token. Every key and value
  load serves the 8 tokens and the 8 heads of the group. Each key carries an
  8-bit mask of the tokens that chose it; a token's scores for other keys are
  dropped before the softmax.
- Within the QSA budget the same kernel runs causal attention, with the masks
  made from positions instead of lists.
- Key lists are built per run of 8 tokens from the chosen blocks, by marking
  a byte per position, in key order.
- PLE reads each distinct n-gram row once, in file order; the gating and the
  conv run in parallel over tokens (the conv only reads earlier rows).
- `fattn` stays for gpt-oss (sinks, sliding window) and for other head
  ratios.

## Consequences

- Greedy output is unchanged token for token at 673 and 4.6k tokens, and
  with MTP drafts.
- Attention GPU time at 4.6k tokens: 2.2 s to 1.1 s. Masked keys cost
  arithmetic (up to 1.6 times the useful products), which the shared loads
  more than repay.
- M3 Pro, same session: Qwen4 4.6k-token prompt 327 → 368 tokens/s;
  673 tokens about 388.
- What is left at 4.6k tokens is the dense and expert matrix products, near
  3.3 TFLOP/s in float tiles. Larger register tiles spilled and half tiles
  gave no gain on the M3 Pro.
