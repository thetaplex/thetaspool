# 33. Share key and value loads across gpt-oss query heads on CUDA prompts

Date: 2026-12-25

## Status

Proposed

## Context

The CUDA `attn` kernel reads every visible key and value separately for each
query head and token. In gpt-oss-20b, eight adjacent query heads share one key
and value head, and attention takes most of the GPU time of a long prompt.
Qwen4 prompts already share those reads in a half-precision tensor-core kernel.

## Decision

Extend that kernel rather than write another. New entries (`attention_oss8` for
head width 64, `attention_oss` for other widths) switch on, at compile time,
a learned sink per head (one more logit, already in logit units, with no value),
a sliding window (loading starts at the 32-key chunk of the oldest key the
tile's first token sees) and no output gate. The Qwen4 entries compile with
these off.

Use them for more than 16 tokens, eight query heads per key and value head, a
head width that is a multiple of 32 up to 256, and a GPU with tensor cores.
Replies and other shapes stay on `attn`.

## Consequences

gpt-oss prompts round differently: greedy text can differ from the `attn`
kernel. CUDA tests compare both new entries with an f64 CPU sum around the
window boundary.
