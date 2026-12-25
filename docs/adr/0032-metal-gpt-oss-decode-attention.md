# 32. Share key and value loads across gpt-oss query heads on Metal

Date: 2026-12-25

## Status

Accepted

## Context

The general Metal attention kernel reads the entire visible cache separately
for each query head. In gpt-oss-20b, eight adjacent query heads share one
key and value head. Qwen already exploits this grouping for short batches.

## Decision

Use the grouped kernel for gpt-oss batches of one to seven tokens when the
head ratio is eight and the head width is 64, 128 or 256. Keep the existing
prompt and fallback kernels. For each token, begin at the oldest key inside
its sliding window. Full attention starts at key zero.

Each group splits the visible keys into chunks. When combining the partial
softmax sums, include the learned sink once in the maximum and denominator.
It contributes no value. Qwen continues to apply its output gate and can
use the indexer's key selection.

## Consequences

Grouped attention needs scratch space and a second dispatch. Short contexts
may gain little. The order of floating-point additions changes. The Metal
test compares against a CPU sum around the window boundary and with empty
chunks, with a separate check for gated attention.
