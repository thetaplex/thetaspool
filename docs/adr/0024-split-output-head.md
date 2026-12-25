# 24. The output head split in two planes, with an exact bound

Date: 2026-12-25

## Status

Accepted

## Context

A greedy pick needs only the largest logit, but the output head is one of the
largest reads of a reply token.

## Decision

1. On x86-64, `run` and `serve` hold a Q8_0 `output.weight` as two planes: the
   high and the low half of every weight.
2. A greedy pick first computes every row from the high plane. The error of a
   row is bounded by Cauchy-Schwarz, from one stored norm per row.
3. Only rows whose upper bound reaches the best lower bound are computed in
   full, so the pick, ties included, is the one the full logits give.
4. When too many rows survive, all are computed; after repeated failures the
   coarse pass pauses and is tried again later.
5. MTP drafts use the coarse values: a wrong draft costs time, not text.

## Consequences

- The text does not change.
- The head is private memory in place of the file mapping, plus 4 bytes a row.
- A pass where the bound fails pays for both the coarse and the full product.
- `--no-lock` keeps the head whole.

Rejected: an approximate pick from the coarse plane, which would change text.
