# 47. Team threads take contiguous shares and steal

Date: 2026-12-28

## Status

Accepted

## Context

A CPU reply is many small jobs on the spinning team (ADR 23), most of them
matrix products cut into tiles of 32 rows. The threads took tiles from one
shared counter, so a thread's next tile was rarely next to its last one, and
the hardware prefetcher started again at every tile.

In a microbenchmark of Q4_K matrices in memory, on 5 threads of an M3 Pro:

| Work order | GMAC/s |
|---|---:|
| 32-row tiles from a shared counter | 96 |
| 32-row tiles, fixed and interleaved (no counter) | 99 |
| 32-row tiles, each thread in its own part but out of order | 109 |
| One contiguous part a thread | 146 |

One thread alone fell from 30 to 20 GMAC/s when it took its tiles out of order.
So the cause is the order, not the counter.

## Decision

Each thread of a job starts with a contiguous share of the indices and takes
from its front. A thread with nothing left takes the back half of the largest
share left (`team.rs`). The number of shares is the number of threads in the
job.

## Consequences

- The output does not change: only which thread computes an index.
- A slow core, or a worker that wakes late, still gives its work away, so the
  split needs no knowledge of the machine.
- One fixed contiguous part a thread was not chosen: with more threads than
  performance cores it fell to about half, as every job waited for the slowest.
- Jobs on rayon (prompts) do not change.
- A thread may leave a job only after it has seen every share empty. Commit
  b9f3fca gave up when the share it picked had just emptied, so a sleeping
  worker's indices never ran and results were wrong. Do not take b9f3fca
  without 3fa5526.
