# 14. Cold-start expert reads

Date: 2026-12-10

## Status

Proposed, deferred. Nothing is built yet; revisit when cold starts or
machines too small for all experts are the focus.

## Context

Since ADR 13, experts are windows into one mapping of each model file, filled
from the OS page cache by a buffered read. Restarts find them in memory. A
true cold start (page cache dropped) still pays for the copy through the page
cache on every miss.

Measured on a 16 GB c7gd.2xlarge (Graviton3), Qwen4-35B-A3B, 105-token reply,
commit `c1c85f4`:

| Start | Decode, tokens/s |
|---|---|
| ThetaSpool, cold, mapped (default) | 10.70 |
| ThetaSpool, cold, `--direct-io` (earlier commit) | 11.5 |
| ThetaSpool, restart | 16.2 |

## Decision

When this is taken up, do it in this order:

1. **Read cold misses directly.** Before reading an expert, ask the OS whether
   its pages are resident (`mincore`). Resident: map it as now (restarts stay
   fast). Not resident: read it uncached into a private buffer, as
   `--direct-io` does, skipping the copy through the page cache. After the
   reply, fill the page cache with those experts in the background so the next
   restart still finds them. Expected: cold decode about 10.7 → 11.5 tokens/s
   (+7 %), the measured `--direct-io` figure. About half a day.
2. **Read the next layer's experts early.** While a layer computes, apply the
   next layer's router to the current hidden state and start reading the
   experts it is likely to pick, so SSD reads overlap compute. Expected:
   10–20 % on cold starts and on machines that cannot hold every expert, at
   the cost of wasted reads when the guess is wrong. About 1–2 days.

Recommended: 1 first; 2 when small machines are the focus.

## Consequences

- No code changes until this ADR is accepted.
- Option 1 gives back part of ADR 13's single read path: Unix would have both
  mapped and uncached expert buffers, and a background pass that fills the
  page cache after a reply.
- Option 2 changes what is read and when, so hit rates and SSD traffic need
  re-measuring on every machine profile, including the 4 GB and 8 GB ones.
