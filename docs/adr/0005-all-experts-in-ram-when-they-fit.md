# 5. All experts in RAM when they fit

Date: 2026-12-09

## Status

Accepted. Supersedes the cache-size default in ADR 4.

## Context

ADR 4 sized the expert cache at half the RAM less 4 GB, within 3–24 GB. On a
36 GB Mac that is 15.3 GB, less than Qwen4's 18.1 GB of experts, so the model
kept streaming from the SSD although it fitted in RAM. Total RAM is also the
wrong measure: on a machine whose other programs already fill memory, a large
cache pushes them into swap, and macOS compresses the cache's own pages, which
made decoding slower than streaming (5–6 against 15 tokens/s, measured).

## Decision

- Without `--budget-gb`, the budget is the memory free at start less 5 GB, at
  least 3 GB. Free memory is free, file-cache and purgeable pages on macOS,
  `MemAvailable` on Linux, bounded by a cgroup's limit less its usage. Where it
  is unknown (Windows), ADR 4's RAM rule stays.
- When the budget holds every expert, all are read at start and locked in RAM
  (`mlock`), so the OS neither compresses nor swaps them.
- `--budget-gb` overrides both.

## Consequences

- Machines with room decode with no SSD reads after a few seconds' load
  (Qwen4: 18.1 GB in 3–6 s on an M3 Pro).
- The default depends on what else runs, so the same machine can stream one
  day and hold everything the next; stderr says which.
- Locked memory is not available to other programs while ThetaSpool runs.
