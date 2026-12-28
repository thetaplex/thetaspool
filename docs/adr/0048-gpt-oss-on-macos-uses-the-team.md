# 48. gpt-oss on macOS uses the thread team

Date: 2026-12-28

## Status

Accepted

Supersedes ADR 29.

## Context

ADR 29 kept gpt-oss on macOS on rayon, because the team lost 11% of reply speed
on an M3 Pro and the cause was not known. It was a rule by platform and model.
ADR 47 has since changed how team threads take work: each takes neighbouring
indices, and the team no longer loses the hardware prefetcher between tiles.

On an M3 Pro, 5 threads, gpt-oss-20b, 128-token replies, 6 pairs in rotating
order: rayon 25.5 tok/s (24.1 to 26.8), team 27.0 (20.6 to 29.5), median 25.6
against 28.4. The text was the same.

## Decision

Every CPU model runs passes of a few tokens on the team (ADR 23).

## Consequences

- No rule by model or platform is left.
- That ADR 47 removed the cause of the old loss is likely but not proven: the
  old team was not measured again.
