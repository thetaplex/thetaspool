# 12. Experts read in the background, and less headroom

Date: 2026-12-10

## Status

Accepted. Supersedes the start-up read of ADR 5 and the 1 GB headroom of ADR 8.

## Context

ADR 5 reads every expert before the first token when they all fit the budget.
gpt-oss-20b on a 16 GB Graviton3 then waits 17 s (10.2 GB at the instance's
600 MB/s) before it answers, with the CPU idle. ADR 8 leaves 1 GB of free
memory besides the trunk; with nothing else running that is more than the
sequence state and buffers need.

## Decision

- When the budget holds every expert, all reads start at load and the first
  token begins at once; a layer waits only for experts not read yet. Each
  expert is locked in RAM (`mlock`) as its read completes, as ADR 5 requires.
- The default budget leaves 0.5 GB instead of 1 GB: free memory less the
  trunk less 0.5 GB, at least 1 GB.

## Consequences

- The first tokens of a session can be slower while reads continue, but the
  last expert arrives no later than before, so the session ends sooner.
- "All experts in RAM" no longer reports a read time.
- A program that grows by more than 0.5 GB while ThetaSpool runs pushes the
  cache, or itself, into swap sooner.
