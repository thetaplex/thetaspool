# 35. Keep resident experts in a Metal residency set

Date: 2026-12-26

## Status

Accepted

## Context

When every expert fits in RAM, a Metal pass picks experts on the GPU, so it
may read any of them. Each expert buffer was declared with `useResource`:
three per expert per layer for every token. The driver spends a large time on
each submission for this. A prototype that built the
set during the first prompt made a 94-token prompt 2.4 s instead of 1.65 s.

## Decision

When all experts are resident, build the set on the thread that loads them,
after the last one is read and locked. Commit it, request residency and
attach it to the queue. Only then mark each of its buffers, and skip
`useResource` for marked buffers only, in batches that began after that. All
other buffers are declared as before.

The set is built once and never changes. The GPU backend holds an `Arc` of
each member for as long as the set, so no member is freed under it. The
address table of a layer whose experts are all members is also built once.

Do not use a set while experts stream (in a trial this gave "Insufficient
Memory" errors), when an expert cannot be read or locked, when the experts
and the other weights exceed `recommendedMaxWorkingSetSize`, or before macOS
15, which has no residency sets.

## Alternatives considered

- Build the set on the token path: simple, but slows the first prompt.
- `useResources` with an array: fewer calls, but the driver still handles
  every buffer of each submission.
- `MTLHeap`: the experts are no-copy buffers over mapped files, which a heap
  cannot hold.

## Consequences

On an M3 Pro (4 rounds, 128 reply tokens, prompts of about 1,000 tokens),
Qwen4 replies went from 29.6 to 31.3 tokens/s and gpt-oss-20b replies from
38.4 to 39.7. The noise between two equal builds was up to 0.8%. After prompts
of about 170 tokens the gain was 1 to 2%, about the size of the noise. The
time to the first token did not change.

Until the set is ready, passes work as before. The members stay resident
until the model is dropped. A budget that shrinks must not apply to a model
with a GPU backend, or the evicted experts keep their memory.
