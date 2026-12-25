# 35. Keep resident experts in a Metal residency set

Date: 2026-12-26

## Status

Accepted

## Context

When every expert fits in RAM, a Metal pass picks experts on the GPU, so it
may read any of them. Each expert buffer was declared with `useResource`:
three per expert per layer for every token. The driver spends a large time on
each submission for this. A throwaway prototype put the buffers in one
`MTLResidencySet` on the command queue and skipped the declarations. In the
prototype, Qwen4 replies were 5.3 to 5.5% faster and gpt-oss replies 3.7%
faster, with about 1% of noise. But it built the set during the first prompt,
which made a 94-token prompt 2.4 s instead of 1.65 s.

## Decision

When all experts are resident, build the set on the thread that loads them,
after the last one is read and locked. Commit it, request residency and
attach it to the queue. Only then mark each of its buffers, and skip
`useResource` for marked buffers only. All other buffers are declared as
before.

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

Until the set is ready, passes work as before. The members stay resident
until the model is dropped. A budget that shrinks must not apply to a model
with a GPU backend, or the evicted experts keep their memory.
