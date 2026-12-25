# 27. The default expert budget reserves for the request

Date: 2026-12-25

## Status

Accepted

## Context

The default budget (ADR 8) is set at start. A long request then allocates
attention caches and activations on top of it, and other programs take memory
too. When Windows runs short it trims the process, and reads become slow.

## Decision

On the CPU, without `--budget-gb`:

1. On Windows the default leaves 1.5 GB free.
2. Before a request, the attention caches are allocated once at their full
   length, and what the request needs beyond 200 MiB is taken from the cache.
3. On Windows the cache looks at free memory while it serves requests. Below
   1 GiB it shrinks, aiming at 1.25 GiB, in steps of 256 MiB; after 20 looks
   above 2 GiB it grows by one step.
4. The cache never shrinks below 1 GB (or its start, if smaller).

With `--budget-gb` the budget does not move; ThetaSpool only warns.

## Consequences

- Long prompts and busy machines get a smaller cache, so more reads.
- The text does not change.
- The sizes of state and activations are estimates from the model's shapes, so
  free memory can still fall below the target for a short time.
