# 26. Read experts ahead of the router

Date: 2026-12-25

## Status

Accepted

## Context

A layer's experts are known when its router has run, and the layer then waits
for those that are not cached. The attention or DeltaNet work before the router
is time in which a read could already run.

## Decision

1. In one-token CPU passes of Qwen models, after the router of a layer,
   ThetaSpool guesses the next layer's experts: its router on this layer's
   router input, moved as far as the previous token's input moved between the
   two layers.
2. It reads the best half of the top k, on threads of their own, into free room
   or in place of experts not used lately.
3. When the router runs, guesses it did not choose are dropped, or evicted first.
4. It does this only while a layer pass lacks more than one expert on average,
   and then computes on two thirds of the threads.

## Consequences

- The text does not change.
- Wrong guesses cost a read, some compute and SSD bandwidth.
- With few misses it stays off: on Qwen4, at about 0.35 misses a layer, the
  shorter wait was lost again to slower math.
- gpt-oss does not use it.
