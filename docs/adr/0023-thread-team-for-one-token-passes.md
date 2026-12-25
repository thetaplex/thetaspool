# 23. A spinning thread team for one-token CPU passes

Date: 2026-12-25

## Status

Accepted

## Context

A reply token on the CPU is hundreds of tiny fork-joins. Rayon workers fall
asleep between them, and waking them costs more than the work.

## Decision

1. CPU passes of up to 5 tokens run on our own small team (`src/team.rs`).
   Its workers spin for 200 µs between jobs and then sleep.
2. Larger batches stay on rayon. GPU backends never take the team, so they never
   start its threads.
3. A pass may ask for fewer threads; the others are parked.

## Consequences

- Spinning uses some power while a reply is generated, none when idle.
- The team runs one job at a time. A job from a second thread runs inline on it.
- We maintain unsafe code that rayon would otherwise hold for us.
