# 30. CUDA: missed experts of a reply run on the thread team

Date: 2026-12-25

## Status

Accepted. Supersedes "GPU backends never take the team" in ADR 23.

## Context

When a reply on CUDA needs an expert that is not in VRAM, the CPU computes it
and the GPU waits (ADR 22). This happens in about 8 of 40 layers per token on a
T4, some milliseconds apart. Rayon workers fall asleep between two such jobs,
as in ADR 23.

## Decision

1. The missed experts of a reply run on the thread team (`split::forward_reply`).
   Prompts, with many experts at once, stay on rayon.
2. The CUDA backend holds the team only while it computes them. Metal and Vulkan
   do not take it.

## Consequences

- The gain was measured only together with a faster AVX-512 kernel: one expert
  takes 111 µs instead of 245 µs on a T4 host (Xeon 8259CL).
- The team's threads now start on CUDA machines too, and spin for up to 200 µs
  after each job while a reply is generated.
