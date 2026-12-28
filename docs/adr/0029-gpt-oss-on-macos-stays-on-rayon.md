# 29. gpt-oss on macOS stays on rayon

Date: 2026-12-25

## Status

Superseded by ADR 48

## Context

ADR 23 put CPU passes of up to 5 tokens on the thread team. On an M3 Pro with
5 threads, gpt-oss-20b, 128-token replies in 4 alternating rounds ran at 29.3
tok/s before, 26.1 with the team, and 29.6 with the team turned off. The large
steps (experts, output head) were slower on the team; the small ones were
faster. On a Graviton3 with 8 vCPU the team gained 19 to 26% on the same model,
and Qwen4 gains on both. Changing how long workers wait, or their macOS thread
priority, did not help. The cause is not known.

## Decision

On macOS, gpt-oss passes stay on rayon. Everywhere else ADR 23 holds.

## Consequences

- A rule by platform and model. Remove it when the cause is found.
- Other models with few large experts on macOS are not measured.
