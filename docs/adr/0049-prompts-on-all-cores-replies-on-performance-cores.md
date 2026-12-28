# 49. CPU prompts on all physical cores, replies on performance cores

Date: 2026-12-28

## Status

Accepted

## Context

The default thread count was the performance cores, for prompts and replies
alike. On an M3 Pro (5 performance and 6 efficiency cores), 3 rounds in rotating
order, tok/s on 5, 8 and 11 threads:

| Model | Prompt | Reply |
|---|---|---|
| Inkling 2 Mini | 43.6 / 51.8 / 55.9 | 15.8 / 14.5 / 13.0 |
| Gemma 4 26B A4B | 84.5 / 99.5 / 108.9 | 26.2 / 25.1 / 21.0 |
| Qwen4 | 74.1 / 90.0 / 100.0 | 23.4 / 22.5 / 19.8 |
| gpt-oss-20b | 108.6 / 132.5 / 146.4 | 28.4 / 30.5 / 30.2 |

A prompt is large jobs that rayon balances, so slow cores help it. A reply is
many very short jobs, and each one waits for its slowest thread.

## Decision

On the CPU backend the rayon pool, which reads prompts, has one thread for each
physical core. The thread team, which writes replies (ADR 23), keeps to the
performance cores. `--threads N` sets both to N. A job cut into tiles asks
`team::threads()` how many threads it runs on. GPU backends keep the old count
for both, because more threads are not measured there.

## Consequences

- On a machine with one kind of core both counts are the same as before.
- Replies of passes larger than 5 tokens, and the pick of the next token after
  a pass, run on rayon and so on all cores.
- The split is measured on Apple silicon only.
