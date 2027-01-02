# 51. No power throttling on Windows

Date: 2026-12-30

## Status

Accepted

## Context

Windows 11 can slow down the threads of a process to save power: a lower clock,
or only some of the cores. A reply is many short jobs, and each one waits for
its slowest thread. llama.cpp turns this throttling off for its compute threads;
ThetaSpool did not.

## Decision

At start, ThetaSpool asks Windows to turn off power throttling for its whole
process, with every command that computes and on every backend. If Windows
refuses, ThetaSpool goes on without a message.

## Consequences

- The text does not change. macOS and Linux do not change.
- A laptop on battery can use more power while ThetaSpool computes.
- On an i7-1265U laptop (15.4 GB RAM, Windows 11, AC power), the docs task of
  `scripts/agent_bench.py` with gpt-oss-20b on the CPU, and `serve` started by a
  hidden scheduled task, took 64.2 and 70.9 s with this change, and 76.5 and
  85.4 s without it (two runs each, in the order without, with, with, without).
- On the same laptop, `run` in a desktop window in front showed no clear gain.
