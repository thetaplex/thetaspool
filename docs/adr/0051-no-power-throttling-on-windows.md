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
- No speed was measured for this change yet.
