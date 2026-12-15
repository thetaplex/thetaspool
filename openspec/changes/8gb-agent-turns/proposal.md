# Proposal

## Why

A coding agent on an 8 GB machine is the project's target, and an agent turn there is too slow:
on an 8 GB Graviton (c7gd.xlarge, CPU, default 4.5 GB expert cache, Qwen4-35B-A3B Q4_K_M) the
`agent_bench.py` docs task takes 84.7 s per turn, and prompt processing runs at 1.4–2 tok/s
(measured 2026-12-14; it matches the 8 GB row of `docs/reference/benchmarks/summary.md`, so it is
not a regression).

The cause is bytes read. A CPU prompt batch (512 tokens) routes to nearly every expert, so each
batch streams most of the 18.1 GB of experts through a 4.5 GB cache: about 19 GB read per cold
run. Prompt speed is then the disk's speed. The "about 14 tokens/s" in
`docs/how-to/run-and-serve.md` came from a Docker run on a Mac whose disk read 4.7 GB/s; the AWS
instance store reads about 0.5 GB/s. Long tool outputs make it worse: a 12,918-token turn is
26 batches, each streaming the experts again.

Early fetch of the next layer's experts was measured on this profile and loses (replies
33–45 % slower, agent turns 99.8 vs 84.7 s), so it is out.

## What Changes

- Report bytes read from storage for experts in `run` statistics and `serve` logs, so every
  benchmark shows the quantity this change reduces.
- Profile where an 8 GB agent turn's time goes (disk wait, compute, repeated expert reads) and
  set the target turn time from it.
- Stream each routed expert once per prompt pass instead of once per 512 tokens when the cache
  cannot hold every expert (larger CPU prompt passes for long turns).
- Keep cached experts resident across a prompt pass that touches every expert, instead of
  letting the pass evict them all (scan-resistant eviction for full sweeps).
- Remove the per-miss map and unmap cost on Unix (ADR 13 follow-up: one mapping of the expert
  ranges per model file for the process) if profiling shows it in turn time.
- Correct the 8 GB prompt speed in `docs/how-to/run-and-serve.md` to measured, disk-dependent
  figures.
- Not changed: weights, quant formats, routing, the number of experts per token, or greedy
  output.

## Capabilities

### New Capabilities

- `expert-streaming`: how routed experts are read from storage into the byte-budgeted cache
  during prompt processing and replies: bytes read, reuse across prompt passes, eviction, and
  the statistics that report them.

### Modified Capabilities

None (no specs exist yet).

## Impact

- Machine profiles: 8 GB (primary; c7gd.xlarge, 4 vCPU) and 16 GB (c7gd.2xlarge, must not get
  slower). Expected effect: prompt processing on long turns reads several times fewer bytes, so
  turns with more than 512 new tokens get several times faster; short turns and replies change
  little. The target is set after profiling (task 1).
- Code: `src/experts.rs` (cache, eviction, read accounting), `src/model.rs` (prompt pass,
  prefetch of the next layer's experts during prompt batches), `src/main.rs` (CPU `--batch`
  default, statistics), `src/server.rs` (statistics in logs), `src/io.rs` if the mapping changes.
- Docs: `docs/how-to/run-and-serve.md`, a new benchmark page, an ADR for the prompt-pass and
  eviction decisions.
- AWS: c7gd.xlarge and c7gd.2xlarge runs, about 1 hour each, launched only with approval.
