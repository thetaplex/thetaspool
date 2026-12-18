# Design

## Context

See proposal.md (Why) for the measurements. Current behavior that matters here:

- `prefill` (`src/main.rs`) and the server (`src/server.rs`) split new prompt tokens into chunks of
  `--batch` (CPU default 512, Metal 2048) and call `forward_batch` per chunk. Each chunk runs every
  layer.
- In `Model::layers` (`src/model.rs`), when `tokens × top_k ≥ 4 × n_experts` on the CPU, the next
  layer's experts are all requested ahead (`ExpertCache::prefetch(l + 1, all)`). For Qwen4
  (256 experts, top-8) that is any chunk of 128+ tokens: the whole layer is streamed.
- `ExpertCache` (`src/experts.rs`) is one LRU over (layer, expert) with a byte budget. A chunk that
  streams every layer touches 18.1 GB through a 4.5 GB cache, so it evicts everything, and the
  next chunk or the reply starts cold.
- On Unix, each loaded expert is three `mmap`s of its byte ranges after a buffered read
  (ADR 13); eviction unmaps them. Windows and `--direct-io` read into private buffers.
- Benchmark disks differ: c7gd.xlarge instance store about 0.5 GB/s in our runs, the Mac SSD in
  Docker 4.7 GB/s, laptop NVMe typically 2–5 GB/s. Prompt time at 8 GB scales with it.

## Goals / Non-Goals

**Goals:**
- Fewer expert bytes read per agent turn at 8 GB, mostly in prompt processing.
- Make bytes read visible in every run and server request (spec: Expert bytes read are reported).

**Non-Goals:**
- Reply (decode) speed at 8 GB beyond what falls out of the eviction change; decode work is a
  later change unless profiling puts it first.
- GPU paths (Metal, CUDA, Vulkan) keep their current batching; only CPU defaults change.
- Smaller quants, fewer experts per token, or any change to output.

## Decisions

### 1. Count bytes at the cache, not at the disk

Add a byte counter to `ExpertCache`, incremented by each load's size (misses and ahead-of-time
requests alike), snapshotted around prompt and reply like the hit/miss counters.

- Alternative: per-process disk reads (`/proc/self/io` on Linux, `rusage` on macOS). True disk
  bytes, but includes trunk reads and differs per OS. Benchmarks keep recording disk bytes with
  `/usr/bin/time`, so both are available where it matters.
- Alternative: `mincore` before each load to split file-cache hits from disk reads. Extra system
  calls on the hot path for a number benchmarks already get. Rejected.

### 2. Bigger CPU prompt passes, bounded by memory

Raise the CPU `--batch` default so a typical turn is one pass, capped by what the machine can
afford: activations scale with tokens × hidden size (2048 floats for Qwen4) per buffer, plus
attention state. Start at 4096 and set the cap from measured peak RSS on the 8 GB profile (task
2.x); the default becomes `min(4096, memory-derived cap)`.

Update after task 3.1: at 4096 tokens the dense matmul lost 19 % of prompt speed (activations
out of CPU cache). `QMatrix::matmul` now works in 512-token chunks, which removes the loss (Mac:
28.65 tok/s at 4096 against 28.50 at 512, 36.2 GB of experts read against 171.3 GB). The Mac
cannot show the extra memory of a pass (its RSS includes mapped model pages), so the default is a
plain 4096 for now; the 8 GB run in task 6.1 measures peak RSS and swap, and a cap is added only
if that run swaps.

- Alternative: keep 512-token chunks but process the prompt layer by layer across all chunks
  (layer-major). Same bytes read, but needs every chunk's attention and recurrent state per layer
  at once and a restructured `forward_batch`. More code for the same effect.
- Alternative: only the server gets bigger passes. `run` and `serve` share `prefill` behavior today;
  keeping them equal keeps benchmarks comparable.
- Output: CPU batches are exact against single tokens today (batch == single), so pass size does
  not change greedy output; tests cover it (spec: Output is unchanged).

### 3. Scan-resistant eviction for sweeps

Mark experts loaded by a sweep (the ahead-of-time request for a whole layer during a big prompt
pass) as transient. Eviction takes transient entries first, newest first, before normal LRU
entries. An entry used again by a later request becomes normal. Replies (no sweep) keep plain LRU.

- Effect: a sweep keeps the pre-pass cache contents and cycles its own loads through the free
  space, so the next pass or the reply finds the old working set.
- Alternative: ARC or 2Q for everything. Measured earlier on Qwen traces: within 1 point of LRU
  for replies, so no gain there, and more code. Rejected.
- Alternative: pin a fixed set of hot experts. Needs a popularity estimate and still loses the
  reply's recent experts. Rejected.

### 4. Direct reads by default when the experts do not fit (built, reverted)

The plan was one mapping per model file. The code already has it: `DirectFile` maps each file
once and experts are windows into that mapping (ADR 13). The per-miss cost at 8 GB is elsewhere:
each mapped miss reads the expert into a temporary buffer that is then dropped, and the expert
pages fill the OS page cache and push the non-expert weights out, which are then read again.
The baseline shows it: `--direct-io` read 16.0 GB from disk against 18.7 GB for the same expert
bytes, and replies were 40 % faster at 8 GB and 18 % at 16 GB.

Option 1 (direct reads by default when the budget cannot hold every expert, `--mapped-io` to
opt out) was built, measured in 6.1 and reverted. Mapped reads stay the default. `--direct-io`
stays as an opt-in switch. `--mapped-io` was never released and is removed.

Measurements (agent_bench docs task, `serve`, CPU, default budget):
- 8 GB, 4.5 GB budget: direct reads OOM-killed the server (maxrss 7.6 GB) on turn 3, cold and
  after a restart. Mapped: 88.8 s per turn cold, 87.0 restart (before: 85.9 / 85.4).
- 16 GB, 12.7 GB budget: direct cold 166.4 s per turn (restart 22.2). Mapped: 23.1 cold, 19.0
  restart (before: 27.1 / 22.9). About 400 GB was read from disk for about 50 GB of expert bytes.
- Short `run` (128 tokens): direct was faster (8 GB 4.72 against 3.33 tok/s, 16 GB 12.52 against
  10.60), but `run` uses less memory than `serve`.
- Mac M3 Pro, USB SSD, Metal, 6 GB budget, cold: mapped 9.40 / 9.48 tok/s, direct 7.68 / 7.63.

Cause: the default budget (available - trunk - 0.5 GB) assumes the expert cache is reclaimable
page cache. With direct reads it is private memory, so the trunk and the server have no room. On
16 GB about 2 GB was left for the page cache, less than the 2.8 GB of trunk weights each token
reads, so the trunk was read again for every token. Direct reads by default need a smaller
budget. That is future work for 8 GB replies.

- Alternative: ADR 14's per-miss check (`mincore`): map an expert when it is in the page cache,
  read it directly otherwise. Keeps experts warm across restarts, Unix only, more code. Taken up
  if the 16 GB restart turn gets more than 5 % slower in 6.1.
- Alternative: skip. This is what stays: mapped is the default.

### 6. Prefetch only where it pays

On the CPU, a prompt pass of 128 tokens or more asks for all experts of the next layer ahead of time, so the disk reads while the CPU computes. An expert trace of the docs task (Mac, CPU, 4.5 GB) shows that a 420-token prompt uses only 71 % of the experts and a 185-token prompt only 61 %. The rest is read for nothing. With the prefetch off (scratch switch), the 8 GB docs task read 55–58 % fewer bytes on turns 3 and 4 and took 19 % less time per turn (72.1 / 70.8 s against 88.8 / 87.0 s). The replies did not change.

Without the prefetch, the disk no longer reads during compute (0.17 GB/s against 0.41 GB/s possible). So the prefetch can still pay for long prompts, where almost every expert is used, and where the cache is large. Tasks 7.1 and 7.2 measured these cases.

16 GB (c7gd.2xlarge, budget 12.7 GB), docs task, prefetch on against off: 23.1 against 16.1 s per turn cold (-30 %), 19.0 against 13.8 s after a restart (-27 %). After a restart the prompts read 18.8 / 8.7 / 9.2 GB with it and 13.0 / 2.5 / 1.8 GB without it. The replies read 2.45 / 2.84 / 3.86 GB with it and 1.13 / 0.93 / 1.13 GB without it: the unused prefetched experts had pushed out the experts of the reply.

Long prompt (Mac, CPU, 4,661 tokens, warm page cache): at a 4.5 GB budget, on 33.16 GB at 29.72 tok/s, off 28.58 GB at 29.59 tok/s. At a 12.7 GB budget, on 24.60 GB at 28.52 tok/s, off 21.67 GB at 25.89 tok/s (-9 %: with the whole model in RAM the copy no longer overlaps compute). That is not a target machine.

Decision: remove the whole-layer prefetch from the CPU prompt pass. The rule is none. Every target case is faster without it, and the one slower case (a long prompt with the whole model in RAM) is not a target. The GPU path still prefetches and was not measured.

Alternatives considered:
- A better eviction policy (LFU, ARC, keep reply experts): simulated on the trace. ARC saved 1 %, the others were worse. Even the offline optimum (Belady) saves only 11 % of prompt misses. Rejected.
- Read ahead only the experts that the next layer will probably use: the router of the next layer needs the output of this layer, so a guess wastes reads. Early fetch failed for the same reason. Rejected.

### 7. Keep the trunk in memory (added after group 7)

On 8 GB the page cache is too small for the trunk and the experts. The OS evicts trunk pages, and the next token reads them again. On the CPU, ThetaSpool now locks the trunk with `mlock` after it opens the model. The budget subtracts only the trunk bytes that are not locked, because locked memory is no longer available. The lock needs a memory-lock limit of about 3 GB. If it fails, ThetaSpool continues without it. GPU backends do not lock, because they copy the trunk to the GPU.

### 5. Record the decisions

Decisions 2 and 3 go into a new ADR (prompt passes and sweep eviction). ADRs 13 and 14 stay as
they are; if decision 4 is built, the ADR records it as the ADR 13 follow-up.

## Risks / Trade-offs

- [4096-token passes push an 8 GB machine into swap] → cap the default from measured peak RSS
  (task 2); the spec's memory scenario gates it; `--batch` still overrides.
- [Long prompts give no progress until a whole pass ends] → `serve` streams nothing during prompt
  processing today anyway; note it in the docs.
- [Transient marking keeps a stale working set when the topic changes] → transient entries that
  are reused become normal, so the cache shifts within one turn of new use.
- [The AWS disk is slower than laptops, so gains look larger in absolute seconds than on a
  laptop] → report bytes read alongside seconds; bytes transfer across machines, seconds do not.
- [16 GB regresses because its cache already holds most experts and transient marking changes
  its order] → the 16 GB scenario gates the change.

## Migration Plan

No data or API migration. `--batch` keeps its meaning; only the CPU default changes. Rollback is
reverting the commits; the statistics fields are additive.

## Open Questions

- The exact memory-derived cap for the CPU prompt pass (decision 2) comes from the task 2
  measurement; it changes a constant, not the approach.
