# 18. Prompt passes and sweep eviction

Date: 2026-12-14

## Status

Accepted

## Context

On a machine whose memory cannot hold every expert, prompt processing is
limited by the disk. On an 8 GB c7gd.xlarge (Qwen4-35B-A3B, CPU, 4.5 GB
expert cache, 0.42 GB/s disk) an agent turn took about 85 s, and each prompt
read 18.6–19.3 GB of experts.

Two causes:

- A CPU prompt ran in batches of 512 tokens. A batch of more than about 130
  tokens routes to nearly every expert, so each batch read most of the 18.1 GB
  of experts again. A 4,661-token prompt read 171 GB.
- A prompt pass reads every expert once, layer by layer, through a cache
  smaller than the experts. With plain LRU this evicts everything, so the next
  prompt or the reply finds nothing that was there before.

## Decision

1. **CPU prompt batches default to 4,096 tokens.** Each expert is read once
   per batch: the 4,661-token prompt reads 36 GB instead of 171 GB. At 4,096
   tokens the activations of the whole batch do not fit in the CPU cache, and
   the dense matmul lost 19 % of its speed. `QMatrix::matmul` therefore works
   in 512-token chunks, which removes the loss (28.65 tokens/s at 4,096 against
   28.50 at 512 on an M3 Pro). Greedy output does not change.
2. **A prompt pass is a sweep.** Experts that a sweep loads are transient.
   Eviction takes transient entries first, newest first, so the experts cached
   before the pass and the first layers of the pass stay. Entries that a
   prefetch loaded and that the pass has not used yet are not evicted (the
   GPU path still prefetches). A
   transient entry that a later pass or a reply uses becomes normal. With no
   sweep, eviction is plain LRU as before.
3. **The CPU prompt pass does not read the next layer's experts ahead of
   time.** An earlier build asked for all experts of the next layer while the
   current layer computed. A big batch does not use all of them: an expert
   trace of the docs task (Mac, CPU, 4.5 GB) shows that a 420-token prompt
   used 7,248 of 10,240 experts (71 %) and a 185-token prompt used 6,251
   (61 %). The prefetch read the other 29–39 % for nothing. It also pushed
   out experts that the reply needed. Qwen4-35B-A3B Q4_K_M, CPU, mapped reads,
   docs agent task, time per agent turn:

   | Machine | Start | Prefetch on | Prefetch off |
   |---|---|---:|---:|
   | 8 GB c7gd.xlarge (budget 4.5 GB) | cold | 88.8 s | 72.1 s (−19 %) |
   | 8 GB | restart | 87.0 s | 70.8 s (−19 %) |
   | 16 GB c7gd.2xlarge (budget 12.7 GB) | cold | 23.1 s | 16.1 s (−30 %) |
   | 16 GB | restart | 19.0 s | 13.8 s (−27 %) |

   On 8 GB after a restart, the prompt of turn 1 (420 new tokens) read 14.0 GB
   instead of 19.5 GB, turn 3 read 8.4 GB instead of 18.4 GB, and turn 4 (185
   new tokens) read 7.8 GB instead of 18.5 GB. The replies read the same
   bytes. On 16 GB after a restart, the prompts read 13.0, 2.5 and 1.8 GB
   instead of 18.8, 8.7 and 9.2 GB, and the replies read 1.13, 0.93 and
   1.13 GB instead of 2.45, 2.84 and 3.86 GB. The prefetched experts that
   nobody used had pushed out the experts of the reply.

   A 4,661-token prompt (Mac, CPU, warm page cache) shows the one case where
   the prefetch helps. At a 4.5 GB budget, it read 33.16 GB at 29.72 tokens/s
   with the prefetch and 28.58 GB at 29.59 tokens/s without it. At a 12.7 GB
   budget, it read 24.60 GB at 28.52 tokens/s with the prefetch and 21.67 GB
   at 25.89 tokens/s without it (−9 %). With the whole model in RAM, the copy
   no longer overlaps the compute. This is not a target machine, so no rule
   keeps the prefetch.

4. **On the CPU, the trunk weights are locked in memory (`mlock`).** On 8 GB
   the page cache is small, so the OS evicted trunk pages and read them again
   for each token: in the docs task, 20 of the 84 GB that the disk read were
   not experts. With the trunk locked (2.71 GB), page faults that read the
   disk went down from about 134,000 to about 16,700. Same 8 GB c7gd.xlarge,
   docs task, time per agent turn:

   | Start | Lock off | Lock on |
   |---|---:|---:|
   | cold | 70.9 s | 60.7 s (−14 %) |
   | restart | 72.2 s | 60.4 s (−16 %) |

   That test build subtracted the trunk from the free memory two times, so
   its expert cache was 1.8 GB, not 4.5 GB. The budget now subtracts only the
   part of the trunk that is not locked. With that budget (4.5 GB), the
   docs task took 63.9 s per turn cold and 62.9 s on restart (−10 to −13 %). The lock needs a memory-lock limit
   of about 3 GB (`ulimit -l`). Many Linux systems allow only 8 MB. If the
   lock fails, ThetaSpool prints one line and continues without it.
   `--no-lock` turns it off. GPU backends do not lock, because they copy the
   trunk to the GPU.

## Alternatives

- Keep 512-token batches but process the prompt layer by layer across all
  batches. The same bytes are read, but it needs a restructured
  `forward_batch`. Chunking only the matmul gives the same result with less
  code.
- ARC or 2Q for every request. On Qwen traces they were within 1 point of LRU
  for replies, so no gain there, and more code.
- **Direct reads by default when the experts do not fit (built, measured,
  rejected).** The idea: a mapped miss fills the OS page cache and pushes out
  the non-expert weights, so read experts with `--direct-io` when the budget
  cannot hold every expert. A short `run` (128 tokens) was faster: 4.72
  against 3.33 tok/s on 8 GB and 12.52 against 10.60 on 16 GB. But `run` uses
  less memory than `serve`. The agent benchmark (`serve`, docs task, CPU,
  Qwen4-35B-A3B, default budget) showed the problem:
  - 8 GB c7gd.xlarge, budget 4.5 GB: the server was OOM-killed (maxrss 7.6 GB)
    on turn 3, cold and after a restart. Mapped reads: 88.8 s per turn cold,
    87.0 after a restart.
  - 16 GB c7gd.2xlarge, budget 12.7 GB: direct reads took 166.4 s per turn
    cold (22.2 s after a restart). Mapped reads: 23.1 cold, 19.0 after a
    restart. In the cold run `vmstat` showed about 400 GB read from disk for
    about 50 GB of expert bytes.
  - Mac M3 Pro 36 GB, model on a 10 Gb/s USB SSD (exFAT), Metal, 6 GB budget,
    cold: mapped 9.40 and 9.48 tok/s in the reply, direct 7.68 and 7.63. Hit
    rate (90.0 %) and expert bytes were the same.

  Cause: the default budget (available memory, minus trunk, minus 0.5 GB)
  assumes that the expert cache is page cache the kernel can reclaim. With
  direct reads the cache is private memory. The trunk and the server then
  have no room. On 16 GB the cache left about 2 GB of page cache, less than
  the 2.8 GB of trunk weights that each token reads, so the trunk was read
  from disk again for every token. Direct reads by default need a smaller
  budget. That is future work for 8 GB replies. `--direct-io` stays as an
  opt-in switch.
- ADR 14's per-miss check (`mincore`) maps an expert that is in the page cache
  and reads it directly otherwise. It works on Unix only and is more code.
  Not needed now that mapped reads stay the default.
- A better eviction policy for the prompt pass. A simulation on the trace at
  4.5 GB gives these bytes against LRU: ARC 99 %, LFU 126 %, and Belady (the
  offline optimum) 63 %. Only the optimum gains much, and no online policy
  reaches it. Rejected.
- Pin a fixed set of popular experts. It needs a popularity estimate and still
  loses the reply's recent experts.

## Consequences

- Prompt passes on the CPU read about 4.7 times fewer expert bytes.
- The default batch has no memory limit yet. The Mac cannot show the extra
  memory of a 4,096-token pass, because its RSS includes mapped model pages.
  The 8 GB benchmark of this change measures peak RSS and swap; if the pass
  makes that machine swap, the default gets a memory limit.
- Mapped reads stay the default (ADR 13). Experts stay warm in the page cache
  across restarts.
- The CPU prompt pass reads each expert when the layer needs it. On 8 GB and
  16 GB the docs task is 19 % to 30 % faster than with the prefetch.
- The GPU path (`src/model/gpu.rs`) still prefetches. It was not measured.
  Do not read these numbers as a result for the GPU.
- With the lock, a smaller expert cache was faster on 8 GB (1.8 GB: 60.4 s,
  4.5 GB: 62.9 s per turn). The default budget may need more headroom.
  Windows has no lock (`VirtualLock` is not used).
- Eviction during a sweep scans the cache (O(n) per eviction, about 2,500
  entries at 4.5 GB), as before.
