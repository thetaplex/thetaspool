# Agent turns at 8 GB and 16 GB: baseline

Baseline for the OpenSpec change `8gb-agent-turns`, measured on 2026-12-14
before any change to how experts are read. Time per agent turn is the metric.

## Setup

| | |
|---|---|
| Machines | AWS c7gd.xlarge: 4 vCPU Neoverse-V1, 8 GB RAM (7 GB usable), local NVMe instance store; AWS c7gd.2xlarge: 8 vCPU Neoverse-V1, 16 GB RAM (15 GB usable), local NVMe |
| Model | `ggml-org/Qwen4-35B-A3B-GGUF` Q4_K_M: 32.9 GB on disk, 18.1 GB of experts |
| ThetaSpool | working-tree snapshot `b083b7e` on branch `feat/8gb-agent-turns` (adds the expert-bytes statistics, no change to reading); default settings (expert cache 4.5 GB at 8 GB, 12.7 GB at 16 GB), CPU backend |
| Task | `scripts/agent_bench.py --task docs` (4 turns, greedy) |
| Script | `TASKS=docs scripts/aws-bench/agent.sh` |

Cold drops the page cache before starting `serve`. Restart starts a new `serve`
process with the page cache kept.

## Disk speed (`bench-io`, 30 tokens, random routing)

| Machine | Read speed |
|---|---:|
| 8 GB | 0.42 GB/s |
| 16 GB | 0.67 GB/s |

## Time per agent turn

| Machine | Cold | Restart |
|---|---:|---:|
| 8 GB | 85.9 s | 85.4 s |
| 16 GB | 27.1 s | 22.9 s |

## Per turn, 8 GB restart

| Turn | New prompt tokens | Prompt s | Expert GB read (prompt) | Generated | Reply s | Expert GB read (reply) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 420 | 72.0 | 19.29 | 47 | 19.5 | 5.60 |
| 2 | 25 | 9.0 | 2.55 | 24 | 11.5 | 3.28 |
| 3 | 267 | 72.7 | 18.66 | 37 | 24.7 | 6.45 |
| 4 | 185 | 73.2 | 18.69 | 105 | 58.7 | 14.48 |

## Per turn, 16 GB restart

| Turn | New prompt tokens | Prompt s | Expert GB read (prompt) | Generated | Reply s | Expert GB read (reply) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 420 | 22.7 | 18.55 | 47 | 5.7 | 1.93 |
| 2 | 25 | 1.2 | 0.57 | 24 | 2.4 | 0.36 |
| 3 | 267 | 20.7 | 13.80 | 37 | 5.2 | 2.05 |
| 4 | 185 | 20.7 | 14.50 | 105 | 12.9 | 3.58 |

## Where the time goes (`THETASPOOL_PROFILE`, whole 8 GB restart session, seconds)

| Stage | Seconds |
|---|---:|
| experts (includes waiting for expert reads) | 179.3 |
| deltanet | 66.0 |
| hyper | 37.8 |
| attention | 24.5 |
| shared expert | 9.9 |
| head | 8.8 |
| ple | 7.2 |
| ple reads | 6.5 |
| router | 5.8 |

Process: peak RSS 7.53 GB, CPU 87 %, 107.8 GB read from disk, 344 s.

## Mapped (default) against `--direct-io`, one run, 39-token prompt, 128 tokens, cold

| Machine | Read mode | Prompt tok/s | Reply tok/s | Expert GB read (prompt / reply) | Disk read GB | Wall s |
|---|---|---:|---:|---:|---:|---:|
| 8 GB | mapped | 1.45 | 3.37 | 6.25 / 6.92 | 18.7 | 59.1 |
| 8 GB | direct | 1.46 | 4.72 | 6.25 / 6.93 | 16.0 | 50.4 |
| 16 GB | mapped | 3.07 | 10.47 | 6.25 / 3.13 | 12.1 | 24.1 |
| 16 GB | direct | 3.07 | 12.36 | 6.25 / 3.13 | 12.2 | 23.6 |

## Prompt batch size on the CPU (Mac, `--cpu --budget-gb 4.5`, 4,661-token prompt)

| `--batch` | matmul | Prompt tok/s | Expert GB read | Disk s at 0.42 GB/s (estimate) |
|---:|---|---:|---:|---:|
| 512 | whole batch | 28.50 | 171.3 | 408 |
| 1024 | whole batch | 28.04 | 90.6 | 216 |
| 2048 | whole batch | 23.56 | 54.4 | 130 |
| 4096 | whole batch | 23.02 | 36.2 | 86 |
| 4096 | 512-token chunks | 28.65 | 36.2 | 86 |

- At 4096 tokens the activations of the whole batch no longer fit in the CPU
  cache, and each 32-row weight tile reads them again: the dense projections
  (DeltaNet 44.6 → 71.6 s, shared expert 3.3 → 6.3 s) got slower, the experts
  did not (20.9 → 22.6 s). Working in 512-token chunks inside the matmul
  removes the loss.
- Greedy output is identical at batch 512 and 4096 (24 tokens, same prompt).
- Peak RSS on the Mac includes mapped model pages, so it cannot show the
  extra memory of a 4096-token pass: it moved between −0.95 and +0.35 GB
  between runs. The 8 GB run of the change measures it.

## Two prompts in a row (Mac, `--cpu --budget-gb 4.5 --repeat 2`, 4,661 tokens, 8-token reply)

| Eviction | Expert GB read, prompt 1 | Prompt 2 | Reply 1 | Reply 2 |
|---|---:|---:|---:|---:|
| Plain LRU | 36.24 | 35.81 | 1.53 | 1.53 |
| Sweep eviction (ADR 18) | 33.16 | 30.16 | 1.63 | 1.09 |

- The second prompt reads 3.0 GB less than the first, and 5.65 GB (16 %) less
  than with plain LRU. The first prompt also reads less: it is two passes
  (4,096 + 565 tokens), and the second pass finds the first pass's early layers.

## Final measurement (task 6.1)

Same machines, task and script as the baseline. Time per agent turn, default
budget (4.5 GB at 8 GB, 12.7 GB at 16 GB), CPU backend, `serve`. "Direct by
default" is a build that read experts with uncached reads when the cache could
not hold every expert. It was reverted. "Mapped" is the current default.

| Machine | Run | Before | Direct by default | Mapped |
|---|---|---:|---:|---:|
| 8 GB | Cold | 85.9 s | OOM-killed on turn 3 | 88.8 s |
| 8 GB | Restart | 85.4 s | OOM-killed on turn 3 | 87.0 s |
| 16 GB | Cold | 27.1 s | 166.4 s | 23.1 s |
| 16 GB | Restart | 22.9 s | 22.2 s | 19.0 s |

- On 8 GB the direct-read server reached a peak RSS of 7.6 GB and the kernel
  killed it on turn 3.
- A short `run` (128 tokens) was faster with direct reads: 4.72 against 3.33
  tok/s in the reply on 8 GB, and 12.52 against 10.60 on 16 GB. A `run` uses
  less memory than `serve`, so it did not show the problem.

Cause of the 16 GB cold result: the default budget is the available memory
minus the trunk minus 0.5 GB. This assumes that the expert cache is page cache
that the kernel can reclaim. With direct reads it is private memory. The cache
left about 2 GB for the page cache. Each token reads about 2.8 GB of trunk
weights, so the trunk pages were read from disk again for every token. A reply
of 47 tokens took 111 s. `vmstat` showed about 400 GB read from disk against
about 50 GB of expert bytes. Direct reads by default need a smaller budget.
This is future work for 8 GB replies.

USB drive, cold (Mac M3 Pro 36 GB, model on a 10 Gb/s USB SSD with exFAT,
Metal, `--budget-gb 6`, drive remounted before each run, two alternating
rounds):

| Read mode | Reply tok/s, round 1 | Reply tok/s, round 2 |
|---|---:|---:|
| Mapped | 9.40 | 9.48 |
| Direct | 7.68 | 7.63 |

Both modes had the same hit rate (90.0 %) and the same expert bytes (4.81 GB
for the prompt, 7.90 GB for the reply). Mapped reads were 22 % to 24 % faster.

## Prompts without the whole-layer prefetch (task 7)

Method: an expert trace of the docs task found that a big prompt uses only part
of the experts. A scratch build with the prefetch off then ran the same agent
actions on the same machines, with the same script and settings. Time per
agent turn:

| Machine | Start | Prefetch on | Prefetch off |
|---|---|---:|---:|
| 8 GB c7gd.xlarge (budget 4.5 GB) | cold | 88.8 s | 72.1 s (−19 %) |
| 8 GB | restart | 87.0 s | 70.8 s (−19 %) |
| 16 GB c7gd.2xlarge (budget 12.7 GB) | cold | 23.1 s | 16.1 s (−30 %) |
| 16 GB | restart | 19.0 s | 13.8 s (−27 %) |

Prompt expert GB read, 8 GB restart:

| Turn | New tokens | On | Off |
|---:|---:|---:|---:|
| 1 | 420 | 19.5 | 14.0 |
| 3 | 267 | 18.4 | 8.4 |
| 4 | 185 | 18.5 | 7.8 |

The replies read the same bytes.

Expert GB read, 16 GB restart:

| Turn | Prompt, on | Prompt, off | Reply, on | Reply, off |
|---:|---:|---:|---:|---:|
| 1 | 18.8 | 13.0 | 2.45 | 1.13 |
| 3 | 8.7 | 2.5 | 2.84 | 0.93 |
| 4 | 9.2 | 1.8 | 3.86 | 1.13 |

- The prefetched experts that nobody used pushed out the experts of the reply.
- Trace (Mac, CPU, 4.5 GB): a 420-token prompt used 7,248 of 10,240 experts
  (71 %). A 185-token prompt used 6,251 (61 %).
- Policy simulation on the trace at 4.5 GB, bytes against LRU: ARC 99 %, LFU
  126 %, Belady (offline optimum) 63 %.

Long prompt (Mac, CPU, 4,661 tokens, warm page cache):

| Budget | Prefetch | Expert GB read | Prompt tok/s |
|---|---|---:|---:|
| 4.5 GB | on | 33.16 | 29.72 |
| 4.5 GB | off | 28.58 | 29.59 |
| 12.7 GB | on | 24.60 | 28.52 |
| 12.7 GB | off | 21.67 | 25.89 (−9 %) |

With the whole model in RAM, the copy no longer overlaps the compute. This is
not a target machine. Decision: remove the prefetch on the CPU (ADR 18).

## Trunk locked in memory (task 8)

Method: a scratch build with `THETASPOOL_MLOCK_TRUNK=1` locked the trunk
(2.71 GB) on one 8 GB c7gd.xlarge. The docs task ran with the lock off, then
on, each with a cold start and a restart. The script set the memory-lock limit
to unlimited.

| | Off, cold | Off, restart | On, cold | On, restart |
|---|---:|---:|---:|---:|
| Seconds per turn | 70.9 | 72.2 | 60.7 | 60.4 |
| Disk read, total (vmstat) | 83.7 GB | 85.2 GB | 74.3 GB | 71.4 GB |
| Page faults that read the disk | 130,725 | 137,135 | 16,823 | 16,593 |
| CPU busy / waiting for I/O | 22 / 51 % | 22 / 52 % | 25 / 42 % | 26 / 43 % |
| Expert cache budget | 4.5 GB | 4.4 GB | 1.8 GB | 1.8 GB |
| Peak RSS | 7.5 GB | 7.5 GB | 7.6 GB | 7.5 GB |

- With the lock off, 20 of the 84 GB from the disk were not experts: the OS
  evicted trunk pages and read them again.
- The scratch build subtracted the trunk two times from the free memory, so
  its expert cache was 1.8 GB. The branch build subtracts only the part of the
  trunk that is not locked. Measured on a second c7gd.xlarge (snapshot
  e6ebd4d, budget 4.5 GB, trunk locked): 63.9 s per turn cold and 62.9 s on
  restart, with 77.9 and 74.3 GB from the disk and 85,569 and 78,373 page
  faults that read the disk. That is 10–13 % faster than with the lock off,
  but slower than the 1.8 GB budget of the scratch build (60.4–60.7 s).
- Read size: on the KIOXIA USB drive, 256 reads of 0.6 MB with 16 threads
  (763–863 MB/s) were as fast as one 151 MB read (757–761 MB/s). So merged
  expert reads would not help.

## Expert cache budget at 8 GB

Method: one c7gd.xlarge, branch build with the trunk locked, `run --cpu`, a
4,711-token coding prompt (`src/experts.rs` and a request for unit tests) and
a 768-token reply. We dropped the page cache before each run.

| Budget | Total | Prompt tok/s | Reply tok/s | Expert GB, reply | Disk read (vmstat) | Page faults that read the disk | CPU busy / I/O wait |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.5 GB | 647 s | 13.47 | 2.66 | 177.1 | 118.3 GB | 12,212 | 55 / 14 % |
| 2.5 GB | 647 s | 13.50 | 2.66 | 121.8 | 118.5 GB | 18,541 | 54 / 15 % |
| 3.5 GB | 652 s | 13.51 | 2.61 | 90.2 | 120.0 GB | 49,050 | 54 / 15 % |
| 4.5 GB (default) | 675 s | 13.46 | 2.43 | 71.3 | 126.6 GB | 167,776 | 52 / 18 % |
| 6 GB | 698 s | 13.50 | 2.26 | 50.3 | 133.7 GB | 324,606 | 50 / 22 % |

- The prompt speed does not change with the budget.
- A smaller budget gives a faster reply. A larger expert cache leaves less page
  cache, so the OS evicts pages that the cache still uses and reads them again.
  The disk bytes go up, though the expert bytes go down.
- The default (4.5 GB) is 4 % slower than 2.5 GB. Peak RSS was 7.7 GB at each
  budget, with no out-of-memory stop.
- On a Mac with 36 GB, the same prompt showed no effect of the budget (4 to
  12 GB): the page cache holds the whole model.

## Reading the results

- Each prompt of more than about 130 new tokens reads nearly every expert
  (18.6–19.3 GB at 8 GB): 267 tokens route to all 256 experts of each layer.
  Prompt time follows the disk: at 0.42 GB/s, 72 s for 267–420 tokens.
- The prompt also evicts the cache, so the reply after it reads its experts
  again: 14.5 GB for 105 tokens at 8 GB.
- In a short `run`, reading misses directly (`--direct-io`) instead of mapping
  each one made replies 40 % faster at 8 GB and 18 % at 16 GB for the same
  expert bytes. In `serve` it did not hold (see the final measurement), so
  mapped reads stay the default.
- Target for the change: the 8 GB docs task at 70 s per turn or less (from
  85.4 s), and the 16 GB docs task no more than 5 % slower than 22.9 s per turn.
- A laptop NVMe reads 2–5 GB/s, several times this instance store, so prompt
  seconds there are lower; expert GB read per turn carry over between machines,
  seconds do not.
