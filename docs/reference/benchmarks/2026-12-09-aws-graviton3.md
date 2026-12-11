# Benchmark: AWS Graviton3, three machine sizes, 2026-12-09

ThetaSpool on CPU, one real machine for each profile. No memory caps, no
containers: ThetaSpool sees the whole machine.

## Setup

| Profile | Instance | vCPUs | RAM | Disk |
|---|---|---|---|---|
| 8 GB | c7gd.xlarge | 4 | 8 GB | local NVMe |
| 16 GB | c7gd.2xlarge | 8 | 16 GB | local NVMe |
| 32 GB | m7gd.2xlarge | 8 | 32 GB | local NVMe |

| | |
|---|---|
| CPU | AWS Graviton3 (Neoverse V1), us-east-1 |
| OS | Ubuntu 24.04, kernel 7.0.0-1021-aws |
| ThetaSpool | commit `5996c97`, `cargo build --release` |
| Models | `ggml-org/Qwen4-35B-A3B-GGUF` Q4_K_M (32.9 GB); `ggml-org/gpt-oss-20b-GGUF` MXFP4 (12.1 GB) |

Models sit on the local NVMe drive, not EBS. Scripts: [`scripts/aws-bench/`](../../../scripts/aws-bench/).

## Method

- Prompt: `Explain in three sentences why solid state drives are faster than hard disk drives.`
  (39 tokens for Qwen4, 82 for gpt-oss with their chat templates). Greedy decoding.
- All cores (`--threads` = vCPUs). Page cache dropped before each configuration.
- One warm-up run, then 3 runs of 128 generated tokens (Qwen4 stops at 108 at
  its end-of-turn token). Default settings unless a row says otherwise.
- Numbers are means; repeats varied by under 2 % unless shown.

## Results before tuning (commit `5996c97`): decode tokens per second

| Profile | Model | Default | Larger expert cache |
|---|---|---|---|
| 8 GB / 4 vCPU | Qwen4-35B-A3B | 2.44 (3 GB cache) | 3.44 (4 GB cache) |
| 8 GB / 4 vCPU | gpt-oss-20b | 0.77 (3 GB cache) | 3.04 (5.5 GB cache) |
| 16 GB / 8 vCPU | Qwen4-35B-A3B | 8.74 (11 GB cache) | 8.80 (9 GB cache) |
| 16 GB / 8 vCPU | gpt-oss-20b | 16.36 (all in RAM) | |
| 32 GB / 8 vCPU | Qwen4-35B-A3B | 10.41 (all in RAM) | |
| 32 GB / 8 vCPU | gpt-oss-20b | 16.02 (all in RAM) | |

## Results before tuning: prefill tokens per second

| Profile | Model | Prefill tok/s |
|---|---|---|
| 8 GB | Qwen4-35B-A3B | 2.06 |
| 8 GB | gpt-oss-20b | 3.14 |
| 16 GB | Qwen4-35B-A3B | 4.55 |
| 16 GB | gpt-oss-20b | 38.8 |
| 32 GB | Qwen4-35B-A3B | 20.9 |
| 32 GB | gpt-oss-20b | 38.6 |

## Results after Graviton tuning (commit `c763eb7`)

Same instance types and method, on fresh machines, with default settings.
Changes in ThetaSpool: integer dot kernels that work on 4 rows at once and
reduce each row once, int8 matrix multiply (`smmla`) for prompt batches,
one-instruction f16 scales, faster BF16 rows, and a default expert cache of free
memory less the model's trunk and 1 GB (ADR 8). Decode is the mean of 3 runs.

| Profile | Model | Expert cache | Decode (before) | Decode | Prefill |
|---|---|---|---|---|---|
| 8 GB / 4 vCPU | Qwen4-35B-A3B | 3.6–4.0 GB | 2.44 | 3.62 | 2.05 |
| 8 GB / 4 vCPU | gpt-oss-20b | 5.0–5.4 GB | 0.77 | 2.53 | 3.16 |
| 16 GB / 8 vCPU | Qwen4-35B-A3B | 11.8 GB | 8.74 | 11.04 | 4.54 |
| 16 GB / 8 vCPU | gpt-oss-20b | all in RAM | 16.36 | 20.97 | 63.6 |
| 32 GB / 8 vCPU | Qwen4-35B-A3B | all in RAM | 10.41 | 14.84 | 31.0 |
| 32 GB / 8 vCPU | gpt-oss-20b | all in RAM | 16.02 | 21.45 | 64.5 |

Peak RSS after: 8 GB 6.5–7.2 GB for both models, 16 GB Qwen4 12.5 GB, gpt-oss
11.8 GB, 32 GB Qwen4 20.8 GB. The default cache varies by a few hundred MB
between runs because it follows the memory free at start.

Single-core kernel throughput on Graviton3 (`ROWS=4096 RAYON_NUM_THREADS=1 cargo
bench --bench matvec`, GB/s of weights, before → after): Q8_0 9.6 → 20.7,
Q4_K 3.5 → 8.6, IQ4_NL 4.2 → 10.8, BF16 5.7 → 19.0; a token in a batch of 64:
Q8_0 0.46 → 0.25 ms, Q4_K 0.68 → 0.21 ms.

### Reading the tuned results

- Qwen4 decode rises from 2.44 to 3.62 tok/s at 8 GB, 8.74 to 11.04 tok/s at
  16 GB and 10.41 to 14.84 tok/s at 32 GB, with prefill reaching 31.0 tok/s at
  32 GB.
- gpt-oss reaches 20.97–21.45 tok/s decode and 63.6–64.5 tok/s prefill when
  every expert fits in RAM (16 and 32 GB). With all weights in RAM, `perf` shows
  the integer kernels at 63 % of decode CPU time, bound by instruction count
  (the same speed with the matrix in cache). At 8 GB, decode (2.53 tok/s) waits
  on expert reads (86 % cache hits).
- Qwen4 prefill at 16 GB (4.54 tok/s) is bound by expert reads: a prompt touches
  most of the 18.1 GB of experts and only 11.8 GB fit.

### Final 16 GB run with resource use (2026-12-10, commit `a0d85fe`)

One c7gd.2xlarge (8 vCPU, 15 GiB, local NVMe, no swap), same method. `vmstat`
every second per model; `time` per process. Mean of 3 runs; each run starts a
new process.

| Model | Cache | Decode tok/s | Prefill tok/s | Peak RSS | Disk read per process |
|---|---|---|---|---|---|
| Qwen4-35B-A3B | 11.8 GB | 10.91 | 4.53 | 12.5 GB | 9.4 GB |
| gpt-oss-20b | all in RAM | 20.84 | 63.9 | 11.8 GB | 10.2 GB |

What the per-second samples show:

- **Disk.** Reads hold at about 600 MB/s while streaming, the limit of this
  instance's NVMe. No swap is configured and none was needed.
- **gpt-oss.** Each process first reads all 10.2 GB of experts (about 17 s at
  600 MB/s, CPU idle, 85 % iowait), then computes with no disk reads at about
  88 % CPU (81 % user). The page cache stays at 1.3 GB, because expert reads
  bypass it.
- **Qwen4.** Decode reads 120–550 MB/s of expert misses at 55–75 % CPU; prefill
  is the 600 MB/s stretch with CPU mostly waiting. At the end of a run, 3.3 GB
  of RAM is still free and 2.7 GB holds page cache: the default cache leaves
  room unused.

### Cold and warm, after background reads and read-overlap (2026-12-10, commit `cf0ac2e`)

Same c7gd.2xlarge type, each of 3 runs one process with `--repeat 2`: the first
pass starts with an empty expert cache (cold), the second repeats the same
prompt in the same process (warm).

| Model | Cold decode / prefill | Warm decode / prefill |
|---|---|---|
| Qwen4-35B-A3B (cache 12.2–12.5 GB) | 11.14 / 4.44 | 15.04 / 32.3 |
| gpt-oss-20b (all in RAM) | 21.85 / 5.96 | 22.14 / 66.2 |

- The warm pass repeats the prompt, so every expert it needs is cached (100 %
  hits): the best case. A different second prompt would land between cold
  and warm.
- Cold gpt-oss prefill now includes the expert reads that ran before the
  first token in the earlier runs (about 14 s): an 82-token prompt routes to
  every expert, so it waits for nearly all of them. The first token comes
  about 2 s sooner (13.8 s against 15.7 s); decode is 5 % faster.
- Computing each expert as its read completes did not change cold Qwen4
  prefill (4.44 against 4.53): it is bound by the disk's 600 MB/s, with
  little compute to overlap.

### Warm restarts (2026-12-10, commit `d5992b0`)

Experts are now mapped from the page cache (ADR 13). Same c7gd.2xlarge type,
no untimed warm-up: after the page-cache drop, run 1 is a true cold start
(trunk and experts from the SSD), runs 2–3 are restarts, and each run repeats
the prompt in the same process (`--repeat 2`). Cold `--direct-io` was measured
separately on one machine, 2 runs each. The earlier "cold" rows above had the
trunk already cached by an untimed warm-up run.

| Model | Start | Decode | Prefill |
|---|---|---|---|
| Qwen4-35B-A3B | cold, uncached reads | 11.36 | 2.81 |
| Qwen4-35B-A3B | cold, mapped | 9.36 | 2.83 |
| Qwen4-35B-A3B | restart | 14.03 | 27.0 |
| Qwen4-35B-A3B | second prompt, same process | 14.70 | 31.6 |
| gpt-oss-20b | cold, uncached reads | 20.87 | 4.41 |
| gpt-oss-20b | cold, mapped | 20.94 | 4.38 |
| gpt-oss-20b | restart | 21.16 | 64.2 |
| gpt-oss-20b | second prompt, same process | 21.55 | 64.9 |

- A restart reads nothing from the SSD (0 bytes for gpt-oss, 19 MB for Qwen4)
  and prefills 10–15× faster than a cold start.
- Cold prefill is the same either way: both read the same bytes at the
  disk's 600 MB/s. Cold Qwen4 decode, which keeps missing, is 18 % slower
  mapped: each miss maps three ranges and each eviction unmaps them.
- A first try populated mappings through page faults; readahead then read
  40 % more than the experts hold. One exact buffered read per range fixed it.

### Qwen4 decode work (2026-12-10, commit `e9929bd`)

Same machine type and method.

| Qwen4-35B-A3B | Decode | Prefill |
|---|---|---|
| cold | 10.70 | 3.12 |
| restart | 16.23 | 31.4 |
| second prompt, same process | 16.81 | 35.6 |
| restart, 400-token reply | 16.14 | 31.1 |

- A register-only single-token Q4K kernel (output unchanged): 4 % faster per
  core on Graviton3.
- Matrices with few rows (hyper-connection down, 260 rows) are split into
  smaller row chunks so 8 threads stay busy, and the hyper-connection mix and
  the DeltaNet convolution run in parallel. Output unchanged. Restart decode
  14.9 → 16.8, prefill 31.6 → 35.6 tokens/s.
- On Linux, `MADV_RANDOM` on the weight mappings made reclaim ignore that the
  trunk is read every token (`vma_has_recency`, Linux 6.4+ with MGLRU), so a
  streaming cache evicted it: 400-token replies fell to 8.6–14.2 tokens/s with
  0.3–1.2 M major faults. The trunk is now prefetched with `MADV_WILLNEED`
  instead and the mappings keep recency: 16.1 tokens/s, no major faults.
- Tried and reverted: one flat parallel step for all experts' gate/up and one
  for down (14.9 → 14.0), and coarser row chunks (slower).

### One mapping per file and faster single-token kernels (2026-12-10, commit `2a2f298`)

Same c7gd.2xlarge type and method as the warm-restart run (run 1 true cold,
runs 2–3 restarts, each with a second prompt in the same process).

| Model | Start | Decode | Prefill |
|---|---|---|---|
| Qwen4-35B-A3B | cold | 9.82 | 2.83 |
| Qwen4-35B-A3B | restart | 13.96 | 27.4 |
| Qwen4-35B-A3B | second prompt, same process | 14.54 | 31.5 |
| gpt-oss-20b | cold | 22.35 | 4.43 |
| gpt-oss-20b | restart | 22.33 | 64.1 |
| gpt-oss-20b | second prompt, same process | 22.55 | 64.8 |

- Each model file is mapped once for the whole run; an expert is a window
  into it. Cold Qwen4 decode rose from 9.36 to 9.82 tokens/s; uncached reads
  give 11.5 on the same machine (2 runs each). The rest of the cost is
  the copy that fills the page cache on every miss. Queuing the range with
  Linux `readahead` instead of copying made cold decode 4× slower (pages
  faulted in one at a time) and was reverted.
- Single-token products for MXFP4 and Q8_0 keep the weights and scales in
  registers: one core runs a 4096×2048 matvec in 0.42 ms (MXFP4, was 0.47)
  and 0.39 ms (Q8_0, was 0.47), with results bit-identical to before.
  gpt-oss decode rose from 21.2 to 22.4 tokens/s on 8 cores (4.1 to 4.4 on
  one core).
- On gpt-oss, `perf` puts 66 % of decode in the integer kernels. Per token it
  reads 1.27 GB of MXFP4 experts, 0.68 GB of Q8_0 attention and 0.62 GB of Q8_0
  output matrix. ThetaSpool keeps weights in their on-disk layout so warm
  restarts (ADR 13) reuse the page cache without repacking into a private copy.

### Scope: which models these results cover

The tuning targets Qwen4-35B-A3B: 256 small experts per layer (512-wide FFN),
8 picked per token plus 1 shared, Q4_K weights. Models of the same shape
should behave alike: many small experts in K-quant formats, such as Qwen3,
Qwen3.5/3.6, DeepSeek V3/V4, GLM-4.5/5, Kimi K2 and MiMo. They were not tested.

Models with few large experts, such as gpt-oss (32 experts of 2880, 4 per
token, MXFP4), Mixtral, Phi-3.5-MoE and Llama 4, are not covered. Two known limits:

- MXFP4 rows use the generic path rather than a row-interleaved layout: with
  every expert in RAM, gpt-oss decodes at about 22 tok/s on 8 cores.
- When one token's experts do not all fit in the cache, the cache evicts each
  one just before it is needed again. gpt-oss on a 4 GB / 2 vCPU c7gd.large
  (1.1 GB cache, 84 experts for 96 per token) decoded at 0.12 tok/s with 0 %
  hits and prefilled at 1.55 tok/s.

## Memory

| Profile | Model | ThetaSpool peak RSS |
|---|---|---|
| 8 GB | Qwen4, 3 GB / 4 GB cache | 6.1 / 7.1 GB |
| 8 GB | gpt-oss, 3 GB / 5.5 GB cache | 4.8 / 7.3 GB |
| 16 GB | Qwen4, default 11 GB cache | 12.6 GB |
| 32 GB | Qwen4, all experts | 21.3 GB |
| any | gpt-oss, all experts | 11.8 GB |

## Reading the initial (`5996c97`) results

- On 8 GB machines, the initial default expert budget (RAM/2 − 4 GB, at least
  3 GB) left about 3 GB unused: raising it to 4 GB lifted Qwen4 decode from
  2.44 to 3.44 tok/s, and raising it to 5.5 GB lifted gpt-oss from 0.77 to
  3.04 tok/s.
- On Neoverse V1, the initial NEON kernels (tuned on Apple M3) used neither SVE
  nor int8 matrix-multiply (`i8mm`), limiting all-in-RAM decode to 10.41 tok/s on
  Qwen4 and 16.02–16.36 tok/s on gpt-oss before the Graviton tuning above.
- `thetaspool bench-io` failed on gpt-oss at this commit
  (`missing metadata qwen4exp.block_count`): it still assumed the Qwen4
  architecture.
