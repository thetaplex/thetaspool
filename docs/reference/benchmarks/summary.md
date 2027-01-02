# Benchmarks: summary

For each minor release, see the [release benchmark definition](release-benchmark.md) and its dated result pages.

## Release 0.3.0

The [0.3.0 release benchmark](2026-12-29-release-0.3.0.md) was measured on 2026-12-29, and on 2026-12-30 for Metal.

- [Comparison summary](2026-12-29-release-0.3.0-summary.md): ThetaSpool 0.3.0 against ThetaSpool 0.2.0 and llama.cpp v1.2.0.
- [All metrics](2026-12-29-release-0.3.0.md): the measured values of the three engines.

The bad results:

- Seven regressions against 0.2.0, all on CUDA with prompts of about 1,400 tokens. `qwen4`: prompt 🔴 -23%, reply 🔴 -5%, first token 🔴 +26%. `qwen4` + MTP: prompt 🔴 -15%, reply 🔴 -7%, first token 🔴 +15%. `gpt`: prompt 🔴 -7%.
- On CUDA and Vulkan, llama.cpp had faster prompts and replies in most results with prompts of 1,378 tokens or more.
- On Vulkan with the longest prompts (4,240 and 4,604 tokens), the first token came later than with llama.cpp: `qwen4` + MTP 🔴 +66%, `gpt` 🔴 +70%.
- On Vulkan, 6 of the 9 llama.cpp runs of `qwen4` without drafts failed, so the 4,604-token prompt has no comparison.
- On Metal, one regression against 0.2.0: the `qwen4` + MTP prompt of 1,404 tokens is 🔴 -8%.
- On Metal, llama.cpp was faster on `gpt` without drafts: prompts 🔴 -17% and -22%, replies 🔴 -13% and -16%.
- On Metal, `flash` has no comparison with llama.cpp: its runs were stopped because they used more than 8 GB of swap.

## Release 0.2.0

The [0.2.0 release benchmark](2026-12-27-release-0.2.0.md) was measured on 2026-12-26.

- [Comparison summary](2026-12-27-release-0.2.0-summary.md): ThetaSpool 0.2.0 against ThetaSpool 0.1.4 and llama.cpp v1.2.0.
- [All metrics](2026-12-27-release-0.2.0.md): the measured values of the three engines.

The bad results:

- One regression against 0.1.4: the `flash` reply on the CPU after a 25-token prompt from a cold start is 🔴 -10%.
- On CUDA, llama.cpp had faster prompts and replies in most cells without drafts.
- On the CPU, llama.cpp was faster on the `gpt` prompt and reply with 80 prompt tokens from a cold start.
- The Vulkan run did not finish.

## Measurements of 2026-12-10

These are older measurements, from builds before 0.1.0.

One fresh run of every Qwen4-35B-A3B configuration on 2026-12-10 (the T4 on 2026-12-13), same prompt,
default settings. Tokens per second, greedy decoding. gpt-oss results are in
the dated pages ([Graviton3](2026-12-09-aws-graviton3.md),
[M3 Pro](2026-12-08-m3-pro.md)).
[Qwen3.8-Flash-Next](2026-12-10-qwen3.8-flash-next-graviton3.md) (177B,
119.6 GB on disk) runs with default settings on a 32 GB Graviton3 (2.56 tok/s
cold, 3.99 tok/s restart), an M3 Pro (Metal, 4.0 tok/s reply) and a T4 (CUDA,
3.0 tok/s reply on restart).

See [2026-12-18-trunk-copy.md](2026-12-18-trunk-copy.md) for agent turns with the trunk copy, including 120B-class models on 8 and 16 GB.

See [2026-12-25-windows-laptop-cpu.md](2026-12-25-windows-laptop-cpu.md) for all three models against llama.cpp on a 16 GB Windows laptop.

See [2027-01-02-windows-laptop-cpu.md](2027-01-02-windows-laptop-cpu.md) for five models and an agent task against llama.cpp on a 16 GB Windows laptop.

Before and after comparisons of later changes: [CUDA on a T4](2026-12-24-cuda-t4.md),
[Metal replies](2026-12-24-metal-m3-pro.md),
[Metal with all experts in RAM](2026-12-26-metal-resident-m3-pro.md) and
[models on a USB SSD](2026-12-26-usb-ssd-m3-pro.md).

## Setup

| | |
|---|---|
| Model | `ggml-org/Qwen4-35B-A3B-GGUF` Q4_K_M: 32.9 GB on disk, 18.1 GB of experts |
| Prompt | `Explain in three sentences why solid state drives are faster than hard disk drives.` (39 tokens) |
| ThetaSpool | default settings, 128 tokens (stops at 105–121); Graviton commit `aad7dfe`, CUDA commit `7dfdd2b` with `--features cuda` |
| Script | [`scripts/aws-bench/qwen.sh`](../../../scripts/aws-bench/qwen.sh) |

Terms:

- **Cold:** the OS page cache is dropped first, so everything comes from the
  SSD.
- **Restart:** a new process with the model already in the page cache (mean of
  2). Its prompt column is the first prompt of the process.
- **Warm:** the second prompt in the same process.
- Memory is peak RSS per process. CPU is the process's CPU time over wall
  time (100 % = one core). Disk is what the process read from storage
  (`/usr/bin/time`, file-system inputs).

## Reply and prompt speed

| Machine | Cold | Restart | Warm |
|---|---|---|---|
| Graviton3, 4 GB, 2 vCPU (c7gd.large) | 0.15 / 0.69 | 0.16 / 0.74 | 0.15 / 0.70 |
| Graviton3, 8 GB, 4 vCPU (c7gd.xlarge) | 3.31 / 1.45 | 4.20 / 2.14 | 3.89 / 2.11 |
| Graviton3, 16 GB, 8 vCPU (c7gd.2xlarge) | 10.48 / 3.11 | 16.00 / 30.8 | 16.63 / 35.5 |
| Graviton3, 32 GB, 8 vCPU (m7gd.2xlarge) | 16.93 / 1.28 | 17.28 / 35.4 | 17.14 / 36.1 |
| NVIDIA T4 16 GB VRAM, 32 GB, 8 vCPU (g4dn.2xlarge) | 24.94 / 0.63 | 25.15 / 14.4 | 31.59 / 123.9 |
| Apple M3 Pro 36 GB, GPU (Metal) | – | 31.3 / 43.4 | 31.3 / 149.6 |
| Apple M3 Pro 36 GB, CPU | – | 16.4 / 38.7 | 16.4 / 41.7 |

Each cell is reply / prompt tokens per second. On the Mac, cold runs were not
measured (dropping the page cache needs root).

## Against llama.cpp on the CPU

On 2026-12-10, we ran ThetaSpool (commit `aad7dfe` on Graviton) and llama.cpp v1.1.1 (`1579b02`, `llama-bench`) back to back on the same machine and GGUF files. Each engine did one fresh run with the same 39-token prompt.

| Machine | ThetaSpool cold | ThetaSpool restart | ThetaSpool warm | llama.cpp cold | llama.cpp warm | llama.cpp setting |
|---|---|---|---|---|---|---|
| Graviton3, 4 GB, 2 vCPU (c7gd.large) | 0.15 / 0.69 | **0.16** / 0.74 | 0.15 / 0.70 | 0.11 / **0.75** | 0.11 / 0.64 | `--repack 0` |
| Graviton3, 8 GB, 4 vCPU (c7gd.xlarge) | 3.31 / 1.45 | **4.20 / 2.14** | 3.89 / 2.11 | 1.38 / 1.78 | 1.60 / 1.73 | `--repack 0` |
| Graviton3, 16 GB, 8 vCPU (c7gd.2xlarge) | 10.48 / 3.11 | 16.00 / 30.8 | **16.63 / 35.5** | 8.37 / 3.69 | 11.52 / 16.7 | `--repack 0` |
| Graviton3, 32 GB, 8 vCPU (m7gd.2xlarge) | 16.93 / 1.28 | **17.28 / 35.4** | 17.14 / 36.1 | 16.80 / 26.5 | 16.51 / 26.6 | default |
| Apple M3 Pro 36 GB, CPU | – | **16.4 / 38.7** | **16.4 / 41.7** | – | 13.70 / 17.7 | `-ngl 0` |

Each cell is reply / prompt (tok/s). **Bold** marks the faster engine. On the Mac, ThetaSpool ran with `--cpu`, and `–` marks cold runs we did not measure.

On a 32 GB Graviton3, ThetaSpool replies on [Qwen3.8-Flash-Next](2026-12-10-qwen3.8-flash-next-graviton3.md) at 2.56 tok/s when cold, against 1.91 tok/s for llama.cpp. Warm replies on new prompts are a tie.

### Where llama.cpp's defaults do not load the model

With default settings, llama.cpp repacks weights into a private buffer of 20.4 GB on ARM. When that buffer does not fit, llama.cpp stops. ThetaSpool runs with its defaults in every case below:

| Machine | llama.cpp with defaults | ThetaSpool with defaults |
|---|---|---|
| Graviton3 4 GB | `unable to allocate CPU_REPACK buffer` (31 s) | 0.16 tok/s |
| Graviton3 8 GB | `unable to allocate CPU_REPACK buffer` (15 s) | 4.20 tok/s |
| Graviton3 16 GB | `unable to allocate CPU_REPACK buffer` (7 s) | 16.0 tok/s |
| Docker on M3 Pro, 8 GB cap (2026-12-08) | killed by the OOM killer | 4.8 tok/s |

With `--repack 0`, llama.cpp runs in every case and reads the model through the page cache.

### Reading the CPU results

- **CPU, 8–32 GB:** On restart and warm runs, ThetaSpool replies faster at every size. It is 2.6× faster at 8 GB, 1.4× faster at 16 GB and 1.05× faster at 32 GB. Once the cache holds the model, prompts run 1.2–2.1× faster. At 32 GB, its peak memory is 11 GB lower.
- **Cold starts:** At 16 GB, llama.cpp replies at 8.4 tok/s, while ThetaSpool reaches 10.5 tok/s. At 32 GB, the two engines tie. ThetaSpool cold prompts are slower (0.6–3.1 tok/s) because it waits for experts from the SSD.
- **4 GB:** Both engines are unusable (0.1–0.2 tok/s). Both stream the model from the SSD on every token and read 60 to 236 GB.

These results are from 2026-12-10. ThetaSpool changed after that date (prompt passes, sweep eviction, trunk lock and copy). The [0.2.0 release benchmark](#release-020) measured llama.cpp again.

ThetaSpool also runs on Metal, CUDA and Vulkan. This section compares the CPU only.

## Resource use

| Machine | Run | Peak RSS | CPU | Disk read |
|---|---|---|---|---|
| 4 GB | cold | 3.6 GB | 12 % | 236 GB |
| 4 GB | restart | 3.6 GB | 13 % | 231 GB |
| 8 GB | cold | 7.6 GB | 103 % | 32 GB |
| 8 GB | restart | 7.6 GB | 115 % | 29 GB |
| 16 GB | cold | 12.2 GB | 366 % | 12.1 GB |
| 16 GB | restart | 12.2 GB | 665 % | 0.02 GB |
| 32 GB | cold | 20.7 GB | 248 % | 20.9 GB |
| 32 GB | restart | 20.7 GB | 660 % | 0.02 GB |
| T4 | cold | 21.0 GB RAM, 14.1 GB VRAM | 36 % | 20.9 GB |
| T4 | restart | 21.0 GB RAM, 14.1 GB VRAM | 143 % | 0.02 GB |
| M3 Pro GPU | restart / warm | 18.6 GB | – | 0 |
| M3 Pro CPU | restart / warm | 21.2 GB | 470 % | 0 |

GPU utilisation on the T4 (mean over the run): 10 % cold and 64 % restart.

## Reading the results

- **Default settings across sizes:** ThetaSpool runs Qwen4-35B-A3B (32.9 GB on
  disk) with default settings on every machine tested, from 4 GB to 36 GB RAM
  and on a 16 GB T4. Qwen3.8-Flash-Next (177B, 119.6 GB) runs with default
  settings on a 32 GB Graviton3, on an M3 Pro (Metal, 4.0 tok/s reply) and on
  a T4 (CUDA, 3.0 tok/s reply on restart).
- **CPU, 8–32 GB:** restart and warm replies reach 4.2 tok/s at 8 GB,
  16.0–16.6 tok/s at 16 GB and 17.1–17.3 tok/s at 32 GB. At 16 and 32 GB, a
  restart reads 0.02 GB from disk and prompts at 30.8–36.1 tok/s. Peak RSS at
  32 GB is 20.7 GB.
- **Cold starts:** cold replies reach 10.5 tok/s at 16 GB and 16.9 tok/s at
  32 GB. Cold prompts are slow (0.6–3.1 tok/s) because ThetaSpool waits for
  experts read from the SSD. See ADR 14.
- **4 GB:** 0.15–0.16 tok/s is not practical. The 1 GB expert cache is too
  small to hold the working set, so the run streams experts from the SSD on
  every token (231–236 GB read per run).
- **NVIDIA T4:** Qwen4's layers run on the GPU (ADR 15), using 14.1 of
  15 GB of VRAM. Replies reach 24.9–25.2 tok/s from a new process and
  31.6 tok/s warm; the warm prompt runs at 123.9 tok/s. The cold prompt
  (0.63 tok/s) waits for experts read from the SSD.
- **Apple M3 Pro:** 31.3 tok/s reply and 149.6 tok/s warm prompt on Metal GPU;
  16.4 tok/s reply and 41.7 tok/s warm prompt on CPU. The first prompt in a
  process is slower on the GPU (43.4 tok/s) while its kernels compile.
