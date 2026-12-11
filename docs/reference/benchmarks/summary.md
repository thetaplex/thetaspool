# Benchmarks: summary

One fresh run of every Qwen4-35B-A3B configuration on 2026-12-10, same prompt,
default settings. Tokens per second, greedy decoding. gpt-oss results are in
the dated pages ([Graviton3](2026-12-09-aws-graviton3.md),
[M3 Pro](2026-12-08-m3-pro.md)).
[Qwen3.8-Flash-Next](2026-12-10-qwen3.8-flash-next-graviton3.md) (177B,
119.6 GB on disk) runs with default settings on a 32 GB Graviton3 (2.56 tok/s
cold, 3.99 tok/s restart), an M3 Pro (Metal, 4.0 tok/s reply) and a T4 (CUDA,
3.0 tok/s reply on restart).

## Setup

| | |
|---|---|
| Model | `ggml-org/Qwen4-35B-A3B-GGUF` Q4_K_M: 32.9 GB on disk, 18.1 GB of experts |
| Prompt | `Explain in three sentences why solid state drives are faster than hard disk drives.` (39 tokens) |
| ThetaSpool | default settings, 128 tokens (stops at 105–121); Graviton commit `aad7dfe`, CUDA commit `0b30006` with `--features cuda` |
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
| NVIDIA T4 16 GB VRAM, 32 GB, 8 vCPU (g4dn.2xlarge) | 12.10 / 0.64 | 12.14 / 12.8 | 13.82 / 65.5 |
| Apple M3 Pro 36 GB, GPU (Metal) | – | 31.3 / 43.4 | 31.3 / 149.6 |
| Apple M3 Pro 36 GB, CPU | – | 16.4 / 38.7 | 16.4 / 41.7 |

Each cell is reply / prompt tokens per second. On the Mac, cold runs were not
measured (dropping the page cache needs root).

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
| T4 | cold | 21.0 GB RAM, 8.9 GB VRAM | 51 % | 20.9 GB |
| T4 | restart | 21.0 GB RAM, 7.8 GB VRAM | 140 % | 0.02 GB |
| M3 Pro GPU | restart / warm | 18.6 GB | – | 0 |
| M3 Pro CPU | restart / warm | 21.2 GB | 470 % | 0 |

GPU utilisation on the T4 (mean over the run): 14 % cold and 51 % restart.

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
- **NVIDIA T4:** in this run (`0b30006`) ThetaSpool ran Qwen4's DeltaNet,
  attention and hyper-connections on the CPU (ADR 7), using 8.9 of 15 GB of
  VRAM and reaching 12.1–13.8 tok/s reply and 65.5 tok/s warm prompt. ADR 15
  (`029e5ab`, after this run) moves those layers to the GPU; the T4 row
  predates it.
- **Apple M3 Pro:** 31.3 tok/s reply and 149.6 tok/s warm prompt on Metal GPU;
  16.4 tok/s reply and 41.7 tok/s warm prompt on CPU. The first prompt in a
  process is slower on the GPU (43.4 tok/s) while its kernels compile.
