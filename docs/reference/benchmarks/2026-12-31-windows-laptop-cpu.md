# CPU against llama.cpp on a Windows laptop, 2026-12-31

Five models on one 16 GB laptop, ThetaSpool and llama.cpp, in tokens per second.

## Setup

| | |
|---|---|
| Machine | Intel Core i7-1265U (2 P-cores, 8 E-cores, 12 threads), 15.4 GB RAM, Windows 11 Pro, AC power, Balanced power plan |
| Model drive | internal NVMe SSD (WD PC SN810, 512 GB) |
| ThetaSpool | commit 5e76165 (the 0.3.0 code), `run --cpu -n 64 --ignore-eos`, default threads and cache |
| llama.cpp | 1.2.0-dev, build 13719 (525dba565), `llama cli -c 2048 -ngl 0 -dev none --no-repack --no-warmup --temp 0 --ignore-eos -n 64`, default threads |
| Drafts | the same MTP file for both engines: `--mtp FILE`, and `-md FILE --spec-type draft-mtp --spec-draft-ngl 0` |
| Models | gpt-oss-20b MXFP4, Gemma 4 26B A4B QAT Q4_0, Inkling 2 Mini Q4_K_M, Qwen4 35B A3B Q4_K_M, Qwen3.8-Flash-Next Q4_K_M; MTP files Q8_0 |
| Prompt | one fixed text for all runs, 566 tokens on gpt-oss-20b with its chat template |
| Reply | 64 tokens, end tokens ignored |
| Order | a new process for each run, in a desktop window, 10 s apart. ThetaSpool ran before llama.cpp in run 1 and after it in run 2 |
| Cache | the OS file cache was not emptied between runs |

## Prompt speed

| Model | ThetaSpool, runs 1 and 2 | llama.cpp, runs 1 and 2 | ThetaSpool, mean | llama.cpp, mean | Ratio |
|---|---:|---:|---:|---:|---:|
| gpt-oss-20b | 39.1, 27.1 | 17.6, 15.9 | 33.1 | 16.8 | 2.0× |
| Gemma 4 26B A4B | 28.9, 22.1 | 12.2, 11.7 | 25.5 | 12.0 | 2.1× |
| Inkling 2 Mini | 13.7, 11.9 | 7.8, 7.8 | 12.8 | 7.8 | 1.6× |
| Qwen4 35B A3B | 21.9, 19.8 | 10.6, 10.9 | 20.8 | 10.8 | 1.9× |
| Qwen4 35B A3B + MTP | 21.1, 19.7 | 8.9, 9.1 | 20.4 | 9.0 | 2.3× |
| Qwen3.8-Flash-Next | 8.3, 7.6 | 2.7, 2.7 | 7.9 | 2.7 | 2.9× |
| Qwen3.8-Flash-Next + MTP | 8.2, 7.4 | 2.5, 2.5 | 7.8 | 2.5 | 3.1× |

## Reply speed

| Model | ThetaSpool, runs 1 and 2 | llama.cpp, runs 1 and 2 | ThetaSpool, mean | llama.cpp, mean | Ratio |
|---|---:|---:|---:|---:|---:|
| gpt-oss-20b | 10.83, 7.32 | 6.1, 7.1 | 9.1 | 6.6 | 1.4× |
| Gemma 4 26B A4B | 7.20, 6.34 | 4.8, 4.5 | 6.8 | 4.7 | 1.5× |
| Inkling 2 Mini | 3.78, 3.63 | 2.4, 2.4 | 3.7 | 2.4 | 1.5× |
| Qwen4 35B A3B | 5.74, 5.59 | 3.7, 3.6 | 5.7 | 3.7 | 1.6× |
| Qwen4 35B A3B + MTP | 5.44, 5.42 | 2.6, 2.6 | 5.4 | 2.6 | 2.1× |
| Qwen3.8-Flash-Next | 2.16, 2.02 | 0.7, 0.7 | 2.1 | 0.7 | 3.0× |
| Qwen3.8-Flash-Next + MTP | 2.28, 2.15 | 0.5, 0.5 | 2.2 | 0.5 | 4.4× |

## Agent task, server in the background

`scripts/agent_bench.py --task docs --effort low` with gpt-oss-20b, on 2027-01-02, on battery. A hidden
scheduled task started each server. ThetaSpool is commit 00a8e24, which turns off power throttling
([ADR 51](../../adr/0051-no-power-throttling-on-windows.md)) and is not in 0.3.0. llama.cpp is `llama serve -c 16384 -np 1 -ngl 0 -dev none --jinja`.

| Server | Seconds for the task | Mean | Turns |
|---|---:|---:|---:|
| ThetaSpool | 92.5, 90.0, 90.1, 89.7, 96.5 | 91.8 | 6 |
| llama.cpp, `--no-repack` | 127.9, 135.0 | 131.5 | 4 |
| llama.cpp, defaults | 272.6, 154.6 | 213.6 | 4 |

Two of the five ThetaSpool runs (90.0 and 90.1 s) had normal process priority; all other runs had the
below-normal priority that a scheduled task gets by default. Every run found the right file and gave the right answer.

## Limits

- There are two runs for each case, on one laptop.
- Do not read the gpt-oss-20b reply ratio as a stable lead. ThetaSpool's two runs differ by a third, and in run 2
  the engines were almost equal (7.32 and 7.1). In the
  [2026-12-25 runs](2026-12-25-windows-laptop-cpu.md) gpt-oss-20b replies were a tie.
- The speed tables use llama.cpp with `--no-repack`. Its default makes a faster copy of some weights in RAM. That
  default was not measured there, and it may help the models that fit in RAM.
- llama.cpp prints one decimal. Its 0.7 tok/s puts that reply ratio between 2.8× and 3.2×, and its 0.5 tok/s
  puts the ratio with MTP between 4.0× and 4.9×.
- Each run is a new process, so prompt speed includes reading the model from the drive.
- Two test builds of ThetaSpool also ran in each round, between the runs shown here.
- The laptop's temperature and clock speed were not measured.
- The agent runs took different turns in the two engines, so compare the total time, not the time per turn.
