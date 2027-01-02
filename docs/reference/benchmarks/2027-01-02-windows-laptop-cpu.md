# CPU against llama.cpp on a Windows laptop, 2027-01-02

Five models on one 16 GB laptop, ThetaSpool and llama.cpp, in tokens per second.

## Setup

| | |
|---|---|
| Machine | Intel Core i7-1265U (2 P-cores, 8 E-cores, 12 threads), 15.4 GB RAM, Windows 11 Pro, AC power, Balanced power plan |
| Model drive | internal NVMe SSD (WD PC SN810, 512 GB) |
| ThetaSpool | `main` at 970ffe5, after 0.3.0: it turns off power throttling ([ADR 51](../../adr/0051-no-power-throttling-on-windows.md)), `run --cpu -n 64 --ignore-eos`, default threads and cache |
| llama.cpp | 1.2.0-dev, build 13719 (525dba565), `llama cli -c 2048 -ngl 0 -dev none --no-repack --no-warmup --temp 0 --ignore-eos -n 64`, default threads |
| Drafts | the same MTP file for both engines: `--mtp FILE`, and `-md FILE --spec-type draft-mtp --spec-draft-ngl 0` |
| Models | gpt-oss-20b MXFP4, Gemma 4 26B A4B QAT Q4_0, Inkling 2 Mini Q4_K_M, Qwen4 35B A3B Q4_K_M, Qwen3.8-Flash-Next Q4_K_M; MTP files Q8_0 |
| Prompt | one fixed text for all runs, 566 tokens on gpt-oss-20b with its chat template |
| Reply | 64 tokens, end tokens ignored |
| Order | a new process for each run, in a desktop window, 60 s apart. ThetaSpool ran before llama.cpp in run 1 and after it in run 2 |
| Cache | the OS file cache was not emptied between runs |

## Prompt speed

| Model | ThetaSpool, runs 1 and 2 | llama.cpp, runs 1 and 2 | ThetaSpool, mean | llama.cpp, mean | Ratio |
|---|---:|---:|---:|---:|---:|
| gpt-oss-20b | 38.83, 33.88 | 22.8, 17.2 | 36.4 | 20.00 | 1.8× |
| Gemma 4 26B A4B | 24.98, 26.28 | 12.8, 12.7 | 25.6 | 12.75 | 2.0× |
| Inkling 2 Mini | 13.09, 13.10 | 8.0, 7.9 | 13.1 | 7.95 | 1.6× |
| Qwen4 35B A3B | 21.79, 22.08 | 11.5, 11.1 | 21.9 | 11.30 | 1.9× |
| Qwen4 35B A3B + MTP | 21.43, 15.71 | 9.3, 7.6 | 18.6 | 8.45 | 2.2× |
| Qwen3.8-Flash-Next | 6.90, 8.03 | 2.5, 2.7 | 7.5 | 2.60 | 2.9× |
| Qwen3.8-Flash-Next + MTP | 7.73, 7.08 | 2.4, 2.4 | 7.4 | 2.40 | 3.1× |

## Reply speed

| Model | ThetaSpool, runs 1 and 2 | llama.cpp, runs 1 and 2 | ThetaSpool, mean | llama.cpp, mean | Ratio |
|---|---:|---:|---:|---:|---:|
| gpt-oss-20b | 11.45, 9.00 | 10.2, 7.3 | 10.2 | 8.75 | 1.2× |
| Gemma 4 26B A4B | 6.40, 6.20 | 3.8, 4.0 | 6.3 | 3.90 | 1.6× |
| Inkling 2 Mini | 3.76, 3.81 | 2.1, 2.1 | 3.8 | 2.10 | 1.8× |
| Qwen4 35B A3B | 5.53, 5.49 | 3.2, 3.5 | 5.5 | 3.35 | 1.6× |
| Qwen4 35B A3B + MTP | 5.28, 4.06 | 2.3, 2.0 | 4.7 | 2.15 | 2.2× |
| Qwen3.8-Flash-Next | 1.84, 2.09 | 0.6, 0.7 | 2.0 | 0.65 | 3.0× |
| Qwen3.8-Flash-Next + MTP | 2.08, 1.75 | 0.5, 0.4 | 1.9 | 0.45 | 4.3× |

## llama.cpp defaults against `--no-repack`

The tables above use `--no-repack`. By default llama.cpp copies some weights into a faster layout in RAM. Runs 1 and 2:

| Model | Prompt, defaults | Prompt, `--no-repack` | Reply, defaults | Reply, `--no-repack` |
|---|---:|---:|---:|---:|
| gpt-oss-20b | 19.1, 14.4 | 22.8, 17.2 | 7.9, 7.1 | 10.2, 7.3 |
| Gemma 4 26B A4B | 13.1, 13.2 | 12.8, 12.7 | 2.5, 2.1 | 3.8, 4.0 |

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
- The gpt-oss-20b reply lead is small and moves between days. On 2026-12-31, with 10 s between runs and commit 5e76165,
  ThetaSpool got 10.83 and 7.32 tok/s and llama.cpp 6.1 and 7.1. In the
  [2026-12-25 runs](2026-12-25-windows-laptop-cpu.md) the replies were a tie.
- Some cases slowed down in run 2 on both engines: gpt-oss-20b, and Qwen4 with MTP. The laptop's temperature and clock
  speed were not measured.
- The llama.cpp defaults were measured on two models only. They were not faster for replies on either.
- llama.cpp prints one decimal, so the ratios for Flash-Next replies are rough.
- Each run is a new process, so the prompt speed includes reading the model from the drive.
- The two engines took a different number of turns in the agent task: compare the total time, not the time per turn.
