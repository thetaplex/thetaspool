# Models on a USB SSD, M3 Pro: before and after ADR 34

Measured on 2026-12-26.

## Setup

| | |
|---|---|
| Machine | MacBook Pro, Apple M3 Pro, 36 GB RAM, macOS 27.2, on AC power, Metal |
| Drive | KIOXIA EXCERIA PLUS G2, USB 10 Gb/s, exFAT: 950 MB/s for reads in file order, about 785 MB/s for random 1 MB reads |
| Versions | `0b4ed5f` (before) and the branch that adds this page (after); `cargo build --release` |
| Models | gpt-oss-20b MXFP4, Qwen4-35B-A3B Q4_K_M, Qwen3.8-Flash-Next Q4_K_M |
| Prompts | Random parts of Markdown and Python files, new for each row and round; 128 reply tokens, greedy, `--ignore-eos`, no drafting |
| Method | One process per run. The model's pages are dropped from the OS cache before each run. Two rounds, the second in the reverse order; means below. |

## Cold start

Each pair of columns is before, then after. "First token" is the time from
process start until the prompt is done. "Total" adds the 128 reply tokens.

| Model | Prompt tokens | First token, s | after | Reply, tok/s | after | Total, s | after | Read from the drive, GB | after |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gpt-oss-20b | 196, 201 | 14.7 | 13.8 | 39.5 | 39.6 | 17.9 | 17.0 | 11.5 | 11.5 |
| gpt-oss-20b | 926, 954 | 15.4 | 13.9 | 39.1 | 39.1 | 18.6 | 17.2 | 11.5 | 11.5 |
| Qwen4-35B-A3B | 163, 174 | 26.1 | 20.3 | 30.6 | 20.4 | 30.3 | 26.6 | 20.8 | 20.9 |
| Qwen4-35B-A3B | 927, 963 | 26.3 | 24.9 | 30.5 | 30.6 | 30.5 | 29.1 | 20.9 | 20.9 |
| Qwen3.8-Flash-Next | 152, 163 | 61.9 | 59.8 | 1.91 | 2.53 | 128.9 | 110.4 | 74.5 | 70.6 |
| Qwen3.8-Flash-Next | 916, 952 | 110.2 | 81.0 | 1.70 | 2.59 | 185.5 | 130.4 | 119.0 | 85.5 |

- The replies of Qwen4 after a short prompt are slower, because the rest of the
  model still loads. The total is shorter.
- 11 of the 12 pairs gave the same text. One Qwen4 pair (174 tokens) did not:
  while a model loads, a layer can run on other kernels, which round differently.

## Model already in the OS cache

Internal SSD, 930 to 1,020 prompt tokens, three rounds, 128 reply tokens: replies
did not change beyond the variation between runs (gpt-oss-20b 39.2 and 39.4 tok/s,
Qwen4 30.8 and 30.8), and all text was the same. With `--cpu`, Qwen4 replies
were 19.0 tok/s before and after.
