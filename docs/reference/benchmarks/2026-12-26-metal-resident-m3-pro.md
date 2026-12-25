# Metal replies with all experts in RAM, M3 Pro: before and after ADR 35

Measured on 2026-12-26.

## Setup

| | |
|---|---|
| Machine | MacBook Pro, Apple M3 Pro, 36 GB RAM, macOS 27.2, on AC power |
| Versions | `0b4ed5f` (before) and the branch that adds this page (after); `cargo build --release` |
| Models | Qwen4-35B-A3B Q4_K_M with the Q8_0 MTP file, gpt-oss-20b MXFP4, both in the OS cache |
| Prompts | Random parts of Markdown and Python files, new for each round; 128 reply tokens, greedy |
| Method | One process per run, four rounds, with the versions in a different order in each round. Geometric means. |

## Reply speed, tokens per second

| Model | Prompt tokens, about | Before | After | Change |
|---|---:|---:|---:|---:|
| Qwen4 | 150 | 32.3 | 32.6 | +0.9% |
| Qwen4 | 1,100 | 30.6 | 32.0 | +4.6% |
| Qwen4 | 3,500 | 28.7 | 30.2 | +5.4% |
| gpt-oss-20b | 190 | 40.4 | 40.9 | +1.3% |
| gpt-oss-20b | 1,000 | 39.0 | 40.1 | +2.8% |
| gpt-oss-20b | 3,500 | 36.7 | 38.1 | +3.9% |
| Qwen4, `--mtp` | 150 | 43.5 | 44.4 | +2.1% |
| Qwen4, `--mtp` | 1,100 | 41.6 | 45.1 | +8.5% |
| Qwen4, `--mtp` | 3,500 | 41.7 | 46.0 | +10.4% |
| Qwen4, `--mtp --draft auto` | 150 | 40.8 | 44.8 | +9.7% |
| Qwen4, `--mtp --draft auto` | 1,100 | 37.8 | 45.0 | +19.0% |
| Qwen4, `--mtp --draft auto` | 3,500 | 35.5 | 45.3 | +27.7% |

The `--mtp` rows were measured when `--mtp` meant a fixed `--draft 3`. Now `--mtp` alone is the `--mtp --draft auto` rows.

- Two equal builds differed by up to 0.4%, but by 1.6% for Qwen4 after 150 tokens.
  The changes without `--mtp` after short prompts are thus not certain.
- Prompt speed did not change without `--mtp`. With it, prompts of 1,100 tokens
  or more were 2 to 3% faster. Shorter prompts varied too much to compare.
- Both versions gave the same text in every round.
- With `--cpu`, `--mtp --draft auto` went from 22.3 to 23.0 tokens/s after 150
  tokens, and from 21.4 to 23.3 after 1,100 (two rounds).
