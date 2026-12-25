# CPU against llama.cpp on a Windows laptop, 2026-12-25

Three models on one laptop, ThetaSpool and llama.cpp in turn, tokens per second.

## Setup

| | |
|---|---|
| Machine | Intel Core i7-1265U (2 P-cores, 8 E-cores, 12 threads, no AVX-512), 15.4 GB RAM, NVMe SSD, Windows 11, on AC power |
| llama.cpp | release b13683, CPU build, `--no-repack`, 10 threads |
| ThetaSpool | `--cpu`, 10 threads (12 for Qwen3.8), no drafting |
| Models | gpt-oss-20b MXFP4, Qwen4-35B-A3B Q4_K_M, Qwen3.8-Flash-Next Q4_K_M |
| Prompt | random English sentences, new for every pair and model, the same for both engines |
| Reply | 64 tokens, greedy, end tokens ignored |
| Cache | the model files are dropped from the OS cache before every run |
| Script | [`scripts/cpu_compare.py`](../../../scripts/cpu_compare.py) |

## Results

Each cell is ThetaSpool / llama.cpp, the mean over the pairs. Time is the whole
process, loading included.

| Model | Prompt tokens | Pairs | Prompt tok/s | Reply tok/s | Reply pairs won | Time (s) |
|---|---|---|---|---|---|---|
| gpt-oss-20b | 40 | 8 | 18.0 / 13.7 | 11.5 / 11.3 | 4 of 8 | 10 / 12 |
| | 480 | 3 | 35.8 / 28.4 | 10.4 / 10.8 | 2 of 3 | 23 / 27 |
| | 2,383 | 1 | 38.6 / 25.7 | 10.4 / 10.1 | 1 of 1 | 70 / 103 |
| Qwen4-35B-A3B | 40 | 8 | 15.2 / 8.1 | 7.2 / 6.9 | 7 of 8 | 17 / 19 |
| | 484 | 3 | 30.8 / 23.0 | 7.8 / 7.1 | 3 of 3 | 29 / 35 |
| | 2,388 | 1 | 27.2 / 24.0 | 7.3 / 7.0 | 1 of 1 | 102 / 114 |
| Qwen3.8-Flash-Next | 40 | 1 | 5.5 / 1.6 | 3.1 / 2.2 | 1 of 1 | 34 / 62 |
| | 485 | 1 | 8.3 / 6.5 | 2.8 / 1.2 | 1 of 1 | 88 / 135 |
| | 2,399 | 1 | 9.2 / 5.7 | 2.5 / 0.9 | 1 of 1 | 292 / 502 |

- ThetaSpool won the prompt in every pair of this table.
- gpt-oss replies are a tie. The model nearly fits in RAM, and both engines are
  held back by memory speed.
- Single pairs vary by several percent on this machine, so a reply lead of a
  few percent from one pair does not settle anything.

## Notes

- The runs used builds made while this work was under way. The 40-token rows of
  gpt-oss and Qwen4 predate the faster attention and the request-sized budget.
- In one of the three 480-token gpt-oss pairs the processor ran slowly during
  ThetaSpool's turn (8.7 against 11.0 tok/s on the reply). It is in the mean.
- One later 40-token pair of gpt-oss and of Qwen4 is not in the table. gpt-oss
  replies were level (11.2 each); in the Qwen4 pair the processor ran slowly
  during llama.cpp's turn.
- Cache: `--budget-gb 7.8` (gpt-oss) and `6` (Qwen4) for the 2,400-token row and
  one 480-token pair, `5` for the longest Qwen3.8 prompt, the default elsewhere.
- The two engines ran the longest Qwen3.8 prompt in separate sessions.
- ThetaSpool counts the first reply token, llama.cpp does not; the script
  corrects for it.

## Repeat it

```sh
python scripts/cpu_compare.py --thetaspool target/release/thetaspool \
  --llama PATH/llama-completion --model MODEL.gguf \
  --prompt-tokens 40,500,2500 --n 64 --pairs 8 --timeout 900 \
  --ts-threads 10 --llama-threads 10 --json results.json
```
