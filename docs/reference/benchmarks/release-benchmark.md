# Release benchmark: definition

What the release benchmark measures, and how. Each result follows this definition and has two pages:

- `<date>-release-<version>.md`: the measured values.
- `<date>-release-<version>-summary.md`: the comparisons and the regressions only.

The raw JSON files next to the pages hold all values.

To set it up or run it, see [the how-to](../../how-to/set-up-release-benchmarks.md).

## When it runs

- Automatically after each release `vX.Y.0`.
- By hand for a release candidate or any other release.
- By hand for the newest commit of `main`, without a tag. The page shows it as `main-<commit>`.
- Metal runs by hand on a Mac, not automatically.

## Engines

| Engine | Version |
|---|---|
| New ThetaSpool | The benchmarked release, from its GitHub release archive, or built on the machine from `main` |
| Previous ThetaSpool | The highest final release of an earlier minor or major version |
| llama.cpp | The newest llama.cpp release at the start of the run |

- The script checks each ThetaSpool archive against `SHA256SUMS`.
- A release candidate is never the previous release.
- llama.cpp comes from its official release archive. If no archive suits the machine, the script builds the release tag.

## Machines

The AWS machines are in `us-east-1`.

| Backend | Machine | RAM | GPU |
|---|---|---|---|
| CPU | `c7gd.2xlarge` (Graviton3) | 16 GB | None |
| CUDA | `g4dn.xlarge` | 16 GB | NVIDIA T4, 16 GB |
| Vulkan | `g4dn.xlarge` | 16 GB | NVIDIA T4, 16 GB |
| Metal | `MacBook Pro (M3 Pro)` | 36 GB | In the chip, shared memory |

- The AWS machines have 16 GB of RAM, because ThetaSpool is made for models that are larger than the RAM.
- On AWS, the models are on the machine's own SSD. The script copies one model from S3, runs all its cases, and deletes it before the next model.

## Models

| Name | Model | Draft file | Prompts | Reply tokens |
|---|---|---|---|---:|
| `qwen4` | Qwen4-35B-A3B Q4_K_M | `mtp-Qwen4-35B-A3B-Q8_0.gguf` | short, medium, long | 128 |
| `gpt` | gpt-oss-20b MXFP4 | `eagle3-gpt-oss-20b-Q8_0.gguf` | short, medium, long | 128 |
| `flash` | Qwen3.8-Flash-Next Q4_K_M | `mtp-Qwen3.8-Flash-Next-Q4_0.gguf` | short | 64 |

Each model runs without and with its draft file. The `MODELS` table in
[`release_bench.py`](../../../scripts/release_bench.py) is the only place that names the draft files.

## Prompts

| Name | Tokens | Content | Task |
|---|---:|---|---|
| short | About 40 | One of 8 fixed questions | Explain in detail |
| medium | About 1,000 | About 4,000 characters of a docs page | Summarize in detail |
| long | About 4,000 | About 14,000 characters of a Rust source file | Explain and review the code |

- The result pages show the real number of prompt tokens instead of these names.
- The text comes from the repository at the benchmarked tag.
- The version number selects the question and the parts. A candidate and its final release get the same text.
- All runs on `main` get the same parts. A part can change when its file changes.
- Parts that are mostly tables or constants, or that hold control tokens, are not used.
- The script puts each model's own chat format around the text, with Qwen thinking off and a fixed gpt-oss date.
- Every engine gets these same bytes as a raw prompt. No engine adds its own template or a start token.
- Token counts differ between models. The result page shows each count.
- The raw JSON holds the exact prompt texts.

## Runs

- Each case runs 3 times with each engine. A case is a model, with or without drafts, and a prompt.
- The order of the engines rotates between rounds.
- Each run is a new process. It decodes greedily.
- A run stops after 10 minutes.
- On macOS, a run stops if swap grows by more than 8 GB during it. Later rounds of that case are not run.
- Engines use their own defaults for threads, memory and GPU offload.
- llama.cpp on the CPU runs with `-ngl 0 --no-repack`, because repacking does not fit the larger models in 16 GB.
- ThetaSpool 0.1.x has no `--ignore-eos`, so its reply can be shorter. The page shows the real token count.

Without drafts, llama.cpp runs `llama-completion`. With drafts, it runs `llama-server`,
because `llama-completion` has no speculative decoding.

## Cold and warm

| Row | Before each run |
|---|---|
| `cold` (short prompt) | `sync`, then drop the file cache |
| `warm` (medium and long prompts) | Read the model files into the file cache |
| `partly cached` (medium and long prompts) | Nothing. The files were read once at the start of the case |

- `cache not emptied` marks a short run where the script could not drop the file cache.
- On macOS, the script drops only the pages of the model files from the file cache, without root.
- `qwen4` is larger than the file cache on all AWS machines, so reading it before each run would not cache more.
- Never compare a cold row with a warm row.

## Cold start

On both pages, the main tables show only the medium and long prompts. The short prompts have their own
cold start tables, with time to first token and peak memory only. `flash` has only a short prompt, so it is
not in the main tables.

The prompt and reply speeds of the short prompts are not on the pages, whether they are good or bad:
a run with a short prompt includes the model load, and the load affects both speeds.
The raw JSON holds them.

## What is measured

| Metric | Method |
|---|---|
| Prompt and reply speed | The engine's own timing line or response |
| Time to first token | Wall clock from the start of the process to the first byte of generated text |
| Peak memory | Maximum resident set size from the operating system (`wait4`), for all engines |
| Peak GPU memory | The highest `nvidia-smi` sample during the run, 5 samples a second. Metal has no such row: its memory is RAM |

- Time to first token includes the model load. All engines print special tokens, so hidden reasoning does not delay it.
- For `llama-server`, the clock also starts at the server process. The text arrives through HTTP on the same machine.
- Resident set size includes mapped model file pages that are in memory.
- ThetaSpool reply speed is corrected for the first token, as in `scripts/cpu_compare.py`.

## Rules

- Each metric cell on the metrics page shows the median, the lowest and the highest run.
- The summary page compares the medians. Its peak memory is RAM (RSS) for the CPU and Metal, and RAM plus VRAM for CUDA and Vulkan.
- That sum adds the two peaks of a run, which can be at different times. Weights that are in both count twice.
- A difference below 3% is a tie.
- 🟢 better, 🔴 worse, 🔵 tie. The sign is the change of the number, so for time and memory `-` is better.
- A speed or time to first token more than 5% worse than the previous release is a regression.
- The prompt and reply speeds of a short prompt never count as a regression, because the pages do not show them. Its time to first token does.
- Regressions are first on the summary page. They do not fail the job.

## Cells without a number

| Text | Meaning |
|---|---|
| `failed` | The engine stopped with an error |
| `failed: wrong backend` | The output does not confirm the wanted backend |
| `timed out` | The run took more than 10 minutes |
| `not supported` | The engine cannot use the draft file |
| `out of memory` | On macOS, the run was stopped because swap grew by more than 8 GB. Later rounds of that case are not run |
| `not run` | The benchmark stopped before this run |

ThetaSpool supports a draft file when the run loads and prints a `drafts accepted` line.
