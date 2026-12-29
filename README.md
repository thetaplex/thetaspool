# ThetaSpool

[![CI](https://github.com/thetaplex/thetaspool/actions/workflows/ci.yml/badge.svg)](https://github.com/thetaplex/thetaspool/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](#license)

ThetaSpool runs large Mixture-of-Experts language models on an ordinary CPU,
even when the model is bigger than the RAM. **No GPU needed.** It keeps the
dense trunk of the model in memory and streams the routed experts each token
needs from the SSD, through its own expert cache. One Rust codebase runs on
macOS, Linux and Windows, and can also use Metal, CUDA and Vulkan GPUs.

## Why

A model such as Qwen4-35B-A3B stores about 33 GB at 4 bits but touches only
about 3 B parameters per token. With mmap, the OS pages weights in and out but
does not know which ones are experts. ThetaSpool instead:

- reads only the experts that a token uses,
- keeps the most recently used experts in a cache with a fixed byte budget,
- on the CPU, locks the trunk in memory, so the OS does not evict it.

Speed against llama.cpp:

- [0.2.0 release benchmark](docs/reference/benchmarks/2026-12-27-release-0.2.0-summary.md)
  (Qwen4-35B-A3B without drafts, 16 GB Graviton3 CPU, llama.cpp v1.2.0):
  ThetaSpool read short, medium and long prompts 1.5, 2.1 and 2.5 times as fast.
  Its replies were 12% and 9% faster on the short and medium prompts, and a tie
  on the long one.
- On an 8 GB machine, an earlier measurement (2026-12-10) showed
  [replies 2.6 times as fast](docs/reference/benchmarks/summary.md#against-llamacpp-on-the-cpu).
- On an NVIDIA T4, llama.cpp was faster in most Qwen4 and gpt-oss speed results.

## Install

macOS and Linux (Homebrew):

```bash
brew install thetaplex/tap/thetaspool
```

macOS and Linux (shell script):

```bash
curl -fsSL https://github.com/thetaplex/thetaspool/releases/latest/download/install.sh | sh
```

Windows (PowerShell):

```powershell
irm https://github.com/thetaplex/thetaspool/releases/latest/download/install.ps1 | iex
```

Or [build from source](CONTRIBUTING.md#build-from-source).

## Quickstart

`qwen4` (32.9 GB) gives the best answers; `gpt` (gpt-oss-20b, 12.1 GB) is the
smaller choice.

```bash
# Download the model
thetaspool pull qwen4

# Ask it something
thetaspool run qwen4 -p "Explain SSD wear levelling in two sentences."

# Install and start the background OpenAI-compatible server on http://127.0.0.1:8080/v1
thetaspool service install qwen4

# Send a request, when the server has started
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d '{"messages":[{"role":"user","content":"Say hello in five words."}],"reasoning_effort":"off"}'
```

ThetaSpool picks a GPU or the CPU at start, and `--cpu` forces the CPU. See
[GPU or CPU](docs/how-to/run-and-serve.md#gpu-or-cpu) and
[memory settings](docs/how-to/run-and-serve.md#choose-memory-settings).

## Models

All models are text only.

| Model | Short name | Download | Runs on |
|---|---|---|---|
| Qwen4-35B-A3B | `qwen4` | 32.9 GB | CPU, Metal, CUDA, Vulkan |
| Qwen3.8-Flash-Next | `flash` | 119.6 GB | CPU, Metal, CUDA |
| gpt-oss-20b | `gpt` | 12.1 GB | CPU, Metal, CUDA, Vulkan |
| Gemma 4 26B A4B | `gemma4` | 14.4 GB | CPU, Metal, Vulkan |
| Inkling 2 Mini | `inkling` | 18.7 GB | CPU, Vulkan |

See the run guide for [file details and draft files](docs/how-to/run-and-serve.md#get-a-model)
and to [add your own model](docs/how-to/run-and-serve.md#add-your-own-model).

## Commands

| Command | What it does |
|---|---|
| `thetaspool pull <name>` | Download a model |
| `thetaspool list` | List the short names and local models |
| `thetaspool run <model>` | Generate text |
| `thetaspool serve <model>` | Start the API server |
| `thetaspool service <command>` | Run the server in the background |

The [CLI reference](docs/reference/cli.md) has every option and the other
commands, such as `bench-io` and `inspect`.

## Status

Early: options and names can still change before 1.0. See the
[changelog](CHANGELOG.md).

## Documentation

- [Run a model and serve an agent](docs/how-to/run-and-serve.md)
- [How ThetaSpool works](docs/explanation/design.md)
- [Benchmark ThetaSpool](docs/how-to/benchmark.md)
- [Benchmark results](docs/reference/benchmarks/), with commands and hardware
- [CLI reference](docs/reference/cli.md)
- [Architecture decisions](docs/adr/)
- [Contributing](CONTRIBUTING.md)

## License

Licensed under the [Apache License, Version 2.0](LICENSE). See [NOTICE](NOTICE) for attribution.
