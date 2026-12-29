# ThetaSpool

[![CI](https://github.com/thetaplex/thetaspool/actions/workflows/ci.yml/badge.svg)](https://github.com/thetaplex/thetaspool/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](#license)

ThetaSpool runs large Mixture-of-Experts language models on an ordinary CPU,
even when the model is bigger than the RAM. **No GPU needed.** It keeps the
dense trunk of the model in memory and streams the routed experts each token
needs from the SSD, through its own expert cache. One Rust codebase runs on
macOS, Linux and Windows, and can also use Metal, CUDA and Vulkan GPUs.

θ is the usual symbol for model parameters: ThetaSpool spools parameters off disk.

## Why

A model such as Qwen4-35B-A3B stores about 33 GB at 4 bits but touches only
about 3 B parameters per token. With mmap, the OS pages weights in and out
without knowing which ones are experts. ThetaSpool instead:

- reads only the experts that a token uses (1.77 MB each for Qwen4 Q4_K),
- keeps the most recently used experts in a cache with a fixed byte budget,
- on the CPU, locks the trunk in memory, so the OS does not evict it.

In the [0.2.0 release benchmark](docs/reference/benchmarks/2026-12-27-release-0.2.0.md)
(Qwen4-35B-A3B without drafts, 16 GB Graviton3 CPU, against llama.cpp v1.2.0),
ThetaSpool read short, medium and long prompts 1.5, 2.1 and 2.5 times as fast.
Its replies were 12% and 9% faster on the short and medium prompts, and a tie on
the long one. On an 8 GB machine, an earlier measurement (2026-12-10) showed
[replies 2.6 times as fast](docs/reference/benchmarks/summary.md#against-llamacpp-on-the-cpu).
It also runs on Metal, CUDA and Vulkan GPUs. On an NVIDIA T4, llama.cpp was
faster in most Qwen4 and gpt-oss speed results.

## Status

Early: 0.2 is the current release series. Options and names can still change
before 1.0. See the [0.2.0 results](docs/reference/benchmarks/2026-12-27-release-0.2.0.md)
and the [changelog](CHANGELOG.md). All measured results, with their commands and
hardware, are in [docs/reference/benchmarks/](docs/reference/benchmarks/).

Upgrading from 0.1? The short names `flash` and `gpt` are new, `pull` gets draft
files only with `--mtp`, and `--mtp auto` is gone. Rename the old model folders
first, or `pull` downloads those models again. See the
[0.2.0 changes](CHANGELOG.md#020---2026-12-26).

Supported models, text only (the architecture is read from the GGUF):

| Model | Short name | GGUF architecture | Tested file |
|---|---|---|---|
| Qwen4-35B-A3B | `qwen4` | `qwen4exp` | ggml-org Q4_K_M, optional MTP draft file |
| Qwen3.8-Flash-Next | `flash` | `qwen4exp` | bartowski Q4_K_M (119.6 GB), optional MTP draft file; CPU, Metal and CUDA |
| gpt-oss-20b | `gpt` | `gpt-oss` | ggml-org MXFP4, optional EAGLE-3 draft file (CPU and Metal only) |
| Gemma 4 26B A4B | `gemma4` | `gemma4` | Google QAT Q4_0 (14.4 GB); Metal and CPU |
| Inkling 2 Mini | `inkling` | `inkling2_loop` | bartowski Q4_K_M (18.7 GB); text only, CPU only for now |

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

Windows (winget): planned, not available yet.

Build from source: see [CONTRIBUTING.md](CONTRIBUTING.md).

Each release archive has a build provenance attestation. To check that a
downloaded archive was built by this repo's release workflow:

```bash
gh attestation verify thetaspool-aarch64-apple-darwin.tar.gz -R thetaplex/thetaspool
```

## Quickstart

1. Download a tested model. Qwen4-35B-A3B (32.9 GB) gives the best answers;
   gpt-oss-20b (`gpt`, 12.1 GB) is smaller. Add `--mtp` to also get the draft
   file for faster replies (2.0 GB and 0.9 GB).

   ```bash
   thetaspool pull qwen4
   ```

   Or pull the smaller model:

   ```bash
   thetaspool pull gpt
   ```

2. Ask it something:

   ```bash
   thetaspool run qwen4 -p "Explain SSD wear levelling in two sentences."
   ```

3. Install and start the background OpenAI-compatible server on
   `http://127.0.0.1:8080/v1`:

   ```bash
   thetaspool service install qwen4
   ```

   ```bash
   curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d '{"messages":[{"role":"user","content":"Say hello in five words."}],"reasoning_effort":"off"}'
   ```

- On Apple silicon, ThetaSpool uses the GPU (Metal) automatically.
- Release binaries for Linux and Windows include CUDA (NVIDIA) and Vulkan (AMD
  Radeon, Qualcomm Adreno, Intel Iris Xe; early, part of the work runs on the
  GPU). Windows on Arm binaries include Vulkan only.
- Without a usable GPU driver, ThetaSpool uses the CPU. CUDA also needs NVRTC.
- On Intel and Qualcomm Adreno integrated GPUs, the CPU is the default because
  it is faster. Set `THETASPOOL_VULKAN=1` to force Vulkan.
- `--cpu` forces the CPU.

ThetaSpool sizes its expert memory from the memory free at start. When every
expert fits, it reads them all into RAM and pins them there, so nothing streams.
For memory settings on 8 and 16 GB machines, faster replies with drafts, and
connecting agents, see
[Run a model and serve an agent](docs/how-to/run-and-serve.md).

## Usage

```text
thetaspool pull <name> [--mtp]
thetaspool list
thetaspool run <model> [-p PROMPT] [-n TOKENS] [--budget-gb GB] [--threads N] [--cpu] [--mtp [FILE]] [--draft N] [--raw] [--think]
thetaspool serve <model> [--host H] [--port P] [--alias NAME] [--states N] [model options as for run]
thetaspool service install <model> [serve options]
thetaspool service <start|stop|status|logs|uninstall>
thetaspool perplexity <model> -f FILE [--ctx N] [--chunks N]
thetaspool bench-io <model> [--budget-gb GB] [--tokens N]
thetaspool inspect <model>
thetaspool tokenize <model> TEXT
```

`<model>` is a short name (`qwen4`, `flash`, `gpt`, `gemma4`, `inkling`), a
folder holding one model, a `.gguf` file, or a Hugging Face repo already in the
local cache (`owner/repo[:QUANT]`).
You can add or change short names in [the config file](docs/reference/cli.md#config-file).

See [docs/reference/cli.md](docs/reference/cli.md) for every option.

## Documentation

- [Run a model and serve an agent](docs/how-to/run-and-serve.md)
- [How ThetaSpool works](docs/explanation/design.md)
- [Benchmark ThetaSpool](docs/how-to/benchmark.md)
- [CLI reference](docs/reference/cli.md)
- [Architecture decisions](docs/adr/)
- [Changelog](CHANGELOG.md)
- [Contributing](CONTRIBUTING.md)

## License

Licensed under the [Apache License, Version 2.0](LICENSE). See [NOTICE](NOTICE) for attribution.
