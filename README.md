# ThetaSpool

[![CI](https://github.com/thetaplex/thetaspool/actions/workflows/ci.yml/badge.svg)](https://github.com/thetaplex/thetaspool/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](#license)

ThetaSpool runs large sparse Mixture-of-Experts language models on machines
with little RAM. It keeps the dense trunk of the model in memory and streams
the routed experts each token needs from the SSD, through its own expert
cache. One Rust codebase runs on macOS, Linux and Windows.

θ is the usual symbol for model parameters: ThetaSpool spools parameters off disk.

## Why

A model such as Qwen4-35B-A3B stores about 33 GB at 4 bits but touches only
about 3 B parameters per token. With mmap, the OS pages weights in and out
without knowing which ones are experts. ThetaSpool instead:

- reads only the experts that a token uses (1.77 MB each for Qwen4 Q4_K),
- keeps the most recently used experts in a cache with a fixed byte budget,
- on the CPU, locks the trunk in memory, so the OS does not evict it.

On the CPU, ThetaSpool replied [2.6 times faster than llama.cpp](docs/reference/benchmarks/summary.md#against-llamacpp-on-the-cpu) on an 8 GB machine (1.4 times on 16 GB) with the same model file. It also runs on Metal, CUDA and Vulkan GPUs.

## Status

Early, not yet released. Measured results, with the commands and hardware they
came from, are in [docs/reference/benchmarks/](docs/reference/benchmarks/).

Supported models, text only (the architecture is read from the GGUF):

| Model | GGUF architecture | Tested file |
|---|---|---|
| Qwen4-35B-A3B | `qwen4exp` | ggml-org Q4_K_M, optional MTP file for faster replies |
| Qwen3.8-Flash-Next | `qwen4exp` | bartowski Q4_K_M (119.6 GB); CPU, Metal and CUDA |
| gpt-oss-20b | `gpt-oss` | ggml-org MXFP4 |

## Install

Prerequisites: [Rust](https://rustup.rs) 1.98 or newer, and
[just](https://github.com/casey/just#installation) for the recipes below.

```bash
git clone https://github.com/thetaplex/thetaspool
cd thetaspool
just setup
```

## Quickstart

1. Download a model into `models/<name>` with the
   [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli).
   Qwen4-35B-A3B (32.9 GB, plus its 2 GB file for faster replies) gives the best
   answers; gpt-oss-20b (12.1 GB) is smaller.

   ```bash
   hf download ggml-org/Qwen4-35B-A3B-GGUF --include "Qwen4-35B-A3B-Q4_K_M-*" --include "mtp-Qwen4-35B-A3B-Q8_0.gguf" --local-dir models/qwen4-35b-a3b
   ```

   ```bash
   hf download ggml-org/gpt-oss-20b-GGUF gpt-oss-20b-MXFP4.gguf --local-dir models/gpt-oss-20b
   ```

2. Ask it something. Pass the model's folder:

   ```bash
   ./target/release/thetaspool run models/qwen4-35b-a3b -p "Explain SSD wear levelling in two sentences."
   ```

   ```bash
   ./target/release/thetaspool run models/gpt-oss-20b -p "Explain SSD wear levelling in two sentences."
   ```

3. Start the OpenAI-compatible server, and point any OpenAI client or agent at
   `http://127.0.0.1:8080/v1`:

   ```bash
   ./target/release/thetaspool serve models/qwen4-35b-a3b
   ```

   ```bash
   curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d '{"messages":[{"role":"user","content":"Say hello in five words."}],"reasoning_effort":"off"}'
   ```

On Apple silicon ThetaSpool uses the GPU (Metal) automatically; on Linux and
Windows with an NVIDIA GPU, build with `cargo build --release --features cuda`
to use CUDA. For Intel Iris Xe, AMD Radeon and Qualcomm Adreno GPUs, build with
`--features vulkan` (early: part of the work runs on the GPU). On Intel
integrated GPUs the CPU is currently faster, so ThetaSpool uses it by default;
set `THETASPOOL_VULKAN=1` to force the Vulkan path. Other machines use the CPU,
and `--cpu` forces the CPU. ThetaSpool sizes its expert memory from
the memory free at start: when every expert fits, it reads them all into RAM and
pins them there, so nothing streams. For memory settings on 8 and 16 GB machines, faster
replies with Qwen4's MTP file, and connecting agents, see
[Run a model and serve an agent](docs/how-to/run-and-serve.md).

## Usage

```text
thetaspool run <model> [-p PROMPT] [-n TOKENS] [--budget-gb GB] [--threads N] [--cpu] [--mtp FILE] [--draft N] [--raw] [--think]
thetaspool serve <model> [--host H] [--port P] [--alias NAME] [--states N] [model options as for run]
thetaspool perplexity <model> -f FILE [--ctx N] [--chunks N]
thetaspool bench-io <model> [--budget-gb GB] [--tokens N]
thetaspool inspect <model>
thetaspool tokenize <model> TEXT
```

`<model>` is a folder holding one model (`models/qwen4-35b-a3b`). A `.gguf`
file or a Hugging Face repo already in the local cache (`owner/repo[:QUANT]`)
works too.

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
