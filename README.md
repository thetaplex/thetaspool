# ThetaSpool

[![CI](https://github.com/thetaplex/thetaspool/actions/workflows/ci.yml/badge.svg)](https://github.com/thetaplex/thetaspool/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/thetaplex/thetaspool)](https://github.com/thetaplex/thetaspool/releases/latest)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](#license)
[![Platforms](https://img.shields.io/badge/platforms-macOS%20%7C%20Linux%20%7C%20Windows-informational)](#install)

**Run 20B–177B Mixture-of-Experts models on an ordinary 8–32 GB laptop—no GPU required.**

ThetaSpool is a from-scratch **Rust** inference engine (not a `llama.cpp` wrapper) built for sparse Mixture-of-Experts (MoE) GGUF models that are larger than your RAM. It locks the dense trunk in memory and streams only the active experts each token needs off your NVMe SSD through a fixed-budget expert cache.

One binary runs on **macOS, Linux, and Windows** (CPU, Metal, CUDA, and Vulkan) and serves both **OpenAI** (`/v1/chat/completions`) and **Anthropic** (`/v1/messages`) APIs with tool calling and prompt-state caching—ready for **Claude Code** and local coding agents.

---

## See It Running on a 16 GB Windows Laptop (No GPU)

Recorded on an ordinary **Dell Latitude 7430** (Intel Core i7-1265U, 16 GB RAM, NVMe SSD, Windows 11, CPU only):

### 1. 120 GB `Qwen3.8-Flash-Next` (177B) on 16 GB RAM

https://github.com/user-attachments/assets/5bc603eb-9d8a-4836-8989-7f9c8185a36f

### 2. 12.1 GB `gpt-oss-20b` on 16 GB RAM

https://github.com/user-attachments/assets/f004cd5f-0662-420c-a7cc-a2590fa0c281

---

## Benchmarks

![ThetaSpool vs llama.cpp CPU Speed](docs/assets/benchmark-cpu.svg)

### Separate Windows CPU Benchmark (Not the Dell Demo Videos)

These scripted results are from the [2026-12-25 Windows laptop report](docs/reference/benchmarks/2026-12-25-windows-laptop-cpu.md), not measurements from the Dell demo videos. The report identifies an Intel Core i7-1265U, 15.4 GB RAM, NVMe SSD, and Windows 11; it does not identify the laptop model. It compares `ThetaSpool --cpu` with `llama.cpp b13683 --no-repack` after dropping the model files from the OS cache. The 2,399-token Qwen3.8-Flash-Next row is one paired run; see the report for setup and caveats.

| Model (on disk) | Prompt | Prompt speed (ThetaSpool / llama.cpp) | Reply speed (ThetaSpool / llama.cpp) | Total wall time |
|---|---:|---:|---:|---:|
| **Qwen3.8-Flash-Next** (119.6 GB) | 40 tok | **5.5** / 1.6 tok/s (3.4×) | **3.1** / 2.2 tok/s (1.4×) | **34 s** vs 62 s |
| **Qwen3.8-Flash-Next** (119.6 GB) | 2,399 tok | **9.2** / 5.7 tok/s (1.6×) | **2.5** / 0.9 tok/s (**2.8×**) | **292 s** vs 502 s |
| **Qwen4-35B-A3B** (32.9 GB) | 484 tok | **30.8** / 23.0 tok/s (1.3×) | **7.8** / 7.1 tok/s | **29 s** vs 35 s |
| **gpt-oss-20b** (12.1 GB) | 2,383 tok | **38.6** / 25.7 tok/s (1.5×) | **10.4** / 10.1 tok/s | **70 s** vs 103 s |

### CPU Release Benchmarks: `v0.3.0` vs `v0.2.0` (16 GB AWS Graviton3)

Release-to-release changes below are from the same 16 GB AWS Graviton3 CPU runs. The full report also compares `v0.3.0` with `llama.cpp v1.2.0`; selected results from that comparison follow ([v0.3.0 summary](docs/reference/benchmarks/2026-12-29-release-0.3.0-summary.md)).

| Model and case | Prompt speed vs `v0.2.0` | Reply speed vs `v0.2.0` | TTFT vs `v0.2.0` |
|---|---:|---:|---:|
| Qwen4, 1,404-token prompt | +13% | +19% | 10% lower |
| Qwen4, 4,604-token prompt | +10% | +21% | 9% lower |
| Qwen4 + MTP, 4,604-token prompt | +13% | +26% | 12% lower |
| gpt-oss-20b, 4,240-token prompt | +7% | +3% | 7% lower |
| gpt-oss-20b + EAGLE-3, 4,240-token prompt | +10% | +5% | 9% lower |

Selected results against `llama.cpp v1.2.0` on the same 16 GB Graviton3 setup:

| Model and case | ThetaSpool `v0.3.0` | `llama.cpp` | Result |
|---|---:|---:|---:|
| Qwen4, 4,604-token prompt | 41.1 tok/s | 15.5 tok/s | 2.6× faster prompt |
| Qwen4 + MTP, reply after 4,604-token prompt | 10.8 tok/s | 5.9 tok/s | 83% faster reply |
| gpt-oss-20b + EAGLE-3, reply after 4,240-token prompt | 21.1 tok/s | 8.5 tok/s | 2.5× faster reply |
| Qwen3.8-Flash-Next, cold start TTFT | 26.6 s | 158.2 s | 83% lower TTFT |

An earlier 8 GB Graviton3 comparison (2026-12-10, before this release benchmark) measured a 4.2 tok/s ThetaSpool restart reply vs 1.6 tok/s for a warm `llama.cpp --repack 0` run (2.6×). `llama.cpp` defaults failed to allocate its repack buffer on that machine. See the [8 GB benchmark summary](docs/reference/benchmarks/summary.md#against-llamacpp-on-the-cpu).

> **Honest caveat:** On an NVIDIA Tesla T4 (CUDA), `llama.cpp` is currently faster in most warm speed runs, though ThetaSpool starts 61–84% faster from a cold cache. Every measured number—including regressions—is published in [docs/reference/benchmarks/](docs/reference/benchmarks/).

---

## How It Works

![How ThetaSpool Streams Sparse Experts Off SSD](docs/assets/architecture.svg)

A model like `Qwen4-35B-A3B` takes 32.9 GB on disk at 4 bits, yet touches only ~3 B parameters per token (8 of 256 routed experts per layer). Ordinary `mmap` lets the OS page weights in and out blindly—often evicting the dense layers every token needs. ThetaSpool instead:

- **Locks the dense trunk** (~3.3 GB for Qwen4) via `mlock()` or a private copy, so the OS never evicts attention, DeltaNet, or shared experts.
- **Streams only missed experts** (~1.77 MB each) through an explicit byte-budgeted cache with async I/O and read-ahead.
- **Uses sweep eviction on prompts** ([ADR 18](docs/adr/0018-prompt-passes-and-sweep-eviction.md)) so one-off experts loaded during a long prompt are evicted before the hot experts needed for your reply.
- **Pins everything automatically when it fits**—on a 32 GB+ machine where all experts fit in RAM, nothing streams from disk.

Read the full deep dive in [How ThetaSpool works](docs/explanation/design.md) or browse all 50 [Architecture Decision Records](docs/adr/).

---

## Install

**macOS and Linux (Homebrew):**

```bash
brew install thetaplex/tap/thetaspool
```

**macOS and Linux (shell script):**

```bash
curl -fsSL https://github.com/thetaplex/thetaspool/releases/latest/download/install.sh | sh
```

**Windows (PowerShell):**

```powershell
irm https://github.com/thetaplex/thetaspool/releases/latest/download/install.ps1 | iex
```

Or [build from source](CONTRIBUTING.md#build-from-source) with Cargo (Rust 1.98+). Every release archive includes a GitHub build provenance attestation (`gh attestation verify`).

---

## Quickstart

Pick a model for your disk and RAM—`gpt` (12.1 GB) or `gemma4` (14.4 GB) download fastest; `qwen4` (32.9 GB) gives the strongest answers; `flash` (119.6 GB) is the 177B giant:

```bash
# 1. Download a model (add --mtp for speculative drafting on qwen4, flash, or gpt)
thetaspool pull gpt

# 2. Ask it something
thetaspool run gpt -p "Explain SSD wear levelling in two sentences."
```

ThetaSpool picks Metal, CUDA, Vulkan, or CPU automatically at startup (`--cpu` forces CPU). See [GPU or CPU](docs/how-to/run-and-serve.md#gpu-or-cpu) and [memory settings](docs/how-to/run-and-serve.md#choose-memory-settings).

---

## Use With Claude Code & Coding Agents

ThetaSpool runs as a per-user background service (no root/admin required) exposing both **OpenAI** (`/v1/chat/completions`) and **Anthropic Messages** (`/v1/messages`) endpoints, complete with tool calling and multi-turn prompt-state caching:

```bash
# Install and start the local server on http://127.0.0.1:8080
thetaspool service install qwen4
```

**Connect Claude Code (Anthropic Messages API):**

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:8080 ANTHROPIC_API_KEY=unused claude
```

**Connect OpenAI-compatible agents (Cline, Roo, OpenCode, Pi, SDKs):**

```bash
export OPENAI_BASE_URL=http://127.0.0.1:8080/v1
export OPENAI_API_KEY=unused
```

**Or test with `curl`:**

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Say hello in five words."}],"reasoning_effort":"off"}'
```

See [Run a model and serve an agent](docs/how-to/run-and-serve.md#serve-an-agent) for 8 GB / 16 GB agent tuning tips (`--budget-gb`, `--states 1`, `reasoning_effort`).

---

## Supported Models

All models are text-only standard GGUF files. Add your own compatible GGUF in `~/.thetaspool/config.yaml` ([guide](docs/how-to/run-and-serve.md#add-your-own-model)).

| Model | Short name | Size | Runs on | Speculative drafts (`--mtp`) |
|---|---|---:|---|---|
| **Qwen4-35B-A3B** | `qwen4` | 32.9 GB | CPU, Metal, CUDA, Vulkan | MTP (2.0 GB) |
| **Qwen3.8-Flash-Next** (177B) | `flash` | 119.6 GB | CPU, Metal, CUDA | MTP (2.2 GB) |
| **gpt-oss-20b** | `gpt` | 12.1 GB | CPU, Metal, CUDA, Vulkan | EAGLE-3 (0.9 GB, CPU & Metal) |
| **Gemma 4 26B A4B** | `gemma4` | 14.4 GB | CPU, Metal, Vulkan | — |
| **Inkling 2 Mini** | `inkling` | 18.7 GB | CPU, Vulkan | — |

---

## How ThetaSpool Compares

| Feature | ThetaSpool | `llama.cpp --mmap` | Mac-only MLX SSD streamers |
|---|---|---|---|
| **Platforms** | macOS, Linux, Windows | macOS, Linux, Windows | macOS (Apple Silicon) only |
| **Backends** | CPU, Metal, CUDA, Vulkan | CPU, Metal, CUDA, Vulkan | Metal (MLX) only |
| **Expert-aware SSD cache** | Built-in byte-budgeted cache + sweep eviction | OS page cache (`mmap`) | Built-in |
| **Dense trunk locking** | Automatic (`mlock` / private copy) | Manual (`--mlock` locks whole file) | Varies |
| **8 GB laptop defaults** | Auto-sizes budget, avoids OOM | Default repack OOMs on 33 GB MoE | Mac 16 GB+ typical |
| **Anthropic + OpenAI API** | Both built in (`/v1/messages` + `/v1/chat/completions`) | OpenAI + Anthropic | Varies |
| **Model format** | Standard GGUF | Standard GGUF | MLX weights |

---

## FAQ

**Will streaming experts wear out my SSD?**
No. SSD endurance (TBW — *Terabytes Written*) is consumed by **writes and erase cycles**, not reads. ThetaSpool only **reads** the model file. The main risk of SSD wear when running oversized models is *OS swap writes*—which is why ThetaSpool enforces a fixed byte budget and locks the dense trunk in RAM instead of letting your OS thrash swap.

**Why build an inference engine from scratch in Rust instead of patching `llama.cpp`?**
Expert-aware scheduling touches every layer of the stack: file I/O (`O_DIRECT` / `F_NOCACHE` / unmapping on Windows so reads run in parallel), prompt batching grouped by expert, sweep eviction between prompt and decode, and a custom thread team for short 1-token passes. Owning the full engine in one dependency-free Rust codebase made all of those clean to test across macOS, Linux, and Windows.

**What happens if the model fits in my RAM?**
ThetaSpool checks free memory at startup. When all experts fit, it loads and pins them in RAM/VRAM (`all experts in RAM`) and performs zero SSD streaming.

**How can I share results from my machine?**
Run `thetaspool run <model> -p "Explain SSD wear levelling in two sentences."` (or `thetaspool bench-io <model>`) and submit your numbers using the [Hardware Benchmark issue template](.github/ISSUE_TEMPLATE/hardware_benchmark.md).

---

## Commands

| Command | What it does |
|---|---|
| `thetaspool pull <name>` | Download a model (add `--mtp` for draft weights) |
| `thetaspool list` | List short names and local models |
| `thetaspool run <model>` | Generate text from the CLI |
| `thetaspool serve <model>` | Start the OpenAI + Anthropic API server |
| `thetaspool service <command>` | Install/manage the per-user background service |
| `thetaspool bench-io <model>` | Measure SSD expert streaming throughput |

See the [CLI reference](docs/reference/cli.md) for every flag and subcommand (`perplexity`, `inspect`, `tokenize`).

## Status

Early (`0.3.x`): options and names can still change before `1.0`. See [CHANGELOG.md](CHANGELOG.md).

## Documentation

- [Run a model and serve an agent](docs/how-to/run-and-serve.md)
- [How ThetaSpool works](docs/explanation/design.md)
- [Benchmark ThetaSpool](docs/how-to/benchmark.md)
- [Benchmark results](docs/reference/benchmarks/), with commands and hardware
- [CLI reference](docs/reference/cli.md)
- [Architecture decisions](docs/adr/) (50 ADRs)
- [Contributing](CONTRIBUTING.md)

## License

Licensed under the [Apache License, Version 2.0](LICENSE). See [NOTICE](NOTICE) for attribution.
