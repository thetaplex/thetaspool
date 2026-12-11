# 7. A CUDA backend for NVIDIA GPUs

Date: 2026-12-09

## Status

Accepted

## Context

The main use case on NVIDIA is a small-VRAM card that cannot hold the model,
such as a T4 (16 GB) with Qwen4-35B-A3B. ADR 4 and ADR 6 assume unified
memory, which a discrete GPU does not have. The build must stay toolkit-free
and every platform must keep its CPU path.

## Decision

- Cargo feature `cuda`. The driver (`libcuda`, `nvcuda.dll`) and NVRTC are
  opened at run time; kernels are CUDA C (`src/cuda/kernels.cu`) compiled at
  start-up for the device found. No CUDA crate, no toolkit at build time.
  Without a driver, a device or NVRTC, the CPU path runs.
- Trunk weights are copied to VRAM on first use and kept. A matrix that does
  not fit, or has no kernel, is multiplied on the CPU.
- Routed experts go through a VRAM cache of fixed-size slots, least recently
  used out, filled from the RAM expert cache over PCIe: VRAM, RAM, SSD. Slots
  take the free VRAM less the trunk and 1 GB; `THETASPOOL_VRAM_GB` caps it.
- gpt-oss and other `Ops` architectures run through `CudaOps`, with the CPU
  fallback per op of ADR 6. Routing stays on the CPU: one wait per layer.
- Qwen4 keeps its CPU layer code; its matrix products and experts run on the
  GPU (the same hooks the Metal path uses for single products).
- Sequence state stays in CPU memory (`Store`); attention caches keep a GPU
  copy that takes only rows changed since the last use.

## Consequences

- Platform code now also lives in `src/cuda/` and `src/model/cuda_ops.rs`,
  behind `cfg(feature = "cuda")`.
- Qwen4's DeltaNet, attention and hyper-connections run on the CPU, with a
  copy over PCIe per product. Putting Qwen4 on `Ops` would move them to the GPU.
- Matrix kernels read each weight once per 8 tokens; prompt processing will
  need a tiled kernel to compete with cuBLAS-based engines.
- Correctness is checked on an NVIDIA machine: `cargo test --release
  --features cuda` (kernels against the CPU, `gpu_matches_cpu`).
