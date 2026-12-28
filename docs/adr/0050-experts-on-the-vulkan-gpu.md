# 50. Routed experts on the Vulkan GPU

Date: 2026-12-28

## Status

Accepted. Supersedes "the routed experts stay on the CPU" in ADR 17.

## Context

The Vulkan backend ran only trunk products (ADR 17), so a Mixture-of-Experts
reply ran at CPU speed on a discrete GPU. There the trunk also did not use the
GPU's memory: the backend preferred a memory type that is device-local and
host-visible, which is a small window on a GPU without resizable BAR.

## Decision

- Weights go into the GPU's own memory (its largest device-local heap), written
  directly where the CPU can, else through a staging buffer.
- Budget: `THETASPOOL_VULKAN_GB`, else a quarter of the heap on an integrated
  GPU, else 9/10 of the free heap (`VK_EXT_memory_budget`), or 8/10 of the
  heap without it. The trunk is set aside first.
- Expert cache: slots of the largest expert, in chunks. An expert stays until
  its slot is wanted and it has been idle for 4 passes over the layers. Plain
  LRU would copy every expert on every pass once the model does not fit. An
  expert without a slot runs on the CPU, at the same time as the GPU's.
- One submission computes all the experts of a layer for all tokens: gate and
  up products, activation, down products and each token's weighted sum. Experts
  that must be copied in first take a submission of their own.
- Expert and trunk weight types: MXFP4, Q4_0, IQ4_NL, Q8_0, Q4_K and Q5_K.
  Others stay on the CPU.
- One product thread per matrix row and 8 tokens. No optional shader feature:
  core Vulkan 1.1 only. Sums are f32.
- Portability drivers (MoltenVK) are accepted. A Mac uses Vulkan only when
  `THETASPOOL_VULKAN` is set.

## Consequences

- Greedy text can differ from the CPU's, which takes 8-bit activations
  (ADR 44), and can depend on which experts were on the GPU.
- On an integrated GPU the cached experts are a second copy in RAM.
  `VK_EXT_external_memory_host` could import the model file instead.
- Attention and norms stay on the CPU, so a layer still moves its activations
  both ways.
- Integrated GPUs still leave one-token passes to the CPU, experts included.
