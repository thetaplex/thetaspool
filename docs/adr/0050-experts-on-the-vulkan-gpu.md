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
- Trunk products run on the GPU too: several of the same input in one
  submission (q, k and v; the shared expert's gate and up).
- Attention of gpt-oss, Gemma 4 and Inkling runs on the GPU, over a copy of
  the CPU's f16 keys and values that takes the new rows with each call. It runs
  on the GPU only when a timing of its head size says that beats the CPU.
- A matrix kernel has two shapes: threads that share a row, or rows that a
  thread takes. The best differs by GPU, so each weight type is timed on its
  first use, for one token and for more, and the fastest shape is kept. No
  list of vendors or models. A product goes to the GPU only when an empty
  submission plus its time there beats the CPU's time, from the same timing.
  Experts are not gated.
- A discrete GPU is chosen before an integrated one, and a device that
  defaults to the CPU does not hide another.
- No optional shader feature: core Vulkan 1.1 only. Sums are f32.
- Portability drivers (MoltenVK) are accepted. A Mac uses Vulkan only when
  `THETASPOOL_VULKAN` is set.

## Consequences

- Greedy text can differ from the CPU's, which takes 8-bit activations
  (ADR 44). As the timing decides where a small product runs, near ties can
  also differ between runs.
- On an integrated GPU the cached experts are a second copy in RAM.
  `VK_EXT_external_memory_host` could import the model file instead.
- Norms, RoPE, Qwen4's attention and DeltaNet stay on the CPU, and a layer
  still waits for the GPU several times. One submission a layer is the next
  step.
- Integrated GPUs still leave one-token passes to the CPU, experts included.
- On a Tesla T4, gpt-oss-20b with a 1,302-token prompt went from 13.8 to about
  149 tok/s for the prompt and from 4.5 to 35 tok/s for the reply, once warm.
- Known problem: on that T4 the first passes are slower (73 and 83 tok/s). The
  GPU runs three or four layers in a row up to 20 times slower, for about 6 s,
  once or twice in the first minute. The cause is not known.
- Qwen4 gains less, as its attention, DeltaNet and hyper-connections run mostly
  on the CPU and its experts (18 GB) do not fit a T4: 20 and 6.6 tok/s, against
  10.7 and 3.2 on that machine's CPU.
