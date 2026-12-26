# 38. EAGLE-3 drafts for gpt-oss

Date: 2026-12-26

## Status

Accepted

## Context

gpt-oss has no MTP block. `ggml-org/gpt-oss-20b-GGUF` has an EAGLE-3 draft
model. It reads the inputs of target layers 2, 12 and 21. llama.cpp runs it.

## Decision

`--mtp` uses the EAGLE-3 file for gpt-oss. We follow the llama.cpp graph. The
draft has one layer and its own cache. It shares the draft and verify code with
MTP. No new option exists.

The draft runs on the CPU and on Metal. A Metal pass copies the three layer
inputs into shared buffers and reads them once at its end. Draft steps run on
the CPU. Prompt batches of the draft cache run on the GPU. With CUDA or Vulkan,
the load stops with a message.

On an M3 Pro, one draft step took about 4 ms on the CPU. It took about 5.5 ms
with one GPU submission per product. The draft head is about half of that time.
We rejected one submission per step, because it needs new kernels for small gain.

We rejected a silent run without drafts, because it hides a user request. We
rejected an abstraction for other EAGLE variants, because only one exists here.

## Consequences

Greedy text does not change. Each token costs one more projection to fill the
draft cache.

On an M3 Pro, 128-token replies were about as fast as without drafts (38 to 40
tokens per second). Some were slower. 400-token replies were 13% faster for code
and 1 to 2% slower for two text prompts. 1024-token replies were 7 to 22% faster.
The draft cut-off stays at 60%. No other value was clearly better on 5 prompts.

CUDA and Vulkan must copy the three inputs without a wait per layer. Other
EAGLE-3 files must use both norm flags and one layer.
