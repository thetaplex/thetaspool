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

The draft runs on the CPU only. The GPU passes do not give out the three layer
inputs. With a GPU backend, the load stops with a message.

We rejected a silent run without drafts, because it hides a user request. We
rejected an abstraction for other EAGLE variants, because only one exists here.

## Consequences

Greedy text does not change. Each token costs one more projection to fill the
draft cache. Metal, CUDA and Vulkan must copy the three inputs without a wait
per layer. Other EAGLE-3 files must use both norm flags and one layer.
