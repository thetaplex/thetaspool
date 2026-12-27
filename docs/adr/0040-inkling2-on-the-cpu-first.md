# 40. Inkling 2 on the CPU first

Date: 2026-12-27

## Status

Proposed

## Context

Inkling 2 Mini (`inkling2_loop`) has 24 layers of weights and runs layers 6 to
17 three times. In place of a plain residual stream, each layer takes a learned
mix of earlier block outputs, and controllers feed a pass of the loop from the
pass before. It also has short causal convolutions, a relative-position bias in
place of RoPE, a sink for each query, a sigmoid router with a selection bias,
and a padded vocabulary. No GPU backend has these ops.

## Decision

- Follow llama.cpp's `models/inkling2.cpp` and `inkling2-loop.cpp`.
- Give the architecture its own layer code (`model/inkling.rs`), on CPU rows.
  It uses `CpuOps` for norms, matrix products and experts. No op goes into
  `Ops` (ADR 6) until a GPU backend needs it as a unit.
- As `gemma4` does (ADR 39), use the CPU even when a GPU is found, and say so.
- Keys, values and convolution history are per slot: one each time a layer
  runs, 48 in all. Weights and experts are per layer, so the three passes share
  the expert cache.
- The loader checks the name and shape of every tensor of every layer.
- The head multiplies only the rows of real tokens, so a padded id cannot be
  picked. It is not split for the greedy pick.
- A GGUF pre-tokenizer `inkling2` takes a word that is a token as that token
  before it applies merges, as llama.cpp does.

We rejected the vision part, and a loop of one pass, which llama.cpp allows for
a file trained with a varying count: the published file runs three.

## Consequences

- Replies are CPU speed until the GPU backends gain its ops.
- A token costs 48 layer passes and reads up to 48 times 8 experts.
- Sliding-window layers keep their whole KV cache, as gpt-oss's do.
- There is no draft model for it.
