# 3. One engine, architecture chosen from the GGUF

Date: 2026-12-09

## Status

Accepted

## Context

ThetaSpool started as a Qwen4-35B-A3B engine. Most large open-weight models are
mixtures of experts stored the same way in GGUF (`blk.N.ffn_{gate,up,down}_exps`),
so expert streaming, the cache, quant kernels, the server and speculative decoding
do not depend on the model. The layers around them do: attention variants,
norms, routing details, RoPE scaling, tokenizer regex and reply format.

## Decision

Read `general.architecture` and pick the layer code from it. Each architecture
fills the shared `Config` and runs its own layers over the shared `State`
(attention caches, DeltaNet state) and `ExpertCache`. Tokenizer pre-tokenizers
and chat reply formats are chosen from the GGUF as well (`tokenizer.ggml.pre`,
special tokens). The model is a command-line argument; nothing else names it.

First two: Qwen4 (`qwen4exp`) and gpt-oss (`gpt-oss`).

## Consequences

- A new MoE architecture is one file in `src/model/` plus any missing quant type.
- Dense models load the same way but gain little: there are no experts to stream.
