# 1. GGUF as the weight format

Date: 2026-12-08

## Status

Accepted

## Context

ThetaSpool results will be published, and others must be able to reproduce the
weight file. The first prototype read MLX 4-bit safetensors, and some popular
GGUF uploads mix quant types per tensor.

## Decision

Read GGUF, and use the plain Q4_K_M published by ggml-org as the reference file.
Implement the ggml block formats directly.

## Consequences

- Results are reproducible by downloading the reference file.
- GGUF stacks each layer's experts, so one expert is a contiguous slice, which
  suits streaming.
- ThetaSpool must keep up with ggml block formats and GGUF tensor naming.
