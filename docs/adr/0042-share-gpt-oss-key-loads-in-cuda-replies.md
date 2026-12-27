# 42. Share key loads across gpt-oss query heads in CUDA replies

Date: 2026-12-27

## Status

Proposed

## Context

ADR 33 made gpt-oss prompts faster on CUDA. Replies stayed on the `attn` kernel,
which reads each key and value again for each of the 8 query heads that share
them, in one thread block per head. The time of a reply token therefore grew
with the length of the prompt.

## Decision

Extend the split-key kernel that Qwen4 replies use. For up to 16 tokens, one
thread block takes the 8 query heads of a key and value head, and each block
takes 256 keys. A second kernel joins the parts, and counts the learned sink
once. The window, the sink and the missing gate are switched at compile time,
so the Qwen4 kernels do not change.

The kernel is used when 8 query heads share a key and value head, and the head
width is a multiple of 4 up to 128. Other shapes stay on `attn`.

## Consequences

Measured on gpt-oss-20b MXFP4, one Tesla T4 (g4dn.xlarge), same machine and
prompts, 2 runs each:

| Prompt | Reply before | Reply after |
|---|---:|---:|
| Medium | 44.2 tok/s | 49.6 tok/s |
| Long | 32.6 tok/s | 44.1 tok/s |

Prompt speed does not change. A reply token after a long prompt is still slower
than after a short one, but by less.
