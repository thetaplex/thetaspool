# 36. The token limit counts only the answer

Date: 2026-12-26

## Status

Accepted

## Context

`run` defaulted to 128 tokens. gpt-oss can use all of them for hidden
reasoning, so `run` printed nothing.

## Decision

`-n` in `run` and `max_tokens` or `max_completion_tokens` in `serve` count
only the tokens after the reasoning. gpt-oss message headers do not count.
Tool call bodies count. Reasoning and headers stop the reply at 4096 tokens,
or at the limit if it is higher, with the finish reason `length`.
`run --ignore-eos` still counts every token.
The default limit is 1024 tokens in `run` (it was 128). It stays 4096 in
`serve`, because agents write long files in one reply.

## Consequences

A reply can be longer and slower than its limit. This differs from the OpenAI
and Anthropic APIs, where the limit includes reasoning. Usage still counts
all generated tokens.
