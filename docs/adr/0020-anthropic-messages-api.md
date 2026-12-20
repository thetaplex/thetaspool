# 20. Anthropic Messages API

Date: 2026-12-20

## Status

Accepted

## Context

Anthropic clients, such as Claude Code through ThetaRelay's lite tier, send
`/v1/messages`. ThetaRelay forwards request bodies in the client's own format,
so the local server must accept that format.

## Decision

Translate `/v1/messages` at the HTTP edge into the existing OpenAI chat path.
Translate replies back the same way. For streaming, translate each OpenAI chunk
into Anthropic stream events as it is produced.

## Consequences

- One generation path: the prompt, the prefix cache and the templates are shared with `/v1/chat/completions`.
- Anthropic features without an OpenAI equivalent are ignored: images, `cache_control`, `tool_choice`, thinking signatures.
- Thinking blocks carry an empty `signature`.
