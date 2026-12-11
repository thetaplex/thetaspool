# 2. Uncached reads and an expert cache instead of mmap

Date: 2026-12-08

## Status

Accepted

## Context

On a machine with less RAM than the model, mmap leaves eviction to the OS,
which does not know which pages are experts and reads missing pages in small pieces.

## Decision

Read routed experts with uncached positional reads (`F_NOCACHE`, `O_DIRECT`,
`FILE_FLAG_NO_BUFFERING`) into an LRU cache with a byte budget. Keep mmap for the
trunk and the n-gram table.

## Consequences

- One large read per expert tensor, and a cache that only holds experts.
- Platform code is limited to opening files and aligned reads in `src/io.rs`.
- The cache budget is a user setting and must be reported with benchmark results.
