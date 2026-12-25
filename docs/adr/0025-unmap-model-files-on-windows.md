# 25. Unmap the model files on Windows once the trunk is copied

Date: 2026-12-25

## Status

Accepted

## Context

On Windows, while a model file is mapped, its uncached reads go nearly one at a
time: experts were read at 1.2 GB/s instead of 3.6, and one expert took 1.8 ms
instead of 0.9 ms.

## Decision

1. On the CPU, after the trunk is copied (ADR 19), ThetaSpool opens the files
   for direct reads and then drops the maps.
2. Embedding rows are read from the file when needed.
3. If any tensor is neither copied, held in another form, read by the expert
   cache nor an embedding table, the maps stay and a note says so.

## Consequences

- Experts are read many at once.
- Nothing changes when the trunk is not copied, on a GPU backend, or elsewhere
  than Windows.
- An embedding row not in the OS cache costs a read.
