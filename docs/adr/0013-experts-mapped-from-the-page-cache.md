# 13. Experts mapped from the page cache

Date: 2026-12-10

## Status

Accepted. Supersedes the uncached expert reads of ADR 2 on Linux and macOS.

## Context

ADR 2 reads experts with uncached I/O into private buffers, so the OS cache
never competes with the expert cache. The cost shows on every start: nothing
of the experts survives the process, and each run reads them from the SSD
again. On a 16 GB Graviton3 with 600 MB/s local NVMe, Qwen4-35B-A3B prefilled
39 tokens at 2.8 tokens/s from cold.

## Decision

- On Linux and macOS an expert is a read-only `mmap` of its byte range. Before
  mapping, one buffered read of exactly that range fills the page cache (no
  readahead: `POSIX_FADV_RANDOM` on Linux), so the mapping is resident when
  the expert is used and compute never faults on the SSD.
- The expert cache, its budget and eviction are unchanged. Evicting an expert
  unmaps it; its pages stay in the page cache, which the OS reclaims like any
  cached file page. A restart finds them there.
- `--direct-io` keeps ADR 2's uncached reads. Windows always uses them.

## Consequences

- Restarts start warm: Qwen4 prefills at 27 tokens/s and decodes at 14 on the
  second start, against 2.8 and 9.4 cold (16 GB Graviton3).
- Pages are held once, in the page cache: no second copy.
- On Linux the default memlock limit refuses `mlock`, so under memory pressure
  the kernel can drop clean expert pages, which then fault back from the SSD
  in small reads. The budget keeps the cache within free memory to avoid it.
- A cold start that keeps missing decodes about 18 % slower than with
  uncached reads (Qwen4 at 16 GB: 9.4 against 11.4 tokens/s): each miss maps
  and later unmaps three ranges. One mapping of all experts, kept for the
  process, would remove that cost.
