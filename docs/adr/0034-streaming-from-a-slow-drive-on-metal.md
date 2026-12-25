# 34. Stream from a slow drive on Metal

Date: 2026-12-26

## Status

Accepted. Supersedes in part: the default cache budget of ADRs 8 and 12, the
CPU-only trunk lock of ADR 19, the mapped experts of ADR 13, the prefetch and
sweep rules of ADR 18, and "CPU passes only" of ADR 26. It also changes how
ADR 5 loads experts that all fit, and how ADR 4 caches them on Metal.

## Context

The models were on a USB SSD: 950 MB/s for reads in file order, about
785 MB/s for random reads. The machine was an M3 Pro with 36 GB, on Metal,
from a cold start. Qwen3.8-Flash-Next has 80.5 GB of experts and streams them.
Qwen4-35B-A3B and gpt-oss-20b keep all their experts in RAM.

- Qwen4, short prompt: 19 of 24 s went to n-gram row reads that waited behind
  every expert load. Each layer then waited for all of its experts.
- Qwen3.8: macOS dropped trunk pages and cached experts, and read them again
  (54 MB of experts for each reply token).
- Qwen3.8: a prompt read every expert of the next layer. For 1,141 tokens that
  was 80.5 GB, where 61.8 GB was enough.

## Decision

- Read n-gram rows on threads of their own.
- On macOS, lock the trunk on Metal too. Lock each cached expert when its read
  ends, and unlock it when it is dropped.
- When all experts fit but are still loading, route and wait for the chosen
  experts only. The background load reads in file order, and starts nothing
  while a requested read is under way.
- On Metal, read the next layer's experts ahead in replies and in prompts.
- In Metal prompts, read only routed and guessed experts, never whole layers.
- On Metal, every prompt pass of more than 5 tokens is a sweep.
- Queue requested reads in file order, the three parts of an expert apart.
- While experts stream on Metal, cap the default cache at 0.83 of Metal's
  `recommendedMaxWorkingSetSize`, less the trunk. Nearer to it, replies were
  slower: 2.26, 2.46, 2.63, 2.78 and 2.75 tokens/s with 26, 24.5, 23, 21.5
  and 20 GB.

## Alternatives

Each was measured with Qwen3.8 and rejected.

- **A Metal residency set.** It saved 46 ms of driver time a token, but reads
  failed with "Insufficient Memory" while experts streamed.
- **Uncached reads into private buffers.** Replies ran at 1.54 tokens/s,
  against 2.14.
- **Guess the full top k in replies.** 2.44 tokens/s, against 2.64.
- **A lower switch-on threshold for guesses.** 2.64 tokens/s: no gain.
- **A decayed use count instead of LRU.** 2.56 tokens/s, against 2.64.

## Consequences

- Cold starts and streamed replies are faster
  ([measurements](../reference/benchmarks/2026-12-26-usb-ssd-m3-pro.md)). With
  about 930 prompt tokens, Qwen3.8 gives its first token after 81 s, not 110 s,
  and replies at 2.6 tokens/s, not 1.7.
- While a model loads, a layer can run on the routed kernels, which round
  differently, so greedy text can differ from that of a loaded model.
- Locked memory is not available to other programs. `--no-lock` does not turn
  off the lock of cached experts.
- The first reply tokens of a model that still loads are slower.
- The drive now limits the speed.
