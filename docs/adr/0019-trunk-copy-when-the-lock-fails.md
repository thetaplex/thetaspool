# 19. Keep the trunk in RAM with a private copy when the lock fails

Date: 2026-12-18

## Status

Accepted

## Context

On the CPU, locking the trunk in RAM (`mlock`) keeps the OS from dropping trunk pages while expert reads fill the page cache (ADR 18).
The lock needs a memory-lock limit of about 3 GB.
The Linux default is lower.
We measured about 1/8 of RAM on Ubuntu 24.04 on AWS (`992724 KB` on 8 GB, `2005116 KB` on 16 GB).
On many systemd systems, the limit is only 8 MB.
Windows has no lock.

Without the trunk in RAM, agent turns for Qwen4-35B-A3B on 8 GB were 10% slower (70.9 s, compared with 63.9 s cold).
So users on a normal Linux or Windows laptop did not get the gain of ADR 18.

## Decision

1. On the CPU, ThetaSpool tries the trunk lock first.
2. If the lock fails or locks 0 bytes, ThetaSpool copies the trunk tensors into one read-only anonymous mapping.
   Each tensor has 64-byte alignment in that mapping.
   ThetaSpool copies the trunk only when `trunk + 1 GB < free memory`.
3. `Gguf::bytes` returns the copy for trunk tensors and the file mapping for other tensors.
4. ThetaSpool computes the expert budget after the lock or copy, so the budget counts the trunk once.
5. `--no-lock` turns off both the lock and the copy.
6. One note on stderr reports the path: locked, copied, or neither with the reason.

## Alternatives

- **`MAP_FIXED` overlay over the file mapping.**
  This works on Unix only, so Windows still needs a copy.
  It uses unsafe code, too.
- **Docs only (tell users to raise `ulimit -l`).**
  Raising the limit needs root.
  Most users do not read it, and Windows gets nothing.
- **Raise the soft limit to the hard limit at start.**
  On many systemd systems, the hard limit is also 8 MB.
- **Trunk streaming with a ring buffer.**
  We defer this until a model has a trunk larger than RAM.

## Consequences

- On 8 GB with the default lock limit (`992724 KB`), the copy matches the lock.
  Qwen4-35B-A3B (trunk 2.7 GB, expert cache 4.5 GB of 18.1 GB) took 63.7 s a turn.
  Over 4 turns, the run took 254.9 s.
  Earlier cold runs on 2026-12-15 took 63.9 s with the trunk locked and 70.9 s with the lock off.
- The OS can swap a private copy, while it cannot swap a locked page.
  On 8 GB with `--mtp auto`, turns took 71.0 s with no swap.
  With a swap file of 4 GB (`vm.swappiness` 60), turns slowed to 79.1 s.
  Over 4 turns, `vmstat` showed about 14 GB of swap-in and about 11 GB of swap-out.
  We did not find which pages the OS swapped.
- Start reads the trunk once to fill the copy, as the lock does.
