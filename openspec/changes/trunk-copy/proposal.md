# Proposal

## Why

On the CPU, ThetaSpool locks the trunk in RAM, so the page cache cannot evict it and read it again for each token. On 8 GB this made an agent turn 10–13% faster (70.8 → 62.9 s, Qwen4-35B-A3B). But the lock needs a memory-lock limit of about 3 GB. Most Linux systems allow 8 MB, and only root can raise that limit. On Windows, the lock does nothing. So on a normal Linux or Windows laptop, the gain does not happen.

The next target is a 120B-class MoE model on a Linux laptop with 8 or 16 GB of RAM and default settings. The trunks of these models are small (qwen3.8-flash-next 3.5 GB, gpt-oss-120b about 1.65 GB by calculation). So the trunk fits in RAM, but it must stay there while many expert reads go through the page cache.

## Changes

- On the CPU, when the trunk lock fails or locks nothing, ThetaSpool copies the trunk tensors into private memory before the first token. The OS cannot drop private pages and read them again from the file. This needs no permission and works on Linux, macOS and Windows.
- ThetaSpool copies the trunk only when it fits: trunk size less than the free memory less 1 GB. If not, it prints one line and continues as before.
- The expert budget is calculated after the trunk is in RAM, so the budget does not subtract the trunk a second time. This is how the lock works now.
- One line on stderr tells which path was used: locked, copied, or neither (with the reason).
- `--no-lock` turns off the lock and the copy.
- Out of scope: trunk streaming (a ring buffer for a trunk larger than RAM). No model that ThetaSpool supports needs it. We plan it with the first model that does.

**Approaches considered:**

| Approach | Result |
|---|---|
| A. Copy the trunk tensors into one buffer that the model file object owns, and read trunk tensors from it | **Chosen.** One change in one file. No platform code. Works on all 3 systems. |
| B. Replace the trunk pages of the file mapping with private pages in place (`mmap` with `MAP_FIXED`) | Loses: Unix only, so Windows still needs A. Unsafe code that is easy to get wrong. |
| C. Documentation only (raise `ulimit -l`) | Loses: needs root, most users do not read it, and Windows gets nothing. Already on main as a hint. |
| D. Raise the soft memory-lock limit to the hard limit at start | Loses: on most systemd Linux systems the hard limit is also 8 MB. |
| E. Trunk streaming with a ring buffer | Deferred: only useful when the trunk is larger than RAM. |

**Target profiles and expected effect:**
- **8 GB Linux (c7gd.xlarge), default lock limit:** Qwen4-35B-A3B agent turns about 70.8 → 63 s, the same as with the lock. qwen3.8-flash-next: first measurement, no baseline.
- **16 GB Linux (c7gd.2xlarge), default lock limit:** first measurement with qwen3.8-flash-next, and with gpt-oss-120b after approval of the download.
- **macOS:** no change, because the lock works there.
- **Windows:** the copy gives the trunk-first gain for the first time. We cannot measure it in this change.

## Capabilities

### New Capabilities

- `trunk-residency`: how ThetaSpool keeps the trunk weights in RAM on the CPU (lock or private copy), when it does not, how it reports it, and how the expert budget accounts for it.

### Modified Capabilities

None.

## Impact

- `src/gguf.rs`: a method that copies the trunk tensors into an owned buffer. `bytes()` returns the copy for those tensors.
- `src/main.rs`: after a failed or empty lock, call the copy when it fits. Print the result line. The budget code stays the same.
- Docs: `docs/how-to/run-and-serve.md` and `docs/explanation/design.md` (the trunk paragraph). The README step about `ulimit -l` becomes optional advice, not a need.
- Benchmark: runs on 8 and 16 GB with the default lock limit, 3 repeats each.
- No new dependencies. `memmap2` is already used.
