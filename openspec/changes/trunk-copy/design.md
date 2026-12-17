# Design

## Context

See proposal.md for the reason. The current state:

- `Gguf` maps each model file with `memmap2::Mmap`. `Gguf::bytes(name)` returns a slice of that mapping (`src/gguf.rs:547`).
- The model does not keep slices. It looks up each tensor by name on each use: `Model::m` calls `g.matrix(name)`, and `Model::vec` calls `g.bytes(name)` (`src/model.rs:626–640`). So if `bytes()` returns a different slice after the model opens, all CPU code uses it with no other change.
- `main.rs` opens the model, calls `force_cpu()` for `--cpu`, and then calls `lock_trunk()` on the CPU backend only (`src/main.rs:341–355`). A successful lock reduces `trunk`, so `default_budget_gb(trunk)` does not subtract the locked bytes a second time.
- `lock_trunk()` returns `Err` on Linux with a low limit and `Ok(0)` on Windows.
- Two functions decide what the trunk is: `trunk_ranges()` in `src/gguf.rs` and `trunk_bytes()` in `src/main.rs`. They use the same filter: no `_exps.` tensors, no `per_layer_token_embd`, and no `token_embd` unless the output matrix is tied to it.
- GPU backends wrap the file mapping in GPU buffers (`src/store.rs:284`). They do not use the trunk lock, and they will not use the copy.

## Goals / Non-Goals

**Goals:**
- The trunk stays in RAM on the CPU on Linux with default limits and on Windows.
- No change for macOS, GPU backends, or Linux where the lock works.
- One code path, no platform-specific code.

**Non-Goals:**
- Trunk streaming for a trunk larger than RAM.
- Changes to the default budget formula, to the expert cache, or to the GPU paths.
- A Windows benchmark. We have no Windows test machine in this change.

## Decisions

**1. One anonymous mapping holds the whole copy.**
- Use `memmap2::MmapMut::map_anon(total)`, then `make_read_only()`. The memory is page-aligned on all 3 systems, and `memmap2` is already a dependency.
- Put each trunk tensor at an offset aligned to 64 bytes. GGUF aligns tensor data to 32 bytes, and `Model::vec` casts F32 data in place, so the copy must keep at least that alignment.
- Alternative: one `Vec<u8>` for each tensor. It loses, because `Vec<u8>` gives no alignment guarantee, and many small allocations make the copy slower.

**2. `GgufTensor` gets the offset of its copy.**
- Add a field such as `copied: Option<usize>`. `bytes()` returns the slice from the copy when it is set, and from the file mapping when it is not.
- `matrix()` and `f32s()` go through `bytes()`, so they need no change.
- Alternative: a separate `HashMap` from name to offset. It loses, because it is a second lookup on each tensor access.

**3. One filter decides what the trunk is.**
- Add `Gguf::is_trunk(name)`. `trunk_ranges()`, `trunk_bytes()` and the new copy all use it. This removes the duplicated filter, so the lock, the copy and the budget always agree.

**4. The order in `main.rs`.**
1. Open the model. Apply `--cpu`.
2. If the backend is the CPU and `--no-lock` is not given, try `lock_trunk()`.
3. If the lock fails or locks 0 bytes, and `trunk + 1 GB < available_bytes()`, call `g.copy_trunk()`. It returns the bytes copied.
4. Subtract the locked or copied bytes from `trunk`, as the lock does now.
5. Calculate the default budget.

If `available_bytes()` is unknown, copy only when the trunk is less than a quarter of `ram_bytes()`. If both are unknown, do not copy.

**5. One result line on stderr.** The copy is quiet if it works, except for this line, which is the same in all cases:
- `trunk locked (2.7 GB)`
- `trunk copied to RAM (2.7 GB)`
- `trunk not kept in RAM: <reason>. <hint>`

The hint for a failed lock that was followed by a successful copy is not shown, because the copy fixed the problem.

**6. The copy reads through the file mapping.**
- Use `copy_from_slice` from the mapped tensor bytes. On Linux, `prefetch_trunk` already advises `WillNeed` on these ranges, so the reads are sequential.
- After the copy, the file pages of the trunk become clean page cache. The OS can drop them, and the code does not need to free them.

## Risks / Trade-offs

- **[The OS swaps out the copy on a machine with swap]** → Linux usually drops clean page cache (the expert pages) before it swaps anonymous memory, but this depends on `vm.swappiness`. Mitigation: one 8 GB benchmark run with a 4 GB swap file, with `vmstat` swap-in recorded. If swap-in is large, we document it and think about `MADV_` hints in a follow-up.
- **[Peak memory during the copy]** → For a short time, the trunk is in the page cache and in the copy. The file pages are clean, so the OS can drop them at once. The 1 GB margin covers this.
- **[Slower start]** → The copy reads the trunk one time: about 1–2 s from NVMe, and about 5–10 s from a USB drive for 3.5 GB. The lock also reads the trunk, so the time is about the same as with a lock.
- **[Two trunk sources in one process]** → Only `bytes()` chooses between them, and GPU backends never see a copy because the copy happens only on the CPU backend, after the GPU is dropped. A test checks that `bytes()` returns equal data before and after the copy.
- **[RSS looks higher]** → The copy counts as resident memory, the same as locked pages. No change from the locked case.

## Migration Plan

- No migration. The change is on by default for the CPU backend and turns off with `--no-lock`.
- Rollback: revert the commit. The lock path is unchanged.
- Docs: if the benchmark shows that the copy is as fast as the lock, remove the README step about `ulimit -l` and keep it only in the how-to as optional advice.
