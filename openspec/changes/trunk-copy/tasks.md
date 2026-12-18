# Tasks

## 1. Code

- [x] 1.1 Add `Gguf::is_trunk(name)` and use it in `trunk_ranges()` and `trunk_bytes()`. Verify: `cargo test` passes, and `trunk_bytes` for Qwen4-35B-A3B is still 2.71 GB.
- [x] 1.2 Add `copied: Option<usize>` to `GgufTensor` and `Gguf::copy_trunk() -> io::Result<u64>`: one anonymous mapping, 64-byte aligned offsets, read-only after the copy. `bytes()` returns the copy when it is set. Verify: a unit test on a small GGUF checks that `bytes()` gives equal data before and after `copy_trunk()`, that copied slices are 64-byte aligned, and that expert tensors are not copied.
- [x] 1.3 In `src/main.rs`, after the lock fails or locks 0 bytes, copy when `trunk + 1 GB < available_bytes()` (fallback: trunk < RAM / 4). Subtract the copied bytes from `trunk` before the budget. Print one result line: locked, copied, or not kept with the reason. Verify on this Mac: `ulimit -l 8192; thetaspool run models/qwen4-35b-a3b --cpu -n 16 -p "Say hi."` prints `trunk copied to RAM (2.7 GB)`, and without `ulimit` it prints `trunk locked`.
- [x] 1.4 `--no-lock` turns off the copy too. Update its help text and `docs/reference/cli.md`. Verify: with `--no-lock`, no lock or copy line, and the budget subtracts the trunk.

## 2. Correctness checks

- [x] 2.1 Greedy output is identical with the copy and with `--no-lock` (Qwen4, `--cpu`, 64 tokens, `ulimit -l 8192`). Verify: `cmp` of the two outputs.
- [x] 2.2 `cargo fmt --check`, `just lint` (clippy `-D warnings`) and `just test` (including `tests/synthetic.rs`) pass on this Mac, and CI passes on Ubuntu, macOS and Windows.

## 3. Benchmark (ask before each AWS launch and before the gpt-oss-120b download)

- [x] 3.1 8 GB (c7gd.xlarge), default lock limit (record `ulimit -l` on the instance), Qwen4-35B-A3B, agent_bench docs task, one run (single runs for now, user decision 2026-12-18). Verify: cold s/turn is within 5% of 63.9 s (locked, cold) and at least 8% faster than 70.9 s (lock off, cold). Result 2026-12-18: 63.7 s, `ulimit -l` 992724 KB, trunk copied (2.7 GB). Record `vmstat`, peak RSS and the result line.
- [x] 3.2 Same as 3.1, with a 4 GB swap file. Verify: record swap-in from `vmstat`. If swap-in is above 100 MB per turn, write it down as a risk in the benchmark page.
- [x] 3.3 8 GB and 16 GB (c7gd.2xlarge), default lock limit, qwen3.8-flash-next, docs task, one run each, copy on and `--no-lock`. Verify: results recorded. This is the first 120B-class baseline, so it has no target. Result 2026-12-18 (cold, s/turn, copy vs --no-lock): 8 GB 339.5 vs 373.1 (-9%), 16 GB 115.6 vs 122.7 (-6%); trunk copied (3.5 GB) on both (`ulimit -l` 992724 and 2005116 KB).
- [x] 3.4 After the user approves the download (about 63 GB): gpt-oss-120b on 16 GB, the same runs as 3.3. Verify: results recorded, or the task notes why it did not run. Result 2026-12-18 (16 GB, cold, one run): 150.8 s/turn with the trunk locked (1.7 GB fits under `ulimit -l` 2005116 KB, so no copy) vs 154.6 s with `--no-lock` (-2%).
- [x] 3.5 Terminate each instance and delete its security group. Record each run in the memory file as RUNNING, then DONE. Verify: `aws ec2 describe-instances` shows no running ThetaSpool instances.

## 4. Docs

- [x] 4.1 Update `docs/explanation/design.md` (trunk paragraph: lock, else copy) and `docs/how-to/run-and-serve.md` (choose memory settings). Change the README `ulimit -l` step to match the benchmark result. Verify: the STE checker passes on the changed lines.
- [x] 4.2 Add an ADR for "keep the trunk in RAM with a private copy when the lock fails" and a benchmark page for the runs in group 3. Add a CHANGELOG entry. Verify: the files exist and `openspec validate trunk-copy --strict` passes.

## Workflow follow-up

- Archive `8gb-agent-turns` and `trunk-copy` with `/opsx:archive` after the merge.
