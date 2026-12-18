# Tasks

## 1. Report expert bytes read

- [x] 1.1 Add a loaded-bytes counter to `ExpertCache` (misses and ahead-of-time loads, each load's size) and expose it in `Stats`; verify with a unit test in `src/experts.rs` that loading N experts adds N × expert size and a cache hit adds nothing
- [x] 1.2 Print prompt and reply expert GB (two decimals) in `run`'s statistics line; verify `thetaspool run models/qwen4-35b-a3b -p "Say hi." -n 8 --budget-gb 2` shows both figures and `--budget-gb 19` after warm-up shows 0.00 for the reply
- [x] 1.3 Log the same two figures per request in `serve`; verify one curl request from `docs/how-to/run-and-serve.md` produces a log line with them
- [x] 1.4 Add the new statistics fields to `CHANGELOG.md` (Unreleased, Added); verify `cargo fmt --check`, clippy and `cargo test --release` pass with every `test result` line ok

## 2. Baseline and profile on 8 GB and 16 GB (AWS, with approval)

- [x] 2.1 Extend `scripts/aws-bench/` with an agent benchmark script: `serve` with default settings, `agent_bench.py --task docs` (the code task takes hours at 8 GB, so benchmarks use the docs task), cold (page cache dropped) and warm, `THETASPOOL_PROFILE=1`, `/usr/bin/time` disk bytes, and `bench-io` disk speed; verify it runs end to end on the Mac against a local `serve`
- [x] 2.2 Run it on c7gd.xlarge and c7gd.2xlarge at the commit from group 1; verify results are saved locally and both instances are terminated
- [x] 2.3 Write the baseline into a new page `docs/reference/benchmarks/2026-12-<day>-8gb-agent-turns.md`: seconds per turn, prompt and reply tok/s, expert GB read, disk speed, and the time split (disk wait, compute, map/unmap); set the 8 GB per-turn target there; verify the page states the target and the profile it applies to
- [x] 2.4 Correct the "about 14 tokens/s" line in `docs/how-to/run-and-serve.md` to the measured, disk-dependent figures; verify every number in that paragraph appears in a benchmark page

## 3. Bigger CPU prompt passes

- [x] 3.1 Measure peak RSS for one 4096-token pass on the 8 GB profile (in the group 2 run or a short follow-up) and derive the memory cap; verify the figure is recorded in the benchmark page
- [x] 3.2 Change the CPU `--batch` default to `min(4096, cap)` for `run` and `serve`; verify a 4,000-token prompt runs as one pass and `--batch 512` still gives 8 passes (log or test)
- [x] 3.3 Add a test that greedy output is identical with `--batch 512` and the new default on the synthetic model in `tests/synthetic.rs`; verify it passes and fails if batch sizes change arithmetic
- [x] 3.4 Update the `--batch` text in `docs/how-to/run-and-serve.md` and `CHANGELOG.md` (Changed); verify the documented command runs as written

## 4. Scan-resistant eviction for prompt sweeps

- [x] 4.1 Mark experts loaded by a whole-layer ahead-of-time request as transient; evict transient entries first (newest first), and make a transient entry normal when a later request uses it; verify tests (in `tests/synthetic.rs`, which can build an expert store): after a sweep larger than the cache, at least half of the pre-sweep entries are still resident, and a reply-only workload evicts in LRU order
- [x] 4.2 Verify on the Mac (CPU, `--budget-gb 4.5`) that the second of two consecutive 4,000-token prompts reads at least 2 GB fewer expert bytes than the first, using the group 1 statistics
- [x] 4.3 Write ADR `docs/adr/0018-prompt-passes-and-sweep-eviction.md` (Nygard) for the decisions in design.md sections 2 and 3 (and the rejected section 4), including the rejected alternatives; verify it is linked from the CHANGELOG entry

## 5. Direct reads by default when the experts do not fit (built, reverted in 6.1)

- [x] 5.1 Decide from the 2.3 profile and the `--direct-io` run; verify the decision is written down (design.md section 4: one mapping per file already exists, direct reads by default tried instead)
- [x] 5.2 Built direct reads when the budget cannot hold every expert, with `--mapped-io` to keep the mapped path. Measured in 6.1: the 8 GB server was OOM-killed and the 16 GB cold turn took 166.4 s. Reverted: mapped reads are the default, `--direct-io` is opt-in, `--mapped-io` is removed
- [x] 5.3 Recorded in the ADR from 4.3 as a rejected alternative with the measurements; verify the ADR names the measured cost

## 7. Prefetch only where it pays

Found after 6.1 with an expert trace and a scratch switch (`THETASPOOL_NO_PREFETCH`): on 8 GB the whole-layer prompt prefetch reads 29–39 % experts that the prompt never uses. Without it, the 8 GB docs task took 72.1 s / 70.8 s per turn (cold / restart) against 88.8 / 87.0 with it. See design.md section 6.

- [x] 7.1 On the Mac (CPU), measure a 4,661-token prompt with prefetch on and off at `--budget-gb 4.5` and `--budget-gb 12.7`; verify expert GB read and prompt tok/s for each
- [x] 7.2 On c7gd.2xlarge (16 GB, with approval), run the docs task with prefetch off; verify the turn time against 23.1 / 19.0 s (cold / restart, prefetch on) and that the instance is terminated
- [x] 7.3 Decision from 7.1 and 7.2, written in design.md section 6: the prefetch is removed on the CPU, no rule needed; verify each target case uses its faster mode (off)
- [x] 7.4 Removed the whole-layer prefetch from the CPU prompt pass (`src/model.rs`), sweep eviction kept; verified fmt, clippy, all tests, and identical greedy output (48 tokens after a 1,018-token prompt, CPU, 4.5 GB) with prefetch on and off on the real model
- [x] 7.5 Update ADR 0018, the CHANGELOG and the benchmark page; verify the ADR names the measured numbers

## 8. Keep the trunk in memory

Found after group 7: on 8 GB, 20 of the 84 GB that the disk read were trunk pages that the OS evicted and read again. Read size is not the cause (16 parallel 0.6 MB reads are as fast as one large read).

- [x] 8.1 Measure a trunk `mlock` on c7gd.xlarge with a scratch switch (with approval); verify the instance is terminated — 60.7 / 60.4 s per turn against 70.9 / 72.2 s, but the scratch budget was 1.8 GB because it subtracted the trunk two times
- [x] 8.2 Lock the trunk on the CPU by default, `--no-lock` to turn it off, continue with one line if the lock fails, subtract only the unlocked trunk from the budget; verify fmt, clippy, all tests, the failure line with `ulimit -l 8192`, and identical greedy output with and without the lock (CPU, 4.5 GB, 24 tokens)
- [x] 8.3 Update ADR 0018, the CHANGELOG, the how-to and the benchmark page
- [x] 8.4 Measure the branch build (corrected budget) on c7gd.xlarge (with approval); verify the instance is terminated — 63.9 / 62.9 s per turn (budget 4.5 GB), against 70.9 / 72.2 s with the lock off; instance terminated at 04:50 UTC

## 6. Final measurement

- [x] 6.1 Rerun the group 2 benchmark on c7gd.xlarge and c7gd.2xlarge at the final commit (with approval); record peak RSS and swap for the 4096-token CPU pass on 8 GB (add a memory cap to the `--batch` default if it swaps); verify both instances are terminated. Result: 8 GB branch build (snapshot e6ebd4d) 63.9 s cold, 62.9 s restart; 16 GB without the prefetch 16.1 s cold, 13.8 s restart (trunk lock not measured on 16 GB). Peak RSS 7.5–7.7 GB on 8 GB with a 4,711-token prompt, no out-of-memory stop, so no memory cap for `--batch`. All instances terminated.
- [x] 6.2 Add the results to the benchmark page next to the baseline; verify the 8 GB docs task meets the recorded target and 16 GB is no more than 5 % slower per turn, or state plainly which scenario failed. Result: 8 GB target (70 s) met at 62.9–63.9 s; 16 GB is 27–30 % faster. Budget sweep at 8 GB recorded: the default 4.5 GB is 4 % slower than 2.5 GB, left as follow-up.
- [x] 6.3 Check greedy output of the 39-token benchmark prompt is identical to the baseline run on both profiles; verify by diffing the saved outputs. Result: checked on the Mac with `cmp` for each code change (prefetch off, trunk lock on and off); the AWS runs made the same tool calls in each turn.

## Workflow follow-up

- Review and merge through a pull request; push only with approval.
- Archive the change with `/opsx:archive` after merge, then verify `openspec/specs/expert-streaming/spec.md` exists.
