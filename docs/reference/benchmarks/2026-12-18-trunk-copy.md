# Trunk copy on 8 GB and 16 GB

Measured on 2026-12-18 for the `trunk-copy` change (ADR 19).
The metric is seconds for each agent turn from a cold start, with the default memory-lock limit.

## Setup

| | |
|---|---|
| Machines | AWS `c7gd.xlarge` (8 GB RAM, `ulimit -l` 992724 KB) and AWS `c7gd.2xlarge` (16 GB RAM, `ulimit -l` 2005116 KB), Ubuntu 24.04 arm64, local NVMe |
| ThetaSpool | `main` `581f8ea`, CPU backend, default memory-lock limit |
| Task | `agent_bench` docs task, cold start, one run for each case |
| Script | `QUICK=1 scripts/aws-bench/agent.sh` |

On both machines, the default `ulimit -l` was about 1/8 of RAM.
All runs are single runs, so a difference under about 5% can be noise.

## Qwen4-35B-A3B on 8 GB: copy against lock

Model: Qwen4-35B-A3B, expert cache 4.5 GB of 18.1 GB, 4 turns, cold start.
The locked and lock-off rows come from the earlier runs on 2026-12-15 in [2026-12-14-8gb-agent-turns.md](2026-12-14-8gb-agent-turns.md).

| Trunk mode | Trunk size | Seconds per turn | Total (4 turns) |
|---|---:|---:|---:|
| Trunk copied (default limit) | 2.7 GB | 63.7 s | 254.9 s |
| Trunk locked (2026-12-15) | – | 63.9 s | – |
| Lock off (2026-12-15) | – | 70.9 s | – |

- The private copy matches the locked trunk: 63.7 s, compared with 63.9 s.
- The copy keeps the gain over lock off (70.9 s) without raising `ulimit -l`.

## Qwen4-35B-A3B on 8 GB with `--mtp auto`

This run used the same machine (8 GB) and docs task (4 turns, cold start, trunk copied).

| Setting | Trunk copied | Expert cache | Seconds per turn | Expert GB read (prompt / reply) |
|---|---:|---|---:|---|
| Without MTP | 2.7 GB | 4.5 GB of 18.1 GB | 63.7 s | 32.5 / 30.9 GB |
| `--mtp auto` | 2.8 GB | 4.4 GB of 19.0 GB | 71.0 s | 41.4 / 62.5 GB |

- Draft acceptance was high: 168 of 189 drafts (89%).
- Even with 89% acceptance, `--mtp auto` was slower than the plain run (71.0 s, compared with 63.7 s).
- Over 4 turns, prompts read 41.4 GB of experts, up from 32.5 GB.
  Replies read 62.5 GB of experts, up from 30.9 GB.

## Qwen4-35B-A3B on 8 GB with a swap file

Same setup as the `--mtp auto` run above, with a swap file of 4 GB (`vm.swappiness` 60).

| Swap | Seconds per turn | Swap-in (`vmstat`, 4 turns) | Swap-out (`vmstat`, 4 turns) |
|---|---:|---:|---:|
| No swap | 71.0 s | – | – |
| 4 GB swap file (`vm.swappiness` 60) | 79.1 s | about 14 GB | about 11 GB |

- Adding a swap file of 4 GB slowed the run from 71.0 s to 79.1 s for each turn.
- Over the 4 turns, `vmstat` showed about 14 GB of swap-in and about 11 GB of swap-out.
- Unlike locked pages, the OS can swap a private copy.
  We did not find which pages the OS swapped.

## Qwen3.8-Flash-Next on 8 GB and 16 GB

Model: Qwen3.8-Flash-Next (177B, bartowski `Q4_K_M`, 119.6 GB on disk, 80.5 GB of experts, trunk 3.5 GB).
The 3.5 GB trunk is larger than `ulimit -l` on both machines, so ThetaSpool copies it on both.

| Machine | Expert cache | Trunk copied | `--no-lock` | Change |
|---|---:|---:|---:|---:|
| 8 GB (`c7gd.xlarge`) | 3.7 GB | 339.5 s | 373.1 s | -9% |
| 16 GB (`c7gd.2xlarge`) | 11.8 GB | 115.6 s | 122.7 s | -6% |

- On 8 GB, the copy reduced time for each turn by 9% (339.5 s, compared with 373.1 s).
- On 16 GB, the copy reduced time for each turn by 6% (115.6 s, compared with 122.7 s).
- Both modes gave the same answer and read the same expert bytes.

## gpt-oss-120b on 16 GB

Model: gpt-oss-120b (`ggml-org` `MXFP4`, 63.4 GB on disk, 60.9 GB of experts).
Machine: 16 GB (`c7gd.2xlarge`), expert cache 13.7 GB, 5 turns, cold start.

| Trunk mode | Trunk size | Seconds per turn (5 turns) |
|---|---:|---:|
| Trunk locked (no copy) | 1.7 GB | 150.8 s |
| `--no-lock` | – | 154.6 s |

- The trunk (1.7 GB) fits under the 2.0 GB limit, so ThetaSpool locked it with no copy.
- The difference (150.8 s, compared with 154.6 s) is under 5%, so it can be noise.
- The last reply (276 tokens) read 185 GB of experts and took 314 s.

## Limits

- **Single runs.** Each number is one run, so a difference under about 5% can be noise.
- **AWS NVMe, not a laptop SSD.** Seconds depend on the disk speed of the host.
- **No GPU.** All runs used the CPU backend, because GPU backends do not lock or copy the trunk.
- **No Windows run.** We ran all tests on Ubuntu 24.04 arm64, not on Windows.
