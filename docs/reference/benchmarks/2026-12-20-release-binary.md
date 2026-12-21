# Release binary against a local build

Measured on 2026-12-20 for the `easy-install` change (ADR 21).
The question: does the release archive run as fast as a local `cargo build --release` of the same commit?

## Setup

| | |
|---|---|
| Machine | MacBook Pro, Apple M3 Pro, 36 GB RAM, internal SSD |
| Release binary | `thetaspool-aarch64-apple-darwin.tar.gz` from Release run 50629597350 (`macos-latest`, `--locked`) |
| Local build | `cargo build --release`, rustc 1.99.1, `ffee0b0`; same source as the run's commit `7eb5ba0` |
| Model | Qwen4-35B-A3B Q4_K_M with MTP (`qwen4`), Metal, warm (second and later runs) |
| Command | `thetaspool run qwen4 -p "<first 80 lines of docs/explanation/design.md> Summarise the text above in three sentences." -n 128` |

The two binaries ran in turns, 5 runs each.

## Result

| Binary | Prompt tok/s (849 tokens), median | Reply tok/s, median |
|---|---:|---:|
| Release | 127.47 | 10.33 |
| Local | 128.06 | 10.45 |
| Difference | −0.5% | −1.1% |

Every run:

| Run | Release prompt | Local prompt | Release reply | Local reply |
|---|---:|---:|---:|---:|
| 1 | 110.48 | 128.06 | 10.34 | 10.45 |
| 2 | 106.06 | 126.93 | 10.28 | 10.43 |
| 3 | 127.47 | 128.98 | 10.33 | 10.51 |
| 4 | 130.03 | 108.07 | 10.50 | 10.26 |
| 5 | 129.34 | 131.12 | 10.33 | 10.52 |

- On the 849-token prompt, both binaries are within the 3% limit of the spec.
- Both binaries sometimes drop to about 107 tok/s on the prompt. This is run-to-run variation, not a difference between the builds.
- With `-p "Explain SSD wear levelling in two sentences." -n 64`, both binaries gave the same greedy output.
- A first set of 3 runs per binary used the 33-token prompt above (`-n 128`). There, the release binary's median was 4.9% lower for the prompt (31.85 against 33.49 tok/s) and 2.0% lower for the reply (13.58 against 13.86). The release prompt speeds varied from 30.6 to 33.7 tok/s, and a prompt of 33 tokens takes about 1 s, so these short runs are too noisy to compare.

## Service against a hand-started `serve`

`scripts/agent_bench.py --task docs` (5 turns, greedy) against `qwen4` on port
18080, `--budget-gb 2 --threads 5`. Each run starts a new server process: the
launchd service (`service start`) or `serve` from a shell, in turns. The model
file is in the page cache for all runs.

| Plist | Runs each | Service median | `serve` median | Difference |
|---|---|---|---|---|
| No `ProcessType` | 3 | 58.2 s | 51.5 s | +13.0% |
| `ProcessType` = `Interactive` | 6 | 52.8 s | 52.35 s | +0.9% |

Without `ProcessType`, launchd runs the agent at a lower priority than a shell,
and every agent turn is slower. The service plist now sets `Interactive`.
