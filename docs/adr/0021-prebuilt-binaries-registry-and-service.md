# 21. Prebuilt binaries, a model registry and per-user services

Date: 2026-12-20

## Status

Accepted

## Context

Installing and running ThetaSpool required a Rust toolchain to build from
source, the Python `hf` CLI to download a model, and a manual terminal session
running `thetaspool serve`. Users who only want a local model server should not
need Rust or Python.

## Decision

- **Prebuilt binaries (D1):** build in GitHub Actions on native runners for
  macOS arm64, Linux x86_64 and aarch64 (`--features cuda,vulkan`), Windows
  x86_64 (`--features cuda,vulkan`) and Windows arm64 (`--features vulkan`).
  Pack version-less archives (`thetaspool-<target>.tar.gz`/`.zip`) with
  `LICENSE` and `NOTICE` plus `SHA256SUMS`, so `releases/latest/download` URLs
  stay stable for Homebrew, winget and the install scripts.
- **Model registry in the binary (D3):** keep tested short names (`qwen4`,
  `qwen3.8-flash-next`, `gpt-oss-20b`) as a `const` table in `src/registry.rs`,
  tied to the release that tested them.
- **Model downloads via `curl` (D4):** `thetaspool pull` fetches Hugging Face
  metadata and downloads files with `curl -fL -C -` into plain folders under
  `~/.thetaspool/models/<name>` (`$THETASPOOL_MODELS`), checking size and
  SHA-256 before renaming `.part` files. If every file is already in the local
  Hugging Face hub cache, `pull` reuses it without downloading again.
- **Per-user background service (D6):** `thetaspool service` manages a user
  service with no root or administrator rights: a launchd agent on macOS, a
  systemd user unit on Linux, and a Task Scheduler logon task on Windows.

## Consequences

- Binaries are not yet notarized on macOS or Authenticode-signed on Windows;
  Homebrew, winget and the install scripts avoid browser quarantine and
  SmartScreen prompts.
- Windows Task Scheduler XML cannot set environment variables, so the task
  passes the saved ones to the supervisor as `--env K=V` arguments.
- Task Scheduler's RestartOnFailure covers only a task that fails to start, not
  a process that exits with an error. The Windows task therefore runs
  `thetaspool service run serve ...`, a supervisor that starts `serve` again
  after a non-zero exit, stops after 5 failed starts in 60 seconds, and holds
  `serve` in a job object so `schtasks /End` ends both.
- macOS launchd retries a crashing agent every 10 seconds with no cap, unlike
  systemd and the Windows supervisor.
- `thetaspool pull` requires `curl` on the `PATH`, avoiding new Rust HTTP or
  TLS crates.
