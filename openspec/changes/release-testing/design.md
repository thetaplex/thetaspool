# Design

## Context

- CI (`ci.yml`) runs `just check` and `cargo test` on Linux, macOS and Windows. `tests/cli.rs` has 3 tests (version, help, no arguments; help and no-arguments arrive with PR #27).
- `release.yml` jobs: `build` (5 targets) → `install-test` (install scripts on 3 OSes) and `glibc` (`--version` and `list` in `ubuntu:22.04`, `debian:12`) → `release` (only on `refs/tags/v*`: `gh release create`, attestations, Homebrew tap PR).
- `install.sh` and `install.ps1` read `THETASPOOL_DOWNLOAD_URL` (default `releases/latest/download`) and `THETASPOOL_INSTALL_DIR`, so they can install any tag into any folder.
- GitHub's `releases/latest` never resolves to a pre-release, so rc releases do not reach users of the install scripts.
- The synthetic test model (`tests/synthetic.rs`) has no tokenizer, so `thetaspool run` cannot run it from the CLI.
- macOS runners are scarce; `retry.yml` restarts jobs that got no runner.

## Goals / Non-Goals

**Goals:**
- Catch the five bug kinds of 0.1.0–0.1.2 before a final tag.
- Every check gives one clear PASS or FAIL line; no judgement by eye.
- No model download by any script or CI job.

**Non-Goals:**
- Running real models in CI.
- Benchmarks or performance gates.
- Automating the winget-pkgs PR (separate change).
- Testing GPU kernels (covered by existing tests and benchmarks).

## Decisions

### D1. CLI contract tests run the real binary

`tests/cli.rs` uses `env!("CARGO_BIN_EXE_thetaspool")`, as the existing tests do. Each test asserts exit code, stdout and stderr separately. Missing-file test uses a path inside a fresh temp dir; `list` sets `THETASPOOL_MODELS` and `HOME`/`USERPROFILE` to an empty temp dir so no real models or Hugging Face cache leak in. Model-run output (line breaks, clean stderr) is not tested here, because the synthetic model has no tokenizer; D5 covers it on real machines.
*Alternative:* add a tokenizer to the synthetic model. Rejected for now: it tests formatting but not the driver noise that only appears on real machines.

### D2. Windows import check uses `dumpbin` on the Windows runner

A step in `install-test` on `windows-latest` (after download, before anything else) runs `dumpbin /dependents` for each Windows `.exe` (x86_64 and aarch64; dumpbin reads both) and fails on `^(vcruntime|msvcp|api-ms-win-crt-)` (case-insensitive). `dumpbin` is found with `vswhere`. The step prints the full list either way.
*Alternative:* `llvm-objdump -p` on Linux. Equally good; dumpbin avoids installing LLVM. `strings` was rejected: it can match text that is not an import.
Prerequisite: PR `fix/windows-static-crt` (`+crt-static`), without which this check fails.

### D3. Plain-image job adds `--help`

The `glibc` job runs `--help` next to `--version` and `list`, and checks exit code 0 for all three.

### D4. Release candidates are decided by the tag name

In `release.yml`, `rc = contains(github.ref_name, '-rc.')`.
- `gh release create` gets `--prerelease --latest=false` when `rc`.
- The Homebrew steps get `&& !rc` in their `if:`.
- Attestations run for rc too (they cost nothing and are tested that way).
- A final tag on the same commit as the last rc rebuilds; it does not reuse rc files. Building twice is simpler than promoting files, and the build is deterministic enough for this.

### D5. One smoke script per shell, same checks, same output

`scripts/smoke.sh TAG [MODEL]` and `scripts/smoke.ps1 -Tag TAG [-Model MODEL]`.
- Work folder: a new temp dir; `THETASPOOL_INSTALL_DIR` points into it; `THETASPOOL_DOWNLOAD_URL=https://github.com/thetaplex/thetaspool/releases/download/TAG`. The user's installed `thetaspool` and service are not touched, except in the service checks, which first record any existing service and refuse to run (FAIL with a message) if one is installed.
- Output: one line per check, `PASS <name>` or `FAIL <name>: <detail>`, then `SUMMARY <n> passed, <m> failed, <k> skipped`; exit code = number of failures (capped at 1 is enough: exit 1).
- Checks, in order: `install`, `version` (matches TAG without `v`), `help`, `list`, `run` (only when MODEL is given, else SKIP), `stderr-clean`, `service` (install → status → `curl` to `/v1/chat/completions` with the model → stop → uninstall; SKIP when there is no launchd, systemd user session or Task Scheduler, e.g. in a container), `upgrade` (install previous final release, `service install`, install TAG over it, `service status` shows TAG's version, service definition path has no version folder; SKIP without a service manager), and on Windows `winget` (`winget validate` and `winget install --manifest` on manifests filled from `packaging/winget/` and the release's `SHA256SUMS`, `thetaspool --version`, `winget uninstall`).
- Stderr allowlist: built from every `eprintln!` reachable in `run` (read from `src/main.rs`); kept as a list of line prefixes at the top of each script. A new stderr line in the code without an allowlist update fails smoke, which is the point.
- The previous final release is found with `gh release list --exclude-pre-releases --limit 2` (skipping TAG itself) or the GitHub API without `gh`.
*Alternative:* one script in Python for both. Rejected: adds a runtime dependency on Windows and the install scripts are already shell and PowerShell.

### D6. Homebrew is checked after the final tag

An rc does not reach the tap (D4), so the brew upgrade path is checked once after the final release: `brew upgrade thetaspool`, `brew test thetaspool`, `thetaspool service status`. It is in the release procedure as a post-release step; a failure means an immediate patch release.

### D7. Release procedure document

`docs/how-to/release.md` (how-to, Diátaxis): version PR → merge → tag `vX.Y.Z-rc.1` → CI green → smoke on the four machines (commands per machine) → paste the SUMMARY lines into the release PR or a comment on it → tag `vX.Y.Z` on the same commit → post-release brew check (D6) → winget PR. `CONTRIBUTING.md` links it.

## Risks / Trade-offs

- **Smoke needs a model on each machine** (about 13 GB for gpt-oss-20b). The scripts never download one; the doc names which model to keep on each machine.
- **The maintainer must run four machines per release** (about an hour). Accepted: every bug so far was found on these machines, after release.
- **The stderr allowlist can go stale** and fail a good build. Accepted: the failure names the line; updating the list is one edit.
- **The Windows laptop is not always reachable over SSH.** The script runs locally on the laptop; remote running is optional.
- **Rebuilding for the final tag** could in theory differ from the tested rc. Accepted for now; promoting rc files is a later improvement if a difference ever shows.
