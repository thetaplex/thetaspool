# Proposal

## Why

To use ThetaSpool today, a person installs Rust 1.98, clones the repo, builds it, downloads
a model with `hf download` and the correct `--include` patterns, and starts `serve` by hand.
Each step loses users, and ThetaRelay needs a lite tier that is always running. The engine is
ready for 8 GB and 16 GB laptops; installation is not. A GUI is out of scope: these three
steps remove most of the effort, and a tray app can wrap them later.

## Changes

- **Prebuilt binaries.** Each tagged release publishes archives for macOS arm64, Linux x86_64
  and aarch64, and Windows x86_64 and arm64, with SHA-256 checksums. Installers: a Homebrew
  tap (macOS, Linux), a shell script (macOS, Linux), a PowerShell script (Windows) and a
  winget manifest. Linux and Windows binaries include the CUDA and Vulkan backends. Both load
  at run time, so one binary runs on machines with and without a GPU.
- **`thetaspool pull <name>`.** Downloads a tested model by short name (`qwen4`, `gpt-oss-20b`,
  `qwen3.8-flash-next`) into `~/.thetaspool/models/<name>/`, including the MTP file where one
  exists. `THETASPOOL_MODELS` moves that folder. A model already in the Hugging Face cache
  from `hf download` is used where it is, not downloaded again. `thetaspool list` shows the
  short names and which are downloaded.
- **`serve` as a background service.** `thetaspool service install <model> [serve options]`
  registers `serve` as a per-user service: a launchd agent (macOS), a systemd user unit (Linux)
  or a logon scheduled task (Windows). `start`, `stop`, `status`, `logs` and `uninstall`
  manage it. No root or administrator rights are needed.
- **Short model names for every command.** `run`, `serve` and the others accept a short name
  from the registry, and a short name of a pulled model enables MTP automatically.

Target profiles: every profile (8 GB and 16 GB laptops, AWS c7gd/c7i/c7a .xlarge and .2xlarge,
Apple silicon). Agent-turn time does not change. The release binary must match a local
`--release` build within run-to-run noise, and the service runs the same `serve`.

Approaches considered:

- **Desktop app first (like LM Studio).** Rejected: it means signing, notarization and an
  updater on 3 OSes before anyone can install the engine. The main consumer is ThetaRelay,
  which needs an HTTP endpoint, not a window.
- **Docker image as the install path.** Rejected as the main path: Docker Desktop on macOS
  cannot use Metal, and it adds a VM memory cap on 8 GB machines. The existing `Dockerfile`
  stays for benchmarks.
- **`cargo install thetaspool` only.** Rejected as the main path: it still needs Rust and a
  long build. It stays available once the crate is published.
- **Download into the Hugging Face cache.** Rejected: its blob, snapshot and symlink layout
  needs Windows fallbacks, and the files sit in a hidden cache folder that users cannot find or
  move. Plain folders under `~/.thetaspool/models` are easy to see, delete and move with
  `THETASPOOL_MODELS`. Models already in the Hugging Face cache are still used, so nothing is
  downloaded twice.
- **A content-addressed store (Ollama style).** Rejected: other tools cannot read it, and the
  GGUF files are already the unit of storage.
- **Pull any Hugging Face repo.** Rejected for now: untested models fail in ways users blame on
  ThetaSpool. Any cached repo still works through `owner/repo` as today.

## Capabilities

### New Capabilities

- `release-distribution`: prebuilt binaries per OS and CPU, checksums, and the installers that put them on the PATH.
- `model-registry`: short names for tested models, downloading them into `~/.thetaspool/models`, and resolving short names in every command.
- `background-service`: registering, controlling and inspecting `serve` as a per-user OS service.

### Modified Capabilities

None. `expert-streaming` and `trunk-residency` do not change.

## Impact

- `src/main.rs`: new `pull`, `list` and `service` commands; short-name lookup before the existing model lookup in `gguf::resolve`.
- New `src/registry.rs` (the tested-model table) and `src/service.rs` (per-OS service files).
- Downloads run through the system `curl` (shipped with macOS, Windows 10 1803+ and common Linux distributions). No new Rust dependency.
- `.github/workflows/release.yml`: builds, checksums and publishes on a `v*` tag. Updates the Homebrew tap formula.
- New repo `thetaplex/homebrew-tap`. A winget manifest is submitted to `microsoft/winget-pkgs` for each release.
- `scripts/install.sh`, `scripts/install.ps1`.
- Docs: README install and quickstart, `docs/how-to/run-and-serve.md`, `docs/reference/cli.md`, an ADR on binary distribution and the model registry, and CHANGELOG.
