# Spec Delta

## Purpose

Defines how ThetaSpool is published as prebuilt binaries for macOS, Linux and Windows, and how
users install them without a Rust toolchain.

## ADDED Requirements

### Requirement: Each release publishes prebuilt archives
A tagged release `vX.Y.Z` SHALL publish one archive per target: macOS arm64, Linux x86_64,
Linux aarch64, Windows x86_64 and Windows arm64. Each archive holds the `thetaspool` binary,
LICENSE and NOTICE. A `SHA256SUMS` file lists every archive.

#### Scenario: archives and checksums
- **WHEN** the tag `v0.1.0` is pushed and the release workflow finishes
- **THEN** the GitHub release `v0.1.0` has 5 archives and a `SHA256SUMS` file whose lines match each archive's SHA-256

#### Scenario: version reported
- **WHEN** a user runs `thetaspool --version` from any release archive of `v0.1.0`
- **THEN** it prints `thetaspool 0.1.0`

### Requirement: Release binaries carry every backend for their OS
The macOS binary SHALL use Metal. The Linux and Windows binaries SHALL include the CUDA and Vulkan backends and SHALL start on machines that have neither a GPU driver nor a Vulkan loader, and use the CPU there.

#### Scenario: no GPU
- **WHEN** the Linux x86_64 release binary runs `thetaspool run <model> -p "hi" -n 8` on an AWS c7i.xlarge with no GPU driver
- **THEN** it completes on the CPU and its greedy output is identical to a local `cargo build --release` of the same commit

#### Scenario: NVIDIA GPU
- **WHEN** the Linux x86_64 release binary runs on a machine with an NVIDIA driver and NVRTC
- **THEN** its backend line names CUDA

### Requirement: Release binaries match a source build in speed
A release binary SHALL reach within 3% of the reply tok/s and prompt tok/s of a local `cargo build --release` of the same commit on the same machine and model.

#### Scenario: Apple silicon
- **WHEN** the macOS arm64 release binary and a local release build each run the same Qwen4-35B-A3B prompt three times, warm, on the same Mac
- **THEN** the medians of reply tok/s and prompt tok/s differ by at most 3%

### Requirement: Installers put the binary on the PATH
Users SHALL be able to install the latest release with one command: `brew install thetaplex/tap/thetaspool` on macOS and Linux, a shell script on macOS and Linux, a PowerShell script on Windows, and `winget install ThetaPlex.ThetaSpool` on Windows. No installer needs root or administrator rights except winget's own prompts.

#### Scenario: shell script
- **WHEN** a user on Linux aarch64 runs the documented `curl … | sh` command
- **THEN** `thetaspool --version` in a new shell prints the latest release version, and the binary is in `~/.local/bin`

#### Scenario: checksum mismatch
- **WHEN** the downloaded archive's SHA-256 differs from its line in `SHA256SUMS`
- **THEN** the shell and PowerShell installers stop with an error and install nothing

#### Scenario: Homebrew
- **WHEN** a user runs `brew install thetaplex/tap/thetaspool` after a release
- **THEN** Homebrew installs the release binary (no Rust build) and `thetaspool --version` prints that release's version
