# Spec Delta

## Purpose

Defines what must hold for a ThetaSpool build before it is published as a release, and how each condition is checked: on every pull request, on the release files in CI, and on real machines with a release candidate.

## ADDED Requirements

### Requirement: CLI contract

Every pull request SHALL run tests on Linux, macOS and Windows that execute the built binary and check its exit code and which stream each text goes to.

#### Scenario: Help
- **WHEN** `thetaspool --help`, `thetaspool -h` or `thetaspool help` runs
- **THEN** the exit code is 0, stdout starts with `usage:`, and stderr is empty

#### Scenario: Version
- **WHEN** `thetaspool --version` or `thetaspool -V` runs
- **THEN** the exit code is 0, stdout is exactly `thetaspool <Cargo version>` and a line break, and stderr is empty

#### Scenario: No arguments or unknown command
- **WHEN** `thetaspool` runs with no arguments, or with an unknown command such as `bogus`
- **THEN** the exit code is 1, stderr contains `usage:`, and stdout is empty

#### Scenario: Missing model file
- **WHEN** `thetaspool run` gets a path that does not exist
- **THEN** the exit code is 1, stderr has one line starting with `error:`, stdout is empty, and there is no panic message

#### Scenario: List
- **WHEN** `thetaspool list` runs with `THETASPOOL_MODELS` set to an empty folder
- **THEN** the exit code is 0, stdout has one line per registry model, and stderr is empty

### Requirement: Windows executables are self-contained

The release workflow SHALL fail before publishing when a Windows executable imports the Visual C++ runtime.

#### Scenario: Runtime import found
- **WHEN** the import table of `thetaspool.exe` (x86_64 or aarch64) lists a DLL whose name starts with `VCRUNTIME`, `MSVCP` or `api-ms-win-crt-` (case-insensitive)
- **THEN** the job fails and prints the DLL names, and no release is published

#### Scenario: Static runtime
- **WHEN** the executables are built with the C runtime linked statically
- **THEN** the check passes, and the job prints the full import list

### Requirement: Linux binaries run on plain images

The release workflow SHALL run each Linux binary in `ubuntu:22.04` and `debian:12` containers with nothing else installed.

#### Scenario: Plain container
- **WHEN** the job runs `--version`, `--help` and `list` in each container
- **THEN** each exits 0 and no output mentions `GLIBC`

### Requirement: Release candidates

A tag of the form `vX.Y.Z-rc.N` SHALL build, check and publish the release files as a GitHub pre-release, and SHALL NOT update Homebrew, winget, or the release marked latest.

#### Scenario: rc tag
- **WHEN** `v0.1.3-rc.1` is pushed
- **THEN** a pre-release `v0.1.3-rc.1` with all files, `SHA256SUMS` and attestations exists, no Homebrew tap PR is opened, and `releases/latest` still points to the previous final release

#### Scenario: Final tag
- **WHEN** `v0.1.3` is pushed
- **THEN** the workflow behaves as today: a normal release marked latest and a Homebrew tap PR

### Requirement: Smoke test on real machines

`scripts/smoke.sh` (macOS, Linux, WSL) and `scripts/smoke.ps1` (Windows) SHALL test one release tag end to end, print one `PASS` or `FAIL` line per check, and exit non-zero when any check fails.

#### Scenario: Install and basic commands
- **WHEN** the script installs the given tag into a temporary folder with the release install script
- **THEN** `--version` prints that tag's version, `--help` exits 0, and `list` exits 0

#### Scenario: Model run with clean output
- **WHEN** the script runs a model already on the machine (given by short name or path, never downloaded by the script) with a fixed prompt and `-n 32`
- **THEN** the exit code is 0, stdout is non-empty and ends with a line break, and every stderr line matches the allowlist of lines ThetaSpool itself prints during `run` (for example `backend:`, `loaded in`, `drafts accepted`, `prefill`); any other stderr line fails the check and is printed

#### Scenario: Service lifecycle
- **WHEN** the script runs `service install`, `service status`, an HTTP request to the served model, `service stop` and `service uninstall`
- **THEN** each command exits 0, the request returns a completion, and after uninstall no service entry remains

#### Scenario: Upgrade from the previous release
- **WHEN** the script installs the previous final release, installs the service, then installs the tag under test over it
- **THEN** the service starts the new version (`service status` and the served version match the tag), and the service definition does not point into a versioned folder

#### Scenario: winget manifest
- **WHEN** `smoke.ps1` runs with filled winget manifests for the tag
- **THEN** `winget validate` passes, `winget install --manifest` installs a `thetaspool` that prints the tag's version, and `winget uninstall` removes it

### Requirement: Release gate

A final release SHALL be tagged only after its release candidate passed CI and the smoke test on macOS, Windows native, WSL and a Linux container; the results are recorded in the release PR.

#### Scenario: Smoke failure
- **WHEN** any smoke check fails on any of the four machines
- **THEN** no final tag is pushed; the bug is fixed and a new `-rc.N+1` is tagged

#### Scenario: Smoke pass
- **WHEN** all four machines pass
- **THEN** the release PR lists each machine with its `PASS` summary, and the final tag is pushed on the same commit as the rc
