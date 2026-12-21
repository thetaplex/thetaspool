# Proposal: release testing

## Why

Every bug shipped in 0.1.0–0.1.2 passed CI and was found by hand afterwards:

| Bug | Kind | Why no test caught it |
|---|---|---|
| Homebrew service stored the Cellar path (0.1.0) | install environment | no test upgraded after `service install` |
| `drafts accepted` on the reply's line (0.1.1) | output format | no test checks where lines go |
| Mesa `TU: error` on stderr in WSL (0.1.1) | output, other machine | no test checks that stderr is clean |
| `thetaspool.exe` needs `VCRUNTIME140.dll` (0.1.2) | install environment | CI runners have the runtime |
| `--help` exits 1 (0.1.2) | CLI contract | only `--version` had a test |

Each cost a patch release. The project is now public and about to be announced, so first-run bugs cost users, not only us. 0.1.3 is held until this change is in place.

## What Changes

1. **CLI contract tests** in `tests/cli.rs`, run on every PR on Linux, macOS and Windows: exit code and stream (stdout or stderr) for help, version, no arguments, unknown command, missing model file, and `list`.
2. **Release file checks** in `release.yml`: Windows executables must not import the Visual C++ runtime (`VCRUNTIME*.dll`, `MSVCP*.dll`); the existing Linux plain-image job also runs `--help`.
3. **Release candidates**: a `vX.Y.Z-rc.N` tag builds and publishes a GitHub *pre-release*, and does not update Homebrew or winget.
4. **Smoke scripts** `scripts/smoke.sh` and `scripts/smoke.ps1`, run by hand on real machines against a release candidate: install, version and help, a real model run with a stderr allowlist, service start/status/stop, upgrade from the previous release, and on Windows `winget validate` plus a manifest install.
5. **Release procedure** in `docs/how-to/release.md`: rc tag → CI → smoke on macOS, Windows native, WSL and a Linux container → final tag.

No change to the engine, the CLI's behaviour, or any user-facing interface.

## Capabilities

### New Capabilities

- `release-testing`: what must hold for a build before it is published as a release, and how each condition is checked.

### Modified Capabilities

None.

## Impact

- `tests/cli.rs` (more tests); `.github/workflows/release.yml` (import check, rc handling); `scripts/smoke.sh`, `scripts/smoke.ps1` (new); `docs/how-to/release.md` (new); `CONTRIBUTING.md` (link).
- Machine profiles: the smoke scripts run on the maintainer's Mac, the 16 GB Windows 11 laptop (native and WSL), and a Linux container. No effect on agent-turn time; this changes the release process only.
- Each release gains one rc cycle: about one CI run plus roughly an hour of smoke runs.

## Approaches considered

- **Only more unit tests.** Rejected: three of the five bugs depend on the machine (runtime DLLs, GPU drivers, Homebrew paths); unit tests on CI runners cannot see them.
- **Run the smoke scripts in CI.** Rejected for now: hosted runners have the VC++ runtime, no real GPU drivers, no Homebrew upgrade history, and a model download per run; the result would be green and still miss the bugs. The import check covers the runtime case in CI.
- **Windows Sandbox in CI** to mimic winget's clean machine. Rejected: not available on hosted runners.
- **Manual checklist without scripts.** Rejected: checks done by hand drift and get skipped; a script fails loudly.
