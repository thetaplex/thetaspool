# Tasks

Prerequisites: PR #27 (`--help` exits 0) and the `fix/windows-static-crt` PR are merged.

## 1. CLI contract tests (D1)

- [ ] 1.1 In `tests/cli.rs`, add tests for: unknown command `bogus` (exit 1, `usage:` on stderr, stdout empty); `run` with a missing path in a fresh temp dir (exit 1, one stderr line starting `error:`, no `panicked`, stdout empty); `list` with `THETASPOOL_MODELS`, `HOME` and `USERPROFILE` set to an empty temp dir (exit 0, one stdout line per `registry::MODELS` entry, stderr empty). Tighten the existing tests: help and no-arguments also assert the other stream is empty; version asserts stderr empty.
- [ ] 1.2 Run each new test against `main` before any code fix and record which fail; fix only what the spec requires (report any other failure instead of fixing it).
- [ ] 1.3 `just check` and `cargo test --test cli` pass locally; CI passes on all three OSes.

## 2. Release file checks (D2, D3)

- [ ] 2.1 In `release.yml` `install-test`, on Windows only, add a step "Check Windows imports": find `dumpbin` via `vswhere`, run `dumpbin /dependents` on each `thetaspool.exe` from `dist/*windows*.zip`, print the list, fail on `^(vcruntime|msvcp|api-ms-win-crt-)` (case-insensitive).
- [ ] 2.2 Prove the check: run the workflow on a branch without `+crt-static` (or against the v0.1.2 zip) and see it FAIL with the DLL names; then on main with `+crt-static` and see it PASS. Record both run ids.
- [ ] 2.3 In the `glibc` job, add `--help` to the commands run in each image and fail on a non-zero exit of any command.
- [ ] 2.4 `actionlint` passes on `release.yml`.

## 3. Release candidates (D4)

- [ ] 3.1 In `release.yml`, compute `rc` from `contains(github.ref_name, '-rc.')`; `gh release create` gets `--prerelease --latest=false` when rc; the Homebrew token and tap steps are skipped when rc.
- [ ] 3.2 Test on the next real release: tag `v0.1.3-rc.1`; check it is a pre-release, `releases/latest` still serves v0.1.2 (`curl -sI .../releases/latest/download/install.sh` redirects to v0.1.2), no tap PR was opened, attestations exist.

## 4. Smoke scripts (D5)

- [ ] 4.1 Write `scripts/smoke.sh TAG [MODEL]` with the checks, order, output format and exit code of D5; stderr allowlist derived from every `eprintln!` reachable in `run` in `src/main.rs`, listed at the top of the script. `shellcheck` passes.
- [ ] 4.2 Write `scripts/smoke.ps1 -Tag TAG [-Model MODEL]` with the same checks plus `winget`; manifests filled from `packaging/winget/` and the release's `SHA256SUMS` into the temp dir. PSScriptAnalyzer passes if available.
- [ ] 4.3 Prove the stderr check: run `smoke.sh v0.1.1 <model>` in WSL on the laptop and see `stderr-clean` FAIL on the `TU: error` line; run it with v0.1.2 and see PASS.
- [ ] 4.4 Prove the runtime check: run `smoke.ps1 -Tag v0.1.2` on a Windows machine without the VC++ runtime (Windows Sandbox if available) and see `version` FAIL; if no such machine is available, record that and rely on 2.2.
- [ ] 4.5 Run both scripts against `v0.1.3-rc.1` on: macOS (this Mac), Windows 11 native (laptop), WSL (laptop), Linux container (`ubuntu:24.04` via Docker on the Mac; service and upgrade SKIP). All PASS. Paste the SUMMARY lines into the 0.1.3 release PR.

## 5. Procedure and docs (D6, D7)

- [ ] 5.1 Write `docs/how-to/release.md` per D7, including which model to keep on each machine and the post-release Homebrew check.
- [ ] 5.2 Link it from `CONTRIBUTING.md`; add a CHANGELOG entry under Unreleased (`### Added`: release candidates and smoke scripts for maintainers).
- [ ] 5.3 Release 0.1.3 with the procedure: rc → smoke (4.5) → final tag → brew check (D6) → update winget PR #513158 to 0.1.3.

No benchmark run is needed: no engine code changes. Correctness checks that must pass: `just check`, CI on three OSes, 2.2, 4.3, 4.5.
