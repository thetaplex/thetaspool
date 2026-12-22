# Tasks

## 1. Version and short names

- [x] 1.1 Add `--version` (and `-V`) that prints `thetaspool <CARGO_PKG_VERSION>`; verify with a test that runs the binary and checks the output against `env!("CARGO_PKG_VERSION")`
- [x] 1.2 Add `src/registry.rs` with the 3 entries from design D3 (repo, file pattern, MTP file, size); verify with a unit test that every entry's pattern matches only the files named in the README supported-models table
- [x] 1.3 Resolve short names in `gguf::resolve` after files and folders and before `owner/repo` (D5); verify with unit tests on a temp `THETASPOOL_MODELS` and a temp hub cache: short name resolves to the models folder, then to the hub cache, a same-named folder in the working directory wins, a missing model gives the error that names `thetaspool pull <name>`
- [x] 1.4 Turn on `--mtp auto` for registry entries with an MTP file unless `--mtp` or `--draft 0` is given; verify with a unit test on the argument handling (reverted after 0.1.3: MTP is off by default; bare `--mtp` turns it on)
- [x] 1.5 Add `thetaspool list` (name, repo, GB, downloaded yes/no); verify with a unit test over a temp models folder and hub cache
- [x] 1.6 Document short names, `list` and `--version` in `docs/reference/cli.md`; verify every command in the new text runs as written

## 2. pull

- [x] 2.1 Fetch revision, file list, sizes and LFS SHA-256 values from the Hugging Face API through `curl`; verify with a unit test that parses a saved API response for each registry repo
- [x] 2.2 Check free disk space against the remaining bytes before downloading (statvfs / GetDiskFreeSpaceExW); verify with a unit test of the comparison and its error text
- [x] 2.3 Resolve `<models>` from `THETASPOOL_MODELS`, else `~/.thetaspool/models` (`%USERPROFILE%` on Windows); skip the download when the hub cache already has every file (D4); verify with unit tests on temp folders and env values
- [x] 2.4 Download each file with `curl -fL -C -` to `<models>/<name>/<file>.part`, check size and SHA-256, rename (D4); verify with a test against a local HTTP fixture, on Linux, macOS and Windows CI: fresh download, resume after a cut at half size, a corrupt file is deleted and reported, a second pull downloads no file
- [x] 2.5 Clear errors: `curl` not found, HTTP status with URL, unknown short name listing the known ones; verify with unit tests on each message
- [x] 2.6 Ask the user before downloading a real model, then run `thetaspool pull gpt-oss-20b` on the Mac and check that the file is in `~/.thetaspool/models/gpt-oss-20b/` and `thetaspool run gpt-oss-20b -p "hi" -n 16` gives output identical to the same file loaded from a folder
- [x] 2.7 Document `pull` in `docs/reference/cli.md`, and change "Get a model" in `docs/how-to/run-and-serve.md` to use `pull`, with `~/.thetaspool/models`, `THETASPOOL_MODELS` and how to delete a model (keep `hf download` as the alternative); verify the documented commands run as written

## 3. Release binaries and installers

- [x] 3.1 Add `.github/workflows/release.yml` (D1): 5 native targets, `--locked`, `--features cuda,vulkan` on Linux and Windows, archives with LICENSE and NOTICE, `SHA256SUMS`, tag-equals-Cargo-version check; verify with `workflow_dispatch` on a branch that uploads artifacts without making a release
- [x] 3.2 Add the `cuda,vulkan` combination to `just check` for Linux and Windows targets; verify `just check` passes locally
- [x] 3.3 Add `scripts/install.sh` (OS and CPU detection, checksum check, `~/.local/bin`, `$THETASPOOL_INSTALL_DIR`, PATH hint); verify with `shellcheck` and a CI job that installs from the 3.1 artifacts on Ubuntu and macOS, plus a test that a changed checksum stops it
- [x] 3.4 Add `scripts/install.ps1` (checksum check, `%LOCALAPPDATA%\Programs\thetaspool`, user PATH); verify with a Windows CI job that installs from the 3.1 artifacts and runs `thetaspool --version`, plus the changed-checksum test
- [x] 3.5 Check glibc: run the Linux x86_64 and aarch64 artifacts' `--version` and `inspect` in `ubuntu:22.04` and `debian:12` containers; verify all pass, else move the Linux jobs to an older image (done: Linux builds run on ubuntu-22.04 and ubuntu-22.04-arm, glibc 2.35)
- [x] 3.6 Add a weekly CI job that reads the Hugging Face metadata for every registry entry (no download) and fails if a file is missing or its size differs; verify it passes once
- [x] 3.7 Homebrew publishing (design D2.1). The tap repo `thetaplex/homebrew-tap` exists with a README only.
  - [x] 3.7.1 In `homebrew-tap`, add `.github/workflows/tests.yml` on `pull_request` to `main`:
    job `test`, matrix `macos-latest` and `ubuntu-latest`, steps `Homebrew/actions/setup-homebrew@adc387859055a3361ce97cd8b835d79563269a3f`,
    then for each changed `Formula/*.rb`: `brew audit --strict --online thetaplex/tap/<name>`,
    `brew install thetaplex/tap/<name>`, `brew test thetaplex/tap/<name>`; then job `tests` with
    `needs: test` and `if: always()` that fails unless `needs.test.result == 'success'` (one stable
    check name for the ruleset; done with `brew test-bot` as `brew tap-new` generates). Verify with `actionlint`, and with a PR that adds a formula with a
    wrong `sha256` (check fails) and one with no formula change (check passes, nothing to test)
  - [x] 3.7.2 Ask the user, then set the tap repo with `gh api`: squash merge only, `allow_auto_merge`,
    `delete_branch_on_merge`; ruleset "main" on the default branch: `pull_request` (0 approvals),
    `required_status_checks` [`tests`], `non_fast_forward`, `deletion`, no bypass. Verify a direct
    `git push` to `main` is rejected and the 3.7.1 test PRs show `tests` as required
  - [x] 3.7.3 The user creates the GitHub App (steps in the PR description): owner `thetaplex`, name
    `thetaplex-release`, no webhook, repository permissions Contents read/write and Pull requests
    read/write, installed on `homebrew-tap` only; then sets variable `RELEASE_APP_ID` and secret
    `RELEASE_APP_PRIVATE_KEY` on `thetaspool`. Verify with `gh variable list` and `gh secret list`
  - [x] 3.7.4 In `release.yml`, replace the step "Update Homebrew tap": a step
    `actions/create-github-app-token@acaece7d8da19e4b5d04e168913c70a76932682e # v3.5.0` with
    `if: vars.RELEASE_APP_ID != ''`, `owner: thetaplex`, `repositories: homebrew-tap`; then the
    update step, which skips with a message if the token is empty, fills the formula as now, clones
    the tap with the token, commits on branch `thetaspool-<version>` as `thetaplex-release[bot]`
    (email from `gh api /users/thetaplex-release%5Bbot%5D --jq .id`), force-pushes the branch,
    opens a PR only if none is open for that branch, and runs `gh pr merge --auto --squash`.
    No commit and no PR if the formula is unchanged. Remove `HOMEBREW_TAP_TOKEN` from the workflow
    and `packaging/README.md`. Verify with `actionlint`, and by running the step's script locally
    against a scratch clone of the tap twice for the same version (second run: no new PR, no error)
  - [x] 3.7.5 After the `v0.1.0` release: the tap PR opens, `tests` passes, GitHub merges it;
    then `brew install thetaplex/tap/thetaspool` installs the release binary (no Rust build) and
    `brew audit --strict thetaplex/tap/thetaspool` passes
- [x] 3.8 Write the winget manifest (`ThetaPlex.ThetaSpool`, portable zip); verify with `winget validate` and a local `winget install --manifest` in the Windows CI job (done: `winget validate` on AWS; `winget install --manifest` from the v0.1.0 release on a Windows 11 laptop, hash verified, `--version` 0.1.0; run on the laptop, not in a CI job. A manifest install is listed as `ARP\User\X64\ThetaPlex.ThetaSpool__DefaultSource`. Submission to `microsoft/winget-pkgs` is a separate step.)
- [x] 3.9 Write ADR 21 "Prebuilt binaries, a model registry and per-user services" (D1, D3, D4, D6); move build-from-source from the README to CONTRIBUTING.md; change the README install and quickstart to install, `pull`, `service install`; verify each README command runs as written (done for v0.1.0: `brew install`, `curl | sh` and `irm | iex` from the release; quickstart `pull`, `run qwen4`, `service install qwen4` and the `curl` request on macOS. `winget install ThetaPlex.ThetaSpool` works only after the winget-pkgs submission is accepted.)

## 4. Background service

- [x] 4.1 Add `src/service.rs` with the stored invocation (absolute binary path, absolute paths in arguments, copied `HF_*` and `THETASPOOL_*` variables) and the per-OS file generators (plist, systemd unit, task XML); verify with unit tests that compare generated files to expected text
- [x] 4.2 macOS: `install/start/stop/status/logs/uninstall` through `launchctl` (D6); verify by hand on the Mac with `gpt-oss-20b`: install, `/health` ok, kill -9 restarts it, stop frees the port, uninstall removes the plist
- [x] 4.3 Linux: the same through `systemctl --user` and `journalctl`; verify on an AWS c7gd.xlarge (ask before launching) with `gpt-oss-20b`: the same checks, plus logout and login with lingering off
- [x] 4.4 Windows: the same through `schtasks` with task XML (logon trigger, 5 restarts); verify on a Windows machine (ask the user which one) with the same checks, plus sign-out and sign-in
- [x] 4.5 `status` health check over `TcpStream` with a 2-second timeout, and the last log error line when the service is not running; verify with a unit test against a local listener that answers, one that hangs, and no listener
- [x] 4.6 Check that model resolution runs before anything is registered, and that reinstalling replaces the service; verify with unit tests on a temp home folder
- [x] 4.7 Document "Run ThetaSpool as a service" in `docs/how-to/run-and-serve.md` (including `loginctl enable-linger`) and `service` in `docs/reference/cli.md`; verify each command runs as written on the Mac

## 5. Integration checks

- [x] 5.1 Correctness: `just check` passes; `tests/synthetic.rs` CPU/GPU parity and batch == single still pass; greedy output of the release artifact equals a local `cargo build --release` for `run qwen4 -p "<fixed prompt>" -n 64` on the Mac
- [x] 5.2 Speed (target profile: Apple silicon M3 Pro, Qwen4-35B-A3B warm): 3 runs each of the release artifact and a local release build; medians of prompt and reply tok/s within 3%; record in `docs/reference/benchmarks/`
- [x] 5.3 Service speed: the same agent turn from `scripts/agent_bench.py` against the service and a hand-started `serve` on the Mac; time per turn within 3%
- [x] 5.4 End-to-end on a clean machine with no Rust: install script, `pull gpt-oss-20b`, `service install gpt-oss-20b`, `curl /v1/chat/completions`, in a fresh macOS user account and in a fresh Ubuntu 24.04 container (service step on the AWS host from 4.3) (done with the v0.1.0 release URLs: macOS with an empty HOME, and an Ubuntu 24.04 container (no systemd there, so the service part ran on AWS in 4.3); `gh attestation verify` passes for the macOS archive. Found and fixed: a Homebrew install stored the versioned Cellar path in the service file.)
- [x] 5.5 Update CHANGELOG (Added: binaries, installers, `pull`, `list`, `service`, `--version`); verify the entry links ADR 21

## Workflow follow-up

- Ask the user before pushing the `v0.1.0` tag. The tag publishes the first release.
- After the release, submit the winget manifest to `microsoft/winget-pkgs` (first submission is reviewed by hand).
- Archive the change after the release is verified.
