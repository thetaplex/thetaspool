# Release ThetaSpool

How to cut a release, smoke test it on four machines, and publish it.

## Prerequisites

- Push rights to `thetaplex/thetaspool`.
- [`gh`](https://cli.github.com) installed and logged in: `gh auth login`.
- On each smoke machine, a model already on disk. The scripts never download one.
  - macOS: `gpt` (gpt-oss-20b) in `~/.thetaspool/models`. Get it with `thetaspool pull gpt` (12.1 GB).
  - Windows laptop (native): `gpt` in `%USERPROFILE%\.thetaspool\models`.
  - WSL: `gpt` in WSL's own `~/.thetaspool/models`. Do not use `/mnt/c`.
  - Any other folder works. Set `THETASPOOL_MODELS` to the folder that contains `gpt/`. On the Windows laptop: `$env:THETASPOOL_MODELS = "C:\Models"`.
  - Or pass the full `.gguf` path as `MODEL` (`-Model` on Windows) instead of the short name.
- No ThetaSpool service installed on the smoke machine:

  ```bash
  thetaspool service status
  ```

  The output must be `not installed`. If it shows an installed service, run `thetaspool service uninstall` first.
- Docker on the Mac, for the Linux container run.

## 1. Version PR

1. Create a branch: `git switch -c release/X.Y.Z`.
2. In `Cargo.toml`, set `version = "X.Y.Z"`. Use the final version. Release candidates use the same number.
3. Build once so `Cargo.lock` updates. The release workflow builds with `--locked`:

   ```bash
   cargo build --release
   ```

4. In `CHANGELOG.md`:
   - Rename `## [Unreleased]` entries to `## [X.Y.Z] - YYYY-MM-DD`. Add a new empty `## [Unreleased]` above it.
   - Add the compare link at the bottom: `[X.Y.Z]: https://github.com/thetaplex/thetaspool/compare/vPREV...vX.Y.Z`.
   - Point the `[Unreleased]` link to `compare/vX.Y.Z...HEAD`.
5. Commit `Cargo.toml`, `Cargo.lock` and `CHANGELOG.md`. Open the PR and merge it.
6. Note the merge commit: `git fetch origin && git rev-parse origin/main`.

## 2. Release candidate

1. Tag the merge commit:

   ```bash
   git tag -a vX.Y.Z-rc.1 -m vX.Y.Z-rc.1 <merge commit>
   git push origin vX.Y.Z-rc.1
   ```

2. Wait for the Release workflow:

   ```bash
   gh run list --workflow release.yml --limit 1
   gh run watch <run id>
   ```

3. Check the release is a pre-release:

   ```bash
   gh release view vX.Y.Z-rc.1 --json isPrerelease
   ```

   The field must be `"isPrerelease": true`.

4. Check no Homebrew tap PR was opened for the rc:

   ```bash
   gh pr list --repo thetaplex/homebrew-tap --state open
   ```

   The list must not show a ThetaSpool PR for `X.Y.Z-rc.1`.

## 3. Smoke tests

Run both scripts for the rc tag. Each machine prints one line per check, then a `SUMMARY` line. Exit code 0 means pass.

### macOS

```bash
scripts/smoke.sh vX.Y.Z-rc.1 gpt
```

### Linux container

Run from the repository root on the Mac. The container has no model, so `run`, `service` and `upgrade` print `SKIP`. This is expected.

```bash
docker run --rm -it -v "$PWD/scripts:/s:ro" ubuntu:24.04 bash -c 'apt-get update -qq && apt-get install -y -qq curl ca-certificates >/dev/null && /s/smoke.sh vX.Y.Z-rc.1'
```

### WSL

Inside WSL, from the repository checkout:

```bash
scripts/smoke.sh vX.Y.Z-rc.1 gpt
```

### Windows (native, PowerShell)

```powershell
powershell -ExecutionPolicy Bypass -File scripts\smoke.ps1 -Tag vX.Y.Z-rc.1 -Model gpt
```

winget support is planned. The `winget` check tests the manifests locally. It prints `SKIP` unless the setting is on. Once, in an admin shell, run:

```powershell
winget settings --enable LocalManifestFiles
```

### Read the output

- One line per check: `PASS <name>`, `FAIL <name>: <detail>` or `SKIP <name>: <reason>`.
- The last line is `SUMMARY <n> passed, <m> failed, <k> skipped`.
- Exit code 0 means no failures.

### Test a fix before any tag

Build the fix, then point the script at the local binary. `X.Y.Z` must be the version the build reports (`thetaspool --version`).

```bash
THETASPOOL_SMOKE_BIN=target/release/thetaspool scripts/smoke.sh vX.Y.Z gpt
```

PowerShell:

```powershell
$env:THETASPOOL_SMOKE_BIN = 'target\release\thetaspool.exe'
powershell -ExecutionPolicy Bypass -File scripts\smoke.ps1 -Tag vX.Y.Z -Model gpt
```

## 4. Gate

1. Run the four machines in section 3. Each must print `SUMMARY` with 0 failed.
2. `SKIP` lines listed in section 3 are fine. Any other `SKIP` is a problem.
3. All four pass: comment on the version PR with the four `SUMMARY` lines. Label each line with its machine.
4. Any `FAIL`:
   1. Fix it in a PR.
   2. Tag `vX.Y.Z-rc.2` on the fixed merge commit.
   3. Repeat from section 2.

## 5. Final release

1. Tag the same commit as the last rc:

   ```bash
   git tag -a vX.Y.Z -m vX.Y.Z <same commit as the last rc>
   git push origin vX.Y.Z
   ```

2. Wait for the Release workflow (same commands as section 2).
3. Check the Homebrew tap PR merged by itself:

   ```bash
   gh pr list --repo thetaplex/homebrew-tap --state all --limit 5
   ```

   The ThetaSpool PR for `X.Y.Z` must show `MERGED`. If it stays open, check its checks with `gh pr checks <number> --repo thetaplex/homebrew-tap`.

The release `vX.Y.0` also starts the [release benchmark](../reference/benchmarks/release-benchmark.md).
It opens a pull request with the results. Before that, you can run it on a candidate:
[set up and run the release benchmark](set-up-release-benchmarks.md).

## 6. After release

1. On the Mac, check the Homebrew install:

   ```bash
   brew upgrade thetaspool && brew test thetaspool && thetaspool --version
   ```

2. If you run the service from Homebrew, check it:

   ```bash
   thetaspool service status
   ```

3. Winget (planned, `winget install` does not work until Microsoft accepts the first PR):
   1. Fill the manifests in `packaging/winget/` with the new version and the hashes from the release's `SHA256SUMS`. See `packaging/README.md`.
   2. Validate: `winget validate <manifest folder>`.
   3. Open the PR to `microsoft/winget-pkgs` from the `thetaplex` fork. `packaging/README.md` covers the submit step.

4. Any failure in steps 1 to 3 means a patch release. Start again at section 1 with `X.Y.(Z+1)`.
