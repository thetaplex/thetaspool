# Design

## Context

See proposal.md for the motivation. Current state that shapes the approach:

- `gguf::resolve` already accepts a folder, a `.gguf` file, or `owner/repo[:QUANT]` from the
  Hugging Face hub cache (`$HF_HUB_CACHE`, `$HF_HOME/hub`, `~/.cache/huggingface/hub`). It
  reads `refs/main` to find the snapshot, and it skips `mtp-*` companion files.
- `--mtp auto` already finds an `mtp-*.gguf` next to the model.
- The CLI parses its own arguments (no clap); `--version` does not exist.
- The Cargo dependencies are small (no HTTP client, no TLS). The server is hand-written.
- `cuda` and `vulkan` features load their libraries at run time (ADR 7, ADR 17).
  `cargo check --features cuda,vulkan --target x86_64-unknown-linux-gnu` passes today, so one
  Linux or Windows binary can carry both.
- Kernels pick SIMD at run time, so a generic `x86_64` / `aarch64` build loses no speed.
- On the CPU the trunk is locked or, if the lock fails, copied (ADR 19), so a low
  memory-lock limit under a service manager does not break `serve`.

## Goals / Non-Goals

**Goals:**

- A user with no Rust toolchain gets from nothing to a running server in 3 commands:
  install, `thetaspool pull qwen4`, `thetaspool service install qwen4`.
- No new Rust dependencies.
- No change to the engine or to the speed of the engine.

**Non-Goals:**

- A GUI or tray app.
- macOS notarization and Windows Authenticode signing (see Risks).
- Automatic updates. Users update with their installer (`brew upgrade`, `winget upgrade`, rerun the script).
- System-wide services, or more than one service per user.
- Linux packages (`.deb`, `.rpm`) and Intel Mac binaries.

## Decisions

### D1. Release build in GitHub Actions on native runners

`release.yml` runs on a `v*` tag, with a matrix of native runners: `macos-latest` (arm64),
`ubuntu-latest`, `ubuntu-24.04-arm`, `windows-latest` and `windows-11-arm`. Each runner runs
`cargo build --release --locked` (Linux and Windows with `--features cuda,vulkan`), packs
`tar.gz` (macOS, Linux) or `zip` (Windows) with LICENSE and NOTICE, and uploads it. A final
job writes `SHA256SUMS` and creates the GitHub release with `gh release create`.

- *Alternative: cross-compile everything from Linux (`cross`, `cargo-zigbuild`).* Rejected:
  Metal needs the macOS SDK, and the MSVC targets need Windows. Native runners exist for
  every target.
- *Alternative: `cargo-dist`.* Rejected: it generates and owns workflows and installers. That is
  a lot of tooling for 5 targets and two scripts. Reconsider if the number of targets grows.

Linux glibc: the build uses `ubuntu-latest`. If that needs a glibc newer than the target
distributions have, the Linux jobs move to an older runner image. A release task checks this.

`--version` prints `thetaspool <CARGO_PKG_VERSION>`. The workflow fails if the tag differs
from `Cargo.toml`'s version.

### D2. Installers

- **Homebrew:** a formula in the new `thetaplex/homebrew-tap` repo. It downloads the release
  archive for the platform and checks its SHA-256 (a binary formula, not a build from source). After it
  publishes, the release workflow commits the new version and checksums to the tap.
- **Shell script** (`scripts/install.sh`, served from the release assets): detects the OS and
  CPU, downloads the archive and `SHA256SUMS`, verifies the checksum, and installs to
  `~/.local/bin` (or `$THETASPOOL_INSTALL_DIR`). It prints a PATH hint if that folder is not
  on the PATH. It needs only `curl`, `tar` and `shasum`/`sha256sum`.
- **PowerShell script** (`scripts/install.ps1`): the same steps with `Invoke-WebRequest` and
  `Get-FileHash`. It installs to `%LOCALAPPDATA%\Programs\thetaspool` and adds that folder to the user PATH.
- **winget:** a manifest for `ThetaPlex.ThetaSpool` (portable installer type, zip), submitted
  to `microsoft/winget-pkgs` for each release with `wingetcreate`. The first submission is
  manual, because it needs review.

### D2.1 Homebrew publishing uses an org-owned GitHub App and a PR to the tap

**Why:** the release workflow must write to a second repo, and the built-in `GITHUB_TOKEN` cannot.
The credential for that write must belong to `thetaplex`, not to a person, so that it continues
to work when a person's account or role changes.

**Goals:** a tagged release updates the tap with no manual step; the credential is org-owned
and limited to the tap; a formula that fails `brew audit` or `brew install` never reaches users.
**Non-goals:** homebrew-core (see below); bottles; signed commits.
**Anti-goal:** a credential that a person must renew or that stops working when they leave.

**Approaches considered**

| Approach | Result |
|---|---|
| Formula in `thetaspool` itself, pushed with `GITHUB_TOKEN` | Rejected. No credential, but users need a 2-command install with a URL, and a protected `main` blocks the push. |
| Separate tap, deploy key on the tap repo | Rejected. Org-owned, but the key never expires, has full git write (any branch, force-push) and no API access, so it cannot open a PR. |
| Separate tap, personal fine-grained token | Rejected. Belongs to a person (the anti-goal). |
| **Separate tap, GitHub App owned by `thetaplex`** | **Chosen.** Each run gets a token that is valid for 1 hour, limited to the tap and to the permissions below. |

**Design**

```
tag vX.Y.Z
  thetaspool release.yml
    build, test, publish the GitHub release
    tap job: app token -> branch thetaspool-X.Y.Z -> Formula/thetaspool.rb -> PR -> enable auto-merge
  homebrew-tap tests.yml (on the PR)
    macos-latest, ubuntu-latest: brew audit --strict, brew install, brew test
  checks pass -> GitHub merges -> users get it with brew upgrade
```

- **App** `thetaplex-release`, owned by the `thetaplex` org. Repository permissions: Contents
  read and write, Pull requests read and write (Metadata read is mandatory). No other
  permissions, no webhook. Installed on `thetaplex/homebrew-tap` only.
- **`thetaspool` settings:** variable `RELEASE_APP_ID`, secret `RELEASE_APP_PRIVATE_KEY`.
- **Tap job in `release.yml`:** gets a token with `actions/create-github-app-token` (pinned to
  a commit SHA), `owner: thetaplex`, `repositories: homebrew-tap`. It pushes branch
  `thetaspool-X.Y.Z` with one commit as `thetaplex-release[bot]`, opens a PR, and runs
  `gh pr merge --auto --squash`. If the variable or the secret is not set, it prints a
  message and skips, as now.
- **`homebrew-tap` repo:**
  - `.github/workflows/tests.yml` on `pull_request`: on `macos-latest` and `ubuntu-latest`, the
    `brew test-bot` steps that `brew tap-new` generates (tap syntax, then audit, install and
    `brew test` of each changed formula), then one `tests` job that passes only if both passed.
    The formula's `test do` block runs `thetaspool --version` and checks the version.
  - Settings: auto-merge allowed; delete head branches after merge.
  - Ruleset on `main`: changes only through a PR, required check `tests`, no force-push,
    no deletion. No required approvals, so the bot PR can merge on its own.
- **Formula shape:** no `version` line (Homebrew reads it from the URL). Intel Macs have no
  release build, but Homebrew loads a formula for every OS and CPU, so `on_intel` repeats the
  Apple silicon URL and `depends_on arch: :arm64` stops the install there.
- **Script:** the tap step runs `scripts/update-homebrew-tap.sh VERSION SHA256SUMS`, so it can
  be run and tested outside Actions.
- **Removed:** `HOMEBREW_TAP_TOKEN`, from the workflow and the docs.
- **If the checks fail:** the PR stays open and Homebrew users stay on the previous version.
  The failed check is the alert; fix the formula template and release a patch, or fix the PR by hand.

**Later:** when ThetaSpool meets the homebrew-core rules, submit a source formula there.
Homebrew's bots then update it, and the tap and the app can be retired.

**Left to the builder:** commit and PR text; the bot's git author email
(`<app-user-id>+thetaplex-release[bot]@users.noreply.github.com`); runner versions.

### D3. Model registry is a table in the binary

`src/registry.rs` holds a `const` table: short name, repo, file pattern (the same as
`:QUANT`), optional MTP file name, and download size. Three entries:

| Short name | Repo | Files | MTP |
|---|---|---|---|
| `qwen4` | `ggml-org/Qwen4-35B-A3B-GGUF` | `Qwen4-35B-A3B-Q4_K_M-*` | `mtp-Qwen4-35B-A3B-Q8_0.gguf` |
| `qwen3.8-flash-next` | `bartowski/Qwen3.8-Flash-Next-GGUF` | `*Q4_K_M*` | none |
| `gpt-oss-20b` | `ggml-org/gpt-oss-20b-GGUF` | `gpt-oss-20b-MXFP4.gguf` | none |

- *Alternative: a registry file fetched from the network.* Rejected: a model is only "tested"
  for the engine version that tested it, so the table belongs to the release.

### D4. pull writes plain folders under ~/.thetaspool/models through curl

The models folder `<models>` is `$THETASPOOL_MODELS`, else `~/.thetaspool/models`
(`%USERPROFILE%\.thetaspool\models` on Windows). Each model gets `<models>/<short-name>/` with
its files under their Hugging Face names. This is the layout that `hf download --local-dir` makes, and
the existing folder lookup already reads it.

`pull` first checks the Hugging Face cache for the repo (the existing `owner/repo:QUANT`
lookup). If every file is there, it reports that path and stops. Otherwise it asks the Hugging Face API
(`/api/models/<repo>/revision/main`) for the commit hash and the file list, with each file's
size and LFS SHA-256. Then for each file it:

1. runs `curl -fL -C - -o <models>/<name>/<file>.part https://huggingface.co/<repo>/resolve/<rev>/<file>`
   (curl resumes and shows progress),
2. checks the size and SHA-256, deletes the `.part` file on a mismatch,
3. renames it to `<file>`.

A file without `.part` is complete, so a second `pull` only compares sizes, with no hashing. The
folder is not shared with other tools, which is why no symlinks or snapshots are needed.
`HF_TOKEN` is passed as a header when set. The tested repos are public, so no token is needed.

The disk check uses `statvfs` (Unix) or `GetDiskFreeSpaceExW` (Windows) on the models folder.

- *Alternative: the Hugging Face cache layout (`blobs/`, `snapshots/`, `refs/`).* Rejected:
  it needs symlinks with Windows fallbacks, and it hides 33–120 GB in a cache folder that users
  do not look in. Reading that cache (above) gets the only benefit, no second download.

- *Alternative: a Rust HTTP client (`ureq` + `rustls`).* Rejected: about 30 new crates, for a
  task that `curl` already does well, with resume and progress. `curl` ships with macOS,
  Windows 10 1803+ (`curl.exe`) and the common Linux distributions. If `curl` is not found,
  `pull` stops with an error that names it.
- *Alternative: run `hf download`.* Rejected: it needs Python, which is the dependency this
  change removes.

### D5. Short names resolve before Hugging Face repos

In `gguf::resolve`, an existing file or folder still wins. Next comes a registry short name:
`<models>/<name>/` if it holds the complete model, else the registry's `owner/repo:QUANT` in
the Hugging Face cache. If neither has it, the error names `thetaspool pull <name>`. `open_model` sets `--mtp auto` for a
registry entry with an MTP file, unless `--mtp` or `--draft 0` is given.

### D6. Service per OS, generated from one argument list

`thetaspool service install <model> [args]` first resolves the model (D5), so errors show
before anything is registered. It stores the absolute path of the running binary
(`std::env::current_exe`) and the arguments. The arguments are the user's own, with the model
as given. Paths are made absolute, so the service does not depend on the working directory.

| OS | Mechanism | File | Control | Logs |
|---|---|---|---|---|
| macOS | launchd agent, `RunAtLoad`, `KeepAlive.SuccessfulExit=false` | `~/Library/LaunchAgents/dev.thetaplex.thetaspool.plist` | `launchctl bootstrap/bootout/kickstart gui/<uid>` | `~/Library/Logs/thetaspool/serve.log` |
| Linux | systemd user unit, `Restart=on-failure`, `StartLimitBurst=5`, `StartLimitIntervalSec=60` | `~/.config/systemd/user/thetaspool.service` | `systemctl --user` | `journalctl --user -u thetaspool` |
| Windows | Task Scheduler task at logon that runs `service run` (supervisor: restarts `serve`, 5 failures in 60 s) | task `\ThetaPlex\ThetaSpool` | `schtasks /Run`, `/End`, `/Delete`, `/Query` | `%LOCALAPPDATA%\thetaspool\serve.log` |

On macOS, the agent runs in the user's GUI session, so it can use Metal. The plist copies
`HF_HOME`, `HF_HUB_CACHE` and `THETASPOOL_*` (which includes `THETASPOOL_MODELS`) from the install environment into
`EnvironmentVariables`. The systemd unit and the task get the same variables.

`status` reads the service manager's state and PID, and calls `GET /health` on the stored
host and port with a 2-second timeout over a plain `TcpStream`, so no HTTP client is needed.

On Linux and Windows, the crash-restart limit (5 in 60 s) prevents a restart loop when the model
files are gone or the port is taken. launchd has no such limit: on macOS the agent tries again every
10 s (`ThrottleInterval`), which costs little because a failed start exits fast. `status` shows the
last error line from the log.

- *Alternative: a real Windows service (SCM).* Rejected: it needs administrator rights to
  install, the `windows-service` crate, and it runs in session 0 without the user's profile
  or HF cache. A logon task runs as the user with their environment.
- *Alternative: `serve --daemon` (fork and detach ourselves).* Rejected: there is no start at
  login and no restart after a crash, and Windows has no fork. Service managers already do this.
- *Alternative: systemd system unit with `loginctl enable-linger`.* Not the default: starting at
  boot without a login is a server use case. The how-to describes `loginctl enable-linger` for
  users who want it.

### D7. Docs and ADR

ADR 21, "Prebuilt binaries, a model registry and per-user services", records D1, D3, D4 and D6.
Following Diátaxis:

- README install and quickstart change to the 3 commands. Build from source moves to `CONTRIBUTING.md`.
- How-to: a new section "Run ThetaSpool as a service" in `docs/how-to/run-and-serve.md`.
- Reference: `docs/reference/cli.md` gains `pull`, `list`, `service` and `--version`.

## Risks / Trade-offs

- [Unsigned macOS binary] → Homebrew and `curl` downloads do not set the quarantine flag, so
  Gatekeeper does not block them. A browser download of the archive does set it. The README
  install section names only brew and the script. Notarization is a later change if users download by browser.
- [Unsigned Windows binary: SmartScreen and Defender warnings] → winget and the PowerShell
  script do not trigger SmartScreen. The winget review runs its own scans. Signing is a later
  change.
- [Linux glibc too new for older distributions] → a release task runs the binary on
  Ubuntu 22.04 and Debian 12. If it fails, build on an older image.
- [Hugging Face API or file names change] → `pull` fails with the HTTP status and the URL. The
  registry entries are covered by a CI check that only reads metadata (task 3.6).
- [Large downloads fail midway] → curl resumes with `-C -`, and every file is checked against
  its SHA-256 before the `.part` suffix is removed.
- [A user moves the models folder after `service install`] → the service keeps the
  `THETASPOOL_MODELS` value from install time. The how-to says to run `service install` again
  after a move.
- [The service starts at login on an 8 GB laptop and takes memory the user wants] → the
  service is opt-in, and `service stop` / `uninstall` are documented. Expert memory is still
  sized from the memory free at start.

## Migration Plan

Nothing to migrate. Source builds and `--local-dir` folders keep working. Models already in the
hub cache from `hf download` are found by `pull` and by short names. Rollback: delete the
GitHub release and the tap commit. The binary keeps state only in `~/.thetaspool/models`
(delete it to remove downloaded models) and in the service files, which `service uninstall` removes.
