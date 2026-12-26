# Packaging

These files are templates with `@VERSION@` and `@SHA_<target>@` placeholders.
On a tagged release, `.github/workflows/release.yml` runs `scripts/update-homebrew-tap.sh`: it fills `homebrew/thetaspool.rb` from `SHA256SUMS` and opens a PR on `thetaplex/homebrew-tap` with auto-merge, using a token from the `thetaplex-release` GitHub App (`RELEASE_APP_ID`, `RELEASE_APP_PRIVATE_KEY`). The tap's checks decide whether it merges. Without the app settings, the step is skipped.
winget support is planned: the package is not in `microsoft/winget-pkgs` yet. To submit it, fill the same placeholders in `winget/` from the release's `SHA256SUMS`, validate with `winget validate`, and submit with `wingetcreate submit` after a release.
