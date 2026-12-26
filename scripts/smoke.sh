#!/usr/bin/env bash
# Smoke test one ThetaSpool release tag on a real machine (macOS, Linux, WSL).
#
# Usage: [THETASPOOL_SMOKE_BIN=/path/to/thetaspool] scripts/smoke.sh TAG [MODEL]
#   TAG    release tag, e.g. v0.1.2 or v0.1.3-rc.1
#   MODEL  model already on this machine (short name or path). Never downloaded.
#   THETASPOOL_SMOKE_BIN  test this local binary instead of the TAG's release.
#          Copied in place of the install script for install and the upgrade's
#          new step. TAG must be the version the local build reports (e.g. v0.1.2).
#
# Prints one PASS, FAIL or SKIP line per check, then a SUMMARY line.
# Exit 1 if any check fails, else 0. Never touches the user's own thetaspool
# or service: a service found already installed makes the service checks FAIL.
set -u

# Stderr lines ThetaSpool itself prints while `run` works (checked by stderr-clean).
# Sources are the eprintln! calls reachable from `run` in src/main.rs.
ALLOW=(
  "error: "                 # src/main.rs:93 die(); only on a failed run
  "backend: "               # src/main.rs:624, 629 open_model
  "trunk copy failed "      # src/main.rs:590 open_model
  "trunk lock failed "      # src/main.rs:592 open_model
  "trunk not kept in RAM"   # src/main.rs:595 open_model
  "loaded in "              # src/main.rs:677 run
  "first token "            # src/main.rs first_line, run
  "prefill "                # src/main.rs:755 run
  "drafts accepted "        # src/main.rs:747 run (only with MTP)
  "cuda: "                  # src/cuda/mod.rs:354, 425 (builds with --features cuda)
  "vulkan: "                # src/vulkan/mod.rs:122, 612 (builds with --features vulkan)
)
# Not allowed on purpose: THETASPOOL_PROFILE output (src/main.rs:771, 776, 780).
# It needs an env var, so it fails stderr-clean when that var is set.

PASSED=0
FAILED=0
SKIPPED=0
pass() { PASSED=$((PASSED + 1)); echo "PASS $1"; }
fail() { FAILED=$((FAILED + 1)); echo "FAIL $1: $2"; }
skip() { SKIPPED=$((SKIPPED + 1)); echo "SKIP $1: $2"; }

usage() {
  echo "usage: [THETASPOOL_SMOKE_BIN=/path/to/thetaspool] scripts/smoke.sh TAG [MODEL]" >&2
  exit 2
}

TAG="${1:-}"
MODEL="${2:-}"
[ -n "$TAG" ] || usage
if ! printf '%s\n' "$TAG" | grep -Eq '^v[0-9]+\.[0-9]+\.[0-9]+(-rc\.[0-9]+)?$'; then
  echo "error: TAG must look like v0.1.2 or v0.1.3-rc.1" >&2
  exit 2
fi
VER="${TAG#v}"
LOCAL_BIN="${THETASPOOL_SMOKE_BIN:-}"
if [ -n "$LOCAL_BIN" ] && [ ! -f "$LOCAL_BIN" ]; then
  echo "error: THETASPOOL_SMOKE_BIN is not a file: $LOCAL_BIN" >&2
  exit 2
fi
if [ -n "$LOCAL_BIN" ]; then
  echo "NOTE using local binary $LOCAL_BIN"
fi
# An rc build reports the final version (Cargo.toml is not changed for rc tags).
BASE_VER="${VER%%-rc.*}"
REPO="https://github.com/thetaplex/thetaspool"
PORT=8080
PROMPT="Explain SSD wear levelling in two sentences."

WORK="$(mktemp -d)" || { echo "error: mktemp failed" >&2; exit 2; }
BIN_DIR="$WORK/bin"
BIN="$BIN_DIR/thetaspool"
# launchd and systemd store the resolved path (/var -> /private/var on macOS).
REAL_BIN="$(cd -P "$WORK" && pwd -P)/bin/thetaspool"
SERVICE_OWNED=0

# Removes the service by hand when `service uninstall` cannot run.
force_remove_service() {
  if [ "$(uname -s)" = Darwin ]; then
    launchctl bootout "gui/$(id -u)/dev.thetaplex.thetaspool" >/dev/null 2>&1
  else
    systemctl --user disable --now thetaspool >/dev/null 2>&1
  fi
  rm -f "$(definition_path)"
  if [ "$(uname -s)" != Darwin ]; then
    systemctl --user daemon-reload >/dev/null 2>&1
  fi
}

cleanup() {
  if [ "$SERVICE_OWNED" = 1 ]; then
    if [ -x "$BIN" ]; then
      "$BIN" service stop >/dev/null 2>&1
      "$BIN" service uninstall >/dev/null 2>&1
    fi
    # Still defined: uninstall failed or the binary is gone. Remove it by hand.
    if [ -e "$(definition_path)" ] || [ ! -x "$BIN" ]; then
      force_remove_service
    fi
    if [ -e "$(definition_path)" ]; then
      echo "warning: service definition still present: $(definition_path)" >&2
    fi
  fi
  rm -rf "$WORK"
}
trap cleanup EXIT
trap 'exit 130' INT TERM

last_line() { tail -n 1 "$1" 2>/dev/null; }

# Installs the TAG $1 build into $BIN_DIR: the local binary when set, else the
# release's install script. Sets INSTALL_WHY on failure.
install_tag() {
  if [ -n "$LOCAL_BIN" ]; then
    mkdir -p "$BIN_DIR"
    # Copy to a new name, then rename: replacing a running file in place is killed on macOS.
    if cp "$LOCAL_BIN" "$BIN.tmp.$$" && chmod 755 "$BIN.tmp.$$" && mv -f "$BIN.tmp.$$" "$BIN"; then
      return 0
    fi
    rm -f "$BIN.tmp.$$"
    INSTALL_WHY="cannot copy $LOCAL_BIN to $BIN"
    return 1
  fi
  install_release "$1"
}

# Installs release $1 into $BIN_DIR with the release's install script.
# Sets INSTALL_WHY on failure.
install_release() {
  local t="$1"
  mkdir -p "$BIN_DIR"
  if ! curl -fsSL "$REPO/releases/download/$t/install.sh" -o "$WORK/install.sh" 2>/dev/null; then
    INSTALL_WHY="cannot download $REPO/releases/download/$t/install.sh"
  elif ! THETASPOOL_DOWNLOAD_URL="$REPO/releases/download/$t" THETASPOOL_INSTALL_DIR="$BIN_DIR" \
      sh "$WORK/install.sh" >"$WORK/install.out" 2>&1; then
    INSTALL_WHY="install.sh exited non-zero: $(last_line "$WORK/install.out")"
  elif [ ! -x "$BIN" ]; then
    INSTALL_WHY="no executable at $BIN"
  else
    return 0
  fi
  return 1
}

# Service manager check. Sets MANAGER_WHY when there is none.
MANAGER_WHY=""
case "$(uname -s)" in
  Darwin)
    command -v launchctl >/dev/null 2>&1 || MANAGER_WHY="launchctl not found" ;;
  Linux)
    systemctl --user show -p LoadState thetaspool >/dev/null 2>&1 \
      || MANAGER_WHY="systemctl --user does not work here" ;;
  *)
    MANAGER_WHY="no service manager for this OS" ;;
esac

# Where the service definition lives on this OS.
definition_path() {
  if [ "$(uname -s)" = Darwin ]; then
    echo "$HOME/Library/LaunchAgents/dev.thetaplex.thetaspool.plist"
  else
    echo "${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user/thetaspool.service"
  fi
}

# Exit 0 when `service status` says installed.
service_installed() {
  "$BIN" service status 2>&1 | grep -q '^installed: yes'
}

# Exit 0 when `service status` says running and health is ok.
is_running() {
  local st
  st="$("$BIN" service status 2>&1)"
  printf '%s\n' "$st" | grep -qx 'state: running' && printf '%s\n' "$st" | grep -qx 'health: ok'
}

# Polls up to 120 s for running and healthy.
wait_running() {
  local i=0
  while [ "$i" -lt 60 ]; do
    is_running && return 0
    sleep 2
    i=$((i + 1))
  done
  return 1
}

# POSTs one short chat completion; needs a non-empty reply.
# Sets CHAT_RESP to the raw response. gpt-oss reasons before it answers, so the budget is 128 tokens.
chat_ok() {
  CHAT_RESP="$(curl -sS --max-time 120 "http://127.0.0.1:$PORT/v1/chat/completions" \
    -H 'Content-Type: application/json' \
    -d '{"messages":[{"role":"user","content":"Say hello."}],"max_tokens":128}' 2>&1)" \
    || return 1
  printf '%s' "$CHAT_RESP" | grep -Eq '"content" ?: ?"[^"]'
}

# Stops and uninstalls the service, then checks it is gone. Sets TEAR_WHY on failure.
teardown() {
  "$BIN" service stop >/dev/null 2>&1
  if ! "$BIN" service uninstall >"$WORK/uninstall.out" 2>&1; then
    TEAR_WHY="service uninstall failed: $(last_line "$WORK/uninstall.out")"
    return 1
  fi
  SERVICE_OWNED=0
  if ! "$BIN" service status 2>&1 | grep -qx 'not installed'; then
    TEAR_WHY="status after uninstall is not 'not installed'"
    return 1
  fi
  return 0
}

# Newest final release older than $1, from the GitHub API. Empty if none.
previous_release() {
  local tags t first best
  tags="$(curl -fsSL "https://api.github.com/repos/thetaplex/thetaspool/releases?per_page=100" 2>/dev/null \
    | awk -F'"' '
        /"tag_name"/ { tag = $4 }
        /"prerelease"/ { if ($0 ~ /true/) pre = 1; else pre = 0 }
        /"prerelease"/ { if (!pre && tag !~ /-/) print tag }')" || return 1
  best=""
  for t in $tags; do
    [ "$t" = "$1" ] && continue
    first="$(printf '%s\n%s\n' "$t" "$1" | sort -V | head -n 1)"
    [ "$first" = "$t" ] || continue
    if [ -z "$best" ] || [ "$(printf '%s\n%s\n' "$t" "$best" | sort -V | tail -n 1)" = "$t" ]; then
      best="$t"
    fi
  done
  printf '%s' "$best"
}

# --- install ---------------------------------------------------------------
INSTALL_WHY=""
HAVE_BIN=0
if install_tag "$TAG"; then
  pass install
  HAVE_BIN=1
else
  fail install "$INSTALL_WHY"
fi

# --- version, help, list ---------------------------------------------------
if [ "$HAVE_BIN" = 1 ]; then
  got="$("$BIN" --version 2>/dev/null)"
  rc=$?
  if [ "$rc" -ne 0 ]; then
    fail version "exit $rc"
  elif [ "$got" = "thetaspool $BASE_VER" ]; then
    pass version
  else
    fail version "expected 'thetaspool $BASE_VER', got '$got'"
  fi

  out="$("$BIN" --help 2>/dev/null)"
  rc=$?
  if [ "$rc" -ne 0 ]; then
    fail help "exit $rc"
  else
    case "$out" in
      usage:*) pass help ;;
      *) fail help "stdout does not start with 'usage:'" ;;
    esac
  fi

  "$BIN" list >/dev/null 2>"$WORK/list.err"
  rc=$?
  if [ "$rc" -eq 0 ]; then
    pass list
  else
    fail list "exit $rc: $(last_line "$WORK/list.err")"
  fi
else
  for c in version help list; do skip "$c" "install failed"; done
fi

# --- run and stderr-clean --------------------------------------------------
RUN_CMD="$BIN run MODEL -p \"$PROMPT\" -n 32"
if [ "$HAVE_BIN" != 1 ]; then
  skip run "install failed"
  skip stderr-clean "install failed"
elif [ -z "$MODEL" ]; then
  skip run "no MODEL given; would run: $RUN_CMD"
  skip stderr-clean "no MODEL given"
else
  "$BIN" run "$MODEL" -p "$PROMPT" -n 32 >"$WORK/run.out" 2>"$WORK/run.err"
  rc=$?
  run_ok=1
  if [ "$rc" -ne 0 ]; then
    fail run "exit $rc: $(last_line "$WORK/run.err")"
    run_ok=0
  elif [ ! -s "$WORK/run.out" ]; then
    fail run "stdout is empty"
    run_ok=0
  elif [ "$(tail -c 1 "$WORK/run.out"; printf x)" != "$(printf '\nx')" ]; then
    fail run "stdout does not end with a line break"
    run_ok=0
  else
    pass run
  fi

  if [ "$run_ok" = 0 ]; then
    skip stderr-clean "run failed"
  else
    : >"$WORK/unexpected"
    n=0
    while IFS= read -r line || [ -n "$line" ]; do
      [ -z "$line" ] && continue
      ok=0
      for p in "${ALLOW[@]}"; do
        case "$line" in
          "$p"*) ok=1; break ;;
        esac
      done
      if [ "$ok" = 0 ]; then
        n=$((n + 1))
        printf '%s\n' "$line" >>"$WORK/unexpected"
      fi
    done <"$WORK/run.err"
    if [ "$n" -eq 0 ]; then
      pass stderr-clean
    else
      fail stderr-clean "$n stderr line(s) not on the allowlist, shown below"
      while IFS= read -r line; do
        echo "    stderr: $line"
      done <"$WORK/unexpected"
    fi
  fi
fi

# --- service ---------------------------------------------------------------
# Runs install, start, health, chat, stop. Sets WHY on failure. Caller runs teardown.
service_steps() {
  SERVICE_OWNED=1
  if ! "$BIN" service install "$MODEL" >"$WORK/svc.out" 2>&1; then
    WHY="service install failed: $(last_line "$WORK/svc.out")"; return 1
  fi
  if ! is_running; then
    if ! "$BIN" service start >"$WORK/svc.out" 2>&1; then
      WHY="service start failed: $(last_line "$WORK/svc.out")"; return 1
    fi
  fi
  if ! wait_running; then
    WHY="not running and healthy after 120 s: $("$BIN" service status 2>&1 | tr '\n' ' ')"; return 1
  fi
  if ! chat_ok; then
    WHY="no non-empty content from POST http://127.0.0.1:$PORT/v1/chat/completions: $(printf '%s' "$CHAT_RESP" | head -c 300)"; return 1
  fi
  if ! "$BIN" service stop >"$WORK/svc.out" 2>&1; then
    WHY="service stop failed: $(last_line "$WORK/svc.out")"; return 1
  fi
  return 0
}

if [ "$HAVE_BIN" != 1 ]; then
  skip service "install failed"
  skip upgrade "install failed"
elif [ -n "$MANAGER_WHY" ]; then
  skip service "$MANAGER_WHY"
  skip upgrade "$MANAGER_WHY"
elif service_installed; then
  fail service "existing service installed, refusing to touch it"
  fail upgrade "existing service installed, refusing to touch it"
elif [ -z "$MODEL" ]; then
  skip service "no MODEL given"
  skip upgrade "no MODEL given"
else
  WHY=""
  TEAR_WHY=""
  service_steps
  steps_rc=$?
  teardown
  tear_rc=$?
  if [ "$steps_rc" -ne 0 ]; then
    fail service "$WHY"
  elif [ "$tear_rc" -ne 0 ]; then
    fail service "$TEAR_WHY"
  else
    pass service
  fi

  # --- upgrade -------------------------------------------------------------
  # Previous final release -> service -> this tag installed over it -> restart.
  PREV="$(previous_release "$TAG")"
  if [ -z "$PREV" ]; then
    skip upgrade "no previous final release found (none older than $TAG, or GitHub API unreachable)"
  else
    PREV_VER="${PREV#v}"
    upgrade_steps() {
      SERVICE_OWNED=1
      if ! install_release "$PREV"; then WHY="install of $PREV failed: $INSTALL_WHY"; return 1; fi
      if [ "$("$BIN" --version 2>/dev/null)" != "thetaspool $PREV_VER" ]; then
        WHY="installed $PREV is not version $PREV_VER"; return 1
      fi
      if ! "$BIN" service install "$MODEL" >"$WORK/svc.out" 2>&1; then
        WHY="service install of $PREV failed: $(last_line "$WORK/svc.out")"; return 1
      fi
      if ! wait_running; then WHY="service did not run $PREV within 120 s"; return 1; fi

      # Stop before replacing the binary, then start the new one.
      if ! "$BIN" service stop >"$WORK/svc.out" 2>&1; then
        WHY="service stop before the upgrade failed: $(last_line "$WORK/svc.out")"; return 1
      fi
      if ! install_tag "$TAG"; then WHY="install of $TAG over $PREV failed: $INSTALL_WHY"; return 1; fi
      if ! "$BIN" service start >"$WORK/svc.out" 2>&1; then
        WHY="service start after the upgrade failed: $(last_line "$WORK/svc.out")"; return 1
      fi
      if ! wait_running; then WHY="service did not run $TAG within 120 s"; return 1; fi
      if [ "$("$BIN" --version 2>/dev/null)" != "thetaspool $BASE_VER" ]; then
        WHY="installed binary is not thetaspool $BASE_VER"; return 1
      fi

      def="$(definition_path)"
      if [ ! -f "$def" ]; then
        WHY="service definition not found at $def"; return 1
      fi
      if ! grep -qF -e "$BIN" -e "$REAL_BIN" "$def"; then
        WHY="service definition does not point at $BIN"; return 1
      fi
      if grep -Eq '/v?[0-9]+\.[0-9]+\.[0-9]+' "$def"; then
        WHY="service definition points into a versioned folder"; return 1
      fi
      return 0
    }

    WHY=""
    TEAR_WHY=""
    upgrade_steps
    steps_rc=$?
    teardown
    tear_rc=$?
    if [ "$steps_rc" -ne 0 ]; then
      fail upgrade "$WHY"
    elif [ "$tear_rc" -ne 0 ]; then
      fail upgrade "$TEAR_WHY"
    else
      pass upgrade
    fi
  fi
fi

echo "SUMMARY $PASSED passed, $FAILED failed, $SKIPPED skipped"
[ "$FAILED" -eq 0 ]
