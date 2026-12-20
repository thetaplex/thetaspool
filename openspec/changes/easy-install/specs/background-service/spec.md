# Spec Delta

## Purpose

Defines how `thetaspool serve` runs as a per-user background service on macOS, Linux and
Windows, and the commands that install, control and inspect it.

## ADDED Requirements

### Requirement: service install registers serve as a per-user service
`thetaspool service install <model> [serve options]` SHALL register one service that runs `thetaspool serve` with those arguments when the user logs in, and SHALL start it. It SHALL use a launchd agent on macOS, a systemd user unit on Linux and a logon scheduled task on Windows, with no root or administrator rights.

#### Scenario: install and answer
- **WHEN** a user runs `thetaspool service install qwen4 --port 8080` and waits for the model to load
- **THEN** `curl http://127.0.0.1:8080/health` succeeds without a terminal kept open

#### Scenario: survives logout
- **WHEN** the user logs out and in again (on Linux, with lingering off)
- **THEN** the server answers `/health` again after the model loads, with no command from the user

#### Scenario: reinstall replaces
- **WHEN** `service install` runs while a service is installed
- **THEN** the old service is stopped and replaced; only one ThetaSpool service exists

#### Scenario: model checked first
- **WHEN** `service install` names a model that does not resolve
- **THEN** it exits with the same error `serve` gives, and registers nothing

### Requirement: The service restarts after a crash
The service SHALL restart `serve` when it exits with a non-zero status. On Linux and Windows it SHALL stop trying after 5 failed starts in 60 seconds. On macOS, launchd has no such limit, so the service SHALL try again every 10 seconds with no limit. It SHALL NOT restart after `service stop`.

#### Scenario: crash
- **WHEN** the `serve` process is killed with SIGKILL (on Windows, ended in Task Manager)
- **THEN** a new `serve` process answers `/health` within the model load time plus 10 seconds

#### Scenario: repeated failed starts on macOS
- **WHEN** `serve` exits with a non-zero status on each start
- **THEN** launchd starts it again every 10 seconds, with no limit, until `service stop` or `service uninstall`

### Requirement: The service is controllable and inspectable
`thetaspool service start|stop|status|logs|uninstall` SHALL control the installed service. `status` SHALL print whether it is installed and running, its PID, the model and the URL, and the result of a `/health` check. `logs` SHALL print the last 100 lines of the server log, and `logs -f` SHALL follow it.

#### Scenario: status
- **WHEN** the service runs and the model is loaded
- **THEN** `thetaspool service status` prints `running`, the PID, the model, `http://127.0.0.1:8080/v1` and `health: ok`

#### Scenario: stop and start
- **WHEN** a user runs `service stop` and then `service start`
- **THEN** after stop no `serve` process exists and the port is free; after start `/health` answers again

#### Scenario: uninstall
- **WHEN** a user runs `service uninstall`
- **THEN** the process is stopped, the launchd plist, systemd unit or scheduled task is removed, and `service status` prints `not installed`

#### Scenario: logs
- **WHEN** the service has handled one chat request
- **THEN** `service logs` includes that request's log line with its expert bytes read

### Requirement: The service runs serve unchanged
The service SHALL run the same binary and arguments as a `serve` started by hand. It SHALL keep the user's memory-lock limit and environment variables that change backend choice (`THETASPOOL_VULKAN`, `HF_HOME`, `HF_HUB_CACHE`), so speed and output match.

#### Scenario: same output
- **WHEN** the same chat request with `temperature` 0 is sent to the service and to a `serve` started by hand with the same arguments
- **THEN** both replies are identical, and reply tok/s differs by at most 3%
