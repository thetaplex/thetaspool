# Spec Delta

## Purpose

Defines how ThetaSpool measures the usable compute backends for a model on a machine, stores the result, and chooses the backend when it opens a model.

## ADDED Requirements

### Requirement: Measured choice

`thetaspool tune <model>` SHALL run the same workload with the real model on every usable backend, whatever the vendor, CPU type or model architecture, and save the backend with the lowest estimated agent-turn time.

#### Scenario: One backend clearly faster
- **WHEN** a backend's score is at least 15 % better than that of the backend the fixed rules would pick
- **THEN** it is saved as the choice, with prompt and reply tok/s for every backend measured

#### Scenario: Close result
- **WHEN** no backend is at least 15 % better than the rules' choice
- **THEN** the rules' choice is saved

#### Scenario: A backend fails
- **WHEN** a backend crashes, reports an error or times out while being measured
- **THEN** it is excluded, the others are still compared, and `tune` exits 0 if at least one succeeded

#### Scenario: Only the CPU is usable
- **WHEN** no GPU backend is usable
- **THEN** no workload runs and the CPU is used

### Requirement: No first-token delay

`run` and `serve` SHALL NOT measure backends.

#### Scenario: No saved result
- **WHEN** `run` starts without a matching result
- **THEN** the fixed rules choose the backend, and start-up time is within 50 ms of a build without this feature

### Requirement: Stale results are ignored

A saved result SHALL be used only when the ThetaSpool version, hardware, GPU drivers, model fingerprint and expert-cache budget match.

#### Scenario: Driver update
- **WHEN** the GPU driver version differs from the saved one
- **THEN** the saved result is ignored and the fixed rules apply

#### Scenario: Damaged file
- **WHEN** `tuning.json` is missing, unreadable or not valid
- **THEN** the model still loads with the fixed rules, and the exit code is unaffected

### Requirement: Explicit choice wins

`--backend` and `--cpu` SHALL take precedence over saved results and fixed rules.

#### Scenario: Forced backend
- **WHEN** `run --backend cpu` starts and the saved result names another backend
- **THEN** the CPU is used

#### Scenario: Unusable backend
- **WHEN** `--backend` names a backend that is not built in or does not start
- **THEN** the exit code is 1 and stderr has one line starting with `error:`

### Requirement: Measurement during pull

`thetaspool pull` SHALL measure after a successful download unless `--no-tune` is given, for at most 120 seconds.

#### Scenario: Measurement fails
- **WHEN** the download succeeds and the measurement fails
- **THEN** one line reports it and `pull` exits 0

### Requirement: Output unchanged

The chosen backend SHALL NOT change greedy output.

#### Scenario: Same prompt on each backend
- **WHEN** the same prompt runs greedily on each usable backend
- **THEN** the generated tokens are identical
