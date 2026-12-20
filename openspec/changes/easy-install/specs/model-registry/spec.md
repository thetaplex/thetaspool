# Spec Delta

## Purpose

Defines the short names of tested models, how `thetaspool pull` downloads them into
`~/.thetaspool/models`, and how every command resolves a short name to model files.

## ADDED Requirements

### Requirement: Tested models have short names
ThetaSpool SHALL carry a fixed table that maps each short name to a Hugging Face repo, the model file pattern, the optional MTP file and the total download size. The table SHALL hold only models in the README's supported-models table: `qwen4`, `qwen3.8-flash-next` and `gpt-oss-20b`.

#### Scenario: list
- **WHEN** a user runs `thetaspool list`
- **THEN** it prints one line per short name with its repo, download size in GB and whether it is downloaded

### Requirement: pull downloads a model into the models folder
`thetaspool pull <name>` SHALL download every file of the model and its MTP file, if any, as plain files into `<models>/<name>/`. `<models>` is `$THETASPOOL_MODELS` when set, else `~/.thetaspool/models` (`%USERPROFILE%\.thetaspool\models` on Windows). It SHALL print progress and check that the disk has room before it starts.

#### Scenario: fresh pull
- **WHEN** a user runs `thetaspool pull gpt-oss-20b` with no model downloaded
- **THEN** `~/.thetaspool/models/gpt-oss-20b/gpt-oss-20b-MXFP4.gguf` exists, and `thetaspool run ~/.thetaspool/models/gpt-oss-20b -p "hi"` works

#### Scenario: models folder moved
- **WHEN** `THETASPOOL_MODELS=/Volumes/ssd/models` is set and a user runs `thetaspool pull gpt-oss-20b`
- **THEN** the file is in `/Volumes/ssd/models/gpt-oss-20b/`, and nothing is written under `~/.thetaspool`

#### Scenario: already in the Hugging Face cache
- **WHEN** every file of `qwen4` is already in the Hugging Face hub cache from `hf download`
- **THEN** `pull qwen4` reports the model as present at that path and downloads nothing

#### Scenario: MTP file included
- **WHEN** a user runs `thetaspool pull qwen4`
- **THEN** both the Q4_K_M split parts and `mtp-Qwen4-35B-A3B-Q8_0.gguf` are downloaded

#### Scenario: not enough disk
- **WHEN** the free space on the models folder's disk is less than the model's remaining download size
- **THEN** `pull` stops before it downloads anything and prints the space needed and the space free

#### Scenario: unknown name
- **WHEN** a user runs `thetaspool pull llama-9`
- **THEN** it exits with an error that lists the known short names, and downloads nothing

### Requirement: pull resumes and verifies
An interrupted `pull` SHALL resume from the bytes already on disk. A file whose size or SHA-256 differs from the Hugging Face metadata SHALL be deleted and reported, not used. A second `pull` of a complete model SHALL download nothing.

#### Scenario: resume
- **WHEN** `pull qwen4` is interrupted after 10 GB and run again
- **THEN** the second run downloads only the remaining bytes, and the finished files' SHA-256 values match the Hugging Face metadata

#### Scenario: already downloaded
- **WHEN** a user runs `thetaspool pull gpt-oss-20b` a second time
- **THEN** it reports the model as present and reads no bytes from the network apart from metadata

### Requirement: Every command accepts a short name
Every command that takes `<model>` SHALL accept a short name and resolve it to `<models>/<name>/`, else to the model in the Hugging Face cache. A short name with an MTP file SHALL turn on MTP as `--mtp auto` does, unless `--mtp` or `--draft 0` is given. Paths and `owner/repo[:QUANT]` SHALL resolve as before.

#### Scenario: short name
- **WHEN** a user runs `thetaspool run qwen4 -p "hi"` after `pull qwen4`
- **THEN** it loads the Q4_K_M files and the MTP file, and its greedy output is identical to `thetaspool run <same folder> --mtp auto -p "hi"`

#### Scenario: not pulled
- **WHEN** a user runs `thetaspool serve qwen4` before pulling it
- **THEN** it exits with an error that says to run `thetaspool pull qwen4`

#### Scenario: folder with the same name
- **WHEN** a folder named `qwen4` exists in the current directory
- **THEN** the folder is used, as before this change
