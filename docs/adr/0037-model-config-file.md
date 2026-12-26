# 37. Models come from a config file

Date: 2026-12-26

## Status

Accepted. Supersedes the model registry decision (D3) of [ADR 21](0021-prebuilt-binaries-registry-and-service.md).

## Context

The short names were a `const` table in `src/registry.rs`. A user needed a new
build to add or change a model.

## Decision

`~/.thetaspool/config.yaml` holds the short names, repos, quantizations, MTP
files and sizes. The binary embeds the default file, `src/config.yaml`. `pull`
and `list` write it when it is absent, and never overwrite it. Other commands
only read. If the file exists, it is the only source. A bad file is an error.
The default names are short labels, `qwen4`, `flash` and `gpt`, and users can
change them. Case does not matter when a user types a name.

We rejected a merge of the file with built-in defaults. With a merge, a user
cannot remove a model, and two sources are harder to explain.

## Consequences

New defaults in a release do not enter an existing file. The user deletes or
renames the file to get them. The binary needs a YAML parser (`serde-saphyr`).
This breaks existing setups, because the default names `qwen3.8-flash-next` and
`gpt-oss-20b` no longer work.
