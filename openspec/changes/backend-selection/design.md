# Design

## Context

- `Model::open` (`src/model.rs`) constructs every compiled-in backend; `backend()` reports the first present: Metal, CUDA, Vulkan, else CPU. `force_cpu()` drops them all.
- `open_model` (`src/main.rs`) sizes memory after the backend is known: only the CPU backend locks or copies the trunk, and a GPU sharing system RAM reserves part of it.
- Below the backend choice, a matrix without a GPU kernel already falls back to the CPU. That stays as it is.
- `~/.thetaspool` already holds `models/` and `service.json`.

## Goals / Non-Goals

**Goals:**
- Pick the fastest backend for this model on this machine, by the same method everywhere.
- Never delay the first token of `run` or `serve`.
- A failed measurement never breaks `pull`, `run` or `serve`.

**Non-Goals:**
- Making any backend faster.
- Splitting one model's work between CPU and GPU in new ways.
- Tuning thread counts. The file format leaves room for it (see Open Questions).

## Decisions

### D1. Measure the real model

Each candidate runs the same workload: a fixed 256-token prompt and 16 greedy reply tokens. Prompt and reply speed are recorded separately. This covers whole-layer GPU paths, expert streaming, memory pressure and per-matrix fallback without knowing which of them a backend uses.

### D2. Score by agent-turn time

`score = 1000 / prompt_tok_s + 200 / reply_tok_s` seconds; lowest wins. This follows the project metric (time per agent turn) and stops a backend winning on prompts alone while losing the turn. The two token counts are constants and should be checked against `scripts/agent_bench.py`.

### D3. One child process per measurement

`tune` starts itself once per measurement. A driver crash or a panic then loses one candidate, not the command, and all memory is returned before the next one. Each child has a timeout.

### D4. Guard against noise

- Order is A B B A, so drift from heat or background load falls on both sides.
- If a candidate is more than 1.5 times slower after the first round, it is dropped.
- A backend replaces the rule's choice only if its score is at least 15 % better. The same settings varied by more than that between passes on the i7-1265U, so a close result keeps the rule's choice.
- Total limit: 120 seconds. If it runs out before every remaining candidate has one result, nothing is saved.

### D5. When a saved result applies

`tuning.json` holds a format version and a list of entries. An entry applies only when all of these match:

- ThetaSpool version
- CPU name, and total RAM within 10 %
- the name and driver version of every usable GPU
- model fingerprint: architecture, plus a hash of tensor names, shapes and types from the GGUF header
- expert-cache budget within 25 % of the measured one, because it changes how much is read from disk

Otherwise it is ignored, which also covers a home folder shared between machines and an image built on another host. Files are written to a temporary name and renamed. A missing, unreadable or damaged file means "no result".

### D6. Order of precedence

1. `--backend` or `--cpu`
2. existing environment variables that force or disable a backend
3. a matching saved result
4. today's rules

A backend named with `--backend` that is not usable is an error, not a silent fallback. A saved backend that fails to start falls back to the rules.

### D7. Choose before sizing memory

The choice is passed into `Model::open`, so only that backend is constructed and `open_model` sizes the trunk and expert cache for it. The header is read first to compute the fingerprint.

### D8. What the user sees

`run` and `serve` extend the `backend:` line with the reason: `measured`, `default` or `forced`. With more than one usable backend and no result they add one line: ``backend not measured; run `thetaspool tune <model>` ``. Both must be in the smoke scripts' stderr allowlists.

## Risks / Trade-offs

- **`pull` takes up to 2 minutes longer.** Decided 2026-12-24: measuring is on by default, because few people would turn it on themselves. `pull` prints what it is doing, and `--no-tune` turns it off.
- **A result measured on battery or a busy machine can be wrong.** D4 reduces this; `tune` can be run again. The power source is stored for diagnosis.
- **People who never run `pull` or `tune` keep today's rules.** Accepted, to protect the first token; the hint line tells them.
- **Every release makes results stale.** Accepted: kernels change between releases.

## Open Questions

- **Different backends for prompt and reply.** This might beat any single backend, but sequence state may live on the GPU. The separate speeds in D1 will show whether it is worth designing.
- **Thread counts.** On the i7-1265U (gpt-oss-20b, 4 GB cache, on battery) 12 threads were 23 % faster than 4 for prompts, and 4 were 10 % faster than 10 or 12 for replies. A follow-up change could measure this with the same tool.
