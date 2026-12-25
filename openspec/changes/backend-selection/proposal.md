# Proposal: measured backend selection

## Why

ThetaSpool picks a backend by fixed rules, not by speed. `Model::open` takes the first backend that is built in and starts: Metal, then CUDA, then Vulkan, else the CPU. The exceptions are hard-coded (Metal needs unified memory; Vulkan skips Intel integrated GPUs, from one measurement on an i7-1265U). No rule looks at how the loaded model performs on the machine, so a GPU that starts but is slower than the CPU is still used.

The right answer depends on the CPU, the GPU and its driver, the model's architecture and weight types, and how much of the model fits in memory. Rules cannot cover those combinations; a measurement can.

Measured on 2026-12-24 (i7-1265U, 16 GB, Windows 11, AC power, Qwen4-35B-A3B Q4_K_M, 3 GB expert cache, 210-token prompt, 8-token reply, mean of 2 runs):

| Backend | Prompt | Reply |
|---|---|---|
| CPU | 15.1 tok/s | 3.2 tok/s |
| GPU forced on | 7.0 tok/s | 2.9 tok/s |

A wrong pick here would halve prompt speed.

## What Changes

1. **`thetaspool tune <model>`** runs a short, fixed workload with the real model on every usable backend, and saves the fastest to `~/.thetaspool/tuning.json`.
2. **`thetaspool pull`** runs the same measurement after a successful download. `--no-tune` skips it.
3. **`run` and `serve`** use the saved result when it matches the machine and model. Without one they use today's rules at once, so the first token is never delayed, and print one line naming `thetaspool tune`.
4. **`--backend auto|cpu|metal|cuda|vulkan`** overrides the choice. `--cpu` stays, as a short form of `--backend cpu`.

The method is the same for every backend, CPU type and model architecture; no vendor or architecture is special-cased in it.

## Capabilities

### New Capabilities

- `backend-selection`: how ThetaSpool measures, stores and chooses the compute backend.

### Modified Capabilities

None.

## Impact

- `src/tune.rs` (new); `src/model.rs` (open with a chosen backend); `src/main.rs` (`tune`, `--backend`, startup line); `src/pull.rs` (measure after download); smoke-script stderr allowlists; `docs/reference/cli.md`; a new ADR.
- Machine profiles: 8 GB and 16 GB laptops with an integrated GPU (main target), Apple silicon, NVIDIA GPUs, and CPU-only hosts.
- Expected effect on agent-turn time: none where today's rule is already right; where it is wrong, the turn takes as long as on the faster backend. How often it is wrong is unknown until measured on more machines.
- `pull` takes longer when there is more than one usable backend: up to 2 minutes (the limit). With only the CPU usable, nothing is measured.
- Greedy output does not change: backends already have to match.

## Approaches considered

- **Time a few matrix products at load (under a second).** Rejected as the deciding test: Metal and CUDA can run whole layers and experts on the GPU, which single products do not show, and it ignores disk reads. On the i7-1265U a matrix benchmark favoured 12 threads, while real gpt-oss-20b replies with a 4 GB cache were fastest with 4.
- **Measure at install time.** Rejected: there may be no model yet, every install channel would need a hook, and driver updates make the result stale.
- **Measure on the first `run` or `serve`.** Rejected: it would delay the first token by up to 2 minutes.
- **Add more vendor rules.** Rejected: each needs a machine to measure on, and goes stale as kernels and drivers change.
