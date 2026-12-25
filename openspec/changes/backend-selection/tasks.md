# Tasks

## 1. Choosing a backend (D6, D7)

- [ ] 1.1 Add a `Backend` type and pass the choice into `Model::open`, so only that backend is constructed. With no choice, behaviour is as today.
- [ ] 1.2 Add `--backend` to every command that opens a model; keep `--cpu`. An unusable named backend exits 1 with one `error:` line.
- [ ] 1.3 List usable backends with GPU name and driver version, without loading a model.
- [ ] 1.4 Unit tests for precedence: flag, environment, saved result, rules.

## 2. Saved results (D5)

- [ ] 2.1 Read and write `~/.thetaspool/tuning.json` in `src/tune.rs`, with atomic replacement.
- [ ] 2.2 Compute the model fingerprint from the GGUF header.
- [ ] 2.3 Unit tests: each key field that differs makes the entry stale; missing, damaged and read-only files are treated as no result.

## 3. Measuring (D1 to D4)

- [ ] 3.1 Child mode that runs the fixed workload on one backend and prints machine-readable results.
- [ ] 3.2 `thetaspool tune <model>`: A B B A order, early drop, 15 % margin, 120-second limit, results table.
- [ ] 3.3 Unit tests for scoring and selection on fixed numbers, including a close result and a failed candidate.
- [ ] 3.4 Check the 1000 and 200 token weights against `scripts/agent_bench.py`.

## 4. Using it (D8)

- [ ] 4.1 `run` and `serve` use a matching result, and show the reason on the `backend:` line.
- [ ] 4.2 `pull` measures after a successful download, or when the model is present without a matching result; add `--no-tune`. A failure prints one line and `pull` still exits 0.
- [ ] 4.3 Update the stderr allowlists in `scripts/smoke.sh` and `scripts/smoke.ps1`.

## 5. Verification

- [ ] 5.1 `just check` passes; greedy output is identical on every backend (`tests/synthetic.rs`).
- [ ] 5.2 On the 16 GB i7-1265U laptop, `tune` picks the CPU for Qwen4-35B-A3B in three runs out of three.
- [ ] 5.3 Run `tune` on Apple silicon, on an NVIDIA GPU and on an AMD integrated GPU with qwen4 and gpt-oss-20b. Record both backends' speeds and whether the choice differs from today's rule. Ask before launching any cloud machine or downloading a model.
- [ ] 5.4 On each machine in 5.2 and 5.3, compare agent-turn time with `scripts/agent_bench.py` for the measured and the rule-based choice.
- [ ] 5.5 Start-up time of `run` with a saved result is within 50 ms of today's.

## 6. Docs

- [ ] 6.1 Add an ADR for measured backend selection.
- [ ] 6.2 Update `docs/reference/cli.md` (`tune`, `--backend`, `pull --no-tune`) and `CHANGELOG.md`.
