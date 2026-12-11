# 8. Expert cache sized by the model's trunk

Date: 2026-12-09

## Status

Accepted. Supersedes the default budget rule of ADR 5.

## Context

ADR 5 set the default expert cache to the memory free at start less 5 GB, at
least 3 GB. The 5 GB stood for the trunk (the weights besides the experts),
the sequence state and headroom, whatever the model. On an 8 GB Graviton3
machine (about 7.5 GB free) that left the 3 GB minimum for both models, and
about 3 GB of RAM unused: gpt-oss-20b decoded at 0.77 tokens/s with the
default and 3.04 with a 5.5 GB cache; Qwen4-35B-A3B at 2.44 against 3.44 with
4 GB (benchmark of 2026-12-09). gpt-oss's trunk is 1.3 GB, Qwen4's 2.7 GB.

## Decision

- Without `--budget-gb`, the budget is the memory free at start less the
  model's trunk and 1 GB, at least 1 GB.
- The trunk is every tensor except the experts and the embedding tables, of
  which a token reads one row: `per_layer_token_embd`, and `token_embd` when
  the model has its own `output.weight`.
- Free memory, the cgroup bound, the rule where free memory is unknown,
  loading every expert when they fit, and `--budget-gb` stay as in ADR 5.

## Consequences

- On 8 GB, Qwen4 gets about 3.8 GB of cache and gpt-oss about 5.2 GB, close to
  the best sizes measured. A model with a small trunk gets more cache.
- 1 GB covers `run`'s state and buffers. `serve` keeps conversation states
  (about 0.6 GB for 17k tokens of Qwen4), so on small machines a long agent
  session may need a smaller `--budget-gb` or `--states 1`.
- The minimum drops from 3 GB to 1 GB, so a machine with little free memory
  streams more instead of swapping.
