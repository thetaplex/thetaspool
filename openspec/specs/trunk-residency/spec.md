# trunk-residency Specification

## Purpose
Defines how ThetaSpool keeps the trunk weights (the tensors that every token reads) in RAM on the CPU, so that expert reads through the page cache do not evict them, and how it reports this and accounts for it in the expert budget.

## Requirements

### Requirement: The trunk stays in RAM without special permission
On the CPU, when locking the trunk fails or locks no bytes, ThetaSpool SHALL copy the trunk tensors into private memory before the first token, with no root rights and no change to system limits.

#### Scenario: Linux with the default memory-lock limit
- **WHEN** `thetaspool run <model> --cpu` starts on Linux with `ulimit -l` at 8 MB
- **THEN** stderr shows one line that the trunk was copied to RAM, with its size in GB, and no line that the run continues without the trunk in RAM

#### Scenario: Windows
- **WHEN** `thetaspool run <model> --cpu` starts on Windows
- **THEN** stderr shows one line that the trunk was copied to RAM, with its size in GB

#### Scenario: lock works
- **WHEN** the trunk lock succeeds, as on macOS or on Linux with a raised limit
- **THEN** ThetaSpool does not copy the trunk, and stderr shows that the trunk is locked, as before this change

#### Scenario: GPU backend
- **WHEN** the model runs on Metal, CUDA or Vulkan
- **THEN** ThetaSpool neither locks nor copies the trunk, as before this change

### Requirement: The copy happens only when the trunk fits
ThetaSpool SHALL copy the trunk only when its size is less than the free memory at start less 1 GB. Otherwise it SHALL print one line with the reason and continue without the trunk in RAM.

#### Scenario: not enough free memory
- **WHEN** the free memory at start is less than the trunk size plus 1 GB
- **THEN** ThetaSpool prints one line that it did not copy the trunk and why, does not use swap for a copy, and the run continues

### Requirement: The expert budget counts the trunk once
When the trunk is locked or copied, the default expert budget SHALL be calculated after that step from the memory still free, and SHALL NOT subtract the trunk size again.

#### Scenario: default budget after a copy
- **WHEN** the trunk is copied and `--budget-gb` is not given
- **THEN** the expert budget equals the free memory after the copy less 0.5 GB, at least 1 GB

### Requirement: The user can turn off trunk residency
`--no-lock` SHALL turn off both the lock and the copy.

#### Scenario: no-lock
- **WHEN** `thetaspool run <model> --cpu --no-lock` starts
- **THEN** the trunk is neither locked nor copied, and the default budget subtracts the trunk size as before this change

### Requirement: Output is unchanged
Copying the trunk SHALL NOT change the model's output.

#### Scenario: greedy output
- **WHEN** the same prompt runs with greedy sampling, once with the trunk copied and once with `--no-lock`
- **THEN** the generated tokens are identical

### Requirement: Agent turns on 8 GB keep the trunk-first gain
On an 8 GB Linux machine with the default memory-lock limit, agent turns with the trunk copied SHALL be as fast as with the trunk locked.

#### Scenario: Qwen4-35B-A3B on c7gd.xlarge
- **WHEN** the agent_bench docs task runs 3 times with the default settings and the default lock limit
- **THEN** the median time per turn is within 5% of the locked result (62.9 s) and at least 8% faster than without the lock (70.8 s)
