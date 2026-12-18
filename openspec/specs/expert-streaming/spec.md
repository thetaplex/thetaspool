# expert-streaming Specification

## Purpose
Defines how ThetaSpool reads routed experts from storage into its byte-budgeted cache during
prompt processing and replies on machines whose memory cannot hold every expert, and how it
reports the bytes read.

## Requirements

### Requirement: Expert bytes read are reported
`run` SHALL print, in its statistics line, the bytes of expert weights read from the model files
into the expert cache, for the prompt and for the reply. `serve` SHALL log the same two figures
for every request. Reads the OS serves from its file cache count too.

#### Scenario: run statistics
- **WHEN** `thetaspool run <model> -p "<prompt>"` finishes
- **THEN** the statistics line on stderr includes the expert bytes read from the model files during the prompt and during the reply, in GB with two decimals

#### Scenario: serve log
- **WHEN** `thetaspool serve` completes a chat completion request
- **THEN** its log line for that request includes the expert bytes read from the model files for the prompt and for the reply

#### Scenario: everything cached
- **WHEN** every expert a request uses is already in the expert cache
- **THEN** the reported expert bytes read are 0.00 GB

### Requirement: A prompt pass reads each routed expert at most once
On the CPU, when the expert cache cannot hold every expert, prompt processing SHALL read each
routed expert of a layer from the model files at most once per prompt pass, where a pass covers up to
`--batch` new tokens and the CPU default is large enough for typical agent turns.

#### Scenario: long tool output in one pass
- **WHEN** a turn adds 4,000 new prompt tokens on an 8 GB machine with the default settings
- **THEN** the prompt is processed in one pass and expert bytes read for the prompt are at most the total expert size of the model

#### Scenario: batch limit respected
- **WHEN** `--batch 512` is given and a turn adds 4,000 new prompt tokens
- **THEN** the prompt is processed in 8 passes, as before this change

#### Scenario: memory stays within the machine
- **WHEN** the default prompt pass runs on an 8 GB machine with the default expert budget
- **THEN** peak resident memory stays below the machine's RAM with no swap use

### Requirement: Cached experts survive a full prompt sweep
When a prompt pass routes to more experts than the cache holds, the experts cached before the
pass SHALL NOT all be evicted by it: the next pass or reply SHALL find at least half of the cache
budget's experts still resident from before.

#### Scenario: consecutive prompt passes
- **WHEN** two prompt passes in a row each route to nearly every expert, with a 4.5 GB cache and 18.1 GB of experts
- **THEN** the second pass reads at least 2 GB fewer expert bytes from the model files than the first

#### Scenario: replies keep LRU behavior
- **WHEN** a reply routes to fewer experts than the cache holds
- **THEN** eviction order for the reply is least recently used, as before this change

### Requirement: Output is unchanged
Changes to how experts are read, cached or batched SHALL NOT change the model's output.

#### Scenario: greedy output identical
- **WHEN** the same prompt is run greedily before and after this change, with the same `--batch`
- **THEN** the generated tokens are identical

#### Scenario: pass size does not change output
- **WHEN** the same prompt is run greedily with `--batch 512` and with the new CPU default
- **THEN** the generated tokens are identical

### Requirement: Agent turns on 8 GB get faster
On the 8 GB benchmark profile (c7gd.xlarge, 4 vCPU, local NVMe, default settings), the
`agent_bench.py` docs task SHALL take less time per turn than before this change, by at least the
target recorded in the benchmark page after profiling. The 16 GB profile SHALL NOT get slower.

#### Scenario: 8 GB docs task
- **WHEN** `scripts/agent_bench.py --task docs` runs against `serve` on c7gd.xlarge, cold and warm
- **THEN** seconds per turn are below the pre-change baseline by at least the recorded target, and the benchmark page records both

#### Scenario: 16 GB does not regress
- **WHEN** the same docs task runs on c7gd.2xlarge
- **THEN** seconds per turn are no more than 5 % above the pre-change baseline
