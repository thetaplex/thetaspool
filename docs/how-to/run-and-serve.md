# Run a model and serve an agent

How to get a model, pick memory settings for your machine, and connect an
agent to ThetaSpool's OpenAI-compatible server. First install `thetaspool` as
in the [README](../../README.md#install), or build it from source as in
[CONTRIBUTING.md](../../CONTRIBUTING.md#build-from-source).

## Check a release download

Each release archive has a build provenance attestation. To check that a
downloaded archive was built by this repo's release workflow:

```bash
gh attestation verify thetaspool-aarch64-apple-darwin.tar.gz -R thetaplex/thetaspool
```

## Get a model

Pull a tested model by its short name:

```bash
thetaspool pull qwen4
```

```bash
thetaspool pull gpt
```

Add `--mtp` to also get the draft file, for [faster replies](#faster-replies-with-mtp-qwen):

```bash
thetaspool pull qwen4 --mtp
```

| Short name | Model (tested file) | GGUF architecture | Size | Runs on | Draft file, only with `--mtp` |
|---|---|---|---|---|---|
| `qwen4` | Qwen4-35B-A3B, ggml-org Q4_K_M | `qwen4exp` | 32.9 GB | CPU, Metal, CUDA, Vulkan | MTP, 2.0 GB |
| `flash` | Qwen3.8-Flash-Next, bartowski Q4_K_M | `qwen4exp` | 119.6 GB | CPU, Metal, CUDA | MTP (`mtp-Qwen3.8-Flash-Next-Q4_0.gguf`), 2.2 GB |
| `gpt` | gpt-oss-20b, ggml-org MXFP4 | `gpt-oss` | 12.1 GB | CPU, Metal, CUDA, Vulkan | EAGLE-3 (CPU and Metal only), 0.9 GB |
| `gemma4` | Gemma 4 26B A4B, Google QAT Q4_0 | `gemma4` | 14.4 GB | CPU, Metal, Vulkan | None |
| `inkling` | Inkling 2 Mini, bartowski Q4_K_M | `inkling2_loop` | 18.7 GB | CPU, Vulkan | None |

All models are text only.

Files go to `~/.thetaspool/models/<name>` (`%USERPROFILE%\.thetaspool\models\<name>` on Windows).
Set `THETASPOOL_MODELS` to put them in another folder.
To delete a model, delete its folder.

## Add your own model

Only models with the `qwen4exp`, `gpt-oss`, `gemma4` or `inkling2_loop` architecture run. A `gemma4` model must be a MoE model
such as 26B A4B. It runs on Metal, Vulkan and the CPU: with a CUDA GPU,
ThetaSpool says so and uses the CPU. An `inkling2_loop` model runs on Vulkan and the CPU.

1. Run `thetaspool list` once. This writes `~/.thetaspool/config.yaml` if it is absent.
2. Add an entry under `models`. The [CLI reference](../reference/cli.md#config-file) explains each field.

   ```yaml
     My-Model:
       repo: owner/My-Model-GGUF
       quant: Q4_K_M
   ```

3. Run `thetaspool pull My-Model`.

A new release can add or change default models. These changes do not enter an existing file.
To get them, delete or rename the file. The next `list` or `pull` writes a new one.

## Download the files yourself

As an alternative, download GGUF files yourself with `hf download` into any folder, such as `models/`:

```bash
hf download ggml-org/Qwen4-35B-A3B-GGUF --include "Qwen4-35B-A3B-Q4_K_M-*" --include "mtp-Qwen4-35B-A3B-Q8_0.gguf" --local-dir models/qwen4-35b-a3b
```

```bash
hf download ggml-org/gpt-oss-20b-GGUF gpt-oss-20b-MXFP4.gguf --local-dir models/gpt-oss-20b
```

## Name the model

A command that takes a model takes it as its first argument. Use a short name
(`qwen4`, `flash`, `gpt`, or your own):

```bash
thetaspool run gpt -p "Hi"
```

These also work:

| Form | Example |
|---|---|
| A folder with one model | `models/gpt-oss-20b` |
| A `.gguf` file; one part of a split model brings the others | `models/qwen4-35b-a3b/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf` |
| A Hugging Face repo already in the cache (`hf download` without `--local-dir`); add `:QUANT` if it holds several | `ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M` |

A folder must hold one model; files named `mtp-*`, `eagle3-*` or `mmproj-*` are companions
and are skipped. The cache is `$HF_HUB_CACHE`, else `$HF_HOME/hub`, else
`~/.cache/huggingface/hub`. Only `pull` downloads.

## Run a prompt

```bash
thetaspool run qwen4 -p "Explain SSD wear levelling in two sentences."
```

The reply goes to stdout; the backend, cache size and speed go to stderr.
The `first token` line gives the time to the first token. It counts from the
start of the command, so it includes the model load. `first text` is the time
to the first visible text. It is later when gpt-oss reasons first, because
the reasoning is hidden.
`-n` caps the answer length (default 1024 tokens). Reasoning is not counted.
`--think` lets Qwen4 reason before answering. For gpt-oss, `run` prints the user-facing content and hides
the Harmony `analysis` channel by default. Pass `--raw-output` to print the
complete Harmony stream, including its `analysis` and `final` channels. This is
separate from `--raw`, which sends the prompt without applying the chat template.

## Choose memory settings

ThetaSpool holds the model's trunk in memory (about 3 GB for Qwen4, 1.5 GB for
gpt-oss) and streams experts from the SSD through a cache whose size you set
with `--budget-gb`. A bigger cache means fewer SSD reads. Peak memory is about
the cache size plus 3.5 GB, plus the saved conversation states of `serve`.

| Machine | Qwen4-35B-A3B | gpt-oss-20b |
|---|---|---|
| 8 GB | `--budget-gb 1.5 --states 1` (peak 5 GB) | `--budget-gb 3` (peak 5.3 GB) |
| 16 GB | `--budget-gb 4` (peak 7.6 GB) | `--budget-gb 4.5` (peak 7 GB) |
| 32 GB and more | default | default |

Without `--budget-gb`, the cache is the memory free at start less the trunk and
0.5 GB (1.5 GB on Windows when running on the CPU), at least 1 GB; inside a container the memory limit bounds it. On the CPU
this default cache also gives up room for a long request's state and buffers,
and on Linux and Windows it shrinks while less than 1 GB is free and grows back later. On
Metal, when not every expert fits, the default is at most 0.83 of what the GPU
keeps resident, less the trunk, because a larger cache makes replies slower. A
budget given with `--budget-gb` does not move. For `serve`
on small machines, leave room for the saved states with a smaller budget. When every expert fits
(18.1 GB for Qwen4, 10.2 GB for gpt-oss), ThetaSpool reads them all at start
and pins them in RAM, and the first line on stderr says `all experts in RAM`.
To keep them all in RAM on a machine with less free memory, pass a budget at
least the experts' size, such as `--budget-gb 19`; close other programs first,
or they will be pushed into swap. On 8 GB, keep `--states 1` for long agent
sessions: each saved state of a 17k-token conversation takes about 0.6 GB.
Measured numbers are in [the benchmark report](../reference/benchmarks/2026-12-08-m3-pro.md).

On the CPU, ThetaSpool keeps the trunk in memory, so the OS does not evict it
and read it again for each token. First it tries to lock the trunk. The first
line on stderr then ends with `trunk locked (2.7 GB)`.

If the lock fails, or locks nothing, ThetaSpool copies the trunk into private
memory. It does this when the trunk plus 1 GB fits in free memory. The first
line then ends with `trunk copied (2.7 GB)`. The lock can fail when the
memory-lock limit is too low, and on Windows. If neither happens, ThetaSpool
prints one line with the reason.

Most users need no setup. On an 8 GB Linux machine, a turn took 63.7 s with the
copy, 63.9 s with the lock and 70.9 s with no lock. The copy is as fast as the
lock. `--no-lock` turns off both.

On Metal, ThetaSpool locks the trunk too. It does not copy it: if the lock
fails, it continues without a message, and `--no-lock` turns the lock off. On
macOS it also locks each cached expert, so that the OS does not drop it and read
it again. `--no-lock` does not change this. Locked memory is not available to
other programs.

`run` and `serve` also keep a Q8_0 output head in private memory, split in two
halves, so that a greedy pick (`run`, or temperature 0) reads about half of it
(x86-64 only). The first line says `head split (0.5 GB)`, and `--no-lock` turns
this off too. On Windows, once the trunk is copied, ThetaSpool stops mapping the
model files, because a mapped file makes uncached expert reads much slower.

You can raise the memory-lock limit. This is optional. Then ThetaSpool can lock
the trunk, and the OS cannot move a locked trunk to swap. This helps when the
machine has swap.

The lock needs a limit of about 3 GB. Many Linux systems allow less. Raise the
limit in one of these ways:

- For one shell: run `sudo prlimit --pid $$ --memlock=unlimited`, then start
  ThetaSpool from that shell.
- For all your sessions: add the line `<your-user> - memlock 4194304` (KB) to
  `/etc/security/limits.conf`, then log out and log in again.

Check the limit with `ulimit -l`. On the test machine (Ubuntu 24.04, 8 GB), it
was about 1 GB, so the lock failed and ThetaSpool used the copy.

On a small machine, swap can slow the replies. In one measured run on 8 GB with
MTP, a swap file of 4 GB made a turn 11% slower (79.1 s against 71.0 s).

The OS moved about 14 GB into memory and 11 GB out to swap in 4 turns. The OS
can swap out a copied trunk but not a locked one. If you can, lower
`vm.swappiness`, for example with `sudo sysctl vm.swappiness=10`. Or raise the
memory-lock limit, so ThetaSpool locks the trunk. This is one measured run.

## GPU or CPU

- On Apple silicon, ThetaSpool runs on the GPU (Metal) and says
  `backend: metal` at start.
- The release binaries for Linux and Windows include CUDA and Vulkan (Windows
  on Arm: Vulkan only). ThetaSpool uses CUDA if it can, else Vulkan, else the
  CPU.
- `--cpu` forces the CPU. To build from source with GPU features, see
  [CONTRIBUTING.md](../../CONTRIBUTING.md#build-from-source).

CUDA (NVIDIA) needs the NVIDIA driver and NVRTC at run time (in the CUDA
toolkit, or the `nvidia-cuda-nvrtc` pip package). ThetaSpool then says
`backend: cuda` and keeps as many experts in VRAM as fit; the rest stream from
RAM or the SSD. `THETASPOOL_VRAM_GB` caps the VRAM it uses.

Vulkan (AMD Radeon, Intel Arc and Iris Xe, Qualcomm Adreno, and others) is
early: part of the work runs on the GPU. It needs only the GPU's normal driver,
which includes Vulkan on current Windows and Linux. ThetaSpool then says
`backend: vulkan`, runs the matrix products (and, except for Qwen4, attention)
on the GPU and keeps the experts in its memory as they fit. The rest, and
products too small to pay for a submission, run on the CPU (ADR 50).
`THETASPOOL_VULKAN_GB` caps the memory the weights take on the GPU, and
`THETASPOOL_VULKAN=0` turns it off. Intel and
Qualcomm Adreno integrated GPUs use the CPU by default, because it is faster.
`THETASPOOL_VULKAN=1` forces Vulkan.

On the CPU, `--threads N` sets the compute threads of prompts and replies. By
default prompts use all physical cores, and replies use the performance cores on
Apple silicon and on hybrid Linux CPUs, else all physical cores
([details](../reference/cli.md#thetaspool-run-model-options)).

```bash
thetaspool run qwen4 --cpu --threads 4 -p "Hi"
```

## Faster replies with MTP (Qwen)

Qwen4 and Qwen3.8-Flash-Next (`flash`) have a small draft block in a separate
file. With it, ThetaSpool drafts up to three tokens at a time and keeps those the
full model agrees with. The output is the same. MTP helps when most experts fit
in RAM, so the expert cache is near the total expert size (18.1 GB for Qwen4).
When the cache is much smaller than the experts, as on 8 GB, MTP can be slower.

On 8 GB, a Qwen4 turn took 71.0 s with MTP and 63.7 s without
([measured on 2026-12-18](../reference/benchmarks/2026-12-18-trunk-copy.md),
before 0.2.0). The model accepted 89% of the drafts. But each check reads about
twice the expert bytes (62.5 GB against 30.9 GB), and the disk is the limit.

On a 16 GB CPU with 0.2.0, the gain was small. Qwen4 replied at 9.92, 9.40 and
8.30 tok/s with MTP, against 9.89, 9.57 and 7.44 without (short, medium and long
prompt). Only the long prompt got faster
([0.2.0 results](../reference/benchmarks/2026-12-27-release-0.2.0.md)).

```bash
thetaspool run qwen4 --mtp -p "Explain SSD wear levelling in two sentences."
```

`thetaspool pull qwen4 --mtp` gets the draft file (`flash` works the same way). MTP is off by default. `--mtp` turns it on and finds the `mtp-*.gguf` next to the model's files. `--mtp FILE` names it. With `--mtp`, a step drafts up to 3 tokens. `--draft N` sets another maximum, and `--draft 0` turns drafting off. A step drafts fewer tokens when the MTP block is not sure, below 60% that all of them are right.

`serve` takes the same options.

## Faster replies with EAGLE-3 (gpt-oss)

gpt-oss has no MTP block. A separate EAGLE-3 draft model drafts its tokens, and
gpt-oss checks them. Greedy text is the same as without drafts. `pull gpt --mtp`
gets the file (0.9 GB). If your `~/.thetaspool/config.yaml` is older, add
`mtp: eagle3-gpt-oss-20b-Q8_0.gguf` to `gpt`, then run `pull gpt --mtp`.

```sh
thetaspool run gpt --mtp -p "Explain SSD wear levelling in two sentences."
```

EAGLE-3 drafts run on the CPU and on Metal. With CUDA or Vulkan, use `--cpu` or
leave out `--mtp`. `--draft N` works as for Qwen4.

On Metal the gain depends on the prompt. On an M3 Pro, 400-token replies with
code were 13% faster. Replies with plain text had about the same speed.

On a 16 GB CPU with 0.2.0, gpt-oss replied at 23.11, 22.61 and 20.13 tok/s with
drafts, against 22.15, 21.44 and 18.81 without (short, medium and long prompt;
[0.2.0 results](../reference/benchmarks/2026-12-27-release-0.2.0.md)).

## Serve an agent

```bash
thetaspool serve qwen4 --budget-gb 1.5 --states 1
```

The server listens on `http://127.0.0.1:8080/v1` (`--host`, `--port` to change)
and serves `POST /v1/chat/completions` with tools and streaming, `GET /v1/models`
and `GET /health`. The model name is the GGUF's own (`qwen4-35b-a3b`,
`gpt-oss-20b`); `--alias` changes it. Any API key is accepted.

Point a client at it. With `curl`:

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d '{"messages":[{"role":"user","content":"Say hello in five words."}],"reasoning_effort":"off"}'
```

Anthropic clients use `POST /v1/messages`. Point their base URL at `http://127.0.0.1:8080` (no `/v1`):

```bash
curl http://127.0.0.1:8080/v1/messages -H "Content-Type: application/json" -d '{"model":"qwen4-35b-a3b","max_tokens":64,"messages":[{"role":"user","content":"Say hello in five words."}]}'
```

With the OpenAI Python SDK, tools work as with any OpenAI model:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="unused")
tools = [{"type": "function", "function": {
    "name": "get_weather", "description": "Current weather for a city",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
}}]
r = client.chat.completions.create(
    model="qwen4-35b-a3b",
    messages=[{"role": "user", "content": "What's the weather in Paris?"}],
    tools=tools,
    reasoning_effort="off",
)
print(r.choices[0].message.tool_calls)
```

Agent tools that accept an OpenAI-compatible endpoint take the same base URL;
many read it from `OPENAI_BASE_URL`.

Tips for agents:

- Requests run one at a time. The server keeps the model state of recent turns,
  so each turn processes only the new tokens; `usage.prompt_tokens_details.cached_tokens`
  shows how many were reused.
- The state after the instructions and tools is also saved in
  `~/.thetaspool/states`, so the first turn after a restart is quick too. Your
  messages and the replies are not saved. It keeps four files, of about 200 MB
  each for gpt-oss and Qwen4 and about 900 MB for Gemma 4 and
  Inkling 2 Mini. `--no-saved-states`
  turns this off; you can delete the folder at any time.
- `reasoning_effort` controls thinking: `off` for Qwen4 gives the quickest
  turns; gpt-oss takes `low`, `medium` or `high`.
- Reading new text is the slow part on 8 GB: each prompt reads most of the
  model's experts from disk, so its speed follows the disk, from 1.4–2 tokens/s
  with a 0.4 GB/s disk to 13–14 tokens/s with a 4.7 GB/s one
  ([8 GB agent turns](../reference/benchmarks/2026-12-14-8gb-agent-turns.md),
  [M3 Pro](../reference/benchmarks/2026-12-08-m3-pro.md)). Tools that return
  short outputs keep turns fast.

To time agent turns on your machine:

```bash
uv run scripts/agent_bench.py --url http://127.0.0.1:8080/v1
```

## Start Pi with skills already read

Skills take minutes to read on a laptop CPU. Read them once, and agents have them
from then on, in every project:

1. Put the server in Pi's `models.json` as a provider with `baseUrl`
   `http://127.0.0.1:8080/v1`.
2. List the skills in `~/.thetaspool/config.yaml`. They come from `~/.agents/skills`:

   ```yaml
   skills: [implement, tdd, code-review]
   ```

3. Stop the server: `thetaspool service stop`, or end `thetaspool serve`.
4. Prime the model, with the thinking level that you use in Pi:

   ```bash
   thetaspool prime qwen4 -- --thinking low
   ```

5. Start the server and Pi as usual. Name a skill to use it: "use `tdd`".

To load only some of them, pick them when you start the server:

```bash
thetaspool serve qwen4 --skills tdd,code-review   # or --skills none
```

- One skill, or all of them, load from disk. For several but not all, the first in
  the config's order does, and the others are read once.
- Prime again after you change the list, a skill, Pi's tools or thinking level, the
  model file or the ThetaSpool version. Only what changed is read again.
- `serve` gives the skills only to requests with tools. Plain chats do not change.
- The first session in a project still reads Pi's own text, which lists every
  installed skill. Fewer installed skills make it shorter.
- gpt-oss puts the date in its prompt, so its state is of use for one day.
- The states are in `~/.thetaspool/primed/<model>`, about 490 MB for three skills with
  Qwen4. You can delete them at any time.

## Run ThetaSpool as a service

Register `thetaspool serve` as a per-user background service so it starts at login and restarts after a crash. On Linux, systemd stops after 5 failed starts in 60 seconds. On macOS, launchd tries again every 10 seconds. On Windows, a small supervisor process (`thetaspool service run`) starts `serve` again and stops after 5 failed starts in 60 seconds. No root or administrator rights are needed.

```bash
thetaspool service install qwen4
```

Pass any `serve` option after the model name, such as `--port 8080` or `--budget-gb 4`. Running `install` again stops and replaces the existing service.

Check that it is running and answers `/health`:

```bash
thetaspool service status
```

Read the last 100 log lines, or follow them:

```bash
thetaspool service logs
thetaspool service logs -f
```

Stop, start, or remove the service:

```bash
thetaspool service stop
thetaspool service start
thetaspool service uninstall
```

Each OS uses its own user service manager:

| OS | Service | Logs |
|---|---|---|
| macOS | launchd agent (`~/Library/LaunchAgents/dev.thetaplex.thetaspool.plist`) | `~/Library/Logs/thetaspool/serve.log` |
| Linux | systemd user unit (`~/.config/systemd/user/thetaspool.service`) | `journalctl --user -u thetaspool` |
| Windows | Task Scheduler logon task (`\ThetaPlex\ThetaSpool`) | `%LOCALAPPDATA%\thetaspool\serve.log` |

- **Linux at boot without a login:** by default, a user unit runs only while you are logged in. To start it at boot and keep it running after logout, run `loginctl enable-linger $USER`.
- **Environment variables:** `install` saves `THETASPOOL_*`, `HF_HOME`, `HF_HUB_CACHE` and `HF_ENDPOINT` from the shell it runs in, and the service uses those values on every start. To change one, run `install` again. On Windows, the supervisor passes them to `serve`, because Task Scheduler cannot set environment variables.
- **Moving `THETASPOOL_MODELS`:** on macOS and Linux, the service keeps the `THETASPOOL_MODELS` value from install time. Run `thetaspool service install` again after moving the folder.
