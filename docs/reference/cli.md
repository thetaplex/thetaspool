# CLI reference

## `thetaspool run <model> [options]`

Generate text greedily.

For every command, `<model>` accepts four forms:

- A folder with one model, such as `models/gpt-oss-20b`.
- A `.gguf` file. A split part brings its sibling parts.
- A short name from the [config file](#config-file). The default names are `qwen4`, `flash`, `gpt`, `gemma4` and `inkling`. Case does not matter.
- A Hugging Face repo in the local cache: `owner/repo`, or `owner/repo:QUANT` to pick one file.

ThetaSpool looks up a short name in `~/.thetaspool/models/<name>` (or `$THETASPOOL_MODELS`), and then in the Hugging Face cache.

| Option | Default | Meaning |
|---|---|---|
| `-p TEXT` | `Write a haiku about SSDs.` | Prompt |
| `-n N` | 1024 | Maximum answer tokens; reasoning is not counted, and reasoning alone stops at 4096 tokens or `-n` if higher |
| `--budget-gb GB` | memory free at start less the trunk (the part that is not locked) and 0.5 GB (1.5 GB on Windows on the CPU), at least 1 (within a cgroup limit). On Linux with swap, 1.2 GB instead of 0.5 GB if the trunk was copied. On the CPU the default also makes room for long requests and, on Linux and Windows, follows free memory. On Metal, when not every expert fits, the default is at most 0.83 of the GPU's recommended working set less the trunk, at least 1 | Expert cache size. When it holds every expert, all are read at start and pinned in RAM |
| `--cpu` | off | Run on the CPU even where a GPU is found |
| `--threads N` | On the CPU: prompts use all physical cores; replies use the performance cores on Apple silicon and on hybrid Linux CPUs (all their threads if fewer than 4 performance cores), else all physical cores. With a GPU: the reply number for both | Compute threads (all commands), for prompts and replies. While a CPU reply of a Qwen model streams many experts from the SSD, its one-token passes use two thirds of them, leaving the rest to the reads |
| `--batch N` | 2048 on Metal, else 4096 | Prompt tokens processed together |
| `--io-threads N` | 16 | Threads that read experts |
| `--direct-io` | off | Read experts with uncached reads (skip the OS page cache); always on Windows |
| `--no-lock` | off | On the CPU and on Metal, ThetaSpool keeps the trunk weights in memory by default. It locks them. On the CPU, if the lock fails (for example, a low memory-lock limit, `ulimit -l`, or on Windows), it copies them into private memory when they fit. `run` and `serve` also hold a Q8_0 output head in private memory, split in two halves, so that a greedy pick (`run`, or temperature 0) reads about half of it; this needs x86-64. This switch turns off all of it. It does not turn off the lock of cached experts on macOS. |
| `--raw` | off | Send the prompt as is, without the chat template |
| `--raw-output` | off | Print the full generated output, including GPT-OSS Harmony channels; by default `run` prints only GPT-OSS user-facing content, no Gemma 4 thought channel and only Inkling 2 text messages |
| `--think` | off | Let the model think (default: empty think block) |
| `--ignore-eos` | off | Meant for benchmarks: never pick an end token, so the reply has exactly `-n` tokens |
| `--mtp [FILE]` | off | Turn on drafting with the model's draft model. Alone, it finds the file next to the model: `mtp-*.gguf` for Qwen, `eagle3-*.gguf` for gpt-oss. With FILE, it uses that GGUF (for Qwen4: `mtp-Qwen4-35B-A3B-Q8_0.gguf`, for gpt-oss-20b: `eagle3-gpt-oss-20b-Q8_0.gguf`). gpt-oss drafts run on the CPU and on Metal. With CUDA or Vulkan, add `--cpu`. |
| `--draft N` | 3 with `--mtp`, else 0 | The maximum number of tokens drafted per step. A step drafts fewer tokens when the draft model is not sure, below 60% that all of them are right. `--draft 0` turns drafting off. On Metal, 4 or more is much slower than 3. Output is unchanged, faster when most experts fit in RAM, slower when they stream from the SSD |
| `--repeat N` | 1 | Run the prompt N times in one process, for benchmarks. Only the first reply is printed; each run prints its statistics |

Writes the generated text to stdout and statistics to stderr.

## `thetaspool serve <model> [options]`

OpenAI-compatible HTTP server: `POST /v1/chat/completions` (messages, `tools`,
`stream`, `max_tokens`, `temperature`, `top_p`, `seed`, `stop`,
`reasoning_effort`, `chat_template_kwargs`), `GET /v1/models`, `GET /health`.
Anthropic Messages API: `POST /v1/messages` (text, tools, streaming; images are
ignored) and `POST /v1/messages/count_tokens`.
The prompt is rendered with the GGUF's own chat template. Requests run one at a
time. The server keeps model states before the last message, and at the start and end of recent replies, and
reuses the longest one that prefixes the next prompt; `usage.prompt_tokens_details.cached_tokens`
reports how many tokens were reused.

`max_tokens` and `max_completion_tokens` (default 4096) limit the answer tokens
only. Reasoning is not counted. This differs from the OpenAI and Anthropic APIs,
where the limit includes reasoning. `usage` still counts all generated tokens.
As a safety stop, reasoning alone stops at 4096 tokens, or at the limit if it is
higher, with the finish reason `length`.

| Option | Default | Meaning |
|---|---|---|
| `--host H` | 127.0.0.1 | Address to listen on |
| `--port P` | 8080 | Port |
| `--alias NAME` | the GGUF's `general.name`, lower-case (`qwen4-35b-a3b`) | Model name reported by the API |
| `--states N` | 4 | Model states kept in memory for reuse |
| `--no-saved-states` | off | Do not save or use prompt states on disk (`~/.thetaspool/states`) |
| `--skills A,B` | all | Which of the config file's `skills` to give to agents; `none` for none |
| `--log FILE` | none | Append stdout and stderr to FILE (for services) |

Also `--budget-gb`, `--threads`, `--batch`, `--io-threads`, `--cpu`, `--direct-io`, `--no-lock`, `--mtp`, `--draft` as for `run`.

## `thetaspool prime <model> [options] [-- agent options]`

Read the config file's `skills` for a coding agent once, and keep a state for each
skill, and one for all, in `~/.thetaspool/primed/<model>` for `serve`. No server may run on the port.
[How to use it](../how-to/run-and-serve.md#start-pi-with-skills-already-read).

| Option | Default | Meaning |
|---|---|---|
| `--agent NAME` | `pi` | The agent. Only `pi` is supported |
| `--port P` | 8080 | The port in the agent's settings for this server |
| `-- OPTIONS` | none | Options for the agent, such as `--thinking low`. Use the same ones later |

It also takes the model options of `serve`. Pass `--cpu` and `--mtp` if you serve
with them: a state fits only the same ones.

## `thetaspool bench-io <model> [options]`

Load experts with uniformly random routing and no compute. Reports ms per token,
GB/s read and the cache hit rate. Options: `--budget-gb`, `--tokens` (default 20), `--io-threads`, `--direct-io`.

## `thetaspool perplexity <model> -f FILE [--ctx N] [--chunks N]`

Perplexity of a text file over consecutive chunks of `--ctx` tokens (default 512),
with the second half of each chunk scored.

## `thetaspool inspect <model>`

Print the GGUF metadata and a summary of tensor types and sizes. Works on a
partial download, since it reads only headers.

## `thetaspool tokenize <model> TEXT`

Print the token ids of `TEXT` and their decoding.

## `thetaspool next <model> TEXT`

Print the 10 most probable next tokens after `TEXT`, with their probabilities.
`TEXT` is raw: no chat template.

## `thetaspool probe <model> TEXT`

Print per-layer sums of the model state for `TEXT`, to debug a backend.

## `thetaspool pull <name> [--mtp]`

Download a model by short name from the [config file](#config-file).
`--mtp` also downloads its draft model file. If the model is already in the models folder, only the draft file is downloaded.
Without `--mtp`, `pull` neither downloads nor deletes a draft file.
Files are saved as plain GGUF files in `~/.thetaspool/models/<name>` (`%USERPROFILE%\.thetaspool\models\<name>` on Windows).
Set `THETASPOOL_MODELS` to store models in another folder.

`pull` uses `curl` and checks free disk space before it starts.
If every file is already in the local Hugging Face hub cache, `pull` reports that path and downloads nothing.
Each file downloads to `<file>.part` so a later run resumes from the bytes already on disk.
Before renaming `.part` to the final name, `pull` checks the file's size and SHA-256 against the Hugging Face metadata; on a mismatch it deletes the `.part` file and exits with an error.

`HF_ENDPOINT` overrides the Hugging Face host (default `https://huggingface.co`).
`HF_TOKEN` is sent as a bearer token when set.

## `thetaspool list`

Print one line for each short name in the [config file](#config-file), in file order.
Each line shows the short name, the Hugging Face repo, the download size in GB without the draft file, and the local path if present.
An unknown size shows as `-`.

## Config file

The file `~/.thetaspool/config.yaml` holds the short names (`%USERPROFILE%\.thetaspool\config.yaml` on Windows).
`THETASPOOL_MODELS` does not move this file.

```yaml
models:
  qwen4:
    repo: ggml-org/Qwen4-35B-A3B-GGUF
    quant: Q4_K_M
    mtp: mtp-Qwen4-35B-A3B-Q8_0.gguf
    size_gb: 32.9
```

| Field | Required | Meaning |
|---|---|---|
| name (the key) | yes | A free label that you can change. It is what you type, and the model folder name |
| `repo` | yes | Hugging Face repo, `owner/name` |
| `quant` | yes | Text in the file names of the quantization. Case does not matter |
| `mtp` | no | Draft model file (MTP for Qwen4, EAGLE-3 for gpt-oss): a file name or a path in the repo, ending in `.gguf` |
| `size_gb` | no | Download size that `list` shows, without the draft model file |

`skills`, next to `models`, is optional: a list of skills from `~/.agents/skills`
that `serve` gives to agents, such as `skills: [implement, tdd]`. Run
[`thetaspool prime`](#thetaspool-prime-model-options----agent-options) after you change it.

- A name and each half of `repo` use letters, digits, `.`, `_` and `-`. They do not start with `.` or `-`.
- A typed name matches in any case. The folder uses the name as the file writes it.
- If you change the name of a downloaded model, give its folder the same name.
- If the file exists, it is the only source of short names. You can add, change and remove models.
- If the file does not exist, ThetaSpool uses its built-in defaults.
- `pull` and `list` write the default file when it is absent. They never overwrite a file. Other commands only read it.
- If they cannot write the file, they print a warning and use the defaults.

A file that cannot be read or parsed is an error. So are these:

- an empty file, or no `models` key
- an unknown field
- an invalid value
- two names that differ only in case

The error shows the file path, and the line or the model name.
A file path or `owner/repo[:QUANT]` does not use this file.

## `thetaspool service <command>`

Register, control and inspect a per-user background service that runs `thetaspool serve`.
No root or administrator rights are needed.

| Command | Meaning |
|---|---|
| `thetaspool service install <model> [serve options]` | Check that `<model>` resolves, register the service to start at login, and start it. Replaces any existing service |
| `thetaspool service start` | Start the installed service |
| `thetaspool service stop` | Stop the running service without removing it |
| `thetaspool service status` | Print whether the service is installed and running, its PID, model, URL, `/health` result, and (on macOS and Windows when stopped) the last log error line |
| `thetaspool service logs [-f]` | Print the last 100 lines of the server log; `-f` follows new output |
| `thetaspool service uninstall` | Stop the service and remove its service file and stored state |

Each OS uses its own user service manager:

- **macOS:** launchd agent at `~/Library/LaunchAgents/dev.thetaplex.thetaspool.plist`, logs in `~/Library/Logs/thetaspool/serve.log`.
- **Linux:** systemd user unit at `~/.config/systemd/user/thetaspool.service` (honours `XDG_CONFIG_HOME`), logs via `journalctl --user -u thetaspool`.
- **Windows:** Task Scheduler logon task `\ThetaPlex\ThetaSpool`, logs in `%LOCALAPPDATA%\thetaspool\serve.log`.

Existing model and `--mtp` paths are stored as absolute paths.
On macOS and Linux, `install` copies `HF_HOME`, `HF_HUB_CACHE`, `HF_ENDPOINT` and `THETASPOOL_*` (never `HF_TOKEN`) into the service definition.
On Windows, Task Scheduler XML cannot set environment variables, so the task passes the saved ones to its supervisor (`service run --env K=V`).

## Environment variables

| Variable | Meaning |
|---|---|
| `THETASPOOL_MODELS` | Folder for pulled models. Default `~/.thetaspool/models` |
| `THETASPOOL_VULKAN` | `0` turns Vulkan off. `1` forces it on Intel and Qualcomm Adreno integrated GPUs, which use the CPU by default. A Mac uses Vulkan (a build with the `vulkan` feature and MoltenVK) only when this is set |
| `THETASPOOL_VULKAN_LANES` | GPU threads that share a matrix row for one token: 1, 2, 4 to 64. Default: the fastest of a few, timed on first use |
| `THETASPOOL_VULKAN_TILE` | Matrix rows a GPU thread takes for more than one token: 1 or 4. Default: timed on first use |
| `THETASPOOL_VULKAN_GB` | Most memory, in GB, for weights on the Vulkan GPU. Default: a quarter of the memory heap on an integrated GPU, else 9/10 of its free memory |
| `THETASPOOL_VRAM_GB` | Most VRAM, in GB, for CUDA. Default the free VRAM less 0.5 GB |
| `THETASPOOL_SIMD` | x86-64 with AVX-512: `avx2` keeps the CPU kernels to 256-bit registers, `avx512` uses 512-bit ones. Default: each kernel is timed at both widths when the model loads and the faster one is used; `THETASPOOL_PROFILE` shows the choice (ADR 46) |
| `THETASPOOL_PROFILE` | Set it to print the time and calls of each step on stderr |
| `HF_ENDPOINT` | Hugging Face host for `pull`. Default `https://huggingface.co` |
| `HF_TOKEN` | Bearer token for `pull` |
| `HF_HUB_CACHE` | Hugging Face cache to search for models. Default `$HF_HOME/hub` |
| `HF_HOME` | Default `~/.cache/huggingface` |

## `thetaspool --version`

Print `thetaspool <version>` and exit.
`-V` is a short form of `--version`.
