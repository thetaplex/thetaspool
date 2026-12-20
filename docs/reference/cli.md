# CLI reference

## `thetaspool run <model> [options]`

Generate text greedily.

`<model>`, for every command: a folder holding one model (`models/gpt-oss-20b`),
a `.gguf` file (a split part brings its sibling parts), or a Hugging Face repo
in the local cache (`owner/repo`, or `owner/repo:QUANT` to pick one of several files).

| Option | Default | Meaning |
|---|---|---|
| `-p TEXT` | `Write a haiku about SSDs.` | Prompt |
| `-n N` | 128 | Maximum new tokens |
| `--budget-gb GB` | memory free at start less the trunk (the part that is not locked) and 0.5 GB, at least 1 (within a cgroup limit) | Expert cache size. When it holds every expert, all are read at start and pinned in RAM |
| `--cpu` | off | Run on the CPU even where a Metal GPU is found (macOS) |
| `--threads N` | performance cores on Apple silicon, else all CPUs | Compute threads (all commands) |
| `--batch N` | 2048 on the GPU, 4096 on the CPU | Prompt tokens processed together |
| `--io-threads N` | 16 | Threads that read experts |
| `--direct-io` | off | Read experts with uncached reads (skip the OS page cache) |
| `--no-lock` | off | On the CPU, ThetaSpool keeps the trunk weights in memory by default: it locks them, or, if the lock fails (for example, a low memory-lock limit, `ulimit -l`, or on Windows), it copies them into private memory when they fit. This switch turns off both. |
| `--raw` | off | Send the prompt as is, without the chat template |
| `--raw-output` | off | Print the full generated output, including GPT-OSS Harmony channels; by default `run` prints only GPT-OSS user-facing content |
| `--think` | off | Let the model think (default: empty think block) |
| `--mtp FILE\|auto` | none | GGUF holding the model's MTP draft block (for Qwen4: `mtp-Qwen4-35B-A3B-Q8_0.gguf`); `auto` finds the `mtp-*.gguf` next to the model |
| `--draft N` | 3 with `--mtp`, else 0 | Tokens drafted per step; output is unchanged, only faster |

Writes the generated text to stdout and statistics to stderr.

## `thetaspool serve <model> [options]`

OpenAI-compatible HTTP server: `POST /v1/chat/completions` (messages, `tools`,
`stream`, `max_tokens`, `temperature`, `top_p`, `seed`, `stop`,
`reasoning_effort`, `chat_template_kwargs`), `GET /v1/models`, `GET /health`.
Anthropic Messages API: `POST /v1/messages` (text, tools, streaming; images are
ignored) and `POST /v1/messages/count_tokens`.
The prompt is rendered with the GGUF's own chat template. Requests run one at a
time. The server keeps model states at the start and end of recent replies and
reuses the longest one that prefixes the next prompt; `usage.prompt_tokens_details.cached_tokens`
reports how many tokens were reused.

| Option | Default | Meaning |
|---|---|---|
| `--host H` | 127.0.0.1 | Address to listen on |
| `--port P` | 8080 | Port |
| `--alias NAME` | the GGUF's `general.name`, lower-case (`qwen4-35b-a3b`) | Model name reported by the API |
| `--states N` | 3 | Model states kept for reuse |

Also `--budget-gb`, `--threads`, `--batch`, `--io-threads`, `--mtp`, `--draft` as for `run`.

## `thetaspool bench-io <model> [options]`

Load experts with uniformly random routing and no compute. Reports ms per token,
GB/s read and the cache hit rate. Options: `--budget-gb`, `--tokens` (default 20), `--io-threads`.

## `thetaspool perplexity <model> -f FILE [--ctx N] [--chunks N]`

Perplexity of a text file over consecutive chunks of `--ctx` tokens (default 512),
with the second half of each chunk scored.

## `thetaspool inspect <model>`

Print the GGUF metadata and a summary of tensor types and sizes. Works on a
partial download, since it reads only headers.

## `thetaspool tokenize <model> TEXT`

Print the token ids of `TEXT` and their decoding.
