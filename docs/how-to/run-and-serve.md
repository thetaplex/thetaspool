# Run a model and serve an agent

How to get a model, pick memory settings for your machine, and connect an
agent to ThetaSpool's OpenAI-compatible server. Build first with `just setup`
(see the README); the binary is `./target/release/thetaspool`.

## Get a model

ThetaSpool reads standard GGUF files and picks the model code from the file.
Put each model in its own folder under `models/`:

```bash
hf download ggml-org/Qwen4-35B-A3B-GGUF --include "Qwen4-35B-A3B-Q4_K_M-*" --include "mtp-Qwen4-35B-A3B-Q8_0.gguf" --local-dir models/qwen4-35b-a3b
```

```bash
hf download ggml-org/gpt-oss-20b-GGUF gpt-oss-20b-MXFP4.gguf --local-dir models/gpt-oss-20b
```

| Folder | Model | Size |
|---|---|---|
| `models/qwen4-35b-a3b` | Qwen4-35B-A3B Q4_K_M in 3 parts, plus the MTP file for faster replies | 32.9 + 2.0 GB |
| `models/gpt-oss-20b` | gpt-oss-20b MXFP4 | 12.1 GB |

## Name the model

Every command takes the model as its first argument, the same way for every
model. Use the folder:

```bash
./target/release/thetaspool run models/gpt-oss-20b -p "Hi"
```

These also work:

| Form | Example |
|---|---|
| A `.gguf` file; one part of a split model brings the others | `models/qwen4-35b-a3b/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf` |
| A Hugging Face repo already in the cache (`hf download` without `--local-dir`); add `:QUANT` if it holds several | `ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M` |

A folder must hold one model; files named `mtp-*` or `mmproj-*` are companions
and are skipped. The cache is `$HF_HUB_CACHE`, else `$HF_HOME/hub`, else
`~/.cache/huggingface/hub`. ThetaSpool never downloads.

## Run a prompt

```bash
./target/release/thetaspool run models/qwen4-35b-a3b -p "Explain SSD wear levelling in two sentences."
```

The reply goes to stdout; the backend, cache size and speed go to stderr.
`-n` caps the reply length (default 128 tokens). `--think` lets Qwen4 reason
before answering; gpt-oss always reasons, and its raw output shows the
`analysis` and `final` channels.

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
0.5 GB, at least 1 GB; inside a container the memory limit bounds it. For `serve`
on small machines, leave room for the saved states with a smaller budget. When every expert fits
(18.1 GB for Qwen4, 10.2 GB for gpt-oss), ThetaSpool reads them all at start
and pins them in RAM, and the first line on stderr says `all experts in RAM`.
To keep them all in RAM on a machine with less free memory, pass a budget at
least the experts' size, such as `--budget-gb 19`; close other programs first,
or they will be pushed into swap. On 8 GB, keep `--states 1` for long agent
sessions: each saved state of a 17k-token conversation takes about 0.6 GB.
Measured numbers are in [the benchmark report](../reference/benchmarks/2026-12-08-m3-pro.md).

On the CPU, ThetaSpool locks the trunk in memory, so the OS does not evict it
and read it again for each token. The first line on stderr then ends with
`trunk locked`. The lock needs a memory-lock limit of about 3 GB. Many Linux
systems allow only 8 MB, and then ThetaSpool prints `trunk lock failed` and
continues without the lock. Raise the limit in one of these ways:

- For one shell: run `sudo prlimit --pid $$ --memlock=unlimited`, then start
  ThetaSpool from that shell.
- For all your sessions: add the line `<your-user> - memlock 4194304` (KB) to
  `/etc/security/limits.conf`, then log out and log in again.

Check the limit with `ulimit -l`. `--no-lock` turns the lock off.

## GPU or CPU

On Apple silicon ThetaSpool runs on the GPU (Metal) and says
`backend: metal` at start. Other machines use the CPU by default (or CUDA when
built with `--features cuda`, below). Force the CPU with `--cpu`. On the CPU, `--threads N` sets the compute threads; the
default is the performance cores on Apple silicon and all CPUs elsewhere.

```bash
./target/release/thetaspool run models/qwen4-35b-a3b --cpu --threads 4 -p "Hi"
```

On Linux or Windows with an NVIDIA GPU, build with the `cuda` feature. It needs
the NVIDIA driver and NVRTC at run time (in the CUDA toolkit, or the
`nvidia-cuda-nvrtc` pip package), not at build time. ThetaSpool then says
`backend: cuda` and keeps as many experts in VRAM as fit; the rest stream from
RAM or the SSD. `THETASPOOL_VRAM_GB` caps the VRAM it uses.

```bash
cargo build --release --features cuda
```

On other GPUs (Intel Iris Xe and Arc, AMD Radeon, Qualcomm Adreno), build with
the `vulkan` feature. It needs only the GPU's normal driver at run time, which
includes Vulkan on current Windows and Linux. ThetaSpool then says
`backend: vulkan` and runs the Q8_0 and Q4_K trunk matrices on the GPU; other
work stays on the CPU (ADR 17). `THETASPOOL_VULKAN_GB` caps the memory the
weights take on the GPU, and `THETASPOOL_VULKAN=0` turns it off.

```bash
cargo build --release --features vulkan
```

## Faster replies with MTP (Qwen4)

Qwen4 ships a small draft block in a separate file. With it, ThetaSpool drafts
three tokens at a time and keeps those the full model agrees with. The output
is the same; decoding is 10–20% faster on the CPU.

```bash
./target/release/thetaspool run models/qwen4-35b-a3b --mtp auto -p "Explain SSD wear levelling in two sentences."
```

`--mtp auto` finds the `mtp-*.gguf` next to the model's files; `--mtp FILE`
names it. `--draft N` changes the number of drafted tokens (default 3; 0 turns drafting off).
`serve` takes the same options.

## Serve an agent

```bash
./target/release/thetaspool serve models/qwen4-35b-a3b --budget-gb 1.5 --states 1
```

The server listens on `http://127.0.0.1:8080/v1` (`--host`, `--port` to change)
and serves `POST /v1/chat/completions` with tools and streaming, `GET /v1/models`
and `GET /health`. The model name is the GGUF's own (`qwen4-35b-a3b`,
`gpt-oss-20b`); `--alias` changes it. Any API key is accepted.

Point a client at it. With `curl`:

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d '{"messages":[{"role":"user","content":"Say hello in five words."}],"reasoning_effort":"off"}'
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
