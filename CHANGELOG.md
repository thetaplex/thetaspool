# Changelog

All notable changes are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- `skills` in `config.yaml` lists skills from `~/.agents/skills` that `serve` gives to agents. `thetaspool prime <model>` reads them once and keeps the state in `~/.thetaspool/primed/<model>` (ADR 54). Only Pi is supported, and a gpt-oss state is of use for one day.
- `serve` saves the state after an agent's instructions and tools in `~/.thetaspool/states`, and uses it after a restart (ADR 52). User messages and replies are not saved. With gpt-oss-20b on the CPU (M3 Pro), the first request after a restart, 3,882 prompt tokens, takes 2.2 s where it took 36.9 s. `--no-saved-states` turns it off.

### Changed

- Attention on the CPU is faster, which helps most in long conversations (ADR 53). Adding about 4,000 tokens to a 4,146-token gpt-oss-20b conversation takes 12.7 s in attention where it took 32.4 s, and the whole request 40 s where it took 59 s (M3 Pro). On an i7-1265U laptop the attention takes 37.7 s where it took 110.8 s. Prompts of about 5,000 tokens are 13% faster with Gemma 4 and 25% faster with Inkling 2 Mini (M3 Pro, one run each). The reply wording can differ from earlier versions.
- Windows: ThetaSpool asks Windows not to slow it down to save power (ADR 51). The text does not change.

### Fixed

- `serve` sends a comment every 15 seconds while a streamed request waits or its prompt is read. Agents that give up on a silent server, such as Pi after 5 minutes, no longer drop long requests.

## [0.3.0] - 2026-12-29

### Added

- Gemma 4 26B A4B (`gemma4`), text only, on Metal, Vulkan and the CPU: CUDA GPUs are not used for it yet (ADR 41). The short name `gemma4` is Google's QAT Q4_0 file (14.4 GB). An existing `config.yaml` needs the new entry (ADR 39).
- Inkling 2 Mini (`inkling2_loop`), text only, on the CPU and Vulkan: Metal and CUDA are not used for it yet. The short name `inkling` is bartowski's Q4_K_M file (18.7 GB). An existing `config.yaml` needs the new entry (ADR 40).

### Changed

- Vulkan runs the routed experts on the GPU, and keeps weights in the GPU's own memory: MXFP4, Q4_0, IQ4_NL, Q8_0, Q4_K and Q5_K (ADR 50). Trunk products and the attention of gpt-oss, Gemma 4 and Inkling run there too, with kernel shapes timed on first use. A discrete GPU is chosen before an integrated one. The default memory budget of a discrete GPU is now 9/10 of its free memory. On a Tesla T4, gpt-oss-20b reads a 1,302-token prompt at about 149 tok/s where it read 13.8, and replies at 35 tok/s where it did 4.5, once warm; the first prompts are slower.
- CPU prompts are faster on ARM64 when one or two query heads share a KV head, as in most Gemma 4 layers: about 9% for a 1,390-token Gemma 4 prompt (M3 Pro). The text does not change.
- Gemma 4 on the CPU does its norms, GELU, RoPE and output softcap on all threads, which takes a reply token from 55 to 53 ms and a prompt from 66 to 70 tok/s (M3 Pro, 6 pairs). The text does not change.
- Inkling 2 Mini on the CPU is faster: prompt 21.9 to 43.8 tok/s and reply 8.7 to 11.5 tok/s (M3 Pro, mean of 3 runs, a 1,474-token prompt and a 512-token reply). The reply wording can differ from earlier versions.
- Q5_K, Q4_1, Q5_1 and IQ4_XS weights use 8-bit activations, as the other quantised types do (ADR 44). Greedy text of models with Q5_K tensors (Inkling 2 Mini, Qwen4 Flash) can differ.
- The CPU, Metal and CUDA keep attention keys and values as f16, as llama.cpp does, so attention state is half the size: for a 1,390-token Gemma 4 prompt and a 256-token reply on Metal, 370.6 MB where it was 741.2 MB (M3 Pro). The reply wording can differ from the f32 one (ADR 45).
- With f16 keys and values, gpt-oss-20b on CUDA (Tesla T4, means of warm runs) reads a 1,302-token prompt at 723 tok/s where it read 719 and replies at 51.5 tok/s where it was 51.2, in 11.7 GB of graphics memory where it took 11.9. After a 6,514-token prompt: prompt 773 to 794 tok/s, reply 40.2 to 44.6 tok/s, attention state 653 to 326 MB.
- gpt-oss prompts on CUDA run their MXFP4 expert products on larger tiles: 723 to 981 tok/s for the 1,302-token prompt and 794 to 1,100 tok/s for the 6,514-token one (Tesla T4). The text does not change.
- On x86-64 with AVX2 and F16C, attention with one or two query heads per KV head scores eight keys at a time, and reads f16 keys four at a time where it read them one at a time.
- On x86-64, a prompt converts the f16 keys and values of one layer to f32 once, not once for every query, and the memory budget counts that copy. The text does not change. On an AMD Zen 3 without AVX-512, replies of this version are about 9% faster than before (7.3 to 7.9 tok/s, gpt-oss-20b, 888-token prompt) and prompts are equal.
- A reply token on the CPU sums attention values in more, smaller jobs; with one or two threads it no longer copies every key and value first (reply 9.5 to 10.4 tok/s on 2 threads, 6.6 to 7.3 on 1, M3 Pro).
- A state with f16 keys and values is counted at its true size, so `serve` reserves half as much for saved states.
- CPU replies are faster: each thread takes neighbouring work first (ADR 47). The text does not change.
- On machines with two kinds of core, CPU prompts use all physical cores. Replies still use the performance cores on macOS and Linux, and all physical cores on Windows. `--threads` sets both. GPU backends do not change (ADR 49).
- gpt-oss on macOS uses the thread team for CPU replies, as other models do: 25.5 to 27.0 tok/s (M3 Pro, mean of 6 pairs). The text does not change (ADR 48).
- `serve` also keeps the model state from before the last message. A chat whose last message is replaced in the next request, such as a router's note, no longer reads the whole prompt again. `--states` is now 4 by default, which holds one more state in memory.
- x86-64 CPUs with AVX-512 use 512-bit kernels for the matrix products and attention where they are faster, timed when the model loads. The text does not change. `THETASPOOL_SIMD=avx2` or `avx512` sets the width (ADR 46). With the other CPU changes, gpt-oss-20b on an AMD Zen 5 reads a prompt at 140 tok/s where it read 123.
- Faster prompt processing on ARM64 CPUs: Qwen4 reads a 1,352-token prompt about 25 % faster on an M3 Pro. Models with 8-bit or 4-bit weights gain from the matrix products; the text does not change.
- gpt-oss replies on CUDA are faster after longer prompts: 32.6 to 44.1 tok/s after a long prompt and 44.2 to 49.6 after a medium one (Tesla T4, ADR 42).

### Fixed

- On Metal, a GPU that allows fewer threads in a threadgroup than the prompt attention kernel needs no longer gives wrong output: it takes the general kernel. Any other kernel over the limit stops with an error.
- A model that almost fills the RAM is no longer killed out of memory on Linux: the budget counts the tokenizer and all batch rows, an evicted expert is unlocked, and the cache gives way when free memory runs short (ADR 43).
- `serve` with gpt-oss failed with "cannot perform a containment check on this value" when a chat had an assistant message with null `content`, as clients send after a tool call. It also failed on `content` given as a list of text parts.

## [0.2.0] - 2026-12-26

### Added

- `--mtp` drafts for gpt-oss with an EAGLE-3 model (`eagle3-*.gguf`), on the CPU and Metal. Greedy text is unchanged. On Metal (M3 Pro), the gain depends on the prompt and is often zero. `pull gpt --mtp` gets the file (0.9 GB). An existing `config.yaml` needs the new `mtp` line (ADR 38).
- The short names and their details are in `~/.thetaspool/config.yaml`. You can add, change or remove models. `pull` and `list` write this file when it is absent. See the [config file](docs/reference/cli.md#config-file) and ADR 37.
- A release benchmark compares each `vX.Y.0` with the previous release and llama.cpp on AWS. See the [definition](docs/reference/benchmarks/release-benchmark.md).
- `run --ignore-eos`, meant for benchmarks: no end token is picked, so the reply has exactly `-n` tokens.
- `run` prints a `first token` line on stderr, before the statistics, with the time to the first token and to the first visible text.

### Changed

- `--mtp` on Metal is about 10% faster when experts stream from the SSD. It reads experts ahead of the router and no longer computes unused rows.
- **Breaking:** `pull` downloads the draft model file only with `--mtp`. Before, `pull qwen4` always got the MTP file. `pull flash --mtp` now gets one too.
- **Breaking:** the default short name `flash` replaces `qwen3.8-flash-next`. The old name no longer works unless you put it in `config.yaml`.
  - Rename the folder `~/.thetaspool/models/qwen3.8-flash-next` to `flash`, or use the old name in `config.yaml`. If you do neither, `pull` downloads the model again.
  - If the service used the old name, run `thetaspool service install flash` again.
- **Breaking:** the default short name `gpt` replaces `gpt-oss-20b`. The old name no longer works unless you put it in `config.yaml`.
  - Rename the folder `~/.thetaspool/models/gpt-oss-20b` to `gpt`, or use the old name in `config.yaml`. If you do neither, `pull` downloads the model again.
  - If the service used the old name, run `thetaspool service install gpt` again.
- `--cpu` no longer starts a GPU backend first.
- On Metal (macOS 15 or later), when all experts stay in RAM, they are kept resident on the GPU once loaded, for faster replies (ADR 35, [measurements](docs/reference/benchmarks/2026-12-26-metal-resident-m3-pro.md)).
- Metal: cold starts from a slow drive are faster. A layer waits only for the experts it uses while the rest load, n-gram rows no longer wait behind them, and the background load reads in file order (ADR 34, [measurements](docs/reference/benchmarks/2026-12-26-usb-ssd-m3-pro.md)).
- Metal: replies and prompts are faster when experts stream from the drive. The next layer's experts are read ahead, prompts read only routed and guessed experts, and reads go in file order (ADR 34).
- macOS: ThetaSpool locks cached experts in memory, and on Metal the trunk too, so the OS does not drop them and read them again (ADR 34).
- Metal: while experts stream, the default expert cache is smaller, to stay within what the GPU keeps resident (ADR 34). `--budget-gb` is unchanged.
- The default token limit of `run` is 1024 (was 128).
- On Metal, gpt-oss-20b shares key and value loads across eight query heads during generation (ADR 32).
- With `--mtp`, Qwen updates the draft cache after a prompt or verification without loading or running the draft block's experts for those updates (ADR 31).
- CUDA keeps new gpt-oss attention keys and values on the device until the CPU reads the cache.
- CUDA: gpt-oss-20b prompts read each key and value once for eight query heads, on tensor cores in half precision (ADR 33). Greedy text can differ, because the new kernel rounds differently.
- CPU on x86-64 with AVX-512 VNNI but no AVX-VNNI, such as Intel Cascade Lake: prompts and replies use the VNNI kernels, for faster prompts and replies.
- CPU: replies and prompts are faster ([measurements](docs/reference/benchmarks/2026-12-25-windows-laptop-cpu.md)). One-token passes run on their own thread team (ADR 23, except gpt-oss on macOS, ADR 29), and, when a Qwen reply streams many experts from the SSD, it reads them ahead of the router and computes on two thirds of the threads (ADR 26).
- CPU on x86-64: `run` and `serve` hold a Q8_0 output head in private memory, split in two, so that a greedy pick reads about half of it (ADR 24). The backend line says `head split (N GB)`; `--no-lock` turns it off.
- Windows, CPU: once the trunk is copied, the model files are no longer mapped, so experts are read many at once (ADR 25). While experts are streamed, a small read now and then keeps the drive out of its low-power state.
- CPU: the default expert cache makes room for a long request. On Windows it also leaves 1.5 GB free at start instead of 0.5 GB, shrinks while less than 1 GB is free and grows back later (ADR 27). A `--budget-gb` that does not fit gets a warning.
- With `THETASPOOL_PROFILE`, each step shows its calls, and `run` prints the prompt and the reply apart. With drafting, `run` also prints the number of reply passes.
- Metal: with `--mtp`, Qwen4 replies are 1.7 to 1.9 times faster than in 0.1.4 on an M3 Pro, and 2 to 22% faster without MTP ([measurements](docs/reference/benchmarks/2026-12-24-metal-m3-pro.md)). The MTP block now runs on the GPU in one submission, drafting stops when a draft is unlikely to be accepted, and long contexts share attention work between tokens.
- CUDA: Qwen4 runs much faster on a T4 than in 0.1.4: prompts of 900 to 4,900 tokens 8 to 13 times, replies 1.5 to 1.8 times, and 7 to 9 times with `--mtp` ([measurements](docs/reference/benchmarks/2026-12-24-cuda-t4.md), ADR 22).
- CUDA: Qwen4 replies on a T4 are a further 7% faster on average, and 9% with `--mtp`. A layer waits only for copies of experts that it uses, and the CPU computes missed experts in about half the time (AVX-512 VNNI, on the thread team of ADR 23; ADR 30).
- CUDA: greedy text can differ from 0.1.4, because the new kernels round differently. The same prompt still gives the same text, with MTP on or off.
- The expert cache counts its budget in bytes, not in experts, so the larger MTP experts no longer take it over the budget.
- Vulkan on Qualcomm Adreno uses the CPU by default, as Intel does (ADR 28); `THETASPOOL_VULKAN=1` forces the GPU.

### Removed

- **Breaking:** The `auto` value of `--mtp`. Use `--mtp`.

### Fixed

- Vulkan on Adreno chose a memory type the driver refuses, so all products silently ran on the CPU.
- Q8_0 products were wrong on Vulkan on Adreno.
- Metal: a rare panic, `cannot wrap N bytes of weights`, while experts were locked in the background.
- `run` with gpt-oss could print nothing when the reasoning used all `-n` tokens. `-n` and the `serve` limits `max_tokens` and `max_completion_tokens` now count only answer tokens (ADR 36).

## [0.1.4] - 2026-12-22

### Changed

- MTP is off by default. Short names no longer turn it on; pass `--mtp` (or `--mtp FILE`). `--mtp auto` still works. On 8 GB, MTP made agent turns slower (71.0 s against 63.7 s).

### Fixed

- Windows: the start-up note says "direct reads", not "mapped reads"; Windows always reads experts uncached.

## [0.1.3] - 2026-12-22

### Added

- Release candidates (`vX.Y.Z-rc.N` tags) and smoke-test scripts for maintainers; see docs/how-to/release.md.

### Fixed

- Windows binaries no longer need the Visual C++ Redistributable (`VCRUNTIME140.dll`): the C runtime is linked in.
- `--help`, `-h` and `help` print the usage and exit with 0, not 1.
- macOS: `service start` after `service install`, and `service stop` then `service start`, no longer fail with a launchctl bootstrap error.

## [0.1.2] - 2026-12-21

### Fixed

- The automatic Vulkan probe no longer shows driver errors such as Mesa's `TU: error: ... failed to open device` in WSL. With `THETASPOOL_VULKAN` set, they still show.
- `run` with MTP drafts prints the `drafts accepted` line on its own line, not after the reply.

## [0.1.1] - 2026-12-21

### Fixed

- `service install` from a Homebrew install stores the stable `<prefix>/opt/thetaspool/bin/thetaspool` path, not the versioned Cellar path that `brew upgrade` deletes. If you ran `service install` from Homebrew 0.1.0, run it again after upgrading.

## [0.1.0] - 2026-12-21

### Added

- Prebuilt binaries for macOS arm64, Linux x86_64 and aarch64, and Windows x86_64 and arm64, with `SHA256SUMS`. Linux and Windows binaries include CUDA and Vulkan. Install with Homebrew, `install.sh` or `install.ps1`. winget support is planned ([ADR 21](docs/adr/0021-prebuilt-binaries-registry-and-service.md)).
- Release archives have GitHub build provenance attestations (`gh attestation verify <file> -R thetaplex/thetaspool`).
- `thetaspool pull <name>` downloads a tested model (`qwen4`, `qwen3.8-flash-next`, `gpt-oss-20b`) into `~/.thetaspool/models/<name>` (`THETASPOOL_MODELS`), with resume and SHA-256 checks. A copy already in the Hugging Face cache is used, not downloaded again.
- Short model names work in every command; `qwen4` turns on `--mtp auto`. `thetaspool list` shows them.
- `thetaspool service install|start|stop|status|logs|uninstall` runs `serve` as a per-user service: a launchd agent, a systemd user unit or a logon scheduled task.
- `serve --log FILE` and `thetaspool --version`.
- `serve` answers the Anthropic Messages API at `POST /v1/messages` (text, tools, streaming; images ignored), translated to the chat path (ADR 20).
- Trunk copy on the CPU when the lock fails or on Windows ([ADR 19](docs/adr/0019-trunk-copy-when-the-lock-fails.md)). The backend line says `trunk copied (N GB)`. `--no-lock` turns off both the lock and the copy.
- Vulkan backend (`--features vulkan`) for Intel Iris Xe, AMD and Qualcomm Adreno GPUs: Q8_0 and Q4_K trunk matrices run on the GPU; the loader is opened at run time (ADR 17).
- Metal: Qwen3.8-Flash-Next runs on the GPU: split tensors and Q5_K weights have GPU kernels.
- CUDA: split tensors on the Qwen4 layer path; the older per-op path hands split files to the CPU.
- Qwen3.8-Flash-Next (177B, about 6B active, `qwen4exp`) runs on the CPU; the loader accepts split tensors (`attn_qkv` + `attn_gate`, `ssm_beta` + `ssm_alpha`, `hc_*_down` + `hc_*_inject`) besides the fused ones, and takes the layer kinds from `full_attention_interval` when `attention.recurrent_layers` is missing (ADR 16).
- `scripts/aws-bench/qwen.sh` takes `MODEL=m/<dir>`.
- CUDA: Qwen4's layers run on the GPU with one wait per layer (ADR 15); on a T4, decode 18 tokens/s fresh and 30.5 warm.
- One way to name the model for every command: a Hugging Face repo in the local cache (`owner/repo[:QUANT]`), a `.gguf` file (a split part brings its siblings) or a folder. `--mtp auto` finds the MTP file next to the model.
- How-to guide: run a model, memory settings for 8 and 16 GB, GPU or CPU, MTP, serving agents.
- `serve` names the model after the GGUF's `general.name` by default.
- GGUF loader with ggml quant formats Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS, IQ4_NL, F16, BF16, F32. Companion `mtp-*`/`mmproj-*` files in a model folder are skipped.
- Uncached direct reads on macOS (`F_NOCACHE`), Linux (`O_DIRECT`) and Windows (`FILE_FLAG_NO_BUFFERING`).
- Expert LRU cache with a byte budget and background loads.
- Qwen4-35B-A3B (`qwen4exp`) forward pass: Gated DeltaNet, QSA sparse attention, MoE, hyper-connections, n-gram embeddings.
- Tokenizer built from the GGUF vocabulary.
- `thetaspool run`, `bench-io`, `inspect` and `tokenize` commands.
- Batched prompt processing (`--batch`, default 512): each weight and expert is read once per batch.
- `--threads` option and `perplexity` command.
- `thetaspool serve`: OpenAI-compatible chat server with tool calls, streaming and prompt-state reuse.
- `scripts/agent_bench.py`: time per agent turn.
- gpt-oss (`gpt-oss` architecture): sliding-window attention with sinks, YaRN RoPE, biased MoE; the architecture is chosen from the GGUF.
- Quant types MXFP4, Q4_0, Q4_1, Q5_0, Q5_1; integer dot paths for MXFP4, Q4_0, Q5_0 and Q6_K.
- o200k tokenizer (`gpt-4o` pre type), harmony reply format (reasoning, content, tool calls) in `serve`, `strftime_now` in chat templates.
- `run` renders the prompt with the GGUF's chat template (Qwen4 keeps its bare prompt).
- Speculative decoding with the model's MTP block (`--mtp`, `--draft`): drafts several tokens, verifies them in one batch, keeps the output identical.
- `scripts/agent_bench.py --task code`: a longer agent session over `src/` (17k-token context).
- SIMD 8-bit dot products: NEON dot product on ARM64, AVX2 on x86-64, chosen at run time.
- Metal backend on Apple silicon, chosen at start-up when a unified-memory GPU is found; `--cpu` forces the CPU path. See ADR 4.
- Every architecture on the GPU through shared ops, with a CPU fallback per op; gpt-oss runs on Metal. GPU kernels for MXFP4, Q4_0, Q5_0 and Q6_K. Top-k routing on the GPU when every expert is in RAM. See ADR 6.
- CUDA backend for NVIDIA GPUs (feature `cuda`): driver and NVRTC loaded at run time, kernels for 14 weight types, experts cached in VRAM and streamed from RAM or SSD, CPU fallback when no GPU is found. See ADR 7.
- NEON unpacking of MXFP4, IQ4_NL and Q4_0 weights: gpt-oss decodes about 2.5 times faster on the CPU.
- ARM int8 matrix multiply (`smmla`, chosen at run time where the CPU has it) for prompt batches on the CPU; it rounds as the dot product kernel does, so a token gives the same result in a batch and alone.
- `--repeat N` for `thetaspool run`: runs the prompt and generation `N` times in one process with a fresh state each time, printing per-repetition stats and the generated text once.
- `run` statistics and `serve` request logs report the expert weights read from the model files, for the prompt and the reply (`experts read X GB prompt, Y GB reply`).

### Changed

- WSL2 mapped expert reads prefetch and populate file pages in the kernel instead of copying weights through a scratch buffer. Older kernels keep the buffered path.
- On integrated GPUs, single-token products use the CPU SIMD path instead of Vulkan submission and wait; the default expert-cache budget reserves room for Vulkan's shared-RAM weight cache. Intel integrated GPUs (Iris Xe) now default to the CPU because the scalar Vulkan kernels are slower; `THETASPOOL_VULKAN=1` forces Vulkan.
- Windows expert reads reuse one overlapped-I/O event per I/O thread instead of creating and closing a kernel handle per read.
- Qwen4's shared expert now runs while routed experts are still being read from disk, overlapping compute with I/O.
- Docs: no setup needed for the memory-lock limit. We added MTP guidance for small machines and a CPU comparison with llama.cpp in the benchmark summary.
- On the CPU, the trunk weights are locked in memory (`mlock`), so the OS no longer evicts them and reads them again for each token; on an 8 GB Linux host, agent turns were 10–13 % faster. The lock needs a memory-lock limit of about 3 GB (`ulimit -l`); if it fails, ThetaSpool continues without it. The expert-cache budget no longer subtracts the locked trunk twice. `--no-lock` turns it off ([ADR 18](docs/adr/0018-prompt-passes-and-sweep-eviction.md)).
- The CPU prompt pass no longer reads the next layer's experts ahead of time: on 8 and 16 GB that read 29–39 % unused experts, and the docs agent task is 19–30 % faster without it. The GPU path is unchanged ([ADR 18](docs/adr/0018-prompt-passes-and-sweep-eviction.md)).
- GPU attention for Qwen4 batches runs 8 tokens per threadgroup over the union of their keys; PLE reads each n-gram row once and mixes tokens in parallel; past the QSA budget the CPU picks keys while the GPU computes Q, K and V. 4.6k-token prompts are about 20% faster on an M3 Pro.
- Faster GPU decode when every expert is in RAM: about a third fewer serial GPU steps per token. Expert gate, up and activation run as one kernel; the shared expert runs beside the routed experts; the stream update and the next RMSNorm are one kernel; the hyper-connection gate input comes out of its matrix product; indexer keys are read after the token instead of with a wait.
- The expert cache size defaults to the memory free at start less 5 GB, at least 3 GB, instead of 3 GB. When every expert fits, all are read at start and pinned in RAM (ADR 5).
- The default expert cache is the memory free at start less the model's trunk and 1 GB, at least 1 GB (ADR 8). On 8 GB machines that is about 3.8 GB for Qwen4 and 5.2 GB for gpt-oss, instead of 3 GB.
- Faster prompt processing on the GPU (Metal) when every expert is in RAM, with output unchanged (ADR 9). All of a layer's routed experts run as one tiled product per projection; with every expert in RAM, a batch is routed and grouped by expert on the GPU, so layers no longer wait for the CPU; the DeltaNet recurrence keeps its state in registers; attention over 8 or more queries uses matrix products (flash attention); GPU buffers are reused as soon as the work that used them completes.
- Faster long prompts on the GPU (ADR 10), output unchanged: QSA attention past 2,048 tokens uses matrix products shared by each key group's 8 heads; QSA key selection runs in parallel and vectorised; prompt batches default to 2048 tokens on the GPU (512 on the CPU); routed-expert tiles hold 32 users at every batch size; n-gram rows are read while the GPU runs earlier layers. Qwen4 on an M3 Pro: 197 → 344 tokens/s at 4.6k tokens, 323 → 376 at 673.
- Faster CPU matrix products: integer dots run 4 rows at a time and reduce each row once instead of once per block; half-precision scales convert in one instruction on ARM64; BF16 rows run 4 at a time.
- CPU MoE computes each expert as soon as its own load finishes instead of waiting for every expert in the layer first, with bit-identical output.
- When every expert fits the budget, they are read in the background and locked as they arrive, so generation starts at once instead of after all are read (ADR 12).
- Single-token Q4K products on ARM64 keep weights in registers; small matrices split into smaller row chunks; the hyper-connection mix and DeltaNet convolution run in parallel. Results unchanged.
- Each model file is mapped once for the whole run and experts are windows into it, so expert misses no longer map and unmap memory.
- Single-token MXFP4 and Q8_0 products on ARM64 keep weights and scales in registers: 11–17 % faster per core, results unchanged.
- On Linux and macOS, experts are mapped from the page cache, so a restart finds them in memory instead of reading the SSD again; `--direct-io` keeps uncached reads (ADR 13).
- The default expert cache leaves 0.5 GB of free memory instead of 1 GB (ADR 12).
- CPU prompt batches default to 4,096 tokens (was 512): each expert is read once per batch, and the dense matmul works in 512-token chunks so the larger batch is as fast. A 4,661-token prompt with a 4.5 GB cache reads 36 GB of experts instead of 171 GB (ADR 18).
- A big CPU prompt pass no longer evicts the whole expert cache: experts it loads are evicted first, newest first, so the experts cached before it stay for the next prompt and the reply (ADR 18).

### Fixed

- x86-64: the AVX2 8-bit dot-product kernel is compiled with AVX2 again (closures in `rows4` and `rows_q8_body` prevented `#[target_feature]` inlining), and x86-64 now uses `F16C` scale conversion, 256-bit `MXFP4` / `IQ4NL` / `Q4_0` / `Q4K` unpacking, register-only single-token kernels, `AVX-VNNI` (`vpdpbusd`) when available, and 4-row AVX2 `BF16` and `F32` dot-product kernels with `FTZ`/`DAZ` subnormal flushing.
- CPU threading and memory defaults on Linux and Windows: `default_threads` uses P-cores or physical cores instead of all SMT logical CPUs; single-token expert loads and small vector steps skip nested Rayon barriers; `DirectFile::map` uses a per-thread scratch buffer instead of pinning up to 256 MB in `POOL`; and `default_budget_gb` leaves 1.2 GB of headroom when `trunk_copy` runs with swap enabled.
- `serve`: a request with `reasoning_effort` `"none"` or `"off"` turns thinking off through `enable_thinking: false`, so templates such as Qwen3.8-Flash-Next that do not list `"off"` as an effort level no longer fail.
- A model folder on an exFAT or FAT drive no longer fails with "holds several models": hidden files such as macOS `._*.gguf` metadata are skipped.
- CUDA: experts dropped from VRAM are no longer copied back to RAM; restarts keep the model in the page cache (Qwen3.8-Flash-Next on a T4: restart reply 1.6 → 3.0 tok/s).
- Linux: weight mappings no longer use `MADV_RANDOM`, which made the kernel evict the trunk under a streaming expert cache; the trunk is prefetched instead.
- `run` renders Qwen4 prompts with the GGUF's chat template; it used a hand-built prompt without the template's system turn.
- Direct reads stop at the end of the file instead of asking for an unaligned read that `O_DIRECT` and `FILE_FLAG_NO_BUFFERING` refuse; a read past the end is an error instead of an underflow.
- Windows reads are overlapped, so the I/O threads read side by side; a synchronous handle serialized them.
- `serve` streaming: with thinking off the reply is streamed once, as `content` (it was sent as `reasoning_content` and then again as `content`); a character split across tokens no longer panics the stream and locks up the server.
- `serve` reads chunked request bodies and limits request headers to 64 KiB.
- `run` and `serve` skip the forward pass after the last token.
- Metal: constant tensors no longer leak the buffer pool; state memory a batch may still use is freed only once its work is done.
- `--cpu`, `--raw` and `--think` no longer take the next word as their value.
- Default expert budget: Windows reads free and total RAM; Linux honours the limits of the process's own cgroup and the ones above it.
- `bench-io` works for gpt-oss; split-file names with multi-byte characters, `general.alignment` 0 and a missing `recurrent_layers` are errors, not panics.
- A failed expert load is retried instead of cached.
- The n-gram embedding table is read uncached, like the experts, so it no longer fills the page cache.

[Unreleased]: https://github.com/thetaplex/thetaspool/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/thetaplex/thetaspool/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/thetaplex/thetaspool/compare/v0.1.4...v0.2.0
[0.1.4]: https://github.com/thetaplex/thetaspool/compare/v0.1.3...v0.1.4
[0.1.3]: https://github.com/thetaplex/thetaspool/compare/v0.1.2...v0.1.3
[0.1.2]: https://github.com/thetaplex/thetaspool/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/thetaplex/thetaspool/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/thetaplex/thetaspool/releases/tag/v0.1.0
