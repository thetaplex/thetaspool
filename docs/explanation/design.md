# How ThetaSpool works

This page explains the design. For commands, see the [CLI reference](../reference/cli.md).

## Where the memory goes

Qwen4-35B-A3B at Q4_K_M has three parts with different access patterns:

| Part | Size | Access per token |
|---|---|---|
| Routed experts (40 layers × 256) | 18.1 GB | 8 per layer |
| N-gram embedding table | 11.5 GB | 16 rows of 128 values |
| Trunk: attention, DeltaNet, hyper-connections, shared experts, embeddings, output | about 3.3 GB | all of it |

ThetaSpool reads the trunk through mmap. On the CPU, ThetaSpool locks it
(`mlock`), or copies it to private memory if the lock fails and it fits (ADR 19).
On Metal, ThetaSpool only locks it (ADR 34). The OS cannot drop and re-read it. A copy can go to swap, while a locked trunk
cannot.
The n-gram table is also mmapped: a token reads 16 rows, so only those pages load.
Experts go through the expert cache.

## The expert cache

GGUF stores each layer's experts as stacked tensors
(`ffn_{gate,up,down}_exps`, dims `[cols, rows, n_expert]`), so one expert is one
contiguous slice of each tensor. A missing expert costs three reads, about 1.77 MB
in total at Q4_K.

The cache maps `(layer, expert)` to the expert's bytes, evicts the least recently
used entry when the byte budget is full, and runs reads on a separate I/O thread
pool. Entries are inserted before their read finishes, so two requests for the
same expert share one read.

## How experts are read

On Linux and macOS, an expert is a read-only mapping of its bytes in the model
file. One buffered read fills the page cache first, so compute does not wait
for the SSD. When the cache evicts an expert, its pages stay in the page cache,
so a restart finds them there (ADR 13). On macOS an expert is locked while the
cache holds it, so the OS does not drop its pages (ADR 34).

Prompts use many experts in each layer. The cache first evicts the experts
that a prompt loaded: those that the fewest tokens chose go first, and of those
the newest. So the experts that were in the cache before the prompt stay there
for the reply (ADR 18).

On Metal, the next layer's experts are read ahead of the router, and reads go in
file order. While all experts load at start, a layer waits only for the experts
it uses (ADR 34).

On the CPU, a streaming Qwen reply also reads ahead. It guesses the next layer's
experts before that layer's router runs. It does this only while a layer lacks
more than one expert on average (ADR 26). One-token passes run on their own
thread team, because a pass has many very short parallel jobs (ADR 23, ADR 48).

With `--direct-io`, and always on Windows, reads skip the page cache:

| OS | Mechanism |
|---|---|
| macOS | `fcntl(F_NOCACHE)` |
| Linux | `O_DIRECT` (falls back to normal reads on filesystems that refuse it) |
| Windows | `FILE_FLAG_NO_BUFFERING` |

Linux and Windows require sector-aligned offsets, lengths and buffers, so every
read is widened to 4 KiB boundaries into an aligned buffer.

On Windows, a mapped model file makes uncached reads go almost one at a time. So,
on the CPU, once the trunk is copied, ThetaSpool unmaps the model files (ADR 25).

## The model

Each of the 40 layers mixes four hyper-connection streams into one input,
runs a token mixer, and adds the result back to each stream with its own weight.
The token mixer is Gated DeltaNet in 30 layers (fixed-size state) and
attention in 10 layers. Past 2,048 tokens of context, the attention layers read
only the key blocks that a small indexer picks (QSA). Every layer then runs a
mixture of experts: 8 routed experts plus one shared expert. Layer 2 also adds
hashed bigram and trigram embeddings.

## Drafts

With `--mtp`, a small draft model guesses the next tokens: the MTP block for
Qwen, an EAGLE-3 model for gpt-oss (ADR 38). The full model then checks the
drafts in one batch and keeps the ones it agrees with, so greedy text does not
change. Qwen updates the draft cache without running the draft block's experts
(ADR 31). EAGLE-3 runs on the CPU and Metal only.

## GPU backends

| Backend | What runs on the GPU |
|---|---|
| Metal (Apple silicon) | Whole layers (ADR 4). When all experts fit, they stay resident on the GPU (ADR 35) |
| CUDA (NVIDIA) | Qwen4 layers (ADR 15), with experts split between GPU and CPU (ADR 22). gpt-oss: single operations (ADR 7) |
| Vulkan (other GPUs) | Trunk matrices and routed experts of MXFP4, Q4_0, IQ4_NL, Q8_0, Q4_K and Q5_K weights; attention of gpt-oss, Gemma 4 and Inkling; norms and the rest stay on the CPU (ADR 17, ADR 50) |

The GPU libraries load at run time. Without a GPU, the CPU path runs.

## Prompt-state caching

A sequence's state (`model::State`) is the DeltaNet states, the attention keys
and values, and the n-gram history. Cloning it after a shared prefix, such as
an agent's system prompt and tool definitions, lets each later turn process only
its new tokens. The DeltaNet part has a fixed size, so the snapshot stays small.

`serve` also saves the state after the instructions and tools, up to the first
user message, on disk, so a restarted server does not read them again (ADR 52).
