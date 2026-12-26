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

Prompts use many experts in each layer. While a prompt runs, the cache evicts
the experts that the prompt loaded first, newest first. So the experts that
were in the cache before the prompt stay there for the reply (ADR 18).

On Metal, the next layer's experts are read ahead of the router, and reads go in
file order. While all experts load at start, a layer waits only for the experts
it uses (ADR 34).

With `--direct-io`, and always on Windows, reads skip the page cache:

| OS | Mechanism |
|---|---|
| macOS | `fcntl(F_NOCACHE)` |
| Linux | `O_DIRECT` (falls back to normal reads on filesystems that refuse it) |
| Windows | `FILE_FLAG_NO_BUFFERING` |

Linux and Windows require sector-aligned offsets, lengths and buffers, so every
read is widened to 4 KiB boundaries into an aligned buffer.

## The model

Each of the 40 layers mixes four hyper-connection streams into one input,
runs a token mixer, and adds the result back to each stream with its own weight.
The token mixer is Gated DeltaNet in 30 layers (fixed-size state) and
attention in 10 layers. Past 2,048 tokens of context, the attention layers read
only the key blocks that a small indexer picks (QSA). Every layer then runs a
mixture of experts: 8 routed experts plus one shared expert. Layer 2 also adds
hashed bigram and trigram embeddings.

## Prompt-state caching

A sequence's state (`model::State`) is the DeltaNet states, the attention keys
and values, and the n-gram history. Cloning it after a shared prefix, such as
an agent's system prompt and tool definitions, lets each later turn process only
its new tokens. The DeltaNet part has a fixed size, so the snapshot stays small.
