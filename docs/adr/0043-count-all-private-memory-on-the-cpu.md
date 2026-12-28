# 43. The budget counts all private memory, and Linux watches free memory

Date: 2026-12-28

## Status

Accepted. Corrects the sizes of ADR 27 and extends its decision 3 to Linux.

## Context

On Linux with no swap and 15.3 GiB of RAM, a model of 14.4 GB (12.8 GB of
experts) was killed out of memory on a 1,390-token prompt. ThetaSpool ran as
root, so every expert was locked. The default budget left 0.7 GB besides the
experts, and the reserve for the request (ADR 27) was too small to make the
cache give up experts:

- activations were counted as 80 bytes of hidden size for each batch token,
  less than the batch code makes;
- the tokenizer, loaded after the budget was set, was not counted;
- on Linux, evicting a locked expert did not unlock it, because the pages
  belong to the map of the whole file;
- in a cgroup, file pages counted as used memory.

## Decision

- Load the tokenizer before the default budget is set, on a thread beside the
  rest of the start. The budget then sees its real size.
- Derive the activation bytes of a batch token from the model's shapes: the
  rows that the widest layer makes (`Widths::batch_token_bytes`).
- Unlock an expert when it is dropped on every Unix, and lock no more experts
  once the background load has stopped.
- On Linux, as on Windows, the default budget gives way when free memory runs
  short. In a cgroup, file pages that are not locked count as free.

## Consequences

- A model whose experts almost fill the free memory streams a few of them in a
  long request, and is not killed.
- The reserve is an upper estimate for some models, so a streaming model can
  give up more cache than it needs on a long prompt.
- The free-memory watch looks at most every 250 ms, on expert requests. It is
  a second guard, not a replacement for the reserve.
- A new batch path that makes more rows needs a new term in `Widths`.
