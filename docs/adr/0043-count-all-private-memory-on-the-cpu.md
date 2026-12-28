# 43. The request reserve counts all private memory

Date: 2026-12-28

## Status

Accepted. Corrects the sizes of ADR 27.

## Context

On Linux with no swap and 15.3 GiB of RAM, a model of 14.4 GB (12.8 GB of
experts) was killed out of memory on a 1,390-token prompt. ThetaSpool ran as
root, so every expert was locked. The default budget left 0.7 GB besides the
experts, and the reserve for the request (ADR 27) was too small to make the
cache give up experts:

- activations were counted as 80 bytes of hidden size for each batch token;
  measured private memory is 90 to 159 bytes;
- the tokenizer (250 to 350 MB), loaded after the budget is set, was not
  counted;
- on Linux, evicting a locked expert did not unlock it, because the pages
  belong to the map of the whole file.

## Decision

- Count activations as 180 bytes of hidden size for each batch token (196 with
  an EAGLE-3 draft model).
- Count the tokenizer as 1,350 bytes for each vocabulary entry.
- Unlock an expert when it is dropped on every Unix, not only on macOS.
- Do not lock more experts once the background load has stopped.

## Consequences

- A model whose experts almost fill the free memory streams a few of them in a
  long request, and is not killed.
- A model that already streams gives up about 0.5 GB more of cache for a long
  prompt.
- A model with room to spare does not change.
- The sizes are measurements from four models. A new architecture with larger
  activations needs a new measurement.
