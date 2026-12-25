# 31. Update the MTP cache without running the draft experts

Date: 2026-12-25

## Status

Accepted

## Context

The MTP block takes a hidden state and the token that follows it. When
drafting, it feeds its output into the next step. After a prompt or
verification, the trunk already supplied each hidden state. Running the
entire draft block for those pairs used expert bandwidth and could evict
trunk experts even though the caller discarded the block's output.

## Decision

For each completed pair, run the input projection and attention input mix.
Append the normalized, rotated keys and the values. On indexed layers,
also record raw indexer keys and finish any complete blocks, even beyond
the selection budget. No query, key selection, attention output or expert
is needed for this update.

Keep the existing rules for pairing the pending trunk state, reusing the
first draft step and truncating rejected drafts. Draft generation still
runs the full block. CPU, Metal and CUDA use the same distinction, including
the CUDA prompt path that keeps the trunk outputs on the device.

## Consequences

The first real draft may need experts that the prompt previously warmed.
Measure prompt and reply time separately. If a future draft architecture
persists state after attention, check that state before using this shortcut.
