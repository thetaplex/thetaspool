# 53. Fused attention on the CPU

Date: 2027-01-02

## Status

Accepted

## Context

In a long conversation each new token attends to all earlier ones, so the
attention time of a prompt grows with the conversation. With gpt-oss-20b on an
i7-1265U, a 4,021-token addition to a 4,146-token conversation spent 111 s in
attention and 112 s in the experts. In a profile on an M3 Pro, attention time
was about 41 % scores, 40 % value sums and 19 % softmax.

Attention gave bit for bit the result of a multiply, then an add, for each
product, and of the C library's `expf`.

## Decision

1. Every product is added with one rounding (fused multiply-add).
2. Softmax uses its own `exp`, within 2 units in the last place, without
   branches or calls, so that it runs on whole vectors. Weights under `e^-87`
   are zero.
3. Scores take eight keys at once (they took four), and value sums take four
   query heads (they took two), so that each key and value is read fewer times.
4. The order of the adds stays. A batch still gives bit for bit the result of
   one token at a time, which drafts and saved states rely on.

On x86-64 this needs AVX2, F16C and FMA. Without them the scalar path runs, and
it calls a library function for each product, which is slow.

## Alternatives considered

- Keep the old rounding and only take more keys and heads at once. It leaves
  out the gain of the fused instruction and of the vector `exp`.
- Let 16 or 64 neighbouring tokens share a block of keys, where 4 do. It made no
  clear difference (M3 Pro).

## Consequences

- The wording of a reply can differ from earlier versions.
- gpt-oss-20b, the 4,000-token addition above: attention takes 37.7 s where it
  took 110.8 s on the i7-1265U, and 12.7 s where it took 32.4 s on the M3 Pro.
- The same shared code serves every model on the CPU. Metal and CUDA do not
  change, except for what the CPU computes for them.
