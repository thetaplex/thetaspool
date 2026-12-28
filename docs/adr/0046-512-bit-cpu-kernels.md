# 46. 512-bit CPU kernels that give the bits of the 256-bit ones

Date: 2026-12-28

## Status

Accepted

## Context

On x86-64 the CPU kernels used 256-bit registers, also on CPUs with AVX-512.
Only the code that computes the experts CUDA leaves to the CPU (ADR 22,
ADR 30) had 512-bit code.

512-bit kernels with the same bits were written and run on four CPUs. A
gpt-oss-20b prompt was 14 % faster on an AMD Zen 5 and 2.5 % on an Intel
Granite Rapids, 8 % slower on an AMD Zen 4 and 10 % slower on an Intel
Cascade Lake, which lowers its clock for them. The kernel benchmark differs
from kernel to kernel, and between one token and several. CPU features do not
tell which width is faster.

## Decision

1. A kernel has a 512-bit path only if it gains on a measured CPU: the
   integer products of Q4_K, Q5_K, Q8_0, MXFP4, Q4_0 and IQ4_NL, BF16 and F32
   weight rows, attention and the coarse pass of the split head. Q6_K, Q4_1,
   Q5_0, Q5_1 and IQ4_XS stay at 256 bits.
2. At model load, each path that the model can use is timed at both widths, on
   all threads at once. That took 25 to 56 ms for gpt-oss-20b on four CPUs.
   All 256-bit timings come first, as a CPU keeps a lower clock for a while
   after 512-bit code. A kernel takes 512 bits when it is at least 5 % faster,
   else 256. A kernel that was not timed runs at 256 bits.
   Where prompt and reply differ, each takes its faster width: the integer
   products are timed for one token (replies) and for four (prompts, and
   drafts of 2 to 4 tokens, which run the same kernel), and attention on f16
   rows (replies) and on the f32 rows of a prompt (ADR 45). The float rows do
   the same work in a call for either, and the coarse pass is reply work only,
   so one timing serves them.
3. A 512-bit kernel gives the same bits as the 256-bit one for the same input.
   Integer sums may be added in another order. Float sums keep their lanes and
   order, so a wider register holds two rows or tokens side by side.
4. `THETASPOOL_SIMD`, read once: `avx2` keeps 256 bits, `avx512` takes 512
   without timing. `THETASPOOL_PROFILE` prints what was chosen.
5. The 512-bit code for CUDA's CPU experts was there before and is not timed:
   it runs on every CPU with AVX-512 VNNI unless `THETASPOOL_SIMD=avx2`.

## Consequences

- One known gain is given up. On an Intel Cascade Lake 8259CL (4 vCPUs, medians
  of 12 alternating rounds), Q5_1 with all threads was 7 % faster at 512 bits
  for one token and 13 % for a batch of 64. With one thread it was 12 % and
  11 % slower there, and the batch was 7 to 45 % slower on the other three
  CPUs. The same runs show why the widths are timed on all threads and for one
  token and several apart: Q5_K was 4 % slower and 22 % faster (one token,
  batch) with all threads, and 18 % and 16 % faster with one.
- Replies do not depend on the register width.
- With gpt-oss-20b and a 1,302-token prompt, the timed choice was within about 1 %
  of the better fixed width on an AMD Zen 5 (140 tok/s; 142 at 512 bits, 127
  at 256), an Intel Granite Rapids (44.5; 43.9, 43.5) and an AMD Zen 4 (90.8;
  82.9, 91.0). Means of the second pass of 3 alternating runs, 8 vCPUs.
- Each 512-bit kernel is a second copy of its loop, and only a machine with
  AVX-512 runs its test.
- The same machine can choose differently in two runs when the widths are
  close to the 5 % margin. The speeds are then close too.
- The timing uses small matrices that fit a core's cache, so it does not show
  where memory, not the kernel, sets the speed.
