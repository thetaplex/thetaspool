# 46. 512-bit CPU kernels that give the bits of the 256-bit ones

Date: 2026-12-28

## Status

Accepted

## Context

On x86-64 the CPU kernels used 256-bit registers, also on CPUs with AVX-512.
Only the code that computes the experts CUDA leaves to the CPU (ADR 22,
ADR 30) had 512-bit code. Some older Intel CPUs lower their clock while
they run 512-bit instructions.

## Decision

1. A CPU with AVX-512 F, BW and VL runs 512-bit kernels. Kernels that need
   another feature, such as VNNI for the integer products, check for it. Every
   other CPU keeps the 256-bit code. No CPU names or models.
2. A 512-bit kernel gives the same bits as the 256-bit one for the same input.
   Integer sums may be added in another order. Float sums keep their lanes and
   order, so a wider register holds two rows or tokens side by side.
3. `THETASPOOL_SIMD=avx2`, read once, keeps the 256-bit code, so that one
   binary compares the two on one machine.

## Consequences

- Replies do not depend on the register width.
- Each 512-bit kernel is a second copy of its loop, and only a machine with
  AVX-512 runs its test.
