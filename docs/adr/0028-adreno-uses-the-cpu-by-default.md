# 28. Adreno integrated GPUs use the CPU by default

Date: 2026-12-25

## Status

Accepted

## Context

On a Snapdragon X Elite (Adreno X1-85), the Vulkan backend (ADR 17) never ran:
it chose a memory type the driver refuses for storage buffers, so every product
silently ran on the CPU. With that and a Q8_0 shader fault fixed, a 923-token
Qwen4 prompt ran at 13.7 tok/s on the GPU against 20.4 tok/s on the CPU, and
replies were level (5.7 and 5.6 tok/s).

## Decision

Adreno integrated GPUs use the CPU unless `THETASPOOL_VULKAN=1` is set, as
ADR 17 already does for Intel integrated GPUs.

## Consequences

- The corrected GPU path stays available for kernel work.
- Qualcomm laptops run as before the Vulkan backend was added, unless forced.
- Revisit when the shaders use integer dot products.
