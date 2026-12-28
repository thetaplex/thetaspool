# 17. A Vulkan backend for other GPUs

Date: 2026-12-13

## Status

Accepted. ADR 50 supersedes "the routed experts stay on the CPU".

## Context

Laptops with an Intel Iris Xe (and AMD Radeon or Qualcomm Adreno) GPU have
neither Metal nor CUDA, so ThetaSpool ran on the CPU there. These GPUs share
system RAM with the CPU, like Apple silicon (ADR 4), so there is no PCIe copy
to hide, but also no extra memory bandwidth: the gain is mostly compute, which
helps prompt batches more than decoding.

## Decision

- Cargo feature `vulkan`, through the `ash` crate. The Vulkan loader
  (`vulkan-1.dll`, `libvulkan.so.1`) is opened at run time; without a loader,
  a GPU or a compute queue, the CPU path runs. No Vulkan SDK at build time.
- Shaders are GLSL (`src/vulkan/matvec.comp`) compiled to SPIR-V with
  `just shaders` (glslangValidator); the `.spv` files are checked in.
- Vendor-neutral: core Vulkan 1.1 and no extensions. Weights are read as
  32-bit words (no 8/16-bit storage), and sums are reduced in shared memory
  with 64-thread workgroups, so the subgroup width (8 to 128 across Intel, AMD
  and Adreno) does not matter.
- The device is the first integrated, then discrete, then virtual GPU.
  Software devices (llvmpipe) are skipped unless `THETASPOOL_VULKAN=cpu`;
  `THETASPOOL_VULKAN=0` turns the backend off.
- First step: the trunk's matrix products (`Model::mm`) for Q8_0 and Q4_K run
  on the GPU, 8 tokens per weight read; other types and the routed experts stay
  on the CPU. Weights are copied once into host-visible memory, at most
  `THETASPOOL_VULKAN_GB` (default a quarter of the memory heap, which on an
  integrated GPU is system RAM the expert cache also wants).
- On integrated GPUs, a one-token matrix product uses the CPU SIMD path rather
  than submit and wait for a Vulkan dispatch. The default expert-cache budget
  reserves the Vulkan weight-cache limit from available host RAM.
- Intel integrated GPUs (Iris Xe) use the CPU by default: measured on an
  i7-1265U, the scalar Vulkan kernels ran a 201-token prompt at 7.49 tok/s
  against 14.99 tok/s on the CPU, and single-token products were also slower.
  `THETASPOOL_VULKAN=1` forces the Vulkan path for kernel development.
- With both `cuda` and `vulkan` built in, CUDA wins.

## Consequences

- Platform code also lives in `src/vulkan/`, behind `cfg(feature = "vulkan")`.
- Each product waits for its result; layers are not yet queued on the GPU
  as the Metal and CUDA paths do, and the trunk copy costs RAM on an
  integrated GPU.
- Next steps: Q6_K and Q5_K kernels, routed experts on the GPU, and whole
  layers per submission. Importing the GGUF map with
  `VK_EXT_external_memory_host` would remove the trunk copy where supported.
- CI has no GPU: `matvec_matches_cpu` passes without a device. Run it locally
  with `THETASPOOL_VULKAN=cpu` and a software driver, or on a real GPU.
