# Contributing

Thanks for helping.

## Build from source

Prerequisites: [Rust](https://rustup.rs) 1.98 or newer, and
[just](https://github.com/casey/just#installation) for the recipes below.

```bash
git clone https://github.com/thetaplex/thetaspool
cd thetaspool
just setup
```

On Apple silicon, Metal is built in automatically. On Linux and Windows, pass
`--features cuda` for NVIDIA GPUs, `--features vulkan` for Intel Iris Xe, AMD
Radeon and Qualcomm Adreno GPUs, or both:

```bash
cargo build --release --features cuda,vulkan
```

Both backends load their driver libraries at run time, so the binary still runs
on machines without a GPU.

## Checks and pull requests

```bash
just check
```

runs formatting, clippy, the tests and type checks for Linux and Windows.
CI runs the same recipe; a pull request must pass it.

- One change per pull request, with a description of what and why.
- Speed claims need the benchmark command and hardware they came from
  (see `docs/how-to/benchmark.md`).
- Design decisions go in `docs/adr/` as a new ADR.

Maintainers: see [Releasing](docs/how-to/release.md).
