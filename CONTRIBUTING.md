# Contributing

Thanks for helping. Prerequisites: [Rust](https://rustup.rs) (stable) and
[just](https://github.com/casey/just#installation).

```bash
just check
```

runs formatting, clippy, the tests and type checks for Linux and Windows.
CI runs the same recipe; a pull request must pass it.

- One change per pull request, with a description of what and why.
- Speed claims need the benchmark command and hardware they came from
  (see `docs/how-to/benchmark.md`).
- Design decisions go in `docs/adr/` as a new ADR.
