default:
    @just --list

# Build in release mode
setup:
    cargo build --release

test:
    cargo test --release

lint:
    cargo clippy --all-targets -- -D warnings

fmt:
    cargo fmt

# Everything CI runs, including cross-platform type checks
check:
    cargo fmt --check
    cargo clippy --all-targets -- -D warnings
    cargo test --release
    cargo check --target x86_64-unknown-linux-gnu
    cargo check --features cuda --target x86_64-unknown-linux-gnu
    cargo check --target x86_64-pc-windows-msvc

# Generate text: just run path/to/model.gguf "Your prompt"
run model prompt="Write a haiku about SSDs.":
    cargo run --release -- run {{model}} -p "{{prompt}}"

# Expert streaming throughput with random routing (no compute)
bench-io model budget="3":
    cargo run --release -- bench-io {{model}} --budget-gb {{budget}}
