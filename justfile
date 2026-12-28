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
    cargo check --features cuda,vulkan --target x86_64-unknown-linux-gnu
    cargo check --target x86_64-pc-windows-msvc
    cargo check --features cuda,vulkan --target x86_64-pc-windows-msvc
    cargo check --features vulkan --target aarch64-pc-windows-msvc
    python3 -B scripts/release_bench.py --self-test

# Compile the Vulkan shaders to the checked-in SPIR-V (needs glslangValidator)
shaders:
    glslangValidator -V --target-env vulkan1.1 -DQ8_0 -o src/vulkan/matvec_q8_0.spv src/vulkan/matvec.comp
    glslangValidator -V --target-env vulkan1.1 -DQ4_0 -o src/vulkan/matvec_q4_0.spv src/vulkan/matvec.comp
    glslangValidator -V --target-env vulkan1.1 -DIQ4NL -o src/vulkan/matvec_iq4nl.spv src/vulkan/matvec.comp
    glslangValidator -V --target-env vulkan1.1 -DMXFP4 -o src/vulkan/matvec_mxfp4.spv src/vulkan/matvec.comp
    glslangValidator -V --target-env vulkan1.1 -DQ4K -o src/vulkan/matvec_q4k.spv src/vulkan/matvec.comp
    glslangValidator -V --target-env vulkan1.1 -DQ5K -o src/vulkan/matvec_q5k.spv src/vulkan/matvec.comp
    glslangValidator -V --target-env vulkan1.1 -o src/vulkan/act.spv src/vulkan/act.comp
    glslangValidator -V --target-env vulkan1.1 -o src/vulkan/sum.spv src/vulkan/sum.comp
    glslangValidator -V --target-env vulkan1.1 -o src/vulkan/attention.spv src/vulkan/attention.comp

# Generate text: just run path/to/model.gguf "Your prompt"
run model prompt="Write a haiku about SSDs.":
    cargo run --release -- run {{model}} -p "{{prompt}}"

# Kernel throughput benchmark, one thread and all, 256 and 512 bits (ROWS, COLS, TYPE via env)
bench:
    cargo bench --bench matvec

# Expert streaming throughput with random routing (no compute)
bench-io model budget="3":
    cargo run --release -- bench-io {{model}} --budget-gb {{budget}}

# Release benchmark by hand (docs/how-to/set-up-release-benchmarks.md): just bench-release run --backend cpu ...
bench-release *args:
    python3 -B scripts/release_bench.py {{args}}
