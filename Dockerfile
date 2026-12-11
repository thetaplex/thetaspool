# Linux build of ThetaSpool, for tests under a memory cap (see docs/how-to/benchmark.md).
FROM rust:1.100-bookworm AS build
WORKDIR /src
COPY . .
RUN cargo build --release --locked && cargo test --release --locked

FROM debian:bookworm-slim
COPY --from=build /src/target/release/thetaspool /usr/local/bin/
ENTRYPOINT ["thetaspool"]
