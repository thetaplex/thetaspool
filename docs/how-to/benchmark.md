# Benchmark ThetaSpool

How to measure ThetaSpool's cold, restart and warm speed, memory use and raw
expert streaming.

For the release comparison, see the [release benchmark definition](../reference/benchmarks/release-benchmark.md)
and [how to run it](set-up-release-benchmarks.md).

## Prerequisites

- A built release binary (`just setup`, or `cargo build --release --features cuda`
  for NVIDIA GPUs).
- A GGUF model on local storage, for example:

  ```bash
  hf download ggml-org/Qwen4-35B-A3B-GGUF --include "Qwen4-35B-A3B-Q4_K_M-*" --local-dir models/qwen4-35b-a3b
  ```

## Steps

1. Record the hardware: OS version, CPU, GPU (if any), RAM and storage device,
   plus the ThetaSpool commit.

2. **Cold** (model read from the SSD). On Linux, drop the OS page cache first,
   then run `thetaspool run` with `--repeat 2`:

   ```bash
   sync && echo 3 | sudo tee /proc/sys/vm/drop_caches >/dev/null
   ./target/release/thetaspool run models/qwen4-35b-a3b \
     -p "Explain in three sentences why solid state drives are faster than hard disk drives." \
     -n 128 --repeat 2
   ```

   The first repetition is the **cold** run. Each repetition prints a
   `first token` line, which gives the time to the first token and to the first
   visible text. In the first repetition both count from the start of the
   command, so they include the model load. In later repetitions they count
   from the start of the request. The last line of each repetition reports
   prefill and decode speed, expert cache hit rate and peak RSS.

3. **Restart and warm.** Run the same command again without dropping the page
   cache:

   ```bash
   ./target/release/thetaspool run models/qwen4-35b-a3b \
     -p "Explain in three sentences why solid state drives are faster than hard disk drives." \
     -n 128 --repeat 2
   ```

   - Repetition 1 is a **restart**: a new process with the model already in the
     OS page cache.
   - Repetition 2 is **warm**: a second prompt in the same process, with experts
     already cached.

   Pass `--budget-gb <GB>` to test a fixed expert cache size instead of the
   default, or `--cpu` to measure CPU execution on a machine with a GPU. Pass
   `--ignore-eos` for replies of exactly `-n` tokens.

4. **Raw expert streaming** (without compute):

   ```bash
   ./target/release/thetaspool bench-io models/qwen4-35b-a3b --budget-gb 3 --tokens 20
   ```

5. To simulate a smaller machine, cap memory with a cgroup or container
   (for example `docker run --memory 8g --memory-swap 8g`) and report the limit
   with the results.

Publish every number with the command and hardware that produced it.

## Benchmark CPU inference on WSL2

Keep the GGUF on the WSL Linux filesystem (for example under `~/models`),
not on a Windows mount such as `/mnt/c`. Use `--cpu` to hold the backend
constant and an explicit `--budget-gb` to keep the expert-cache budget the
same across runs. Compare the same repetition across builds: a restart and
an in-process repeat can have very different amounts of data in RAM.

```bash
./target/release/thetaspool run models/gpt-oss-20b --cpu --budget-gb 4 \
  --raw -p 'Explain why solid state drives are faster than hard disk drives in three sentences.' \
  -n 12 --repeat 2
```

If tuning `--io-threads`, compare 4, 8 and the default 16. More readers can
use more CPU time without making inference faster. Report prefill and decode
separately; the expert-cache hit rate measures cache entries, not whether
every mapped page was still in RAM.

For example, in a measurement before 0.1.0, on WSL2 6.18.58.1 (Core i7-1265U, 9.7 GiB RAM, model files on
ext4), we ran the command above without `--repeat 2`, evicting only the GGUF
pages from the Linux page cache before each run. For Qwen4 we used
`models/qwen4-35b-a3b` and `THETASPOOL_PROFILE=1`, otherwise the same flags.

| Model | Wall time before → after | Prefill tok/s before → after | Decode tok/s before → after |
|---|---:|---:|---:|
| gpt-oss-20b MXFP4 | 54.75–56.97 s → 47.23 s | 0.75–0.77 → 0.61 | 0.57–0.58 → 0.86 |
| Qwen4-35B-A3B Q4_K_M | 57.83 s → 54.36 s | 0.88 → 0.82 | 0.75 → 0.79 |

We also compared a 4 GB and 6 GB expert cache on that 9.7 GiB machine with
gpt-oss, a 15-token prompt, and 12 generated tokens. On the second repetition,
the cache grew from 302 to 453 experts; the hit rate rose from 55.8% to 80.5%,
and expert bytes requested on cache misses fell from 4.69/4.22 GB (prompt/reply)
to 2.37/1.56 GB. Peak RSS was similar (9.7 GB in both cases). Wall-time
measurements varied too much to claim a decode-speed gain, so treat a larger
budget as a setting to test against available RAM and swap, not a universal
default. The reported expert bytes count cache misses; mapped pages may still
be in the OS page cache.

The generated text matched byte for byte. These are short cold runs on one
machine; the lower wall times did not come from faster prefill. Qwen4's peak
RSS rose from 8.98 to 9.71 GB and includes the mapped file pages.
