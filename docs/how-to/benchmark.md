# Benchmark ThetaSpool

How to measure ThetaSpool's cold, restart and warm speed, memory use and raw
expert streaming.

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

   The first repetition is the **cold** run. The last line of each repetition
   reports prefill and decode speed, expert cache hit rate and peak RSS.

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
   default, or `--cpu` to measure CPU execution on macOS.

4. **Raw expert streaming** (without compute):

   ```bash
   ./target/release/thetaspool bench-io models/qwen4-35b-a3b --budget-gb 3 --tokens 20
   ```

5. To simulate a smaller machine, cap memory with a cgroup or container
   (for example `docker run --memory 8g --memory-swap 8g`) and report the limit
   with the results.

Publish every number with the command and hardware that produced it.
