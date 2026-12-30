"""Release benchmark: a new ThetaSpool release against the previous minor release and llama.cpp.

    python3 scripts/release_bench.py run --backend cpu|cuda|vulkan|metal --version X.Y.Z \
        --new PATH --previous PATH --previous-version A.B.C --llama PATH/llama-completion \
        --llama-version TAG --models DIR --out DIR [--repo DIR] [--rounds 3] [--timeout 600]
    python3 scripts/release_bench.py render PAGE.md results-*.json   (also writes PAGE-summary.md)
    python3 scripts/release_bench.py previous X.Y.Z < tags.txt
    python3 scripts/release_bench.py llama-release
    python3 scripts/release_bench.py fetch --backend B --version V --previous P --llama-tag TAG --dir DIR
    python3 scripts/release_bench.py --self-test

`llama-server` must be next to `llama-completion`. --models holds one folder per model (see MODELS).
--repo is a checkout of the benchmarked tag: the prompts come from it.
The method is in docs/reference/benchmarks/release-benchmark.md.
Standard library only. Linux and macOS.
"""

import argparse
import contextlib
import ctypes
import datetime
import hashlib
import html
import http.client
import json
import mmap
import os
import pathlib
import platform
import re
import shlex
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.request

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import cpu_compare as cc  # noqa: E402

REPO = "thetaplex/thetaspool"
LLAMA_REPO = "ggml-org/llama.cpp"

# The chat format of each model around one user message, as `thetaspool run` renders the GGUF's template:
# Qwen with thinking off. The prompts run with --raw, so every engine gets these bytes.
QWEN4_CHAT = ("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n",
              "<|im_end|>\n<|im_start|>assistant\n<think></think>")
FLASH_CHAT = ("<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
# Harmony with a fixed date, the text of tests/reference.rs: the template would put today's date in.
GPT_CHAT = ("<|start|>system<|message|>You are ChatGPT, a large language model trained by OpenAI.\n"
            "Knowledge cutoff: 2024-06\nCurrent date: 2026-12-25\n\nReasoning: medium\n\n"
            "# Valid channels: analysis, commentary, final. "
            "Channel must be included for every message.<|end|><|start|>user<|message|>",
            "<|end|><|start|>assistant")

# The models and their draft files. Change a draft file name here only.
# s3: folder in the bucket. draft: (kind, file); kind is "mtp" or "eagle3".
MODELS = {
    "qwen4": {"s3": "qwen4", "gguf": "Qwen4-35B-A3B-Q4_K_M*.gguf",
              "draft": ("mtp", "mtp-Qwen4-35B-A3B-Q8_0.gguf"),
              "sizes": ("short", "medium", "long"), "reply": 128, "chat": QWEN4_CHAT},
    "gpt": {"s3": "oss20", "gguf": "gpt-oss-20b-MXFP4*.gguf",
            "draft": ("eagle3", "eagle3-gpt-oss-20b-Q8_0.gguf"),
            "sizes": ("short", "medium", "long"), "reply": 128, "chat": GPT_CHAT},
    "flash": {"s3": "q38", "gguf": "Qwen3.8-Flash-Next-Q4_K_M*.gguf",
              "draft": ("mtp", "mtp-Qwen3.8-Flash-Next-Q4_0.gguf"),
              "sizes": ("short",), "reply": 64, "chat": FLASH_CHAT},
}
ENGINES = ("new", "previous", "llama")
# About 4 characters a token in prose, 3.5 in code.
CHARS = {"medium": 4000, "long": 14000}
TOKENS = {"short": 40, "medium": 1000, "long": 4000}
QUESTIONS = (
    "Why is a solid state drive faster than a hard disk drive?",
    "How does a hash table find a key?",
    "Why does the sky look blue during the day and red at sunset?",
    "How does public key encryption keep a message secret?",
    "Why does ice float on water?",
    "How does a garbage collector decide which memory to free?",
    "How do vaccines train the immune system?",
    "Why do seasons change during the year?",
)
TIE, REGRESSION = 0.03, 0.05
# A run is stopped when swap grows by more than this on macOS (out of memory).
SWAP_LIMIT_MB = 8192
# Text that an engine would read as a control token or tag inside a prompt.
CONTROL_RE = re.compile(r"<\||</?think>|</?tool_")
# A draft case that fails with one of these is "not supported", not "failed".
UNSUPPORTED_RE = re.compile(
    r"no MTP block|unsupported (model )?architecture|unknown (model )?architecture|"
    r"speculative decoding (is |was )?not (initialized|supported)|failed to initialize speculative|"
    r"failed to load draft|unknown speculative|drafts do not run on|unsupported ggml type", re.I)
DRAFTS_RE = re.compile(r"drafts accepted (\d+)/(\d+)")
BACKEND_RE = re.compile(r"^backend: (\w+)", re.M)
BUFFER_RE = re.compile(r"\b(CUDA|Vulkan|MTL)\d*(?:_Mapped)?\s+(?:\w+\s+)?model buffer size")


# --- versions and prompts ----------------------------------------------------

def parse_version(text):
    """(major, minor, patch, rc or None); raises ValueError. A leading "v" is allowed."""
    m = re.fullmatch(r"v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)(?:-rc\.([1-9]\d*))?", text.strip())
    if not m:
        raise ValueError(f"not a version: {text!r}")
    return tuple(int(x) for x in m.groups()[:3]) + (int(m.group(4)) if m.group(4) else None,)


def is_main(version):
    """True for a build of a commit without a release: main-<commit>."""
    return re.fullmatch(r"main-[0-9a-f]{7,40}", version) is not None


def previous_version(version, tags):
    """The highest final release of an earlier minor or major version; candidates never count."""
    target = (float("inf"),) if is_main(version) else parse_version(version)[:2]
    older = []
    for tag in tags:
        try:
            v = parse_version(tag)
        except ValueError:
            continue
        if v[3] is None and v[:2] < target:
            older.append(v[:3])
    if not older:
        raise ValueError(f"no release before {version}")
    return "{}.{}.{}".format(*max(older))


def pick_index(version, kind, n):
    """The same part for a candidate and its final version."""
    # Every build of main gets the same text, so that these runs can be compared.
    name = "main" if is_main(version) else "{}.{}.{}".format(*parse_version(version))
    digest = hashlib.sha256(f"{name}:{kind}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % n


def mostly_data(text):
    """True for a part that is mostly a table or constants."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    data = [line for line in lines
            if line.startswith("|") or re.match(r"(pub(\(\w+\))? )?(const|static) ", line)
            or sum(c.isdigit() or c in ",[]|" for c in line) > 0.4 * len(line)]
    return len(data) > 0.3 * len(lines)


def parts(text, size):
    """Consecutive parts of about `size` characters, each made of whole lines."""
    out, part, length = [], [], 0
    for line in text.splitlines(keepends=True):
        part.append(line)
        length += len(line)
        if length >= size:
            out.append("".join(part).strip())
            part, length = [], 0
    return [p for p in out if not mostly_data(p) and not CONTROL_RE.search(p)]


def pick_part(repo, version, kind):
    pattern = "docs/**/*.md" if kind == "medium" else "src/**/*.rs"
    found = []
    for path in sorted(pathlib.Path(repo).glob(pattern)):
        # ADRs are short and benchmark pages are mostly tables.
        if {"adr", "benchmarks", "rfcs"} & set(path.parts):
            continue
        found += [(path.relative_to(repo).as_posix(), p)
                  for p in parts(path.read_text(encoding="utf-8"), CHARS[kind])]
    if not found:
        sys.exit(f"error: no {kind} prompt part in {repo}/{pattern}")
    return found[pick_index(version, kind, len(found))]


def make_prompts(repo, version):
    """{model: {size: {"source", "text"}}}: the exact text every engine gets."""
    q = QUESTIONS[pick_index(version, "short", len(QUESTIONS))]
    doc_path, doc = pick_part(repo, version, "medium")
    code_path, code = pick_part(repo, version, "long")
    user = {
        "short": ("fixed question", f"{q} Explain in detail."),
        "medium": (doc_path, f"{doc}\n\nSummarize the text above in detail."),
        "long": (code_path, f"{code}\n\nExplain and review the code above."),
    }
    return {name: {size: {"source": user[size][0], "text": spec["chat"][0] + user[size][1] + spec["chat"][1]}
                   for size in spec["sizes"]} for name, spec in MODELS.items()}


# --- one run -----------------------------------------------------------------

def rss_mb(usage):
    return round(usage.ru_maxrss / (1024 * 1024 if sys.platform == "darwin" else 1024), 1)


def reap(proc):
    """Wait with resource usage, so that every engine's peak memory comes from the same place."""
    _, status, usage = os.wait4(proc.pid, 0)
    proc.returncode = os.waitstatus_to_exitcode(status)
    return rss_mb(usage)


def swap_used_mb():
    """Swap in use, in MB, on macOS; None elsewhere or if sysctl gives no number."""
    if sys.platform != "darwin":
        return None
    m = re.search(r"used = ([\d.]+)([KMG])", output_of(["sysctl", "-n", "vm.swapusage"]))
    return float(m.group(1)) * {"K": 1 / 1024, "M": 1, "G": 1024}[m.group(2)] if m else None


@contextlib.contextmanager
def swap_guard(proc):
    """While the process runs, kill it if swap grows by more than SWAP_LIMIT_MB (macOS only). Yields an
    Event that is set when it kills. The caller stops this guard before it reaps the process. The watcher
    also kills only a process with no returncode yet (poll and reap set it), so it never kills a reused pid."""
    stopped, out_of_memory = threading.Event(), threading.Event()
    start = swap_used_mb()

    def watch():
        if start is None:
            return
        while not stopped.wait(1):
            used = swap_used_mb()
            if used is not None and used - start > SWAP_LIMIT_MB and proc.returncode is None:
                out_of_memory.set()
                os.kill(proc.pid, signal.SIGKILL)  # as the timer does
                return

    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    try:
        yield out_of_memory
    finally:
        stopped.set()
        watcher.join()


def run_process(cmd, env, timeout):
    """Run one process; ttft_s is from its start to its first output byte."""
    timed_out = threading.Event()
    with tempfile.TemporaryFile() as err:
        t0 = time.monotonic()
        proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=err, env=env)

        def kill():
            timed_out.set()
            os.kill(proc.pid, signal.SIGKILL)  # Popen.send_signal could reap the child before reap()

        timer = threading.Timer(timeout, kill)
        timer.start()
        ttft = None
        try:
            with swap_guard(proc) as out_of_memory:
                while os.read(proc.stdout.fileno(), 65536):
                    if ttft is None:
                        ttft = time.monotonic() - t0
            rss = reap(proc)  # after the guard has stopped, so it cannot kill a reused pid
        finally:
            timer.cancel()
            proc.stdout.close()
        err.seek(0)
        return {"exit": proc.returncode, "stderr": err.read().decode("utf-8", "replace"), "ttft": ttft,
                "rss": rss, "timed_out": timed_out.is_set(), "out_of_memory": out_of_memory.is_set()}


def run_server(cmd, env, timeout, body):
    """Start llama-server, send one completion, stop it. ttft_s is from the server's start to the first
    output text, the same start and end as run_process."""
    port = int(cmd[cmd.index("--port") + 1])
    timed_out = threading.Event()
    with tempfile.TemporaryFile() as err:
        t0 = time.monotonic()
        proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=err, env=env)

        def kill():
            timed_out.set()
            os.kill(proc.pid, signal.SIGKILL)

        timer = threading.Timer(timeout, kill)
        timer.start()
        ttft, timings, rss, problem = None, None, None, ""
        try:
            with swap_guard(proc) as out_of_memory:
                while proc.poll() is None:
                    try:
                        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
                        conn.request("GET", "/health")
                        response = conn.getresponse()
                        response.read()
                        if response.status == 200:
                            break
                    except OSError:
                        pass
                    time.sleep(0.02)
                if proc.returncode is None:
                    conn.request("POST", "/completion", json.dumps(body), {"Content-Type": "application/json"})
                    response = conn.getresponse()
                    for line in response:
                        if not line.startswith(b"data: "):
                            if response.status != 200:
                                problem += line.decode("utf-8", "replace")
                            continue
                        chunk = json.loads(line[6:])
                        if ttft is None and chunk.get("content"):
                            ttft = time.monotonic() - t0
                        if chunk.get("stop"):
                            timings = chunk.get("timings")
                            break
        except (OSError, ValueError, http.client.HTTPException) as e:
            problem += str(e)
        finally:
            timer.cancel()
            if proc.returncode is None:
                os.kill(proc.pid, signal.SIGTERM)
                killer = threading.Timer(30, lambda: os.kill(proc.pid, signal.SIGKILL))
                killer.start()
                rss = reap(proc)
                killer.cancel()
        err.seek(0)
        return {"exit": 0 if timings else 1, "stderr": err.read().decode("utf-8", "replace") + problem,
                "ttft": ttft, "rss": rss, "timed_out": timed_out.is_set(), "timings": timings,
                "out_of_memory": out_of_memory.is_set()}


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def ts_command(args, engine, options, gguf, draft, prompt, n):
    exe = args.new if engine == "new" else args.previous
    cmd = [exe, "run", gguf, "--raw", "--raw-output", "-n", str(n), "-p", prompt]
    if args.backend == "cpu":
        cmd.append("--cpu")
    if "--ignore-eos" in options[engine]:
        cmd.append("--ignore-eos")
    if draft:
        cmd += ["--mtp", draft[1]]
    return cmd


def llama_command(args, gguf, draft, prompt, n, ctx):
    """Without a draft: cpu_compare's llama-completion command. With one: llama-server, because
    llama-completion has no speculative decoding. On a GPU, llama.cpp fits the offload itself."""
    gpu = args.backend != "cpu"
    if not draft:
        ns = argparse.Namespace(llama=args.llama, n=n, llama_threads=None)
        cmd = cc.build_command("llama", ns, gguf, prompt, ctx)
        if gpu:
            at = cmd.index("-ngl")
            del cmd[at:at + 2]
            cmd.remove("--no-repack")
        # -lv 4 shows the timing and buffer lines; -sp counts special tokens as output, as
        # ThetaSpool's --raw-output does.
        return cmd + ["--no-display-prompt", "--no-escape", "-sp", "-lv", "4"]
    server = str(pathlib.Path(args.llama).with_name("llama-server"))
    cmd = [server, "-m", gguf, "-c", str(ctx), "-np", "1", "--no-warmup", "-sp", "-lv", "4",
           "--host", "127.0.0.1", "--port", str(free_port()),
           "-md", draft[1], "--spec-type", f"draft-{draft[0]}"]
    if not gpu:
        cmd += ["-ngl", "0", "--spec-draft-ngl", "0", "--no-repack"]
    return cmd


def measure(args, engine, options, gguf, draft, prompt, n, size):
    """Run one engine once. Returns (result fields, the command without the prompt)."""
    env = dict(os.environ)
    ctx = cc.llama_ctx(TOKENS[size] * 3 // 2, n)
    server = engine == "llama" and draft
    if engine == "llama":
        cmd = llama_command(args, gguf, draft, prompt, n, ctx)
        env["LD_LIBRARY_PATH"] = os.pathsep.join(
            filter(None, [str(pathlib.Path(args.llama).parent), env.get("LD_LIBRARY_PATH")]))
    else:
        cmd = ts_command(args, engine, options, gguf, draft, prompt, n)
        if args.backend == "vulkan":
            env["CUDA_VISIBLE_DEVICES"] = ""  # else a binary with both backends takes CUDA
    shown = shlex.join("<prompt>" if a == prompt else a for a in cmd)
    if server:
        body = {"prompt": prompt, "n_predict": n, "temperature": 0, "ignore_eos": True, "stream": True,
                "cache_prompt": False}
        run = run_server(cmd, env, args.timeout, body)
        shown += " # POST /completion " + json.dumps({**body, "prompt": "<prompt>"})
    else:
        run = run_process(cmd, env, args.timeout)
    return judge_run(args.backend, engine, run, draft), shown


def judge_run(backend, engine, run, draft):
    """Status and numbers of one finished process."""
    text = run["stderr"]
    r = {"status": "ok", "prompt_tps": None, "reply_tps": None, "ttft_s": run["ttft"], "rss_mb": run["rss"],
         "prompt_tokens": None, "reply_tokens": None, "drafted": None, "accepted": None}
    if run.get("out_of_memory"):
        return {**r, "status": "out of memory", "ttft_s": None, "rss_mb": None, "prompt_tps": None,
                "reply_tps": None}
    if run["timed_out"]:
        return {**r, "status": "timed out", "ttft_s": None}
    if engine == "llama":
        found = set(BUFFER_RE.findall(text))
        wrong = found != set() if backend == "cpu" else \
            {"cuda": "CUDA", "vulkan": "Vulkan", "metal": "MTL"}[backend] not in found
        seen = bool(found) or "model buffer size" in text
    else:
        m = BACKEND_RE.search(text)
        wrong, seen = not m or m.group(1) != backend, bool(m)
    timings = run.get("timings")
    if timings and timings.get("predicted_n") and timings.get("prompt_ms"):
        r.update(prompt_tokens=timings["prompt_n"], reply_tokens=timings["predicted_n"],
                 prompt_tps=timings["prompt_n"] * 1000 / timings["prompt_ms"],
                 reply_tps=timings["predicted_n"] * 1000 / timings["predicted_ms"],
                 drafted=timings.get("draft_n"), accepted=timings.get("draft_n_accepted"))
        measured = True
    elif engine == "llama":
        parsed = cc.parse_llama(text)
        if parsed:
            r.update(parsed)
        r["reply_tokens"] = cc.reply_count("llama", text)
        measured = parsed is not None
    else:
        parsed = cc.parse_thetaspool(text)
        m = cc.TS_RE.search(text)
        if parsed:
            r.update(parsed)
        elif m:  # a reply of 0 or 1 tokens has no reply speed
            r.update(prompt_tps=float(m.group(1)), prompt_tokens=int(m.group(2)), reply_tokens=int(m.group(4)))
        measured = m is not None
        d = DRAFTS_RE.search(text)
        if d:
            r.update(accepted=int(d.group(1)), drafted=int(d.group(2)))
    ok = run["exit"] == 0 and measured
    if ok and wrong or not ok and seen and wrong:
        status = "failed: wrong backend"
    elif draft and (not ok and UNSUPPORTED_RE.search(text) or ok and not r["drafted"]):
        status = "not supported"
    elif not ok:
        status = "failed"
    else:
        return r
    note = "\n".join(text.strip().splitlines()[-5:])[-600:]
    return {**r, "status": status, "prompt_tps": None, "reply_tps": None, "ttft_s": None, "note": note}


# --- the matrix --------------------------------------------------------------

def drop_file_pages(paths):
    """macOS without root: msync(MS_INVALIDATE) drops the clean pages of these files from the file cache.
    True if less than 1% of their pages are still resident (mincore)."""
    MS_INVALIDATE, MS_SYNC = 0x2, 0x10
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mmap.restype = ctypes.c_void_p
    libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                          ctypes.c_longlong]
    libc.msync.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p]
    libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    total = resident = 0
    for path in paths:
        size = os.path.getsize(path)
        if not size:
            continue
        pages = -(-size // mmap.PAGESIZE)
        with open(path, "rb") as f:
            addr = libc.mmap(None, size, mmap.PROT_READ, mmap.MAP_SHARED, f.fileno(), 0)
            if addr in (None, ctypes.c_void_p(-1).value):  # MAP_FAILED
                return False
            libc.msync(addr, size, MS_INVALIDATE | MS_SYNC)
            vec = ctypes.create_string_buffer(pages)
            libc.mincore(addr, size, vec)
            total += pages
            resident += pages - vec.raw[:pages].count(0)
            libc.munmap(addr, size)
    return resident * 100 < total


def drop_caches(paths):
    if sys.platform == "darwin":
        for attempt in range(5):  # a drop can fail right after a run and succeed a second later
            if attempt:
                time.sleep(1)
            if drop_file_pages(paths):
                return True
        return False
    os.sync()
    try:
        pathlib.Path("/proc/sys/vm/drop_caches").write_text("3\n")
        return True
    except OSError:
        return sys.platform.startswith("linux") and subprocess.run(
            ["sudo", "-n", "sh", "-c", "echo 3 > /proc/sys/vm/drop_caches"], capture_output=True).returncode == 0


def read_files(paths):
    for path in paths:
        with open(path, "rb", buffering=0) as f:
            buf = bytearray(16 << 20)
            while f.readinto(buf):
                pass


def copy_model(s3, folder, spec):
    folder.mkdir(parents=True)  # fails if it exists: run_matrix deletes this folder later
    subprocess.run(["aws", "s3", "cp", "--only-show-errors", "--recursive", f"{s3}/{spec['s3']}/", str(folder),
                    "--exclude", "*", "--include", spec["gguf"], "--include", spec["draft"][1]], check=True)


def model_files(folder, spec):
    """(all shards of the model, the draft file or None)."""
    found = sorted(folder.glob(spec["gguf"]))
    if not found:
        sys.exit(f"error: no {spec['gguf']} in {folder}")
    draft = folder / spec["draft"][1]
    return found, draft if draft.is_file() else None


def ram_bytes():
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")


def output_of(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=60).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


def machine():
    if sys.platform == "darwin":
        cpu = output_of(["sysctl", "-n", "machdep.cpu.brand_string"]) or platform.machine()
        system = f"macOS {platform.mac_ver()[0]}"
    else:
        m = re.search(r"Model name:\s*(.+)", output_of(["lscpu"]))
        cpu = m.group(1) if m else platform.processor() or platform.machine()
        system = platform.platform()
    return {"cpu": cpu,
            "cores": os.cpu_count(), "ram_gb": round(ram_bytes() / 2 ** 30, 1), "os": system,
            "gpu": output_of(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                              "--format=csv,noheader"])}


def cases():
    return [(model, draft, size) for model, spec in MODELS.items()
            for draft in (False, True) for size in spec["sizes"]]


def run_matrix(args):
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    prompts = make_prompts(args.repo, args.version)
    (out / "prompts.json").write_text(json.dumps(prompts, indent=1) + "\n", encoding="utf-8")
    options = {e: output_of([exe, "--help"]) for e, exe in (("new", args.new), ("previous", args.previous))}
    files = {}
    result = {
        "version": args.version.lstrip("v"), "previous_version": args.previous_version,
        "llama_version": args.llama_version, "backend": args.backend,
        "date": datetime.date.today().isoformat(), "rounds": args.rounds, "timeout_s": args.timeout,
        "machine": machine(),
        "models": {},
        "prompts": prompts, "commands": {}, "runs": [],
    }
    path = out / f"results-{args.backend}.json"

    def save():
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
        os.replace(tmp, path)

    sampler = None
    if shutil.which("nvidia-smi"):
        sampler = cc.ClockSampler(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits",
                                   "-lms", "200"])
        sampler.start()
    stopped = {}  # (engine, model, drafted): "not supported"; (engine, model, drafted, size): "out of memory"
    try:
        for name, drafted, size in cases():
            spec = MODELS[name]
            if name not in files:
                folder = pathlib.Path(args.models) / name
                if args.s3:  # one model on the disk at a time
                    if files:
                        shutil.rmtree(folder.parent / list(files)[-1])
                    copy_model(args.s3, folder, spec)
                files[name] = model_files(folder, spec)
                result["models"][name] = {"files": [f.name for f in (*files[name][0], files[name][1]) if f],
                                          "bytes": sum(f.stat().st_size for f in files[name][0])}
            shards, draft_file = files[name]
            draft = (spec["draft"][0], str(draft_file)) if drafted else None
            every = shards + ([draft_file] if drafted and draft_file else [])
            too_big = sum(f.stat().st_size for f in every) > 0.9 * ram_bytes()
            if too_big and size != "short":
                read_files(every)  # once: reading it before every run would not cache more
            for round_no in range(1, args.rounds + 1):
                for engine in cc.engine_order(ENGINES, round_no):
                    rec = {"model": name, "draft": spec["draft"][0] if drafted else None, "size": size,
                           "round": round_no, "engine": engine}
                    key = (engine, name, drafted)
                    prior = stopped.get(key) or stopped.get((*key, size))
                    if drafted and not draft_file:
                        rec.update(status="failed", note=f"{spec['draft'][1]} is not in the model folder")
                    elif prior:
                        rec.update(status=prior)
                    else:
                        if size == "short":
                            dropped = not args.no_drop_caches and drop_caches(every)
                            rec["cache"] = "cold" if dropped else "cache not emptied"
                        else:
                            if not too_big:
                                read_files(every)
                            rec["cache"] = "partly cached" if too_big else "warm"
                        t0 = time.monotonic()
                        fields, shown = measure(args, engine, options, str(shards[0]), draft,
                                                prompts[name][size]["text"], spec["reply"], size)
                        t1 = time.monotonic()
                        rec.update(fields, wall_s=round(t1 - t0, 1))
                        if sampler:
                            used = [v for t, v in sampler.samples if t0 <= t <= t1]
                            rec["gpu_mb"] = max(used) if used else None
                        result["commands"].setdefault(
                            f"{engine} {name}{' draft' if drafted else ''} {size}", shown)
                        if fields["status"] == "not supported":
                            stopped[key] = fields["status"]
                        elif fields["status"] == "out of memory":
                            stopped[(*key, size)] = fields["status"]
                    result["runs"].append(rec)
                    save()
                    print(f"{args.backend} {name}{' draft' if drafted else ''} {size} r{round_no} {engine}: "
                          f"{rec['status']} prompt {rec.get('prompt_tps') or 0:.2f} reply "
                          f"{rec.get('reply_tps') or 0:.2f} tok/s {rec.get('wall_s', 0)} s", flush=True)
                    if rec.get("note"):
                        print("  | " + rec["note"].replace("\n", "\n  | "), flush=True)
    finally:
        if sampler:
            sampler.stop()
    return path


# --- the page ----------------------------------------------------------------

METRICS = (
    # key, title, lower is better, counts for regressions, scale
    ("reply_tps", "Reply speed (tok/s)", False, True, 1),
    ("prompt_tps", "Prompt speed (tok/s)", False, True, 1),
    ("ttft_s", "Time to first token (s)", True, True, 1),
    ("rss_mb", "Peak memory, RSS (GB)", True, False, 1 / 1024),
    ("gpu_mb", "Peak GPU memory (GB)", True, False, 1 / 1024),
)
MEMORY_TITLE = "Peak Memory, RAM + VRAM (GB)"
GPU_MEMORY_NOTE = ("Peak memory is the highest RAM use plus the highest VRAM use. RAM includes model file pages\n"
                   "that the system can free, and weights can be in both, so this is more than the free memory\n"
                   "you need.\n")
# The comparison columns of the summary page, in order. Peak memory is RAM on the CPU, RAM + VRAM on a GPU.
SUMMARY = (("prompt_tps", "Prompt Speed (tok/s)"), ("reply_tps", "Reply Speed (tok/s)"),
           ("ttft_s", "Time To First Token (s)"), ("memory", MEMORY_TITLE))
# A short prompt's speed depends on how much of the model load runs during the prompt, so the short prompts
# have their own tables, without the speeds.
COLD_SUMMARY = SUMMARY[2:]
COLD_NOTE = ("The time includes loading the model. Prompt and reply speed are left out, because loading affects them.\n")


def values(runs, key):
    return [r[key] for r in runs if r["status"] == "ok" and r.get(key) is not None]


def cell(runs, key, scale, rounds):
    if not runs:
        return "not run"
    got = [v * scale for v in values(runs, key)]
    bad = sorted({r["status"] for r in runs if r["status"] != "ok"})
    if not got:
        if bad:
            return ", ".join(bad)
        tokens = runs[0].get("reply_tokens")
        return f"n/a ({tokens} reply tokens)" if key == "reply_tps" else "n/a"
    text = f"{statistics.median(got):.2f} ({min(got):.2f}–{max(got):.2f})"
    if len(got) < rounds:
        text += f" {len(got)}/{rounds} runs" + (f", {', '.join(bad)}" if bad else "")
    return text


def compare(new, ref, lower_is_better):
    """(how much worse `new` is than `ref`, as a part of `ref`; the text for the table)."""
    if not new or not ref or not statistics.median(ref):
        return None, "n/a"
    change = statistics.median(new) / statistics.median(ref) - 1
    worse = change if lower_is_better else -change
    if abs(worse) < TIE:
        return worse, "🔵 tie"
    emoji = "🔴" if worse > 0 else "🟢"
    return worse, f"{emoji} {'+' if change > 0 else '-'}{abs(change):.0%}"


def case_label(model, draft, tokens):
    return f"`{model}`{' + ' + draft.upper() if draft else ''}, {tokens}"


def prompt_size(by_engine, size):
    """The case's prompt in tokens as ThetaSpool counts them; about, if no run gave a number."""
    counts = [r["prompt_tokens"] for e in ENGINES for r in by_engine.get(e, [])
              if r["status"] == "ok" and r.get("prompt_tokens")]
    return f"{counts[0]:,} tokens" if counts else f"about {TOKENS[size]:,} tokens"


def comparison_table(previous, columns, rows):
    """HTML, because a Markdown header cannot span columns. GitHub removes `style`, not `align`."""
    heads = "".join(f"<th>{title}</th>" for _, title in columns)
    out = ["<table>", "<thead>",
           f'<tr><th rowspan="2">Case</th><th rowspan="2">Cache</th>'
           f'<th colspan="{len(columns)}">vs {html.escape(previous)}</th>'
           f'<th colspan="{len(columns)}">vs llama.cpp</th></tr>',
           f"<tr>{heads}{heads}</tr>", "</thead>", "<tbody>"]
    for label, cache, cells in rows:
        label = re.sub(r"`(.*?)`", r"<code>\1</code>", html.escape(label))
        out.append(f"<tr><td>{label}</td><td>{html.escape(cache)}</td>"
                   + "".join(f'<td align="right">{html.escape(c)}</td>' for c in cells) + "</tr>")
    return out + ["</tbody>", "</table>", ""]


def render(results, page_name):
    """(the metrics page, the comparison summary page); `page_name` is the file name of the first."""
    summary_name = f"{page_name.removesuffix('.md')}-summary.md"
    order = ("cpu", "cuda", "vulkan", "metal")
    results = sorted(results, key=lambda r: order.index(r["backend"]))
    first = results[0]
    version, previous = first["version"], first["previous_version"]
    names = {"new": f"ThetaSpool {version}", "previous": f"ThetaSpool {previous}",
             "llama": f"llama.cpp {first['llama_version']}"}
    regressions, body, compared = [], [], []
    for res in results:
        backend, rounds = res["backend"], res["rounds"]
        groups = {}
        for r in res["runs"]:
            groups.setdefault((r["model"], r["draft"], r["size"]), {}).setdefault(r["engine"], []).append(r)
        keys = [(m, MODELS[m]["draft"][0] if d else None, s) for m, d, s in cases()]
        labels = {(m, d, s): case_label(m, d, prompt_size(groups.get((m, d, s), {}), s)) for m, d, s in keys}
        shown = {"vulkan": "Vulkan", "metal": "Metal"}.get(backend, backend.upper())
        heading = f"## {shown}\n"
        m = res["machine"]
        unit = "cores" if backend == "metal" else "vCPU"
        machine_line = (f"{m['cpu']}, {m['cores']} {unit}, {m['ram_gb']} GiB RAM"
                        f"{', GPU ' + m['gpu'] if m['gpu'] else ''}. Measured on {res['date']}.\n")
        body += [heading, machine_line]
        compared += [heading, machine_line]
        if len(res["runs"]) < len(keys) * len(ENGINES) * rounds:
            body.append("**This backend did not finish.** `not run` marks the missing results.\n")
            compared.append("**This backend did not finish.** `n/a` marks a comparison without results.\n")
        gpu = backend not in ("cpu", "metal")  # Metal's memory is RAM, shared with the GPU
        for r in res["runs"]:
            parts = [r.get("rss_mb"), r.get("gpu_mb")] if gpu else [r.get("rss_mb")]
            r["memory"] = None if None in parts else sum(parts)
        if gpu:
            compared.append(GPU_MEMORY_NOTE)
        elif backend == "metal":
            compared.append("Peak memory is RAM (RSS). The GPU uses the same memory.\n")
        else:
            compared.append("Peak memory is RAM (RSS).\n")
        vs, caches = {}, {}
        metrics = [metric for metric in METRICS
                   if metric[0] != "gpu_mb" or any(r.get("gpu_mb") is not None for r in res["runs"])]
        for key, title, lower, counts, _ in [*metrics, ("memory", "", True, False, 1)]:
            for case in keys:
                g = groups.get(case, {})
                cache = next((r["cache"] for runs in g.values() for r in runs if r.get("cache")), "not run")
                caches[case] = cache
                new = values(g.get("new", []), key)
                worse, vs_previous = compare(new, values(g.get("previous", []), key), lower)
                _, vs_llama = compare(new, values(g.get("llama", []), key), lower)
                vs[key, case] = (vs_previous, vs_llama)
                cold = case[2] == "short"
                # The pages show only the time to first token and the memory of a short prompt.
                if counts and (not cold or key == "ttft_s") and worse is not None and worse > REGRESSION:
                    regressions.append(f"- {shown}, {'cold start, ' if cold else ''}{labels[case]} ({cache}): "
                                       f"{title.split(' (')[0].lower()} {vs_previous} against {previous}.")

        def metric_table(heading, key, scale, chosen):
            body.append(f"{heading}\n")
            body.append("| Case | Cache | " + " | ".join(names[e] for e in ENGINES) + " |")
            body.append("|---|---|" + "---:|" * 3)
            for case in chosen:
                g = groups.get(case, {})
                body.append(f"| {labels[case]} | {caches[case]} | "
                            + " | ".join(cell(g.get(e, []), key, scale, rounds) for e in ENGINES) + " |")
            body.append("")

        def vs_table(columns, chosen):
            columns = [(k, t if gpu else t.replace("RAM + VRAM", "RAM")) for k, t in columns]
            return comparison_table(previous, columns, [
                (labels[case], caches[case],
                 [vs.get((key, case), ("n/a", "n/a"))[side]
                  for side in (0, 1) for key, _ in columns]) for case in chosen])

        warm_keys = [case for case in keys if case[2] != "short"]
        cold_keys = [case for case in keys if case[2] == "short"]
        for key, title, _, _, scale in metrics:
            metric_table(f"### {shown}: {title}", key, scale, warm_keys)
        body += [f"### {shown}: Cold Start\n", COLD_NOTE]
        for key, title, _, _, scale in metrics:
            if key not in ("prompt_tps", "reply_tps"):
                metric_table(f"#### {shown}: Cold Start, {title}", key, scale, cold_keys)
        compared += [*vs_table(SUMMARY, warm_keys), f"### {shown}: Cold Start\n", COLD_NOTE,
                     *vs_table(COLD_SUMMARY, cold_keys)]
        body.append(f"### {shown}: tokens and drafts\n")
        body.append("Prompt tokens / reply tokens, then accepted / drafted tokens.\n")
        body.append("| Case | " + " | ".join(names[e] for e in ENGINES) + " |")
        body.append("|---|" + "---|" * 3)
        for case in keys:
            row = []
            for e in ENGINES:
                runs = groups.get(case, {}).get(e, [])
                r = next((r for r in runs if r["status"] == "ok"), None)
                if not r:
                    row.append(cell(runs, "reply_tps", 1, rounds))
                    continue
                text = f"{r['prompt_tokens']} / {r['reply_tokens']}"
                if r.get("drafted"):
                    text += f", {r['accepted']}/{r['drafted']}"
                row.append(text)
            body.append(f"| {labels[case]} | " + " | ".join(row) + " |")
        body.append("")
        body.append(f"### {shown}: llama.cpp commands\n")
        body.append("```text")
        body += [res["commands"][k] for k in ("llama qwen4 short", "llama qwen4 draft short")
                 if k in res["commands"]]
        body.append("```\n")
    # Metal runs by hand on a Mac, so it is never listed as missing.
    missing = [b for b in order if b != "metal" and b not in {r["backend"] for r in results}]
    missing = [f"**No results for: {', '.join(missing)}.**\n"] if missing else []
    against = f"ThetaSpool {previous} and llama.cpp {first['llama_version']}"
    head = [
        f"# Release benchmark: ThetaSpool {version}\n",
        f"ThetaSpool {version} against {against}. "
        "The method is in [the definition page](release-benchmark.md).",
        f"Each cell is the median of {first['rounds']} runs, with the lowest and highest.",
        "Never compare a cold row with a warm row.",
        "The raw JSON files next to this page hold all values, also the cold start speeds.\n",
        f"For the comparisons and the regressions, see [the comparison summary]({summary_name}).\n",
        *missing,
    ]
    summary = [
        f"# Release benchmark: ThetaSpool {version}, comparisons\n",
        f"ThetaSpool {version} compared with {against}, from the medians on [the metrics page]({page_name}); "
        "the method is in [the definition page](release-benchmark.md).",
        "A difference below 3% is a tie. 🟢 better, 🔴 worse, 🔵 tie. "
        "The sign is the change of the number, so for time and memory `-` is better.",
        "Never compare a cold row with a warm row.\n",
        "## Regressions\n",
        f"More than 5% worse than {previous}:\n",
        *(regressions or ["- None found."]),
        "",
        *missing,
    ]
    return "\n".join(head + body), "\n".join(summary + compared)


# --- download ----------------------------------------------------------------

def get(url, dest=None):
    request = urllib.request.Request(url, headers={"User-Agent": "release-bench"})
    token = os.environ.get("GH_TOKEN")
    if token and url.startswith("https://api.github.com/"):
        request.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(request, timeout=600) as response:
        if dest is None:
            return response.read()
        with open(dest, "wb") as f:
            shutil.copyfileobj(response, f)


def llama_release():
    """(release name, tag that holds the binaries) of the newest llama.cpp release."""
    release = json.loads(get(f"https://api.github.com/repos/{LLAMA_REPO}/releases/latest"))
    for asset in release["assets"]:
        if asset["name"] == "nightly-tag.txt":  # the release points to a build tag
            return release["tag_name"], get(asset["browser_download_url"]).decode().strip()
    return release["tag_name"], release["tag_name"]


def llama_assets(names, tag, backend, arch):
    """The release archives for this backend and machine, or [] if there is no suitable one."""
    flavor = {"cpu": "", "vulkan": "vulkan-", "cuda": r"cuda-12\.\d+-"}[backend]
    pattern = re.compile(rf"llama-{re.escape(tag)}-bin-ubuntu-{flavor}{arch}\.tar\.gz")
    found = sorted(n for n in names if pattern.fullmatch(n))
    if not found:
        return []
    runtime = "cudart-" + found[-1]
    return [found[-1]] + ([runtime] if backend == "cuda" and runtime in names else [])


def unpack(archive, dest):
    with tarfile.open(archive) as tar:
        tar.extractall(dest, filter="data")


def fetch(args):
    root = pathlib.Path(args.dir)
    machine_name = platform.machine()
    target = {"x86_64": "x86_64", "aarch64": "aarch64"}[machine_name]
    for label, version in (("new", args.version), ("previous", args.previous)):
        dest = root / label
        dest.mkdir(parents=True, exist_ok=True)
        if is_main(version):  # no release: build this checkout with the features of the release files
            repo = pathlib.Path(__file__).resolve().parent.parent
            subprocess.run(["cargo", "build", "--release", "--locked", "--features", "cuda,vulkan",
                            "--target-dir", str(root / "build")], cwd=repo, check=True)
            shutil.copy2(root / "build" / "release" / "thetaspool", dest)
            continue
        version = version.lstrip("v")
        parse_version(version)
        base = f"https://github.com/{REPO}/releases/download/v{version}"
        asset = f"thetaspool-{target}-unknown-linux-gnu.tar.gz"
        get(f"{base}/{asset}", dest / asset)
        sums = dict(reversed(line.split()) for line in get(f"{base}/SHA256SUMS").decode().splitlines())
        with open(dest / asset, "rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != sums[asset]:
                sys.exit(f"error: checksum mismatch for {asset} {version}")
        unpack(dest / asset, dest)
    release = json.loads(get(f"https://api.github.com/repos/{LLAMA_REPO}/releases/tags/{args.llama_tag}"))
    urls = {a["name"]: a["browser_download_url"] for a in release["assets"]}
    dest = root / "llama"
    dest.mkdir(parents=True, exist_ok=True)
    chosen = llama_assets(urls, args.llama_tag, args.backend, {"x86_64": "x64", "aarch64": "arm64"}[machine_name])
    for name in chosen:
        get(urls[name], dest / name)
        unpack(dest / name, dest)
    if not chosen:
        src = dest / "src"
        subprocess.run(["git", "clone", "--depth", "1", "--branch", args.llama_tag,
                        f"https://github.com/{LLAMA_REPO}", str(src)], check=True)
        flag = {"cpu": [], "cuda": ["-DGGML_CUDA=ON"], "vulkan": ["-DGGML_VULKAN=ON"]}[args.backend]
        subprocess.run(["cmake", "-S", str(src), "-B", str(src / "build"), "-DCMAKE_BUILD_TYPE=Release", *flag],
                       check=True)
        subprocess.run(["cmake", "--build", str(src / "build"), "-j", str(os.cpu_count()),
                        "--target", "llama-completion", "llama-server"], check=True)
    binary = next(p for p in sorted(dest.rglob("llama-completion")) if p.is_file())
    # The CUDA runtime unpacks into its own folder; llama.cpp looks next to its binaries.
    for lib in dest.rglob("*.so*"):
        if not (binary.parent / lib.name).exists() and lib.relative_to(dest).parts[0] != "src":
            shutil.move(str(lib), binary.parent / lib.name)
    (root / "llama-path").write_text(str(binary) + "\n")


# --- self-test ---------------------------------------------------------------

# Stands in for thetaspool, llama-completion and llama-server, chosen by its file name.
STUB = r'''
import json, os, sys, http.server
name, a = os.path.basename(sys.argv[0]), sys.argv[1:]
old = name == "thetaspool-old"
if "--help" in a:
    print("usage: thetaspool run <model> [--raw-output] [--mtp [FILE]]" + ("" if old else " [--ignore-eos]"))
    sys.exit(0)
if name.startswith("thetaspool"):
    assert not (old and "--ignore-eos" in a)
    if "--mtp" in a and "eagle3" in a[a.index("--mtp") + 1] and old:
        sys.exit("error: eagle3.gguf: no MTP block")
    backend = "cpu" if "--cpu" in a or old else ("vulkan (stub)" if os.environ.get("CUDA_VISIBLE_DEVICES") == ""
                                                  else "cuda")
    print("backend: " + backend + ", all experts in RAM", file=sys.stderr)
    print("reply", flush=True)
    if "--mtp" in a:
        print("drafts accepted 3/4 (75%), 2 reply passes", file=sys.stderr)
    n = 9 if old else int(a[a.index("-n") + 1])
    speed = 12.0 if old else 10.0
    print(f"prefill 100.00 tok/s (40 tokens), decode {speed:.2f} tok/s ({n} tokens)", file=sys.stderr)
elif name == "llama-completion":
    assert "--no-escape" in a and "-p" in a
    if "-ngl" not in a:
        print("load_tensors:        CUDA0 model buffer size =  100.00 MiB", file=sys.stderr)
    print("load_tensors:   CPU_Mapped model buffer size =  100.00 MiB", file=sys.stderr)
    print("reply", flush=True)
    n = int(a[a.index("-n") + 1])
    print("prompt eval time =   400.00 ms /    40 tokens", file=sys.stderr)
    print(f"       eval time =  {100 * (n - 1)}.00 ms /   {n - 1} runs", file=sys.stderr)
else:
    assert "--spec-type" in a
    if "-ngl" not in a:
        print("load_tensors:        CUDA0 model buffer size =  100.00 MiB", file=sys.stderr, flush=True)
    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *x):
            pass
        def do_GET(self):
            self.send_response(200); self.send_header("Content-Length", "0"); self.end_headers()
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.send_response(200); self.end_headers()
            t = {"prompt_n": 40, "prompt_ms": 400, "predicted_n": body["n_predict"],
                 "predicted_ms": 100 * body["n_predict"], "draft_n": 4, "draft_n_accepted": 2}
            for c in ({"content": "reply", "stop": False}, {"content": "", "stop": True, "timings": t}):
                self.wfile.write(b"data: " + json.dumps(c).encode() + b"\n\n"); self.wfile.flush()
    http.server.HTTPServer(("127.0.0.1", int(a[a.index("--port") + 1])), H).serve_forever()
'''


def self_test():
    assert parse_version("v0.2.0-rc.1") == (0, 2, 0, 1)
    for bad in ("0.2", "0.2.0; rm", "0.2.0-beta", "v01.0.0"):
        try:
            parse_version(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(bad)
    tags = ["v0.1.0", "v0.1.4", "v0.1.3", "v0.2.0-rc.1", "v0.2.0", "v0.2.1", "v0.3.0-rc.1", "nightly"]
    assert previous_version("0.2.0", tags) == "0.1.4"
    assert previous_version("v0.2.0-rc.2", tags) == "0.1.4"
    assert previous_version("0.2.1", tags) == "0.1.4"
    assert previous_version("1.0.0", tags) == "0.2.1"
    assert previous_version("main-0123abc", tags) == "0.2.1"
    assert not is_main("main") and not is_main("main-0123abc; rm")
    assert pick_index("main-0123abc", "long", 1000) == pick_index("main-4567def", "long", 1000)

    assert not parts("a <|im_start|> line\n", 1) and parts("a plain line\n", 1)
    assert mostly_data("| a | b |\n| 1 | 2 |\ntext") and mostly_data("const A: u8 = 1;\nconst B: u8 = 2;")
    assert not mostly_data("A sentence about the code.\nfn main() {\n    run();\n}")
    assert pick_index("0.2.0", "long", 1000) == pick_index("v0.2.0-rc.3", "long", 1000)
    assert len({pick_index(f"0.{n}.0", "long", 1000) for n in range(10)}) > 5

    assert compare([98], [100], False)[1] == "🔵 tie" and compare([94], [100], False)[0] > REGRESSION
    assert compare([90], [100], False)[1] == "🔴 -10%" and compare([110], [100], True)[1] == "🔴 +10%"
    assert compare([112], [100], False)[1] == "🟢 +12%" and compare([90], [100], True)[1] == "🟢 -10%"
    assert compare([], [1], False) == (None, "n/a")
    ok = {"status": "ok", "reply_tps": 2.0}
    assert cell([], "reply_tps", 1, 3) == "not run"
    for status in ("failed", "timed out", "not supported", "failed: wrong backend"):
        assert cell([{"status": status}] * 3, "reply_tps", 1, 3) == status
    assert cell([ok, ok, {"status": "timed out"}], "reply_tps", 1, 3) == "2.00 (2.00–2.00) 2/3 runs, timed out"
    assert cell([{"status": "ok", "reply_tokens": 1}], "reply_tps", 1, 1) == "n/a (1 reply tokens)"

    perf = "prefill 7.25 tok/s (38 tokens), decode 4.30 tok/s (32 tokens)"
    done = {"exit": 0, "ttft": 1.0, "rss": 2.0, "timed_out": False, "stderr": "backend: cpu, x\n" + perf}
    assert judge_run("cpu", "new", done, None)["status"] == "ok"
    assert judge_run("cuda", "new", done, None)["status"] == "failed: wrong backend"
    assert judge_run("cpu", "new", done, ("mtp", "f"))["status"] == "not supported"
    assert judge_run("cpu", "new", {**done, "exit": 1, "stderr": "out of memory"}, ("mtp", "f"))["status"] == "failed"
    no_eagle = {**done, "exit": 1, "stderr": "EAGLE-3 drafts do not run on cuda yet: add --cpu, or leave out --mtp"}
    assert judge_run("cuda", "new", no_eagle, ("eagle3", "f"))["status"] == "not supported"
    old_eagle = {**done, "exit": 1, "stderr": "error: d2t: unsupported ggml type Other(27)"}  # 0.1.4
    assert judge_run("cpu", "previous", old_eagle, ("eagle3", "f"))["status"] == "not supported"
    assert judge_run("cpu", "new", {**done, "timed_out": True}, None)["status"] == "timed out"
    host_only = "CUDA_Host model buffer size = 1 MiB"
    assert not BUFFER_RE.findall(host_only) and BUFFER_RE.findall("Vulkan0 model buffer size = 1") == ["Vulkan"]
    assert not BUFFER_RE.findall("load_tensors:   CPU_Mapped model buffer size = 586.82 MiB")
    assert BUFFER_RE.findall("load_tensors:  MTL0 model buffer size = 1 MiB") == ["MTL"]
    timed = {"exit": 0, "ttft": 1.0, "rss": 2.0, "timed_out": False,
             "timings": {"prompt_n": 40, "prompt_ms": 400, "predicted_n": 10, "predicted_ms": 100}}
    on_gpu = ("load_tensors:  MTL0_Mapped model buffer size = 10362.52 MiB\n"
              "load_tensors:   CPU_Mapped model buffer size = 586.82 MiB")
    cpu_only = "load_tensors:   CPU_Mapped model buffer size = 586.82 MiB"
    assert judge_run("metal", "llama", {**timed, "stderr": on_gpu}, None)["status"] == "ok"
    assert judge_run("metal", "llama", {**timed, "stderr": "load_tensors:  MTL0 model buffer size = 1 MiB"},
                     None)["status"] == "ok"
    assert judge_run("metal", "llama", {**timed, "stderr": cpu_only}, None)["status"] == "failed: wrong backend"
    assert judge_run("metal", "new", {**done, "stderr": "backend: metal, x\n" + perf}, None)["status"] == "ok"
    assert judge_run("cuda", "new", {**done, "stderr": "backend: metal, x\n" + perf}, None)["status"] \
        == "failed: wrong backend"
    assert judge_run("cpu", "new", {**done, "out_of_memory": True}, None)["status"] == "out of memory"
    oom = judge_run("cpu", "new", {**done, "out_of_memory": True, "timed_out": True}, None)
    assert oom["status"] == "out of memory" and oom["rss_mb"] is None and oom["ttft_s"] is None
    assert len(cases()) * len(ENGINES) * 3 == 126
    real_swap = swap_used_mb
    try:
        growing = iter([0.0] + [9000.0] * 100)  # swap rises by 9000 MB after the start
        globals()["swap_used_mb"] = lambda: next(growing)
        started = time.monotonic()
        killed = run_process([sys.executable, "-c", "import time; time.sleep(30)"], dict(os.environ), 60)
        assert killed["out_of_memory"] and not killed["timed_out"] and time.monotonic() - started < 20, killed
        globals()["swap_used_mb"] = lambda: 100.0  # constant swap
        calm = run_process([sys.executable, "-c", "import time; time.sleep(1.5)"], dict(os.environ), 60)
        assert calm["exit"] == 0 and not calm["out_of_memory"], calm
    finally:
        globals()["swap_used_mb"] = real_swap

    names = ["llama-b1-bin-ubuntu-x64.tar.gz", "llama-b1-bin-ubuntu-arm64.tar.gz",
             "llama-b1-bin-ubuntu-vulkan-x64.tar.gz", "llama-b1-bin-ubuntu-cuda-12.8-x64.tar.gz",
             "cudart-llama-b1-bin-ubuntu-cuda-12.8-x64.tar.gz"]
    assert llama_assets(names, "b1", "cpu", "arm64") == [names[1]]
    assert llama_assets(names, "b1", "cuda", "x64") == names[3:]
    assert llama_assets(names, "b1", "vulkan", "x64") == [names[2]]
    assert llama_assets(names, "b1", "vulkan", "arm64") == []

    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        slow = run_process([sys.executable, "-c", "import time; time.sleep(60)"], dict(os.environ), 0.3)
        assert slow["timed_out"] and slow["ttft"] is None and slow["rss"] > 0
        for name in ("thetaspool", "thetaspool-old", "llama-completion", "llama-server"):
            (root / name).write_text(f"#!{sys.executable}\n{STUB}")
            (root / name).chmod(0o755)
        for name, spec in MODELS.items():
            folder = root / "models" / name
            folder.mkdir(parents=True)
            (folder / spec["gguf"].replace("*", "")).write_bytes(b"x")
            (folder / spec["draft"][1]).write_bytes(b"x")
        (root / "docs").mkdir()
        (root / "src").mkdir()
        (root / "docs" / "page.md").write_text("A line of the page with some words.\n" * 200)
        (root / "src" / "lib.rs").write_text("fn work(value: u32) -> u32 { value + value }\n" * 700)
        prompts = make_prompts(root, "0.2.0")
        assert prompts == make_prompts(root, "0.2.0-rc.1") and len(prompts["gpt"]["long"]["text"]) > 14000
        assert prompts["qwen4"]["short"]["text"].endswith("Explain in detail." + QWEN4_CHAT[1])
        assert prompts["gpt"]["short"]["text"].startswith(GPT_CHAT[0]) and list(prompts["flash"]) == ["short"]
        # A stand-in for `aws s3 cp` that fails if another model is still on the disk.
        (root / "aws").write_text(f"#!{sys.executable}\n" + """import pathlib, sys
to = pathlib.Path(sys.argv[6])
assert [p.name for p in to.parent.iterdir()] == [to.name], "two models on the disk"
for name in sys.argv[10], sys.argv[12]:
    (to / name.replace("*", "")).write_bytes(b"x")
""")
        (root / "aws").chmod(0o755)
        path = os.environ["PATH"]
        os.environ["PATH"] = f"{root}{os.pathsep}{path}"
        results = []
        for backend in ("cuda", "vulkan"):
            args = argparse.Namespace(
                backend=backend, version="0.2.0", previous_version="0.1.4", llama_version="b1",
                new=str(root / "thetaspool"), previous=str(root / "thetaspool-old"),
                llama=str(root / "llama-completion"), models=str(root / ("copies" if backend == "vulkan" else "models")),
                s3="s3://b" if backend == "vulkan" else None, repo=str(root),
                out=str(root / "out"), rounds=1, timeout=60, no_drop_caches=True)
            with open(os.devnull, "w") as quiet, contextlib.redirect_stdout(quiet):
                results.append(json.loads(run_matrix(args).read_text(encoding="utf-8")))
        os.environ["PATH"] = path
        assert results[0]["models"] == results[1]["models"] and len(results[1]["models"]) == len(MODELS)
        assert [p.name for p in (root / "copies").iterdir()] == [list(MODELS)[-1]]
        runs = results[0]["runs"]
        assert len(runs) == 42

        def one(results_runs, engine, model, draft, size="short"):
            return next(r for r in results_runs if (r["engine"], r["model"], r["draft"], r["size"])
                        == (engine, model, draft, size))

        assert one(runs, "new", "qwen4", None)["status"] == "ok"
        assert one(runs, "new", "qwen4", "mtp")["accepted"] == 3
        assert one(runs, "llama", "gpt", "eagle3")["status"] == "ok", one(runs, "llama", "gpt", "eagle3")
        assert one(runs, "llama", "gpt", "eagle3")["accepted"] == 2
        assert one(runs, "llama", "qwen4", None)["ttft_s"] > 0
        assert one(runs, "previous", "qwen4", None)["status"] == "failed: wrong backend"
        assert one(runs, "previous", "gpt", "eagle3")["status"] in ("failed: wrong backend", "not supported")
        # The llama.cpp stub only knows CUDA, so the Vulkan matrix must refuse it.
        assert one(results[1]["runs"], "llama", "qwen4", None)["status"] == "failed: wrong backend"
        assert one(results[1]["runs"], "new", "qwen4", None)["status"] == "ok"
        for run in [run for res in results for run in res["runs"] if run["status"] == "ok"]:
            run["prompt_tokens"] = {"short": 40, "medium": 1404, "long": 4604}[run["size"]]
        page, summary = render(results, "p.md")
        assert "| `qwen4`, 1,404 tokens |" in page and not re.search(r", (short|medium|long)\b", page + summary)
        assert "failed: wrong backend" in page and "**No results for: cpu.**" in page
        assert "| " + "|" not in page
        assert "(p-summary.md)" in page and "(p.md)" in summary and "**No results for: cpu.**" in summary
        assert " vs " not in page and "## Regressions" not in page and "🟢" not in page
        # A main table and a cold start table for each of the 2 backends.
        assert summary.count('colspan="4"') == 4 and summary.count('colspan="2"') == 4
        assert summary.count('rowspan="2"') == 8 and summary.count("### CUDA: Cold Start") == 1
        assert summary.count(GPU_MEMORY_NOTE) == 2 and "RAM (RSS)" not in summary
        assert summary.count(MEMORY_TITLE) == 8
        tables = [[line for line in t.splitlines() if line.startswith("<tr><td")]
                  for t in summary.split("<table>")[1:]]
        short = sum(size == "short" for _, _, size in cases())
        for table, cold in zip(tables, (False, True) * 2, strict=True):
            assert len(table) == (short if cold else len(cases()) - short), table
            assert all(line.count("<td") == (6 if cold else 10) for line in table), table
            assert all((" 40 tokens<" in line) == cold for line in table), table
        for section in re.split(r"^(?=##)", page, flags=re.M):
            rows = [line for line in section.splitlines() if line.startswith("| `")]
            if "tokens and drafts" not in section:
                assert all((" 40 tokens |" in line) == ("Cold Start" in section) for line in rows), section
        assert page.count("#### CUDA: Cold Start, ") == 2 and "Cold Start, Reply" not in page
        results[0]["runs"] = [r for r in results[0]["runs"] if r["model"] != "flash"]
        for r in results[0]["runs"]:
            if r["engine"] == "previous" and r["model"] == "qwen4" and r["draft"] is None:
                r.update(status="ok", reply_tps=20.0, prompt_tps=1e6, ttft_s=1e-6 if r["size"] == "short" else None)
        page, summary = render(results[:1], "p.md")
        assert "not run" in page and "reply speed 🔴 -50% against 0.1.4" in summary, summary[:600]
        assert "🟢 better, 🔴 worse, 🔵 tie." in summary
        listed = [line for line in summary.splitlines() if line.startswith("- CUDA, ")]
        for speed in ("prompt speed 🔴", "reply speed 🔴"):
            slow = [line for line in listed if speed in line]
            assert any("1,404 tokens" in line for line in slow) and not any(" 40 tokens" in line for line in slow), slow
        # Memory is RAM + VRAM on a GPU and RAM alone on the CPU: 10 + 10 GB against 9 + 1 GB is +100%.
        for run in results[0]["runs"]:
            if run["status"] == "ok":
                run.update(rss_mb=9000 if run["engine"] == "previous" else 10000,
                           gpu_mb=1000 if run["engine"] == "previous" else 10000)
        both = render(results[:1], "p.md")[1]
        ram = render([{**results[0], "backend": "cpu"}], "p.md")[1]
        assert "🔴 +100%</td>" in both and "🔴 +100%</td>" not in ram and "🔴 +11%</td>" in ram
        assert "Peak Memory, RAM (GB)" in ram and "VRAM" not in ram
        assert any("cold start, `qwen4`, 40 tokens" in line and "time to first token 🔴" in line
                   for line in listed), listed
        # Metal: RAM only, like the CPU, with its own heading and note; it is never named as missing.
        metal = {**results[0], "backend": "metal", "machine": {**results[0]["machine"], "gpu": ""},
                 "runs": [{k: v for k, v in r.items() if k != "gpu_mb"} for r in results[0]["runs"]]}
        page, summary = render([metal], "p.md")
        assert "## Metal\n" in page and "Peak memory is RAM (RSS). The GPU uses the same memory.\n" in summary
        assert "RAM + VRAM" not in summary and "Peak Memory, RAM (GB)" in summary
        page, summary = render([results[0], metal], "p.md")
        (missing,) = [line for line in page.splitlines() if line.startswith("**No results for")]
        assert missing == "**No results for: cpu, vulkan.**" and "## Metal\n" in page, missing
    if sys.platform == "darwin":
        with tempfile.TemporaryDirectory() as tmp:
            model = pathlib.Path(tmp) / "model.gguf"
            model.write_bytes(os.urandom(1 << 20))
            assert drop_caches([model])
        assert swap_used_mb() >= 0
        real_drop, real_sleep, calls = drop_file_pages, time.sleep, []

        def flaky(paths):
            calls.append(paths)
            return len(calls) == 3

        try:
            globals()["drop_file_pages"] = flaky
            time.sleep = lambda seconds: None
            assert drop_caches(["a"]) is True and len(calls) == 3
            calls.clear()
            globals()["drop_file_pages"] = lambda paths: calls.append(paths) and False
            assert drop_caches(["a"]) is False and len(calls) == 5
        finally:
            globals()["drop_file_pages"] = real_drop
            time.sleep = real_sleep


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv == ["--self-test"]:
        self_test()
        print("self-test ok")
        return 0
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("--backend", required=True, choices=("cpu", "cuda", "vulkan", "metal"))
    for name in ("--version", "--new", "--previous", "--previous-version", "--llama", "--llama-version",
                 "--models", "--out"):
        run.add_argument(name, required=True)
    run.add_argument("--repo", default=str(pathlib.Path(__file__).resolve().parent.parent))
    run.add_argument("--rounds", type=int, default=3)
    run.add_argument("--timeout", type=float, default=600)
    run.add_argument("--no-drop-caches", action="store_true")
    run.add_argument("--s3", help="copy each model from this S3 URL into --models before its runs, "
                                  "and delete it before the next model")
    page = sub.add_parser("render")
    page.add_argument("page")
    page.add_argument("results", nargs="+")
    sub.add_parser("previous").add_argument("version")
    sub.add_parser("llama-release")
    download = sub.add_parser("fetch")
    for name in ("--backend", "--version", "--previous", "--llama-tag", "--dir"):
        download.add_argument(name, required=True)
    args = ap.parse_args(argv)
    try:
        if args.command == "run":
            run_matrix(args)
        elif args.command == "render":
            results = [json.loads(pathlib.Path(p).read_text(encoding="utf-8")) for p in args.results]
            path = pathlib.Path(args.page)
            metrics, summary = render(results, path.name)
            path.write_text(metrics, encoding="utf-8")
            path.with_name(f"{path.name.removesuffix('.md')}-summary.md").write_text(summary, encoding="utf-8")
        elif args.command == "previous":
            print(previous_version(args.version, sys.stdin.read().split()))
        elif args.command == "llama-release":
            print(*llama_release())
        else:
            fetch(args)
    except ValueError as e:
        sys.exit(f"error: {e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
