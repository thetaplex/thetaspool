"""CPU comparison: ThetaSpool vs llama.cpp, a second ThetaSpool build, or both.

    python scripts/cpu_compare.py --thetaspool PATH [--llama PATH] [--ts-baseline PATH]
        --model A.gguf [--model B.gguf] [--n 32] [--pairs 2] [--cooldown 10] [--timeout 180]
        [--ts-threads N] [--llama-threads N] [--llama-repack off|on|both] [--budget-gb G]
        [--prompt TEXT | --prompt-tokens 40,500] [--seed N] [--warm] [--json PATH]

    python scripts/cpu_compare.py --self-test

Runs one engine process at a time. Every (model, prompt size, pair) has its own random prompt,
derived from the seed, the model file name, the size and the pair: all engines in that pair get
exactly that prompt, and no other model, size or pair uses it. Every engine runs with --ignore-eos, so
it writes --n reply tokens; a run that writes fewer is not ok. Before every run the file cache of
all model files is dropped (cold start; `--warm` turns this off). Pairs alternate the engine order (ABBA with
two engines, rotated with three or more), so drift in machine speed hits every engine evenly.
Without --llama only the ThetaSpool builds run.
Without --ts-threads or --llama-threads an engine chooses its own thread count.
A `--model` given more than once is compared in turn. For split GGUF files, pass the first shard.

  --prompt-tokens LIST  comma-separated prompt sizes in tokens, at least 20 (default 40). Each size is
                        its own group, with its own table and verdicts. Random prompts end in the
                        middle of a sentence, so the model does not choose end of text at once.
  --prompt TEXT         one fixed prompt for every pair (cannot be combined with --prompt-tokens).
  --seed N              seeds the random prompts (default: a fresh seed, printed and stored in the
                        JSON). The same seed gives the same prompts.
  --llama-repack MODE   llama.cpp with --no-repack (off, the default), with repacking (on), or both
                        (engines `llama` and `llama-repack`, compared as the faster variant).

On Windows the processor speed is sampled during the runs and printed as `clock NN%`. An engine
whose clock in a pair is more than 25% below its own best pair gets a warning.
Standard library only; works on Windows, Linux and macOS.
"""

import argparse
import contextlib
import csv
import ctypes
import io
import json
import math
import os
import pathlib
import random
import re
import subprocess
import sys
import tempfile
import threading
import time

PROMPT_LIMIT = 30000  # characters on the command line

# ThetaSpool: "prefill 7.25 tok/s (38 tokens), decode 4.30 tok/s (32 tokens); ..."
TS_RE = re.compile(r"prefill ([\d.]+) tok/s \((\d+) tokens\), decode ([\d.]+) tok/s \((\d+) tokens\)")
# llama.cpp: "... common_perf_print: prompt eval time =   29081.13 ms /    38 tokens (...)"
LLAMA_PROMPT_RE = re.compile(r"prompt eval time =\s*([\d.]+) ms /\s*(\d+) tokens")
# llama.cpp: "... common_perf_print:        eval time =   34122.79 ms /    31 runs   (...)"
# The lookbehind stops this from matching the "prompt eval time" line.
LLAMA_EVAL_RE = re.compile(r"(?<!prompt )eval time =\s*([\d.]+) ms /\s*(\d+) runs")
# A split GGUF shard: name-00001-of-00004.gguf
SHARD_RE = re.compile(r"(.+)-\d{5}-of-(\d{5})\.gguf")

METRICS = ("prompt_tps", "reply_tps")
THETASPOOL_ENGINES = ("thetaspool", "baseline")
# llama.cpp engine name -> whether its run passes --no-repack
LLAMA_NO_REPACK = {"llama": True, "llama-repack": False}
LLAMA_MODES = {"off": ["llama"], "on": ["llama-repack"], "both": ["llama", "llama-repack"]}

CLOCK_COUNTER = r"\Processor Information(_Total)\% Processor Performance"
# A clock more than this far below the engine's own best pair makes that pair unreliable. With turbo
# the counter goes above 100%, so smaller drops are normal.
CLOCK_TOL = 0.25

# Word lists for the random prompts. Words are short, lower case and nearly always one token each.
WORD_LISTS = {
    "SUBJ": [
        "the farmer", "my sister", "the young teacher", "a tall boy", "the baker", "our neighbor",
        "the old fisherman", "a nurse", "the driver", "my uncle", "the student", "the painter",
        "a small girl", "the mechanic", "the cook", "the doctor", "her grandmother", "the shop owner",
        "a quiet man", "the little dog", "the gardener", "the pilot", "my friend", "the librarian",
        "the captain", "the child", "the artist",
    ],
    "P": ["he", "she"],
    "VT": [
        "carries", "opens", "watches", "cooks", "builds", "paints", "finds", "reads", "fixes", "sells",
        "keeps", "cleans", "checks", "buys", "writes", "sends", "counts", "collects", "repairs",
        "measures", "loads", "washes", "chooses", "shares", "delivers", "grows", "stores", "packs",
        "sorts", "tests",
    ],
    "VB": [
        "cook", "clean", "check", "repair", "sell", "read", "paint", "fix", "wash", "pack", "sort",
        "test", "write", "count",
    ],
    "VI": [
        "walks", "runs", "rests", "waits", "sleeps", "works", "smiles", "rides", "swims", "sits",
        "sings", "talks",
    ],
    "OBJ": [
        "the red box", "some warm bread", "a long rope", "the old map", "fresh fish", "a new chair",
        "the broken clock", "a glass of milk", "the garden gate", "two blue cups", "the wooden table",
        "a bag of apples", "the school bus", "a short letter", "the heavy door", "some fresh soup",
        "the small boat", "a green plant", "the tall ladder", "a pot of tea", "the yellow kite",
        "three old books", "a basket of eggs", "the morning news", "the family car",
        "some clean towels", "the iron key", "a sack of rice", "the warm coat", "the paper cups",
        "a pair of shoes", "the back window", "some sweet corn", "the metal pipe", "a bowl of rice",
    ],
    "PP": [
        "to the park", "near the river", "in the town", "by the sea", "across the bridge",
        "into the market", "under the old tree", "behind the school", "along the coast",
        "through the village", "toward the hills", "inside the barn", "beside the lake",
        "to the harbor", "around the square", "up the hill", "down the street", "past the station",
        "in the kitchen", "at the farm",
    ],
    "TIME": [
        "today", "after lunch", "in the morning", "last week", "before dinner", "late at night",
        "every day", "on sunday", "in the spring", "for an hour", "this summer",
        "early in the day", "during the storm", "all winter",
    ],
    "ADJ": [
        "quiet", "warm", "clean", "busy", "bright", "cold", "happy", "slow", "heavy", "fresh", "calm",
        "strong", "open", "green", "tired", "careful", "gentle", "fast", "dry", "wet", "soft", "loud",
        "neat", "proud", "simple",
    ],
    "NOUN": ["train", "boat", "bus", "bird", "cart", "truck", "kite", "horse", "wagon", "tram"],
    "VM": ["moves", "rolls", "turns", "crosses", "drifts", "glides"],
    "SCI": ["water boils", "ice melts", "air rises", "heat spreads", "light travels", "sand shifts",
            "steam rises"],
    "REASON": [
        "it gets very hot", "the sun is out", "the pressure drops", "it gets cold",
        "the wind is strong", "the room is warm", "the tide comes in",
    ],
}

# Sentence cores (no final stop). {NAME} is filled from WORD_LISTS; a name with a number at the
# end (VT2) takes its list from the base name (VT). The same name twice in one sentence gives the
# same word, so "{P}" keeps one pronoun per sentence.
CORE_TEMPLATES = [
    "{SUBJ} {VT} {OBJ} {TIME}",
    "{SUBJ} {VI} {PP} {TIME}",
    "{SUBJ} {VT} {OBJ}, and {P} {VT2} {OBJ2} {TIME}",
    "Because {SUBJ} {VT} {OBJ}, {P} {VI} {PP}",
    "Every morning, {SUBJ} {VT} {OBJ} and then {VT2} {OBJ2}",
    "If {P} {VT} {OBJ}, {P} will {VB} {OBJ2} {TIME}",
    "{SUBJ} thinks that {OBJ} is {ADJ}, but {P} {VT2} {OBJ2}",
    "The {ADJ} {NOUN} {VM} slowly {PP}",
    "{SCI} when {REASON}",
    "People often say that {OBJ} is {ADJ} {TIME}",
    "{SUBJ} {VI} {PP} while {P} {VI2} {PP2}",
    "{SUBJ} {VT} {OBJ} {PP}, and {P} {VI2} {PP2}",
]
# Phrases that can pad a sentence to an exact length (no commas, one token per word).
ADJUNCT_PHRASES = WORD_LISTS["PP"] + WORD_LISTS["TIME"]
ADVERBS = ["again", "today", "too", "here", "now", "often", "still", "soon", "once", "anyway"]
SHORT_CORES = ["It rains", "We wait", "Birds sing", "The sun sets", "She sleeps", "He sits", "Dogs bark"]
# Every random prompt ends with one of these: an unfinished sentence (no full stop) that needs more
# words. A complete last sentence makes some models choose end of text at once, so the reply is empty.
UNFINISHED_OPENINGS = [
    "After that, the old farmer walked slowly to the",
    "The main reason for this is that the",
    "She looked up from the table and said that a",
    "When the train finally reached the",
    "We waited for hours because the",
    "He picked up the box and carried it to the",
    "In the spring the children went with",
    "Nobody knew why the",
    "My sister wanted to buy a",
    "The boat drifted slowly toward the",
    "Before the storm arrived, the farmers ran to the",
    "The doctor told him to stop eating the",
    "Each morning the baker opens the shop and hands out a",
    "The teacher asked the students to read the",
    "If you want to fix it, first you need a",
    "They talked for a long time about the",
    "The cat jumped onto the table and knocked over a",
    "It was cold outside, so the boy put on a",
    "Our plan was simple, we would walk along the",
    "The river runs past the village and into the",
    "The old man sat quietly with",
    "She has always believed that the",
    "After lunch the drivers loaded the trucks with",
    "The price of bread rose because of",
    "He wanted to know whether the",
    "The garden was full of flowers and",
    "Please tell the captain that the ship is near the",
]


def parse_thetaspool(stderr):
    """Return {prompt_tps, reply_tps, prompt_tokens, reply_tokens}, or None if the line is missing or too short."""
    m = TS_RE.search(stderr)
    if not m:
        return None
    reply_tokens = int(m.group(4))
    if reply_tokens < 2:
        return None
    # The decode figure counts `tokens` tokens over the time of `tokens - 1` forward
    # passes, so the reply speed is decode * (tokens - 1) / tokens.
    reply = float(m.group(3)) * (reply_tokens - 1) / reply_tokens
    return {"prompt_tps": float(m.group(1)), "reply_tps": reply,
            "prompt_tokens": int(m.group(2)), "reply_tokens": reply_tokens}


def parse_llama(stderr):
    """Return {prompt_tps, reply_tps, prompt_tokens, reply_tokens} from llama.cpp's perf lines, or None."""
    p = LLAMA_PROMPT_RE.search(stderr)
    e = LLAMA_EVAL_RE.search(stderr)
    if not p or not e:
        return None
    p_ms, p_n = float(p.group(1)), int(p.group(2))
    e_ms, e_n = float(e.group(1)), int(e.group(2))
    if p_ms <= 0 or e_ms <= 0 or p_n < 1 or e_n < 1:
        return None
    # Speeds come from the ms and token counts, not from llama.cpp's rounded tok/s.
    # The "runs" count leaves out the first reply token, so the reply has one more token.
    return {"prompt_tps": p_n * 1000.0 / p_ms, "reply_tps": e_n * 1000.0 / e_ms,
            "prompt_tokens": p_n, "reply_tokens": e_n + 1}


def parse_run(engine, stderr):
    if engine in THETASPOOL_ENGINES:
        return parse_thetaspool(stderr)
    return parse_llama(stderr)


def engine_order(engines, pair):
    """Two engines: ABBA (odd pairs in the given order, even pairs reversed).
    Three or more: the order is rotated by one place per pair, so each engine takes each position
    equally often over len(engines) pairs."""
    n = len(engines)
    if n == 2:
        return list(engines) if pair % 2 == 1 else list(reversed(engines))
    k = (pair - 1) % n
    return list(engines[k:]) + list(engines[:k])


def verdict(pairs):
    """pairs: [(thetaspool, llama)] per pair, None where a run failed."""
    if not pairs or any(a is None or b is None for a, b in pairs):
        return "INCOMPLETE"
    if all(a > b for a, b in pairs):
        return "WIN"
    if all(a < b for a, b in pairs):
        return "LOSS"
    return "MIXED"


def group_of(results, model, size):
    return [r for r in results if r["model"] == model and r["size"] == size]


def paired_values(group, n_pairs, engine, metric):
    """Per-pair value of `metric` for `engine` in one group; None if that run failed or is missing."""
    values = []
    for pair in range(1, n_pairs + 1):
        value = None
        for r in group:
            if r["pair"] == pair and r["engine"] == engine:
                value = r[metric] if r["ok"] else None
                break
        values.append(value)
    return values


def mean_ok(group, engine, metric):
    vals = [r[metric] for r in group if r["engine"] == engine and r["ok"]]
    return sum(vals) / len(vals) if vals else None


def mean_clock(group, engine):
    vals = [r["clock_pct"] for r in group if r["engine"] == engine and r["clock_pct"] is not None]
    return sum(vals) / len(vals) if vals else None


def faster_llama(group, names, metric):
    """The llama.cpp variant with the higher mean `metric` over the group; names[0] if none has a value."""
    best, best_mean = names[0], None
    for name in names:
        m = mean_ok(group, name, metric)
        if m is not None and (best_mean is None or m > best_mean):
            best, best_mean = name, m
    return best


def metric_verdict(group, n_pairs, metric, engine="thetaspool", ref="llama"):
    a = paired_values(group, n_pairs, engine, metric)
    b = paired_values(group, n_pairs, ref, metric)
    return verdict(list(zip(a, b)))


def identical_status(outputs, model, size, n_pairs):
    """Return (identical, missing_pairs): stdout of thetaspool and baseline, compared pair by pair."""
    identical, missing = True, 0
    for pair in range(1, n_pairs + 1):
        a = outputs.get((model, size, pair, "thetaspool"))
        b = outputs.get((model, size, pair, "baseline"))
        if a is None or b is None:
            missing += 1
        elif a != b:
            identical = False
    return identical and missing == 0, missing


def clock_warnings(group, engines, n_pairs):
    """Warn when an engine's clock in a pair is more than CLOCK_TOL below that engine's own best pair.
    Clocks are not compared between engines: an engine that keeps more cores busy runs at a lower clock."""
    clocks = {(r["engine"], r["pair"]): r["clock_pct"] for r in group if r["clock_pct"] is not None}
    msgs = []
    for engine in engines:
        vals = {p: clocks[(engine, p)] for p in range(1, n_pairs + 1) if (engine, p) in clocks}
        if not vals:
            continue
        best = max(vals.values())
        for pair, v in sorted(vals.items()):
            if best > 0 and (best - v) / best > CLOCK_TOL:
                msgs.append(f"warning: {engine} clock {v:.0f}% in pair {pair} is more than {CLOCK_TOL:.0%} below "
                            f"its best pair ({best:.0f}%); results are unreliable")
    return msgs


def token_count_warnings(pair_records, pair):
    """Warn when two engines of one pair report prompt token counts more than 1 apart."""
    counts = [(r["engine"], r["prompt_tokens"]) for r in pair_records if r["prompt_tokens"] is not None]
    msgs = []
    for i, (ea, ca) in enumerate(counts):
        for eb, cb in counts[i + 1:]:
            if abs(ca - cb) > 1:
                msgs.append(f"warning: pair {pair}: {ea} reports {ca} prompt tokens, {eb} reports {cb}")
    return msgs


def count_tokens(text):
    """Token estimate: words plus punctuation marks, one token each."""
    return len(re.findall(r"[A-Za-z]+|[,.]", text))


def fill(rng, template):
    chosen = {}

    def pick(m):
        name = m.group(1)
        if name not in chosen:
            chosen[name] = rng.choice(WORD_LISTS[re.sub(r"\d+$", "", name)])
        return chosen[name]

    return re.sub(r"\{(\w+)\}", pick, template)


def make_core(rng):
    return fill(rng, rng.choice(CORE_TEMPLATES))


def sentence_from(core):
    return core[0].upper() + core[1:] + "."


def fit_sentence(n, rng):
    """A complete sentence of exactly n tokens (n >= 3): a random core, padded with short phrases."""
    if n < 3:
        raise ValueError("a sentence needs at least 3 tokens")
    core = None
    for _ in range(200):
        candidate = make_core(rng)
        if count_tokens(candidate) + 1 <= n:
            core = candidate
            break
    if core is None:
        core = rng.choice([c for c in SHORT_CORES if count_tokens(c) + 1 <= n])
    total = count_tokens(core) + 1
    while total < n:
        options = [p for p in ADJUNCT_PHRASES if total + count_tokens(p) <= n]
        if options and rng.random() < 0.7:
            phrase = rng.choice(options)
        else:
            phrase = rng.choice(ADVERBS)
        core += " " + phrase
        total += count_tokens(phrase)
    return sentence_from(core)


def make_prompt(target, rng):
    """Random text of about `target` tokens, ending in an unfinished sentence (UNFINISHED_OPENINGS).
    The opening counts towards the target. Whole sentences are added while they stay within
    max(2, 5%) of the rest; the remainder is a sentence fitted to the exact number of tokens."""
    opening = rng.choice(UNFINISHED_OPENINGS)
    body = target - count_tokens(opening)
    tol = max(2.0, 0.05 * target)
    sentences, total = [], 0
    while total < body - tol:
        for _ in range(200):
            s = sentence_from(make_core(rng))
            n = count_tokens(s)
            if total + n <= body + tol:
                break
        else:
            break
        sentences.append(s)
        total += n
    if total < body - tol:
        s = fit_sentence(int(body - total), rng)
        sentences.append(s)
        total += count_tokens(s)
    sentences.append(opening)
    return " ".join(sentences)


def build_plan(models, sizes, seed, pairs):
    """One prompt per (model file name, size, pair), derived from (seed, model, size, pair) only: the
    same seed gives the same prompts whatever the order or number of models, and all engines in a
    pair use that pair's prompt."""
    return {(model, size, pair): make_prompt(size, random.Random(f"{seed}:{model}:{size}:{pair}"))
            for model in models for size in sizes for pair in range(1, pairs + 1)}


def pair_prompt(plan, model, size, pair):
    return plan[(model, size, pair)]


def llama_ctx(prompt_tokens, n):
    need = prompt_tokens * 1.5 + n + 64
    return max(512, math.ceil(need / 256) * 256)


def build_command(engine, args, model, prompt, ctx):
    if engine in LLAMA_NO_REPACK:
        cmd = [args.llama, "-m", model, "-p", prompt, "-n", str(args.n), "-c", str(ctx), "--temp", "0"]
        if args.llama_threads is not None:
            cmd += ["-t", str(args.llama_threads)]
        if LLAMA_NO_REPACK[engine]:
            cmd.append("--no-repack")
        return cmd + ["-ngl", "0", "--no-warmup", "--ignore-eos", "-no-cnv"]
    exe = args.ts_baseline if engine == "baseline" else args.thetaspool
    cmd = [exe, "run", model, "--cpu", "--raw", "-n", str(args.n), "--ignore-eos", "-p", prompt]
    if args.ts_threads is not None:
        cmd += ["--threads", str(args.ts_threads)]
    if args.budget_gb is not None:
        cmd += ["--budget-gb", str(args.budget_gb)]
    return cmd


def prompt_length_error(cmd, label):
    length = len(subprocess.list2cmdline(cmd))
    if length > PROMPT_LIMIT:
        return (f"error: the command line for {label} is {length} characters (limit {PROMPT_LIMIT}); "
                f"use smaller --prompt-tokens or a shorter --prompt")
    return None


class ClockSampler:
    """One long-lived helper process for the whole session (typeperf on Windows), read by a thread.
    Samples are (monotonic time, percent) about every 2 seconds."""

    def __init__(self, argv=None):
        if argv is None and sys.platform == "win32":
            argv = ["typeperf", CLOCK_COUNTER, "-si", "2"]
        self.argv = argv
        self.samples = []
        self.lock = threading.Lock()
        self.proc = None
        self.thread = None

    def start(self):
        if not self.argv:
            return False
        try:
            self.proc = subprocess.Popen(self.argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                         stderr=subprocess.DEVNULL)
        except OSError:
            self.proc = None
            return False
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()
        return True

    def _read(self):
        for raw in self.proc.stdout:
            now = time.monotonic()
            try:
                value = float(next(csv.reader([raw.decode("utf-8", errors="replace")]))[-1])
            except (StopIteration, ValueError, IndexError):
                continue  # header, blank or message line
            with self.lock:
                self.samples.append((now, value))

    def mean_between(self, t0, t1):
        with self.lock:
            vals = [v for t, v in self.samples if t0 <= t <= t1]
        return sum(vals) / len(vals) if vals else None

    def stop(self):
        if self.proc is None:
            return
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        if self.thread is not None:
            self.thread.join(timeout=5)


def cold_start_supported():
    return sys.platform == "win32" or (sys.platform.startswith("linux") and hasattr(os, "posix_fadvise"))


def split_shards(path):
    """The files of one model: every shard of a split set (name-00001-of-00004.gguf), or the file itself.
    Raises FileNotFoundError naming any missing shard."""
    p = pathlib.Path(path)
    m = SHARD_RE.fullmatch(p.name)
    if not m:
        return [p]
    prefix, total = m.group(1), int(m.group(2))
    files = [p.with_name(f"{prefix}-{i:05d}-of-{total:05d}.gguf") for i in range(1, total + 1)]
    missing = [f.name for f in files if not f.is_file()]
    if missing:
        raise FileNotFoundError(f"split model {p.name} is missing shard(s): {', '.join(missing)}")
    return files


def drop_cache(path):
    """Drop the cached pages of one file without admin rights. Returns None on success, else an error text."""
    if sys.platform == "win32":
        import ctypes.wintypes as wt
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        create = kernel.CreateFileW
        create.restype = wt.HANDLE
        create.argtypes = [wt.LPCWSTR, wt.DWORD, wt.DWORD, ctypes.c_void_p, wt.DWORD, wt.DWORD, wt.HANDLE]
        kernel.CloseHandle.argtypes = [wt.HANDLE]
        GENERIC_READ, SHARE_READ_WRITE_DELETE, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING = (
            0x80000000, 0x7, 3, 0x20000000)
        handle = create(str(path), GENERIC_READ, SHARE_READ_WRITE_DELETE, None, OPEN_EXISTING,
                        FILE_FLAG_NO_BUFFERING, None)
        if not handle or handle == wt.HANDLE(-1).value:
            return f"Windows error {ctypes.get_last_error()}"
        kernel.CloseHandle(handle)
        return None
    if cold_start_supported():
        try:
            fd = os.open(path, os.O_RDONLY)
        except OSError as e:
            return str(e)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        except OSError as e:
            return str(e)
        finally:
            os.close(fd)
        return None
    return "not supported on this system"


def drop_cache_all(files, warned):
    """Drop every model file's cache; one warning per file for the whole session."""
    for f in files:
        err = drop_cache(f)
        if err and str(f) not in warned:
            warned.add(str(f))
            print(f"  warning: could not drop the file cache of {f.name} ({err}); "
                  f"that run may not be cold-started", flush=True)


def run_process(cmd, timeout):
    """Run one engine process. Returns exit_code, stdout, stderr (bytes), wall_s, timed_out."""
    t0 = time.monotonic()
    try:
        proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except OSError as e:
        return {"exit_code": None, "stdout": b"", "stderr": str(e).encode(), "wall_s": 0.0, "timed_out": False}
    timed_out = False
    try:
        out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        proc.kill()
        out, err = proc.communicate()
    return {
        "exit_code": proc.returncode,
        "stdout": out,
        "stderr": err,
        "wall_s": time.monotonic() - t0,
        "timed_out": timed_out,
    }


def reply_count(engine, text):
    """Reply tokens the log reports, also when the run is not usable; None if the log has no such line."""
    if engine in THETASPOOL_ENGINES:
        m = TS_RE.search(text)
        return int(m.group(4)) if m else None
    m = LLAMA_EVAL_RE.search(text)
    return int(m.group(2)) + 1 if m else None


def make_record(model, size, pair, engine, run, prompt, clock_pct, n):
    text = run["stderr"].decode("utf-8", errors="replace")
    parsed = None if run["timed_out"] else parse_run(engine, text)
    ok = (parsed is not None and not run["timed_out"] and run["exit_code"] == 0
          and parsed["reply_tokens"] >= n)
    count = None if run["timed_out"] else reply_count(engine, text)
    # A normal exit with a short reply (end of text, or a full context): not ok.
    ended = count if run["exit_code"] == 0 and count is not None and count < n else None
    return {
        "model": model,
        "size": size,
        "pair": pair,
        "engine": engine,
        "prompt": prompt,
        "prompt_tps": parsed["prompt_tps"] if ok else None,
        "reply_tps": parsed["reply_tps"] if ok else None,
        "prompt_tokens": parsed["prompt_tokens"] if parsed else None,
        "reply_tokens": parsed["reply_tokens"] if parsed else None,
        "clock_pct": clock_pct,
        "wall_s": round(run["wall_s"], 3),
        "ok": ok,
        "ended_after": ended,
        "exit_code": run["exit_code"],
    }


def fmt(v, unit=""):
    return "n/a" if v is None else f"{v:.2f}{unit}"


def fmt_ratio(a, b):
    return "n/a" if a is None or b is None or b == 0 else f"{a / b:.3f}x"


def fmt_int(v):
    return "n/a" if v is None else str(v)


def fmt_clock(v):
    return "n/a" if v is None else f"{v:.0f}%"


def size_label(size):
    return "fixed prompt" if size is None else f"{size}-token prompt"


def print_run(rec):
    head = f"{rec['model']}  {size_label(rec['size'])}  pair {rec['pair']}  {rec['engine']:<12}"
    clock = f"clock {fmt_clock(rec['clock_pct'])}" if rec["clock_pct"] is not None else "clock n/a"
    if rec["ok"]:
        print(f"{head}  prompt {fmt(rec['prompt_tps'])} tok/s  reply {fmt(rec['reply_tps'])} tok/s  "
              f"tokens in {fmt_int(rec['prompt_tokens'])}, out {fmt_int(rec['reply_tokens'])}  "
              f"wall {rec['wall_s']:.1f} s  {clock}", flush=True)
    elif rec["ended_after"] is not None:
        print(f"{head}  ended after {rec['ended_after']} reply tokens, fewer than --n (not counted)  "
              f"wall {rec['wall_s']:.1f} s  {clock}", flush=True)
    else:
        print(f"{head}  FAILED (exit {rec['exit_code']}, wall {rec['wall_s']:.1f} s)  {clock}", flush=True)


def print_report(results, outputs, groups, args, engines, llama_names):
    has_baseline = "baseline" in engines
    for model, size in groups:
        grp = group_of(results, model, size)
        print(f"\n== {model} ({size_label(size)}, {args.pairs} pairs, n={args.n}) ==")
        print(f"{'engine':<14}{'prompt tok/s':>14}{'reply tok/s':>14}{'clock':>8}")
        for engine in engines:
            print(f"{engine:<14}{fmt(mean_ok(grp, engine, 'prompt_tps')):>14}"
                  f"{fmt(mean_ok(grp, engine, 'reply_tps')):>14}{fmt_clock(mean_clock(grp, engine)):>8}")
        for metric, label in (("prompt_tps", "prompt"), ("reply_tps", "reply")) if llama_names else ():
            ref = faster_llama(grp, llama_names, metric)
            ts = mean_ok(grp, "thetaspool", metric)
            ll = mean_ok(grp, ref, metric)
            print(f"{label} ratio thetaspool/{ref}: {fmt_ratio(ts, ll)}  verdict: "
                  f"{metric_verdict(grp, args.pairs, metric, 'thetaspool', ref)}")
        if has_baseline:
            for metric, label in (("prompt_tps", "prompt"), ("reply_tps", "reply")):
                ts = mean_ok(grp, "thetaspool", metric)
                bl = mean_ok(grp, "baseline", metric)
                print(f"{label} ratio thetaspool/baseline: {fmt_ratio(ts, bl)}")
            same, missing = identical_status(outputs, model, size, args.pairs)
            note = f" ({missing} pair(s) missing a run)" if missing else ""
            print(f"output identical (pair by pair): {'yes' if same else 'no'}{note}")
        for msg in clock_warnings(grp, engines, args.pairs):
            print(f"  {msg}")


def parse_sizes(text):
    try:
        sizes = [int(x) for x in text.split(",")]
    except ValueError:
        sys.exit(f"error: --prompt-tokens must be comma-separated whole numbers, got {text!r}")
    if any(s < 20 for s in sizes):
        sys.exit("error: --prompt-tokens sizes must be at least 20")
    if len(set(sizes)) != len(sizes):
        sys.exit("error: --prompt-tokens sizes must not repeat")
    return sizes


def self_test():
    # Parsing: the real log formats, including the prompt token counts.
    ts_line = ("prefill 7.25 tok/s (38 tokens), decode 4.30 tok/s (32 tokens); expert hit rate 69.0% "
               "(9078 hits, 4073 misses); state 69.4 MB; peak RSS n/a; experts read 5.72 GB prompt, "
               "1.49 GB reply")
    ts = parse_thetaspool(ts_line)
    assert ts["prompt_tps"] == 7.25 and ts["reply_tokens"] == 32 and ts["prompt_tokens"] == 38
    assert abs(ts["reply_tps"] - 4.30 * 31 / 32) < 1e-9
    assert parse_thetaspool(ts_line.replace("(32 tokens)", "(1 tokens)")) is None
    assert parse_thetaspool("no perf line here") is None

    llama_prompt = ("1.10.838.180 I common_perf_print: prompt eval time =   29081.13 ms /    38 tokens "
                    "(  765.29 ms per token,     1.31 tokens per second)")
    llama_eval = ("1.10.838.199 I common_perf_print:        eval time =   34122.79 ms /    31 runs   "
                  "( 1100.74 ms per token,     0.91 tokens per second)")
    assert LLAMA_EVAL_RE.search(llama_prompt) is None
    assert LLAMA_EVAL_RE.search(llama_eval) is not None
    assert parse_llama(llama_prompt) is None
    ll = parse_llama(llama_prompt + "\n" + llama_eval)
    assert abs(ll["prompt_tps"] - 38000.0 / 29081.13) < 1e-9
    assert abs(ll["reply_tps"] - 31000.0 / 34122.79) < 1e-9
    # llama.cpp's "runs" count leaves out the first reply token: 31 runs is a 32-token reply.
    assert ll["prompt_tokens"] == 38 and ll["reply_tokens"] == 32
    recs = [{"engine": "llama", "prompt_tokens": 38}, {"engine": "thetaspool", "prompt_tokens": 38}]
    assert token_count_warnings(recs, 1) == []
    recs[1]["prompt_tokens"] = 41
    assert len(token_count_warnings(recs, 1)) == 1

    # Real llama.cpp lines: 31 runs with --n 32 is a full reply, 30 runs is short.
    ok_line = parse_llama(llama_prompt + "\n" + llama_eval)
    short_line = parse_llama(llama_prompt + "\n" + llama_eval.replace("31 runs", "30 runs"))
    assert short_line["reply_tokens"] == 31
    assert ok_line["reply_tokens"] == 32
    assert abs(short_line["reply_tps"] - 30000.0 / 34122.79) < 1e-9

    # A reply shorter than --n: not ok, out of the means and verdicts, and printed as such.
    def fake_run(stderr, code=0, timed_out=False):
        return {"exit_code": code, "stdout": b"", "stderr": stderr.encode(), "wall_s": 1.0, "timed_out": timed_out}

    ts_zero = "prefill 7.25 tok/s (38 tokens), decode 0.00 tok/s (0 tokens); expert hit rate 69.0%"
    rec0 = make_record("m.gguf", 40, 1, "thetaspool", fake_run(ts_zero), "p", 100.0, 32)
    assert not rec0["ok"] and rec0["ended_after"] == 0
    llama_one = llama_prompt + "\n" + llama_eval.replace("31 runs", "0 runs")
    rec1 = make_record("m.gguf", 40, 1, "llama", fake_run(llama_one), "p", None, 32)
    assert not rec1["ok"] and rec1["ended_after"] == 1
    assert make_record("m.gguf", 40, 1, "thetaspool", fake_run(ts_zero, code=1), "p", None, 32)["ended_after"] is None
    timed = fake_run(ts_zero, timed_out=True)
    assert make_record("m.gguf", 40, 1, "thetaspool", timed, "p", None, 32)["ended_after"] is None
    full = make_record("m.gguf", 40, 1, "thetaspool", fake_run(ts_line), "p", None, 32)
    assert full["ok"] and full["ended_after"] is None
    short = make_record("m.gguf", 40, 2, "thetaspool", fake_run(ts_line), "p", None, 33)
    assert not short["ok"] and short["ended_after"] == 32 and short["reply_tps"] is None
    short_llama = llama_prompt + "\n" + llama_eval.replace("31 runs", "30 runs")
    assert not make_record("m.gguf", 40, 1, "llama", fake_run(short_llama), "p", None, 32)["ok"]
    assert mean_ok([full, short], "thetaspool", "reply_tps") == full["reply_tps"]
    assert verdict(list(zip(paired_values([full, short], 2, "thetaspool", "reply_tps"), [1.0, 1.0]))) == "INCOMPLETE"
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        print_run(rec0)
    text_out = buf.getvalue()
    assert "ended after 0 reply tokens, fewer than --n" in text_out, text_out
    assert "FAILED" not in text_out, text_out

    # Prompts: same seed gives the same text; different pairs and sizes differ.
    a = make_prompt(40, random.Random("7:40:1"))
    assert a == make_prompt(40, random.Random("7:40:1"))
    assert a != make_prompt(40, random.Random("7:40:2"))
    assert a != make_prompt(40, random.Random("8:40:1"))
    models = ["a.gguf", "b.gguf"]
    plan = build_plan(models, [40], 7, 2)
    assert plan[("a.gguf", 40, 1)] != plan[("a.gguf", 40, 2)]   # pairs differ
    assert plan[("a.gguf", 40, 1)] != plan[("b.gguf", 40, 1)]   # models differ
    assert plan == build_plan(models, [40], 7, 2)               # same seed, same prompts
    assert plan == build_plan(models[::-1], [40], 7, 2)         # order of models does not matter
    assert plan != build_plan(models, [40], 8, 2)

    # The openings: enough of them, allowed characters, all ending in one of the allowed last words.
    assert len(UNFINISHED_OPENINGS) >= 20
    assert all(re.fullmatch(r"[A-Za-z ,]+", o) and not o.endswith(".") for o in UNFINISHED_OPENINGS)
    assert {o.split()[-1] for o in UNFINISHED_OPENINGS} <= {"the", "a", "to", "because", "and", "of", "with"}
    # Size within the tolerance, allowed characters only, no full stop at the end, and the last
    # word is the end of one of the openings (an unfinished sentence).
    for size in (20, 40, 500, 2000):
        tol = max(2.0, 0.05 * size)
        for seed in range(50):
            text = make_prompt(size, random.Random(f"{seed}:{size}:1"))
            n = count_tokens(text)
            assert abs(n - size) <= tol, (size, seed, n)
            assert re.fullmatch(r"[A-Za-z ,.]+", text), text[:80]
            assert text[0].isupper() and not text.endswith(" ") and not text.endswith(".")
            assert text.endswith(tuple(UNFINISHED_OPENINGS)), text[-80:]
            assert text.split()[-1] in {"the", "a", "to", "because", "and", "of", "with"}, text[-80:]
    assert parse_sizes("20,40") == [20, 40]
    try:
        parse_sizes("19")
    except SystemExit:
        pass
    else:
        raise AssertionError("size 19 accepted")
    for n in (3, 4, 7, 40):
        assert count_tokens(fit_sentence(n, random.Random(n))) == n

    # The same prompt for every engine within a pair; a different one for other pairs.
    args = argparse.Namespace(llama="llama-cli", thetaspool="ts", ts_baseline="base", n=32,
                              llama_threads=10, ts_threads=12, budget_gb=None)
    engines1 = ("llama", "llama-repack", "thetaspool", "baseline")
    # Within one model's pair every engine gets the same prompt; the other model and pair differ.
    prompt_a1 = pair_prompt(plan, "a.gguf", 40, 1)
    assert all(prompt_a1 in build_command(e, args, "a.gguf", prompt_a1, 512) for e in engines1)
    assert all(prompt_a1 not in build_command(e, args, "b.gguf", pair_prompt(plan, "b.gguf", 40, 1), 512)
               for e in engines1)
    assert prompt_a1 not in build_command("thetaspool", args, "a.gguf", pair_prompt(plan, "a.gguf", 40, 2), 512)

    # Shard names: a single file, a complete split set, a set with a missing shard.
    with tempfile.TemporaryDirectory() as tmp:
        tdir = pathlib.Path(tmp)
        single = tdir / "solo.gguf"
        single.write_bytes(b"x" * 1000)
        assert split_shards(single) == [single]
        for i in (1, 2):
            (tdir / f"big-{i:05d}-of-00002.gguf").write_bytes(b"y")
        shards = split_shards(tdir / "big-00001-of-00002.gguf")
        assert [f.name for f in shards] == ["big-00001-of-00002.gguf", "big-00002-of-00002.gguf"]
        for i in (1, 3):
            (tdir / f"gap-{i:05d}-of-00003.gguf").write_bytes(b"z")
        try:
            split_shards(tdir / "gap-00001-of-00003.gguf")
        except FileNotFoundError as e:
            assert "gap-00002-of-00003.gguf" in str(e), str(e)
        else:
            raise AssertionError("missing shard not reported")
        # Dropping the cache of a small file must not error (where supported).
        if cold_start_supported():
            assert drop_cache(single) is None
            assert drop_cache(tdir / "missing.gguf") is not None

    # llama.cpp context size: prompt * 1.5 + n + 64, rounded up to 256, at least 512.
    assert llama_ctx(40, 32) == 512
    assert llama_ctx(500, 32) == 1024
    assert llama_ctx(2000, 32) == 3328
    assert all("--ignore-eos" in build_command(e, args, "m.gguf", prompt_a1, 512) for e in engines1)
    cmd = build_command("llama", args, "m.gguf", prompt_a1, 1024)
    assert cmd[cmd.index("-c") + 1] == "1024"
    assert "--no-repack" in cmd
    assert "--no-repack" not in build_command("llama-repack", args, "m.gguf", prompt_a1, 512)
    assert "--no-repack" not in build_command("thetaspool", args, "m.gguf", prompt_a1, 512)

    # Thread counts are passed only when given: else each engine chooses its own.
    for engine, flag in (("llama", "-t"), ("thetaspool", "--threads")):
        given = build_command(engine, args, "m.gguf", prompt_a1, 512)
        assert flag in given
        alone = argparse.Namespace(**{**vars(args), "llama_threads": None, "ts_threads": None})
        assert flag not in build_command(engine, alone, "m.gguf", prompt_a1, 512)

    # Command line length check.
    assert prompt_length_error(["x", "a" * 29000], "a test") is None
    assert prompt_length_error(["x", "a" * 30001], "a test") is not None

    # Pairwise output comparison.
    outputs = {("m", 40, 1, "thetaspool"): b"a", ("m", 40, 1, "baseline"): b"a",
               ("m", 40, 2, "thetaspool"): b"b", ("m", 40, 2, "baseline"): b"b"}
    assert identical_status(outputs, "m", 40, 2) == (True, 0)
    outputs[("m", 40, 2, "baseline")] = b"c"
    assert identical_status(outputs, "m", 40, 2) == (False, 0)
    del outputs[("m", 40, 2, "baseline")]
    assert identical_status(outputs, "m", 40, 2) == (False, 1)

    # Faster llama.cpp variant per metric, by group mean.
    rec = lambda engine, pair, p, r: {  # noqa: E731
        "model": "m", "size": 40, "pair": pair, "engine": engine, "prompt_tps": p, "reply_tps": r,
        "ok": True, "clock_pct": None}
    group = [rec("llama", 1, 2.0, 5.0), rec("thetaspool", 1, 3.0, 4.0),
             rec("llama-repack", 1, 3.5, 4.5), rec("llama", 2, 2.0, 5.0),
             rec("thetaspool", 2, 3.0, 4.0), rec("llama-repack", 2, 2.5, 4.5)]
    llama_names = ["llama", "llama-repack"]
    assert faster_llama(group, llama_names, "prompt_tps") == "llama-repack"
    assert faster_llama(group, llama_names, "reply_tps") == "llama"
    assert faster_llama([], llama_names, "reply_tps") == "llama"
    assert metric_verdict(group, 2, "prompt_tps", "thetaspool", "llama-repack") == "MIXED"
    assert metric_verdict(group, 2, "reply_tps", "thetaspool", "llama") == "LOSS"

    # Without llama.cpp the report has the builds only.
    group = [rec("thetaspool", 1, 3.0, 4.0), rec("baseline", 1, 2.0, 5.0)]
    report = argparse.Namespace(pairs=1, n=32)
    for names, expected in (([], False), (["llama"], True)):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            print_report(group, {}, [("m", 40)], report, names + ["thetaspool", "baseline"], names)
        assert ("llama" in buf.getvalue()) is expected, buf.getvalue()
        assert "prompt ratio thetaspool/baseline: 1.500x" in buf.getvalue(), buf.getvalue()

    # Engine order: ABBA with two engines, rotation with three or more.
    two = ["llama", "thetaspool"]
    assert engine_order(two, 1) == two and engine_order(two, 2) == two[::-1]
    assert engine_order(two, 3) == two
    for names in (["llama", "llama-repack", "thetaspool"], ["llama", "llama-repack", "thetaspool", "baseline"]):
        k = len(names)
        orders = [engine_order(names, p) for p in range(1, k + 1)]
        assert all(sorted(o) == sorted(names) for o in orders)
        assert [o[0] for o in orders] == names
        for pos in range(k):
            assert sorted(o[pos] for o in orders) == sorted(names)
        assert engine_order(names, k + 1) == orders[0]

    # Clock warnings: only an engine more than CLOCK_TOL (25%) below its own best pair. Clocks are not
    # compared between engines, and turbo can put the counter above 100%.
    def clock_rec(engine, pair, clock):
        return {"engine": engine, "pair": pair, "clock_pct": clock}

    group = [clock_rec("llama", 1, 95), clock_rec("thetaspool", 1, 110),
             clock_rec("llama", 2, 60), clock_rec("thetaspool", 2, 100)]
    msgs = clock_warnings(group, ["llama", "thetaspool"], 2)
    assert len(msgs) == 1 and "llama" in msgs[0] and "pair 2" in msgs[0], msgs
    # Clocks apart within a pair: no warning.
    assert clock_warnings([clock_rec("llama", 1, 80), clock_rec("thetaspool", 1, 130)],
                          ["llama", "thetaspool"], 1) == []
    # Exactly 25% below: no warning; 26% below: warning.
    assert clock_warnings([clock_rec("llama", 1, 100), clock_rec("llama", 2, 75)], ["llama"], 2) == []
    assert len(clock_warnings([clock_rec("llama", 1, 100), clock_rec("llama", 2, 74)], ["llama"], 2)) == 1
    assert clock_warnings([clock_rec("llama", 1, None), clock_rec("thetaspool", 1, 50)],
                          ["llama", "thetaspool"], 1) == []

    # Clock sampler: a fake helper that prints CSV lines; the header line is skipped.
    code = "\n".join([
        "import time",
        "print('\"(PDH-CSV 4.0)\",\"counter\"', flush=True)",
        "for v in ('50.000000', '60.000000'):",
        "    print('\"stamp\",\"' + v + '\"', flush=True)",
        "    time.sleep(0.3)",
    ])
    sampler = ClockSampler([sys.executable, "-c", code])
    t0 = time.monotonic()
    assert sampler.start()
    sampler.proc.wait(timeout=30)
    sampler.thread.join(timeout=5)
    t1 = time.monotonic()
    sampler.stop()
    assert abs(sampler.mean_between(t0, t1) - 55.0) < 1e-9
    assert sampler.mean_between(t1 + 1, t1 + 2) is None
    assert ClockSampler([]).start() is False
    assert ClockSampler(["no-such-program-for-cpu-compare"]).start() is False


def parse_args(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--self-test", action="store_true", help="check the parsing and verdict logic, then exit")
    ap.add_argument("--thetaspool", help="ThetaSpool executable")
    ap.add_argument("--llama", help="llama.cpp llama-completion executable (default: not run)")
    ap.add_argument("--model", action="append", help="GGUF file (repeatable; first shard for split files)")
    ap.add_argument("--n", type=int, default=32, help="reply tokens (default 32)")
    ap.add_argument("--pairs", type=int, default=2)
    ap.add_argument("--cooldown", type=float, default=10.0, help="seconds between processes (default 10)")
    ap.add_argument("--timeout", type=float, default=180.0, help="seconds per process (default 180)")
    ap.add_argument("--ts-threads", type=int, help="ThetaSpool --threads (default: its own)")
    ap.add_argument("--llama-threads", type=int, help="llama.cpp -t (default: its own)")
    ap.add_argument("--budget-gb", type=float, default=None, help="ThetaSpool cache budget in GB")
    ap.add_argument("--ts-baseline", help="second ThetaSpool build, run as engine 'baseline'")
    ap.add_argument("--prompt", default=None, help="fixed prompt for every pair (not with --prompt-tokens)")
    ap.add_argument("--prompt-tokens", default=None,
                    help="comma-separated sizes in tokens (at least 20) for random prompts, one group each "
                         "(default 40). Each model gets its own prompt; within a model, size and pair, all engines "
                         "get the same one.")
    ap.add_argument("--seed", type=int, default=None,
                    help="seed for the random prompts (default: a fresh seed, printed and stored in the JSON)")
    ap.add_argument("--llama-repack", choices=("off", "on", "both"), default="off",
                    help="llama.cpp with --no-repack (off, default), with repacking (on), or both")
    ap.add_argument("--warm", action="store_true",
                    help="do not drop the file cache before each run (default: cold start)")
    ap.add_argument("--json", help="write all raw results to this file, rewritten after every run")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.self_test:
        self_test()
        print("self-test ok")
        return 0
    if not args.thetaspool or not args.model:
        sys.exit("error: --thetaspool and at least one --model are required")
    if not args.llama and (args.llama_threads is not None or args.llama_repack != "off"):
        sys.exit("error: --llama-threads and --llama-repack need --llama")
    for m in args.model:
        if not pathlib.Path(m).is_file():
            sys.exit(f"error: model file not found: {m}")
    if args.prompt is not None and args.prompt_tokens is not None:
        sys.exit("error: --prompt and --prompt-tokens cannot be combined")
    try:
        cache_files = list(dict.fromkeys(f for m in args.model for f in split_shards(m)))
    except FileNotFoundError as e:
        sys.exit(f"error: {e}")
    if args.warm:
        cache_mode = "warm"
    elif cold_start_supported():
        cache_mode = "cold"
    else:
        cache_mode = "warm (runs are not cold-started on this system)"
        print("warning: cold start is not supported on this system; runs are not cold-started", flush=True)
    print(f"cache: {cache_mode}", flush=True)
    cache_warned = set()

    names = [pathlib.Path(m).name for m in args.model]
    if len(set(names)) != len(names):
        sys.exit("error: --model file names must be unique (prompts and results are keyed by file name)")
    llama_names = LLAMA_MODES[args.llama_repack] if args.llama else []
    engines = llama_names + ["thetaspool"] + (["baseline"] if args.ts_baseline else [])
    if args.prompt is not None:
        sizes, seed, plan = [None], None, {}
    else:
        sizes = parse_sizes(args.prompt_tokens or "40")
        seed = args.seed if args.seed is not None else random.SystemRandom().randrange(1, 2 ** 31)
        print(f"seed {seed}", flush=True)
        plan = build_plan(names, sizes, seed, args.pairs)

    def prompt_for(name, size, pair):
        return args.prompt if size is None else pair_prompt(plan, name, size, pair)

    def ctx_for(size):
        return llama_ctx(count_tokens(args.prompt) if size is None else size, args.n)

    # Fail before starting if any command line would be too long.
    for model, name in zip(args.model, names):
        for size in sizes:
            for pair in range(1, args.pairs + 1):
                for engine in engines:
                    cmd = build_command(engine, args, model, prompt_for(name, size, pair), ctx_for(size))
                    err = prompt_length_error(cmd, size_label(size))
                    if err:
                        sys.exit(err)

    def save_json():
        """Rewrite the JSON after every run: a temporary file next to it, then an atomic replace."""
        if not args.json:
            return
        payload = {"seed": seed, "prompt_tokens": None if args.prompt is not None else sizes,
                   "cache": cache_mode, "results": results}
        tmp = pathlib.Path(args.json + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, args.json)

    results, outputs = [], {}
    started = False
    sampler = ClockSampler()
    if not sampler.start():
        print("clock sampling unavailable here; clock n/a", flush=True)
    try:
        for model, name in zip(args.model, names):
            for size in sizes:
                for pair in range(1, args.pairs + 1):
                    pair_records = []
                    prompt = prompt_for(name, size, pair)
                    for engine in engine_order(engines, pair):
                        if started and args.cooldown > 0:
                            time.sleep(args.cooldown)
                        started = True
                        if cache_mode == "cold":
                            drop_cache_all(cache_files, cache_warned)
                        t_begin = time.monotonic()
                        run = run_process(build_command(engine, args, model, prompt, ctx_for(size)), args.timeout)
                        clock_pct = sampler.mean_between(t_begin, time.monotonic())
                        rec = make_record(name, size, pair, engine, run, prompt, clock_pct, args.n)
                        results.append(rec)
                        pair_records.append(rec)
                        save_json()
                        outputs[(name, size, pair, engine)] = run["stdout"] if rec["ok"] else None
                        print_run(rec)
                        if not rec["ok"]:
                            if rec["ended_after"] is None:
                                if run["timed_out"]:
                                    print(f"  timed out after {args.timeout:g} s; killed", flush=True)
                                for line in run["stderr"].decode("utf-8", errors="replace").splitlines()[-5:]:
                                    print(f"  | {line}", flush=True)
                    for msg in token_count_warnings(pair_records, pair):
                        print(f"  {msg}", flush=True)
    finally:
        sampler.stop()

    groups = [(name, size) for name in names for size in sizes]
    print_report(results, outputs, groups, args, engines, llama_names)
    failed = sum(1 for r in results if not r["ok"])
    if failed:
        print(f"\n{failed} run(s) failed")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
