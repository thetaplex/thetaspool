//! `thetaspool` command line: run a GGUF model, inspect a file, benchmark streaming.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;
use thetaspool::experts::{ExpertCache, ExpertStore};
use thetaspool::gguf::Gguf;
use thetaspool::model::{Arch, Model, pick};
use thetaspool::server::Limit;
use thetaspool::tokenizer::Tokenizer;

const USAGE: &str = "usage:
  thetaspool run <model> [-p PROMPT] [-n TOKENS] [--budget-gb GB] [--threads N] [--batch N] [--io-threads N] [--cpu] [--direct-io] [--no-lock] [--raw] [--raw-output] [--think] [--mtp [FILE]] [--draft N] [--repeat N] [--ignore-eos]
  thetaspool serve <model> [--host H] [--port P] [--alias NAME] [--states N] [--no-saved-states] [--log FILE] [model options as for run]
  thetaspool prime <model> --skills A,B [--agent pi] [--port P] [serve options] [-- agent options]
  thetaspool pull <name> [--mtp]
  thetaspool list
  thetaspool service install <model> [serve options]
  thetaspool service start | stop | status | logs [-f] | uninstall
  thetaspool bench-io <model> [--budget-gb GB] [--tokens N] [--io-threads N] [--direct-io]
  thetaspool inspect <model>
  thetaspool tokenize <model> TEXT
  thetaspool next <model> TEXT      (top-10 next-token probabilities, raw text)
  thetaspool perplexity <model> -f FILE [--ctx N] [--chunks N]
  thetaspool probe <model> TEXT     (per-layer sums)
  thetaspool --version | -V
  thetaspool --help | -h | help

<model> is a .gguf file, a folder, a Hugging Face repo (owner/repo[:QUANT]),
or a short name from ~/.thetaspool/config.yaml (by default qwen4,
flash, gpt) in ~/.thetaspool/models/<name>
($THETASPOOL_MODELS) or the Hugging Face cache. MTP is off unless you pass
--mtp (or --mtp FILE): an MTP block for Qwen, an EAGLE-3 model for gpt-oss
(on the CPU or Metal). --ignore-eos is for benchmarks: run writes exactly -n
tokens and never picks an end token.";

struct Args {
    pos: Vec<String>,
    flags: BTreeMap<String, String>,
}

/// Flags that never take a value, so the word after them stays positional.
const SWITCHES: [&str; 12] = [
    "no-saved-states",
    "cpu",
    "ignore-eos",
    "raw",
    "raw-output",
    "think",
    "direct-io",
    "no-lock",
    "version",
    "V",
    "help",
    "h",
];

impl Args {
    fn parse() -> Self {
        Self::from(std::env::args().skip(1))
    }

    fn from(args: impl Iterator<Item = String>) -> Self {
        let mut pos = Vec::new();
        let mut flags = BTreeMap::new();
        // What follows `--` is for the agent of `prime`.
        let mut it = args.take_while(|a| a != "--").peekable();
        while let Some(a) = it.next() {
            if let Some(k) = a
                .strip_prefix("--")
                .or_else(|| a.strip_prefix('-').filter(|k| k.len() == 1))
            {
                let v = match it.peek() {
                    _ if SWITCHES.contains(&k) => String::new(),
                    // `--mtp` takes a value only for a .gguf file.
                    Some(v) if k == "mtp" => {
                        if thetaspool::service::takes_mtp_value(v) {
                            it.next().unwrap()
                        } else {
                            String::new()
                        }
                    }
                    Some(v) if !v.starts_with('-') || v.parse::<f64>().is_ok() => {
                        it.next().unwrap()
                    }
                    _ => String::new(),
                };
                flags.insert(k.to_string(), v);
            } else {
                pos.push(a);
            }
        }
        Self { pos, flags }
    }
    fn get<T: std::str::FromStr>(&self, k: &str, default: T) -> T {
        self.flags
            .get(k)
            .and_then(|v| v.parse().ok())
            .unwrap_or(default)
    }
    fn has(&self, k: &str) -> bool {
        self.flags.contains_key(k)
    }
}

fn die(msg: impl std::fmt::Display) -> ! {
    eprintln!("error: {msg}");
    std::process::exit(1)
}

fn main() {
    let a = Args::parse();
    // `thetaspool list | head` must end quietly, not panic on a closed stdout.
    // `serve` keeps Rust's default (SIGPIPE ignored) so a closed client socket
    // cannot kill the server.
    #[cfg(unix)]
    if a.pos.first().map(String::as_str) != Some("serve") {
        unsafe { libc::signal(libc::SIGPIPE, libc::SIG_DFL) };
    }
    if a.has("version") || a.has("V") {
        println!("thetaspool {}", env!("CARGO_PKG_VERSION"));
        return;
    }
    if a.has("help") || a.has("h") || a.pos.first().map(String::as_str) == Some("help") {
        println!("{USAGE}");
        return;
    }
    let path = a.pos.get(1).map(PathBuf::from);
    match (a.pos.first().map(String::as_str), path) {
        (Some("run"), Some(p)) => run(&p, &a),
        (Some("bench-io"), Some(p)) => bench_io(&p, &a),
        (Some("inspect"), Some(p)) => inspect(&p),
        (Some("next"), Some(p)) => next(&p, &a),
        (Some("probe"), Some(p)) => probe(&p, &a),
        (Some("perplexity"), Some(p)) => perplexity(&p, &a),
        (Some("serve"), Some(p)) => {
            if let Some(log) = a.flags.get("log").filter(|s| !s.is_empty()) {
                thetaspool::service::redirect_log(Path::new(log)).unwrap_or_else(|e| die(e));
            }
            let (model, tok) = open_model(&p, &a, true).unwrap_or_else(|e| die(e));
            // Default name: the GGUF's general.name, lower-cased with dashes.
            let default_name = model
                .g
                .meta
                .get("general.name")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("model")
                .to_lowercase()
                .replace(' ', "-");
            let name = a.get("alias", default_name);
            let bt = batch(&a, &model);
            let engine = thetaspool::server::Engine::new(model, tok, a.get("states", 4), bt, name)
                .unwrap_or_else(|e| die(e));
            let mut engine = engine;
            engine.draft = if engine.model.mtp {
                a.get("draft", 3)
            } else {
                0
            };
            if let Some(dir) =
                thetaspool::registry::states_dir().filter(|_| !a.has("no-saved-states"))
            {
                match thetaspool::saved::SavedStates::new(dir, &engine.model) {
                    Ok(s) => engine.saved = Some(s),
                    Err(e) => eprintln!("warning: not saving prompt states: {e}"),
                }
            }
            let addr = format!(
                "{}:{}",
                a.get("host", "127.0.0.1".to_string()),
                a.get("port", 8080)
            );
            thetaspool::server::serve(engine, &addr).unwrap_or_else(|e| die(e));
        }
        (Some("tokenize"), Some(p)) => {
            let g = Gguf::open_header(&p).unwrap_or_else(|e| die(e));
            let t = Tokenizer::from_gguf(&g).unwrap_or_else(|e| die(e));
            let ids = t.encode(&a.pos[2..].join(" ")).unwrap_or_else(|e| die(e));
            println!("{ids:?}\n{:?}", t.decode(&ids));
        }
        (Some("prime"), Some(_)) => {
            let own = ["skills", "agent", "port", "host"];
            let serve: Vec<String> = a
                .flags
                .iter()
                .filter(|(k, _)| !own.contains(&k.as_str()))
                .flat_map(|(k, v)| [format!("--{k}"), v.clone()])
                .filter(|s| !s.is_empty())
                .collect();
            let extra: Vec<String> = std::env::args().skip_while(|s| s != "--").skip(1).collect();
            let text = |k: &str, d: &str| a.get(k, d.to_string());
            thetaspool::prime::prime(
                &a.pos[1],
                &text("agent", "pi"),
                &text("skills", ""),
                a.get("port", 8080),
                &serve,
                &extra,
            )
            .unwrap_or_else(|e| die(e));
        }
        (Some("pull"), Some(_)) => {
            thetaspool::pull::pull(&a.pos[1], a.has("mtp")).unwrap_or_else(|e| die(e));
        }
        (Some("list"), _) => list(),
        (Some("service"), _) => match a.pos.get(1).map(String::as_str) {
            Some("install") => {
                let raw: Vec<String> = std::env::args()
                    .skip(1)
                    .skip_while(|s| s != "install")
                    .skip(1)
                    .collect();
                thetaspool::service::install(&raw).unwrap_or_else(|e| die(e));
            }
            Some("run") => {
                let raw: Vec<String> = std::env::args()
                    .skip(1)
                    .skip_while(|s| s != "run")
                    .skip(1)
                    .collect();
                thetaspool::service::supervise(&raw).unwrap_or_else(|e| die(e));
            }
            Some("start") => thetaspool::service::start().unwrap_or_else(|e| die(e)),
            Some("stop") => thetaspool::service::stop().unwrap_or_else(|e| die(e)),
            Some("status") => thetaspool::service::status().unwrap_or_else(|e| die(e)),
            Some("logs") => thetaspool::service::logs(a.has("f")).unwrap_or_else(|e| die(e)),
            Some("uninstall") => thetaspool::service::uninstall().unwrap_or_else(|e| die(e)),
            _ => die(USAGE),
        },
        _ => die(USAGE),
    }
}

fn list() {
    let models = thetaspool::registry::load_or_create().unwrap_or_else(|e| die(e));
    let widths = (
        models.iter().map(|e| e.name.len()).max().unwrap_or(0),
        models.iter().map(|e| e.repo.len()).max().unwrap_or(0),
    );
    for e in &models {
        let found = thetaspool::gguf::resolve(Path::new(&e.name))
            .ok()
            .and_then(|v| v.into_iter().next())
            .map(|p| {
                let dir = p
                    .parent()
                    .filter(|d| !d.as_os_str().is_empty())
                    .map(Path::to_path_buf);
                dir.unwrap_or(p)
            });
        println!(
            "{}",
            thetaspool::registry::list_line(e, widths, found.as_deref())
        );
    }
}

/// The threads of the rayon pool, which reads prompts on the CPU, and of a
/// reply. `--threads` sets both. Without it the CPU backend reads prompts on
/// all physical cores and replies on [`performance_cores`]; with a GPU the
/// pool stays at the latter, as more is not measured there (ADR 49).
fn thread_counts(flag: Option<usize>, reply: usize, cores: usize, cpu: bool) -> (usize, usize) {
    match flag.filter(|&n| n > 0) {
        Some(n) => (n, n),
        None if cpu => (cores.max(reply), reply),
        None => (reply, reply),
    }
}

/// Ask Windows not to slow this process down to save power. Windows 11 can
/// otherwise run its threads at a low clock or on few cores (ADR 51). Older
/// versions refuse, and nothing changes.
#[cfg(windows)]
fn no_power_throttling() {
    use windows_sys::Win32::System::Threading::{
        GetCurrentProcess, PROCESS_POWER_THROTTLING_CURRENT_VERSION,
        PROCESS_POWER_THROTTLING_EXECUTION_SPEED, PROCESS_POWER_THROTTLING_STATE,
        ProcessPowerThrottling, SetProcessInformation,
    };
    // In the control mask but not in the state mask: throttling off.
    let state = PROCESS_POWER_THROTTLING_STATE {
        Version: PROCESS_POWER_THROTTLING_CURRENT_VERSION,
        ControlMask: PROCESS_POWER_THROTTLING_EXECUTION_SPEED,
        StateMask: 0,
    };
    // SAFETY: `state` lives through the call, and the size is its own.
    unsafe {
        SetProcessInformation(
            GetCurrentProcess(),
            ProcessPowerThrottling,
            (&raw const state).cast(),
            size_of_val(&state) as u32,
        )
    };
}

/// Build the thread pool. Call before any compute.
fn start_threads(a: &Args, cpu: bool) {
    #[cfg(windows)]
    no_power_throttling();
    let flag = a.has("threads").then(|| a.get("threads", 0));
    let (pool, reply) = thread_counts(flag, performance_cores(), physical_cores(), cpu);
    let built = rayon::ThreadPoolBuilder::new()
        .num_threads(pool)
        .build_global();
    // Replies keep to their count whatever the pool's size is.
    thetaspool::team::set_reply(reply);
    // Any rayon call starts a pool of the default size, and then this fails.
    // The program still works: warn a user, stop a debug build.
    if let Err(e) = built {
        debug_assert!(false, "rayon was used before start_threads: {e}");
        eprintln!("warning: keeping the thread pool as it is: {e}");
    }
}

#[cfg(target_os = "macos")]
fn sysctl_cores(name: &std::ffi::CStr) -> Option<usize> {
    let (mut n, mut len) = (0i32, size_of::<i32>());
    let ok = unsafe {
        libc::sysctlbyname(
            name.as_ptr(),
            (&raw mut n).cast(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    (ok == 0 && n > 0).then_some(n as usize)
}

/// Performance cores where exposed (Apple silicon, hybrid Linux), otherwise
/// physical cores (SMT hyperthreads contend for the same SIMD units and starve
/// background I/O threads at barriers).
fn performance_cores() -> usize {
    #[cfg(target_os = "macos")]
    if let Some(n) = sysctl_cores(c"hw.perflevel0.physicalcpu") {
        return n;
    }
    #[cfg(target_os = "linux")]
    if let Ok(s) = std::fs::read_to_string("/sys/devices/cpu_core/cpus") {
        let p_cpus = parse_cpu_list(&s);
        let p_cores = unique_cores(&p_cpus);
        if p_cores >= 4 {
            return p_cores;
        }
        if p_cores > 0 {
            return p_cpus.len().max(p_cores);
        }
    }
    physical_cores()
}

/// Physical cores of all kinds.
fn physical_cores() -> usize {
    #[cfg(target_os = "macos")]
    if let Some(n) = sysctl_cores(c"hw.physicalcpu") {
        return n;
    }
    #[cfg(target_os = "linux")]
    if let Ok(s) = std::fs::read_to_string("/sys/devices/system/cpu/online") {
        let cores = unique_cores(&parse_cpu_list(&s));
        if cores > 0 {
            return cores;
        }
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::SystemInformation::{
            GetLogicalProcessorInformation, RelationProcessorCore,
            SYSTEM_LOGICAL_PROCESSOR_INFORMATION,
        };
        let mut bytes = 0u32;
        unsafe { GetLogicalProcessorInformation(std::ptr::null_mut(), &mut bytes) };
        let elem = size_of::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION>();
        if bytes as usize >= elem {
            let mut buf: Vec<SYSTEM_LOGICAL_PROCESSOR_INFORMATION> =
                vec![unsafe { std::mem::zeroed() }; bytes as usize / elem];
            if unsafe { GetLogicalProcessorInformation(buf.as_mut_ptr(), &mut bytes) } != 0 {
                let cores = buf[..bytes as usize / elem]
                    .iter()
                    .filter(|i| i.Relationship == RelationProcessorCore)
                    .count();
                if cores > 0 {
                    return cores;
                }
            }
        }
    }
    std::thread::available_parallelism().map_or(4, |n| n.get())
}

#[cfg(target_os = "linux")]
fn parse_cpu_list(s: &str) -> Vec<usize> {
    let mut out = Vec::new();
    for part in s.trim().split(',').filter(|p| !p.is_empty()) {
        if let Some((a, b)) = part.split_once('-') {
            if let (Ok(a), Ok(b)) = (a.parse::<usize>(), b.parse::<usize>()) {
                out.extend(a..=b);
            }
        } else if let Ok(v) = part.parse::<usize>() {
            out.push(v);
        }
    }
    out
}

#[cfg(target_os = "linux")]
fn unique_cores(cpus: &[usize]) -> usize {
    let mut groups = std::collections::BTreeSet::new();
    for &c in cpus {
        let p = format!("/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list");
        if let Ok(s) = std::fs::read_to_string(p) {
            groups.insert(s.trim().to_string());
        }
    }
    groups.len()
}

/// Prompt tokens per batch: `--batch`, else 2048 on the GPU (fuller expert
/// tiles) and 4096 on the CPU (each expert is read once per batch; the dense
/// matmul works in 512-token chunks so the larger batch costs no speed).
fn batch(a: &Args, m: &Model) -> usize {
    let d = if m.backend() == "metal" { 2048 } else { 4096 };
    a.get("batch", d).max(1)
}

/// Run the prompt in batches of `--batch` tokens; returns the last logits.
fn prefill(model: &Model, st: &mut thetaspool::model::State, ids: &[u32], a: &Args) -> Vec<f32> {
    let batch = batch(a, model);
    let mut logits = Vec::new();
    for chunk in ids.chunks(model.batch_len(ids.len(), batch)) {
        logits = model
            .forward_batch(st, chunk, None)
            .unwrap_or_else(|e| die(e));
    }
    logits
}

/// The share of Metal's `recommendedMaxWorkingSetSize` that the default cache
/// and the trunk may take while experts stream. Nearer to it the driver maps
/// experts again and again: with Qwen3.8-Flash-Next on a 36 GB M3 Pro (30.15
/// GB recommended, 3.5 GB trunk), replies ran at 2.26, 2.46, 2.63, 2.78 and
/// 2.75 tok/s with `--budget-gb` 26, 24.5, 23, 21.5 and 20.
const METAL_SHARE: f64 = 0.83;

/// The default budget on Metal, in bytes: `budget`, capped by `METAL_SHARE` of
/// `recommended` less the whole `trunk` (at least 1 GB) when it cannot hold all
/// `total` bytes of experts.
fn metal_budget(budget: usize, total: usize, recommended: u64, trunk: u64) -> usize {
    if budget >= total {
        return budget;
    }
    let cap = ((recommended as f64 * METAL_SHARE) as u64)
        .saturating_sub(trunk)
        .max(1_000_000_000);
    budget.min(cap as usize)
}

/// The expert cache budget in bytes: `--budget-gb`, or the default for a
/// model whose trunk (see `trunk_bytes`) takes `trunk` bytes.
fn gb(a: &Args, trunk: u64, trunk_copied: bool, shared_gpu_budget: usize, cpu: bool) -> usize {
    (a.get(
        "budget-gb",
        default_budget_gb(trunk, trunk_copied, shared_gpu_budget, cpu),
    ) * 1e9) as usize
}

/// Expert memory without `--budget-gb`: the memory free now less the model's
/// trunk and a margin (see [`margin_gb`]); at least 1 GB. Where free memory is
/// unknown, half the RAM less 4 GB, within 3–24 GB. A Linux cgroup limit bounds both.
fn default_budget_gb(trunk: u64, trunk_copied: bool, shared_gpu_budget: usize, cpu: bool) -> f64 {
    let margin = margin_gb(cfg!(windows) && cpu, trunk_copied && linux_has_swap());
    if let Some(avail) = available_bytes() {
        return available_expert_budget_gb(avail, trunk, shared_gpu_budget, margin);
    }
    let Some(ram) = ram_bytes() else { return 3.0 };
    ((ram as f64 / 2.0 / 1e9 - 4.0).clamp(3.0, 24.0) - shared_gpu_budget as f64 / 1e9).max(1.0)
}

/// Free memory, in GB, that the default cache budget leaves alone.
///
/// Running the CPU on Windows: 1.5. About 1 GB should stay available in a
/// reply, or Windows trims the process and reads slow down; the rest is what
/// is allocated after the budget is set (KV and linear state, read and compute
/// buffers) and the pages of the embedding rows read from the file maps.
///
/// 1.2 when the trunk was copied into unlocked anonymous memory on a Linux
/// host with swap, so page-cache growth does not push the copy into swap;
/// 0.5 otherwise.
fn margin_gb(windows_cpu: bool, linux_copy_with_swap: bool) -> f64 {
    if windows_cpu {
        1.5
    } else if linux_copy_with_swap {
        1.2
    } else {
        0.5
    }
}

/// Default cache budget from known free memory, reserving the trunk, any
/// integrated-GPU weight cache, and a margin for runtime allocations.
fn available_expert_budget_gb(
    available: u64,
    trunk: u64,
    shared_gpu_budget: usize,
    margin_gb: f64,
) -> f64 {
    (available
        .saturating_sub(trunk)
        .saturating_sub(shared_gpu_budget as u64) as f64
        / 1e9
        - margin_gb)
        .max(1.0)
}

fn linux_has_swap() -> bool {
    #[cfg(target_os = "linux")]
    {
        std::fs::read_to_string("/proc/meminfo")
            .ok()
            .and_then(|s| {
                s.lines()
                    .find_map(|l| l.strip_prefix("SwapTotal:"))?
                    .trim()
                    .trim_end_matches("kB")
                    .trim()
                    .parse::<u64>()
                    .ok()
            })
            .is_some_and(|kb| kb > 0)
    }
    #[cfg(not(target_os = "linux"))]
    {
        false
    }
}

/// Bytes of the weights read for every token besides the experts: all
/// tensors but the experts and the embedding tables, of which a token reads
/// one row (the input embedding counts when it doubles as the output matrix).
fn trunk_bytes(g: &Gguf) -> u64 {
    g.tensors
        .iter()
        .filter(|(n, _)| g.is_trunk(n))
        .map(|(_, t)| t.nbytes)
        .sum()
}

/// Whether copying the trunk into private memory fits with 1 GB to spare
/// (or under a quarter of total RAM where free memory is unknown).
fn copy_fits(trunk: u64) -> bool {
    if let Some(avail) = available_bytes() {
        trunk.saturating_add(1_000_000_000) < avail
    } else if let Some(ram) = ram_bytes() {
        trunk < ram / 4
    } else {
        false
    }
}

/// Memory the OS can give without swapping: free, file cache and purgeable
/// pages on macOS; `MemAvailable` on Linux, within a cgroup's limit.
fn available_bytes() -> Option<u64> {
    #[cfg(target_os = "macos")]
    unsafe {
        let mut v: libc::vm_statistics64 = std::mem::zeroed();
        let mut n = libc::HOST_VM_INFO64_COUNT;
        #[allow(deprecated)]
        let host = libc::mach_host_self();
        let ok = libc::host_statistics64(
            host,
            libc::HOST_VM_INFO64,
            (&mut v as *mut libc::vm_statistics64).cast(),
            &mut n,
        ) == 0;
        let page = libc::sysconf(libc::_SC_PAGESIZE) as u64;
        ok.then(|| {
            (v.free_count as u64 + v.external_page_count as u64 + v.purgeable_count as u64) * page
        })
    }
    #[cfg(target_os = "linux")]
    {
        let read = |p: &str| std::fs::read_to_string(p).ok();
        let avail = read("/proc/meminfo")?
            .lines()
            .find_map(|l| l.strip_prefix("MemAvailable:"))?
            .trim()
            .trim_end_matches("kB")
            .trim()
            .parse::<u64>()
            .ok()?
            * 1024;
        Some(
            cgroups()
                .filter_map(|d| {
                    let max = cg_u64(&d, "memory.max")?;
                    let used = cg_u64(&d, "memory.current")?;
                    let stat = std::fs::read_to_string(d.join("memory.stat")).ok()?;
                    Some(cgroup_free(max, used, &stat))
                })
                .fold(avail, u64::min),
        )
    }
    #[cfg(windows)]
    {
        memory_status().map(|m| m.ullAvailPhys)
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux", windows)))]
    None
}

/// What a cgroup of limit `max` and use `used` can still give: its file
/// pages that no one has locked count, as they do in `MemAvailable`.
#[cfg(any(target_os = "linux", test))]
fn cgroup_free(max: u64, used: u64, stat: &str) -> u64 {
    let file: u64 = stat
        .lines()
        .filter_map(|l| l.split_once(' '))
        .filter(|(k, _)| matches!(*k, "active_file" | "inactive_file"))
        .filter_map(|(_, v)| v.parse::<u64>().ok())
        .sum();
    max.saturating_sub(used.saturating_sub(file))
}

/// This process's cgroup (v2) directory and each one above it: a limit on
/// any of them applies. On a host, the process sits deep in the tree
/// (`/sys/fs/cgroup/user.slice/...`), not at its root.
#[cfg(target_os = "linux")]
fn cgroups() -> impl Iterator<Item = PathBuf> {
    let rel = std::fs::read_to_string("/proc/self/cgroup")
        .ok()
        .and_then(|s| {
            s.lines()
                .find_map(|l| l.strip_prefix("0::").map(str::to_string))
        })
        .unwrap_or_default();
    let leaf = Path::new("/sys/fs/cgroup").join(rel.trim().trim_start_matches('/'));
    leaf.ancestors()
        .take_while(|p| p.starts_with("/sys/fs/cgroup"))
        .map(Path::to_path_buf)
        .collect::<Vec<_>>()
        .into_iter()
}

/// A number in a cgroup file (`max` means no limit: `None`).
#[cfg(target_os = "linux")]
fn cg_u64(dir: &Path, file: &str) -> Option<u64> {
    std::fs::read_to_string(dir.join(file))
        .ok()?
        .trim()
        .parse()
        .ok()
}

#[cfg(windows)]
fn memory_status() -> Option<windows_sys::Win32::System::SystemInformation::MEMORYSTATUSEX> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
    (unsafe { GlobalMemoryStatusEx(&mut m) } != 0).then_some(m)
}

fn ram_bytes() -> Option<u64> {
    #[cfg(unix)]
    {
        let pages = unsafe { libc::sysconf(libc::_SC_PHYS_PAGES) };
        let size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        let ram = (pages > 0 && size > 0).then(|| pages as u64 * size as u64)?;
        #[cfg(target_os = "linux")]
        let ram = cgroups()
            .filter_map(|d| cg_u64(&d, "memory.max"))
            .fold(ram, u64::min);
        Some(ram)
    }
    #[cfg(windows)]
    {
        memory_status().map(|m| m.ullTotalPhys)
    }
    #[cfg(not(any(unix, windows)))]
    None
}

/// Peak resident memory in bytes, where the OS reports it.
fn peak_rss() -> Option<u64> {
    #[cfg(unix)]
    unsafe {
        let mut u: libc::rusage = std::mem::zeroed();
        libc::getrusage(libc::RUSAGE_SELF, &mut u);
        // macOS reports bytes, Linux kilobytes.
        let v = u.ru_maxrss as u64;
        Some(if cfg!(target_os = "macos") {
            v
        } else {
            v * 1024
        })
    }
    #[cfg(not(unix))]
    None
}

/// `greedy`: the command picks top tokens, so a split head pays.
fn open_model(path: &Path, a: &Args, greedy: bool) -> std::io::Result<(Model, Tokenizer)> {
    // Loaded here so that the default budget, set from the memory then free,
    // counts it. On a thread of its own, beside the rest of the start.
    let tok = {
        let path = path.to_path_buf();
        std::thread::spawn(move || Tokenizer::from_gguf(&Gguf::open_header(&path)?))
    };
    // A bare `--mtp`: the draft file next to the model's files.
    let mtp = match a.flags.get("mtp").map(String::as_str) {
        None => None,
        Some("") => {
            let shards = thetaspool::gguf::resolve(path)?;
            let first = shards
                .first()
                .ok_or_else(|| std::io::Error::other("no model .gguf"))?;
            let (meta, _) = thetaspool::gguf::read_header(first, 0)?;
            let arch = meta.get("general.architecture").and_then(|v| v.as_str());
            Some(thetaspool::gguf::find_mtp(&shards, arch.unwrap_or(""))?)
        }
        Some(f) => Some(PathBuf::from(f)),
    };
    let (mtp, io) = (mtp.as_deref(), a.get("io-threads", 16));
    let mut m = if a.has("cpu") {
        Model::open_cpu(path, mtp, 0, io)?
    } else {
        Model::open(path, mtp, 0, io)?
    };
    start_threads(a, m.backend() == "cpu");
    let simd = m.choose_simd();
    if let Some(simd) = simd.filter(|_| std::env::var_os("THETASPOOL_PROFILE").is_some()) {
        eprintln!("{simd}");
    }
    let mut trunk_note = String::new();
    // The split head is private memory, like the trunk's copy, in place of its
    // part of that copy.
    let head = m.g.get("output.weight").map_or(0, |t| t.nbytes);
    if greedy && !a.has("no-lock") && copy_fits(head) && m.split_head().is_some() {
        trunk_note = format!(", head split ({:.1} GB)", head as f64 / 1e9);
    }
    // Locked or copied pages already count as used, so they leave the trunk in the budget.
    let mut trunk = trunk_bytes(&m.g);
    let mut trunk_copied = false;
    if m.backend() == "cpu" && !a.has("no-lock") {
        match m.g.lock_trunk() {
            Ok(n) if n > 0 => {
                trunk = trunk.saturating_sub(n);
                trunk_note += &format!(", trunk locked ({:.1} GB)", n as f64 / 1e9);
            }
            _ if copy_fits(trunk) => match m.g.copy_trunk() {
                Ok(n) if n > 0 => {
                    trunk = trunk.saturating_sub(n);
                    trunk_copied = true;
                    trunk_note += &format!(", trunk copied ({:.1} GB)", n as f64 / 1e9);
                }
                Ok(_) => {}
                Err(e) => eprintln!("trunk copy failed ({e}); continuing without it"),
            },
            Err(e) => eprintln!(
                "trunk lock failed ({e}) and the trunk does not fit in free memory; continuing without it. To fix, raise the memory-lock limit: see docs/how-to/run-and-serve.md#choose-memory-settings"
            ),
            Ok(_) => eprintln!("trunk not kept in RAM: it does not fit in free memory"),
        }
    }
    // Metal wraps the mapped pages without a copy, so locking them keeps the
    // OS from evicting them under the experts' reads. No copy if refused.
    if m.backend() == "metal"
        && !a.has("no-lock")
        && let Ok(n) = m.g.lock_trunk()
        && n > 0
    {
        trunk = trunk.saturating_sub(n);
        trunk_note += &format!(", trunk locked ({:.1} GB)", n as f64 / 1e9);
    }
    // Experts are read many at once only while no shard is mapped (Windows).
    // The GPU backends still read weights through the maps.
    if trunk_copied
        && m.backend() == "cpu"
        && let Err(e) = m.unmap_files()
    {
        eprintln!("keeping the model files mapped ({e}); expert reads will be slow");
    }
    // Integrated Vulkan allocations share physical RAM with the expert cache.
    // Reserve the device's maximum weight-cache allocation when sizing the
    // default expert budget, or the two budgets can overcommit system memory.
    let shared_gpu_budget = m.shared_gpu_memory_budget();
    let tok = tok.join().expect("the tokenizer's thread")?;
    let budget = gb(
        a,
        trunk,
        trunk_copied,
        shared_gpu_budget,
        m.backend() == "cpu",
    );
    let budget = match m.gpu_working_set() {
        Some(recommended) if !a.has("budget-gb") => {
            let total = m.experts.total_bytes();
            metal_budget(budget, total, recommended, trunk_bytes(&m.g))
        }
        _ => budget,
    };
    m.experts.set_budget(budget);
    // A budget given by hand stays; the default makes room as requests and
    // the rest of the machine need it.
    if m.backend() == "cpu" && !a.has("budget-gb") {
        let free: Option<thetaspool::experts::FreeMemory> =
            cfg!(any(windows, target_os = "linux")).then(|| Box::new(available_bytes) as _);
        m.experts.adapt(free);
    }
    let total = m.experts.total_bytes();
    if a.has("budget-gb")
        && let Some(free) = available_bytes()
        && budget.min(total) as u64 > free
    {
        eprintln!(
            "warning: --budget-gb cannot fit: {:.1} GB of experts, {:.1} GB free",
            budget.min(total) as f64 / 1e9,
            free as f64 / 1e9
        );
    }
    let direct = a.has("direct-io");
    if direct {
        m.experts.set_direct();
    }
    // When every expert fits in the budget, start reading them all in the background.
    let backend = m.vulkan_device_name().map_or_else(
        || m.backend().to_string(),
        |name| format!("vulkan ({name})"),
    );
    let gpu_note = if shared_gpu_budget > 0 {
        format!(
            ", shared GPU cache up to {:.1} GB",
            shared_gpu_budget as f64 / 1e9
        )
    } else {
        String::new()
    };
    if budget >= total {
        // All of it: `trunk` leaves out what is locked.
        m.prefetch_all(trunk_bytes(&m.g));
        eprintln!(
            "backend: {backend}{gpu_note}, all experts in RAM ({:.1} GB, loading in background)",
            total as f64 / 1e9,
        );
    } else {
        eprintln!(
            "backend: {backend}{gpu_note}, expert cache {:.1} GB of {:.1} GB, {} reads{}",
            budget as f64 / 1e9,
            total as f64 / 1e9,
            if direct || cfg!(windows) {
                "direct"
            } else {
                "mapped"
            },
            trunk_note
        );
    }
    Ok((m, tok))
}

/// Text to print from a generated reply. GPT-OSS normally emits Harmony
/// messages, Gemma 4 thought channels and Inkling 2 typed messages; show only user-facing content
/// unless the caller asks for the complete protocol stream.
fn run_output(arch: Arch, text: &str, raw_output: bool) -> String {
    if arch == Arch::GptOss && !raw_output {
        thetaspool::server::parse_reply(text, &serde_json::Value::Null, false).content
    } else if arch == Arch::Gemma4 && !raw_output {
        thetaspool::server::parse_gemma(text, false, false).content
    } else if arch == Arch::Inkling && !raw_output {
        thetaspool::server::parse_inkling(text, false).content
    } else {
        text.to_string()
    }
}

/// The text of a growing reply, decoding only what is new: decoding all of it
/// for every token took 0.8 ms each in a 64-token reply.
#[derive(Default)]
struct Decoded {
    /// The text of the first `done` tokens, which ends on a whole character.
    text: String,
    done: usize,
}

impl Decoded {
    /// `decode(out)`, where `out` only grows and `decode` turns tokens' bytes,
    /// put end to end, into text, U+FFFD for what is not UTF-8.
    fn of(&mut self, out: &[u32], decode: impl Fn(&[u32]) -> String) -> String {
        let tail = decode(&out[self.done..]);
        let text = [self.text.as_str(), &tail].concat();
        // A U+FFFD at the end may be a character that later tokens complete.
        if !tail.ends_with('\u{fffd}') {
            self.text.push_str(&tail);
            self.done = out.len();
        }
        text
    }
}

/// The stderr line before the statistics: when the first token was known and
/// when the first visible text came, with the tokens hidden before it.
fn first_line(token: f64, text: Option<(f64, usize)>) -> String {
    match text {
        None => format!("first token {token:.1}s"),
        Some((secs, 0)) => format!("first token {token:.1}s, first text {secs:.1}s"),
        Some((secs, 1)) => {
            format!("first token {token:.1}s, first text {secs:.1}s (1 hidden token before it)")
        }
        Some((secs, n)) => {
            format!("first token {token:.1}s, first text {secs:.1}s ({n} hidden tokens before it)")
        }
    }
}

fn run(path: &Path, a: &Args) {
    let t0 = Instant::now();
    let (model, tok) = open_model(path, a, true).unwrap_or_else(|e| die(e));
    let prompt = a
        .flags
        .get("p")
        .cloned()
        .unwrap_or_else(|| "Write a haiku about SSDs.".into());
    let text = if a.has("raw") {
        prompt
    } else {
        // The GGUF's own chat template.
        let think = a.has("think");
        thetaspool::server::ChatTemplate::from_model(&model)
            .and_then(|t| {
                t.render(
                    &serde_json::json!([{"role": "user", "content": prompt}]),
                    &serde_json::Value::Null,
                    &serde_json::json!({"enable_thinking": think}),
                )
            })
            .unwrap_or_else(|e| die(e))
    };
    let ids = tok.encode(&text).unwrap_or_else(|e| die(e));
    let stop = thetaspool::server::stop_tokens(&model, &tok);
    eprintln!(
        "loaded in {:.1}s; prompt {} tokens; expert cache {:.1} GB",
        t0.elapsed().as_secs_f64(),
        ids.len(),
        model.experts.budget() as f64 / 1e9
    );

    let n: usize = a.get("n", 1024);
    let drafts: usize = if model.mtp { a.get("draft", 3) } else { 0 };
    let is_stop = |t: u32| stop.contains(&t);
    // Under --ignore-eos no stop token is ever picked, so none stops the reply.
    let banned: &[u32] = if a.has("ignore-eos") { &stop } else { &[] };
    let repeats: usize = a.get("repeat", 1).max(1);
    let profiling = std::env::var_os("THETASPOOL_PROFILE").is_some();
    for rep in 0..repeats {
        let s0 = model.experts.stats();
        let mut st = model.new_state();
        let held_all = model.experts.holds_all();
        let need = model.admit(&mut st, ids.len(), ids.len() + n, batch(a, &model), 0);
        if held_all && !model.experts.holds_all() {
            eprintln!(
                "this request needs {:.1} GB besides the experts: expert cache now {:.1} GB of {:.1} GB",
                need as f64 / 1e9,
                model.experts.budget() as f64 / 1e9,
                model.experts.total_bytes() as f64 / 1e9
            );
        }
        if rep == 0
            && a.has("budget-gb")
            && let Some(free) = available_bytes()
        {
            let cache = model.experts.budget().min(model.experts.total_bytes()) as u64;
            // Not said again when the experts alone did not fit.
            if cache <= free && cache + need > free {
                eprintln!(
                    "warning: --budget-gb and this request's {:.1} GB of state and buffers exceed the {:.1} GB free",
                    need as f64 / 1e9,
                    free as f64 / 1e9
                );
            }
        }
        let t1 = Instant::now();
        // Rep 0 counts from the start of the command, model load included.
        let base = if rep == 0 { t0 } else { t1 };
        let logits = prefill(&model, &mut st, &ids, a);
        let prefill = t1.elapsed().as_secs_f64();
        let prompt_profile = if profiling {
            thetaspool::model::profile_take()
        } else {
            Vec::new()
        };
        let s1 = model.experts.stats();

        let t2 = Instant::now();
        let mut out = Vec::new();
        let mut printed = 0;
        let mut decoded = Decoded::default();
        let mut limit = Limit::new(n, &text);
        let ignore_eos = a.has("ignore-eos");
        // Seconds to the first visible text, and the tokens before it.
        let mut first_text: Option<(f64, usize)> = None;
        // Takes each token in turn; true when the reply must stop.
        let mut emit = |out: &[u32]| {
            // Print only whole UTF-8: decode all, emit the new tail.
            let text = decoded.of(out, |ids| tok.decode(ids));
            // --ignore-eos counts every token.
            let full = limit.push(&text);
            let full = if ignore_eos { out.len() >= n } else { full };
            if rep > 0 {
                return full;
            }
            let s = run_output(model.cfg.arch, &text, a.has("raw-output"));
            if !s.ends_with('\u{fffd}') {
                // Past an end token (--ignore-eos) GPT-OSS content may shrink.
                print!("{}", s.get(printed..).unwrap_or_default());
                std::io::stdout().flush().ok();
                printed = s.len();
                if first_text.is_none() && s.chars().any(|c| !c.is_whitespace()) {
                    first_text = Some((base.elapsed().as_secs_f64(), out.len() - 1));
                }
            }
            full
        };
        let (mut drafted, mut accepted, mut passes) = (0, 0, 0);
        let mut next = pick(&logits, banned);
        let first_token = base.elapsed().as_secs_f64();
        let mut full = n == 0;
        while !full && !is_stop(next) {
            out.push(next);
            full = emit(&out);
            if full {
                break;
            }
            let got = if drafts == 0 {
                passes += 1;
                next = model
                    .forward_top(&mut st, next, banned)
                    .unwrap_or_else(|e| die(e));
                continue;
            } else {
                passes += 1;
                let d = model
                    .draft(&mut st, next, drafts)
                    .unwrap_or_else(|e| die(e));
                let got = model
                    .verify_top(&mut st, next, &d, banned, &is_stop)
                    .unwrap_or_else(|e| die(e));
                drafted += d.len();
                accepted += got.len() - 1;
                got
            };
            let (&last, kept) = got.split_last().unwrap();
            for &t in kept {
                if full {
                    break;
                }
                out.push(t);
                full = emit(&out);
            }
            next = last;
        }
        // End the reply's line first, so the stats on stderr start on a new line.
        if rep == 0 {
            println!();
            if let Some(hidden) = limit.no_answer().filter(|_| !ignore_eos) {
                eprintln!("no answer: reasoning reached {hidden} tokens (raise -n)");
            }
        }
        if drafted > 0 {
            eprintln!(
                "drafts accepted {accepted}/{drafted} ({:.0}%), {passes} reply passes",
                100.0 * accepted as f64 / drafted.max(1) as f64
            );
        }
        let decode = t2.elapsed().as_secs_f64();
        let reply_profile = if profiling {
            thetaspool::model::profile_take()
        } else {
            Vec::new()
        };
        let s = model.experts.stats();
        let (hits, misses) = (s.hits - s0.hits, s.misses - s0.misses);
        eprintln!("{}", first_line(first_token, first_text));
        eprintln!(
            "prefill {:.2} tok/s ({} tokens), decode {:.2} tok/s ({} tokens); expert hit rate {:.1}% ({} hits, {} misses); state {:.1} MB; peak RSS {}; experts read {:.2} GB prompt, {:.2} GB reply",
            ids.len() as f64 / prefill,
            ids.len(),
            out.len() as f64 / decode,
            out.len(),
            100.0 * hits as f64 / (hits + misses).max(1) as f64,
            hits,
            misses,
            st.bytes() as f64 / 1e6,
            peak_rss().map_or("n/a".into(), |b| format!("{:.2} GB", b as f64 / 1e9)),
            (s1.loaded_bytes - s0.loaded_bytes) as f64 / 1e9,
            (s.loaded_bytes - s1.loaded_bytes) as f64 / 1e9,
        );
        if profiling {
            let mut rows = prompt_profile;
            rows.sort_by(|a, b| b.1.total_cmp(&a.1));
            eprintln!("  prompt profile ({} tokens)", ids.len());
            for (label, secs, calls) in rows {
                eprintln!("    {label:<20} {secs:>8.3} s {calls:>10} calls");
            }
            // Passes after the first token, which the prefill's logits give.
            let passes = out.len().saturating_sub(1).max(1);
            let mut rows = reply_profile;
            rows.sort_by(|a, b| b.1.total_cmp(&a.1));
            eprintln!("  reply profile ({passes} passes)");
            for (label, secs, calls) in rows {
                eprintln!(
                    "    {label:<20} {:>8.1} ms/pass {:>8.1} calls/pass",
                    secs * 1e3 / passes as f64,
                    calls as f64 / passes as f64
                );
            }
            if model.early.on {
                let per_pass = |now: u64, then: u64| (now - then) as f64 / passes as f64;
                eprintln!(
                    "    reads ahead per pass: {:.1} queued, {:.1} started, {:.1} used, {:.1} dropped, {:.1} wasted",
                    per_pass(s.early.issued, s1.early.issued),
                    per_pass(s.early.started, s1.early.started),
                    per_pass(s.early.used, s1.early.used),
                    per_pass(s.early.dropped, s1.early.dropped),
                    per_pass(s.early.wasted, s1.early.wasted),
                );
            }
        }
    }
    #[cfg(target_os = "macos")]
    if std::env::var_os("THETASPOOL_PROFILE").is_some() {
        let (secs, n) = thetaspool::metal::busy();
        eprintln!("  GPU busy {secs:.3} s over {n} submissions");
        let mut tr = thetaspool::metal::trace();
        tr.sort_by(|a, b| b.1.total_cmp(&a.1));
        for (k, secs, n) in tr.iter().take(25) {
            eprintln!(
                "    {k:<32} {:>8.1} ms  {n:>6}  {:>7.1} us each",
                secs * 1e3,
                secs * 1e6 / *n as f64
            );
        }
    }
}

/// Print the top-10 next tokens after raw `TEXT`.
fn next(path: &Path, a: &Args) {
    let (model, tok) = open_model(path, a, false).unwrap_or_else(|e| die(e));
    let ids = tok.encode(&a.pos[2..].join(" ")).unwrap_or_else(|e| die(e));
    let mut st = model.new_state();
    let logits = prefill(&model, &mut st, &ids, a);
    let m = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let z: f32 = logits.iter().map(|l| (l - m).exp()).sum();
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_by(|&x, &y| logits[y].total_cmp(&logits[x]));
    for &i in &idx[..10] {
        println!(
            "{:8} {:.4} {:?}",
            i,
            (logits[i] - m).exp() / z,
            tok.decode(&[i as u32])
        );
    }
}

/// Perplexity over consecutive `--ctx`-token chunks of a text file, scoring the
/// second half of each chunk.
fn perplexity(path: &Path, a: &Args) {
    let (model, tok) = open_model(path, a, false).unwrap_or_else(|e| die(e));
    let file: String = a.get("f", String::new());
    let text = std::fs::read_to_string(&file).unwrap_or_else(|e| die(format!("{file}: {e}")));
    let ids = tok.encode(&text).unwrap_or_else(|e| die(e));
    let ctx: usize = a.get("ctx", 512);
    let chunks = (ids.len() / ctx).min(a.get("chunks", usize::MAX));
    let (mut nll, mut n) = (0f64, 0usize);
    for (i, chunk) in ids.chunks_exact(ctx).take(chunks).enumerate() {
        let mut st = model.new_state();
        let half = ctx / 2;
        prefill(&model, &mut st, &chunk[..half], a);
        // Logits for the scored half, 128 tokens at a time (a vocabulary row is ~1 MB).
        let mut logits = Vec::new();
        for sub in chunk[half..].chunks(128) {
            logits.extend(model.forward_all(&mut st, sub).unwrap_or_else(|e| die(e)));
        }
        for t in half..ctx - 1 {
            let l = &logits[t - half];
            let m = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let z: f64 = l.iter().map(|&v| ((v - m) as f64).exp()).sum();
            nll += z.ln() - (l[chunk[t + 1] as usize] - m) as f64;
            n += 1;
        }
        println!("[{}] {:.4}", i + 1, (nll / n as f64).exp());
    }
    println!(
        "perplexity {:.4} over {n} tokens",
        (nll / n.max(1) as f64).exp()
    );
}

/// Per layer: the sum of the hyper-connection state over all prompt tokens
/// and token 0's first values.
fn probe(path: &Path, a: &Args) {
    let (model, tok) = open_model(path, a, false).unwrap_or_else(|e| die(e));
    let ids = tok.encode(&a.pos[2..].join(" ")).unwrap_or_else(|e| die(e));
    let mut st = model.new_state();
    let mut sums = vec![0f64; model.cfg.layers];
    let mut first = vec![Vec::new(); model.cfg.layers];
    let mut f = |l: usize, h: &[f32]| {
        sums[l] += h.iter().map(|&v| v as f64).sum::<f64>();
        if first[l].is_empty() {
            first[l] = h[..3].to_vec();
        }
    };
    model
        .forward_batch(&mut st, &ids, Some(&mut f))
        .unwrap_or_else(|e| die(e));
    for l in 0..model.cfg.layers {
        println!("{l:2} sum {:12.6} tok0 {:?}", sums[l], first[l]);
    }
}

/// Stream experts with uniformly random routing (no compute): the raw SSD side
/// of a token, a worst case for the cache since real routing repeats experts.
fn bench_io(path: &Path, a: &Args) {
    let g = Gguf::open(path).unwrap_or_else(|e| die(e));
    let arch = g
        .meta
        .get("general.architecture")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("qwen4exp");
    let layers = g
        .meta_u64(&format!("{arch}.block_count"))
        .unwrap_or_else(|e| die(e)) as usize;
    let top_k = g
        .meta_u64(&format!("{arch}.expert_used_count"))
        .unwrap_or(8) as usize;
    start_threads(a, false);
    let store = ExpertStore::open(&g, layers).unwrap_or_else(|e| die(e));
    let expert_layers: Vec<usize> = (0..layers).filter(|&l| store.has_experts(l)).collect();
    let (num_experts, expert_bytes) = (store.num_experts, store.expert_bytes);
    let mut cache = ExpertCache::new(
        Arc::new(store),
        gb(a, trunk_bytes(&g), false, 0, false),
        a.get("io-threads", 16),
    );
    if a.has("direct-io") {
        cache.set_direct();
    }
    let tokens: usize = a.get("tokens", 20);
    let mut rng = 0x2545_F491_4F6C_DD1Du64;
    let mut next = |n: usize| {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        (rng % n as u64) as usize
    };
    let t = Instant::now();
    for _ in 0..tokens {
        for &l in &expert_layers {
            let mut ids: Vec<usize> = Vec::new();
            while ids.len() < top_k {
                let e = next(num_experts);
                if !ids.contains(&e) {
                    ids.push(e);
                }
            }
            cache.get(l, &ids).unwrap_or_else(|e| die(e));
        }
    }
    let secs = t.elapsed().as_secs_f64();
    let s = cache.stats();
    let bytes = s.misses as f64 * expert_bytes as f64;
    println!(
        "{tokens} tokens in {secs:.2}s: {:.1} ms/token, {:.2} GB/s from SSD (~{:.0} MB/token), hit rate {:.1}%",
        1e3 * secs / tokens as f64,
        bytes / secs / 1e9,
        bytes / tokens as f64 / 1e6,
        100.0 * s.hits as f64 / (s.hits + s.misses).max(1) as f64
    );
}

/// Print metadata (short values) and a tensor-type summary by name pattern.
fn inspect(path: &Path) {
    let g = Gguf::open_header(path).unwrap_or_else(|e| die(e));
    let mut keys: Vec<_> = g.meta.iter().collect();
    keys.sort_by_key(|(k, _)| *k);
    for (k, v) in keys {
        let s = v.to_string();
        if s.len() < 200 {
            println!("{k} = {s}");
        } else {
            println!("{k} = <{} chars>", s.len());
        }
    }
    let mut pat: BTreeMap<(String, String), (usize, u64, Vec<u64>)> = BTreeMap::new();
    for (name, t) in &g.tensors {
        let p: String = name
            .split('.')
            .map(|s| if s.parse::<u32>().is_ok() { "N" } else { s })
            .collect::<Vec<_>>()
            .join(".");
        let e = pat
            .entry((p, format!("{:?}", t.ty)))
            .or_insert((0, 0, t.dims.clone()));
        e.0 += 1;
        e.1 += t.nbytes;
    }
    let total: u64 = g.tensors.values().map(|t| t.nbytes).sum();
    for ((p, ty), (n, b, dims)) in pat {
        println!("{n:4} {ty:7} {:9.1} MB {dims:?} {p}", b as f64 / 1e6);
    }
    println!("{} tensors, {:.2} GB", g.tensors.len(), total as f64 / 1e9);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cgroup_counts_its_file_pages_as_free() {
        let stat = "anon 30\nfile 60\nactive_file 25\ninactive_file 15\nunevictable 20\n";
        assert_eq!(cgroup_free(100, 90, stat), 50);
    }

    #[test]
    fn a_model_near_the_ram_size_gives_up_experts_and_a_small_one_does_not() {
        use thetaspool::budget::{FLOOR, Shape, Widths, limit};
        const G: u64 = 1 << 30;
        let widths = Widths {
            residual: 2816,
            qkv: 10240,
            top_k: 8,
            expert_ff: 704,
            hidden: 2816,
            shared_ff: 2112,
            kept: 0,
        };
        assert_eq!(widths.batch_token_bytes(), 400_000);
        let shape = Shape {
            fixed: 0,
            per_position: 450_000,
            per_batch_token: widths.batch_token_bytes(),
        };
        // 1,400 prompt tokens and 500 more of reply: about 1.3 GB.
        let need = shape.need(1900, 1400);
        let avail = 14 * G;
        let base = (available_expert_budget_gb(avail, 0, 0, margin_gb(false, false)) * 1e9) as u64;
        // The experts that stay in RAM, out of `experts` bytes of them.
        let held = |experts: u64| limit(base, need, u64::MAX, FLOOR).min(experts);
        // 1 GB under the free memory: they fit at the start, not with the request.
        assert!(avail - G <= base && held(avail - G) < avail - G);
        assert_eq!(held(8 * G), 8 * G);
        assert_eq!(held(40 * G), base - (need - thetaspool::budget::ALLOWANCE));
    }

    #[test]
    fn decoding_what_is_new_gives_the_text_of_all() {
        // Tokens of one to three bytes of text with characters of up to four
        // bytes, and bytes that are not UTF-8.
        let mut bytes = "aé€😀z, ζ\u{fffd}!".as_bytes().to_vec();
        bytes.extend([0xff, 0x80, b'a', 0xe2, b'b', 0xf0, 0x9f]);
        bytes.extend("ñ.".as_bytes());
        for step in 1..=3 {
            let tokens: Vec<&[u8]> = bytes.chunks(step).collect();
            let out: Vec<u32> = (0..tokens.len() as u32).collect();
            let decode = |ids: &[u32]| {
                let b: Vec<u8> = ids
                    .iter()
                    .flat_map(|&i| tokens[i as usize])
                    .copied()
                    .collect();
                String::from_utf8_lossy(&b).into_owned()
            };
            let mut decoded = Decoded::default();
            for n in 1..=out.len() {
                assert_eq!(
                    decoded.of(&out[..n], decode),
                    decode(&out[..n]),
                    "{step} {n}"
                );
            }
        }
    }

    #[test]
    fn default_expert_budget_reserves_integrated_gpu_memory() {
        assert_eq!(
            available_expert_budget_gb(8_000_000_000, 3_000_000_000, 1_500_000_000, 0.5),
            3.0
        );
        assert_eq!(
            available_expert_budget_gb(2_000_000_000, 3_000_000_000, 0, 0.5),
            1.0
        );
    }

    #[test]
    fn the_budget_leaves_more_free_on_windows_and_for_a_linux_trunk_copy() {
        assert_eq!(margin_gb(true, false), 1.5);
        assert_eq!(margin_gb(false, true), 1.2);
        assert_eq!(margin_gb(false, false), 0.5);
        // What a copy took is no longer in the trunk, and its source pages
        // are free again: the budget is what is left after the margin.
        assert_eq!(
            available_expert_budget_gb(8_000_000_000, 0, 0, margin_gb(true, false)),
            6.5
        );
    }

    #[test]
    fn switches_leave_the_next_word_positional() {
        let a = Args::from(
            [
                "run",
                "--cpu",
                "--direct-io",
                "--no-lock",
                "--raw-output",
                "m.gguf",
                "-n",
                "4",
                "--mtp",
                "mtp.gguf",
                "--think",
                "--ignore-eos",
                "hi",
            ]
            .map(String::from)
            .into_iter(),
        );
        assert_eq!(a.pos, ["run", "m.gguf", "hi"]);
        assert!(a.has("ignore-eos"));
        assert!(a.has("cpu") && a.has("direct-io") && a.has("think") && a.has("no-lock"));
        assert!(a.has("raw-output"));
        assert_eq!(a.get("n", 0), 4);
        assert_eq!(a.flags["mtp"], "mtp.gguf");
    }

    #[test]
    fn prompts_use_all_cores_on_the_cpu_and_threads_sets_both() {
        assert_eq!(thread_counts(None, 5, 11, true), (11, 5));
        assert_eq!(thread_counts(None, 5, 11, false), (5, 5));
        // Fewer than 4 performance cores: their logical CPUs can outnumber all cores.
        assert_eq!(thread_counts(None, 4, 3, true), (4, 4));
        assert_eq!(thread_counts(Some(1), 5, 11, true), (1, 1));
        assert_eq!(thread_counts(Some(16), 5, 11, true), (16, 16));
        assert_eq!(thread_counts(Some(0), 5, 11, true), (11, 5));
    }

    #[test]
    fn ignore_eos_never_picks_a_banned_token() {
        let logits = [1.0, 5.0, 3.0, 4.0];
        assert_eq!(pick(&logits, &[]), 1);
        assert_eq!(pick(&logits, &[0]), 1);
        assert_eq!(pick(&logits, &[1]), 3);
        assert_eq!(pick(&logits, &[3, 1, 99]), 2);
    }

    #[test]
    fn run_hides_gpt_oss_harmony_unless_raw_output_is_requested() {
        let text = "<|channel|>analysis<|message|>reasoning<|end|><|start|>assistant<|channel|>final<|message|>Answer.";
        assert_eq!(run_output(Arch::GptOss, text, false), "Answer.");
        assert_eq!(run_output(Arch::GptOss, text, true), text);
        assert_eq!(run_output(Arch::Qwen4, text, false), text);
        let text = "<|channel>thought\nHidden.<channel|>Answer.";
        assert_eq!(run_output(Arch::Gemma4, text, false), "Answer.");
        assert_eq!(run_output(Arch::Gemma4, text, true), text);
    }

    #[test]
    fn first_line_has_three_forms() {
        assert_eq!(first_line(1.9, None), "first token 1.9s");
        assert_eq!(
            first_line(1.9, Some((1.9, 0))),
            "first token 1.9s, first text 1.9s"
        );
        assert_eq!(
            first_line(1.9, Some((13.2, 440))),
            "first token 1.9s, first text 13.2s (440 hidden tokens before it)"
        );
        assert_eq!(
            first_line(1.9, Some((2.0, 1))),
            "first token 1.9s, first text 2.0s (1 hidden token before it)"
        );
    }

    #[test]
    fn mtp_is_off_without_the_flag() {
        let parse = |v: &[&str]| {
            Args::from(
                v.iter()
                    .map(|s| s.to_string())
                    .collect::<Vec<_>>()
                    .into_iter(),
            )
        };
        let off = parse(&["run", "qwen4", "--draft", "3"]);
        assert!(!off.flags.contains_key("mtp"));
        // `auto` is not a value of `--mtp`.
        assert_eq!(parse(&["run", "qwen4", "--mtp", "auto"]).flags["mtp"], "");
    }

    #[test]
    fn metal_budget_leaves_the_gpu_room_only_when_experts_stream() {
        const G: u64 = 1_000_000_000;
        let budget = |budget: u64, total: u64, recommended, trunk| {
            metal_budget(budget as usize, total as usize, recommended, trunk) as u64
        };
        // Streaming: 0.83 of 30 GB, less the trunk.
        assert_eq!(budget(26 * G, 80 * G, 30 * G, 4 * G), 20_900_000_000);
        // Already under the cap, and all experts fit: untouched.
        assert_eq!(budget(12 * G, 80 * G, 30 * G, 4 * G), 12 * G);
        assert_eq!(budget(26 * G, 18 * G, 30 * G, 4 * G), 26 * G);
        // A trunk that takes it all leaves 1 GB.
        assert_eq!(budget(5 * G, 80 * G, 4 * G, 8 * G), G);
    }

    #[test]
    fn bare_mtp_takes_only_a_gguf() {
        let parse = |v: &[&str]| {
            Args::from(
                v.iter()
                    .map(|s| s.to_string())
                    .collect::<Vec<_>>()
                    .into_iter(),
            )
        };
        let bare = parse(&["run", "qwen4", "--mtp", "-p", "hi"]);
        assert_eq!(bare.flags["mtp"], "");
        assert_eq!(bare.pos, ["run", "qwen4"]);
        assert_eq!(bare.flags["p"], "hi");
        let before_name = parse(&["run", "--mtp", "qwen4"]);
        assert_eq!(before_name.flags["mtp"], "");
        assert_eq!(before_name.pos, ["run", "qwen4"]);
        assert_eq!(
            parse(&["run", "qwen4", "--mtp", "m/mtp-X.GGUF"]).flags["mtp"],
            "m/mtp-X.GGUF"
        );
    }
}
