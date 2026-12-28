//! Routed-expert streaming: per-expert byte ranges, mapped or uncached reads,
//! and an LRU cache with a byte budget and background prefetch.
//!
//! GGUF stores a layer's experts stacked: `blk.L.ffn_{gate,up,down}_exps.weight`
//! with ggml dims `[cols, rows, n_expert]`, so one expert is one contiguous
//! slice of each of the 3 tensors. Gemma 4 fuses gate and up into
//! `ffn_gate_up_exps`, gate rows first: each is half of an expert's slice.

use crate::budget;
use crate::gguf::{GgmlType, Gguf};
use crate::io::{DirectFile, KeepAwake, Region, drain_pool, read_parts};
use crate::quant::QMatrix;
use rayon::prelude::*;
use std::collections::hash_map::Entry::Vacant;
use std::collections::{BinaryHeap, HashMap};
use std::io;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

const PROJ: [&str; 3] = ["gate", "up", "down"];

#[derive(Clone, Copy)]
struct Slice {
    shard: usize,
    base: u64,
    stride: u64,
    ty: GgmlType,
    rows: usize,
    cols: usize,
}

impl Slice {
    /// Bytes of one expert's matrix: `stride`, or half of it in a fused tensor.
    fn len(&self) -> u64 {
        let (be, bb) = self.ty.block().expect("a supported type");
        (self.rows * self.cols / be * bb) as u64
    }
}

/// Where each expert of each layer lives on disk.
pub struct ExpertStore {
    /// Shared with the keep-awake thread, which must not hold the store.
    files: Arc<Vec<DirectFile>>,
    /// `[layer][gate, up, down]`; `None` for layers without routed experts.
    layers: Vec<Option<[Slice; 3]>>,
    pub num_experts: usize,
    /// Largest per-expert size over all layers (quant types vary by layer).
    pub expert_bytes: usize,
    /// Read experts through uncached I/O instead of file-backed mappings.
    direct: bool,
}

pub type Key = (u16, u16);

pub struct Expert {
    /// Metal buffers over `parts`, made on first GPU use. Declared first so
    /// they are released before the memory they wrap.
    #[cfg(target_os = "macos")]
    pub gpu: OnceLock<[crate::metal::Wrapped; 3]>,
    /// (layer, expert number).
    pub key: Key,
    parts: Vec<Region>,
    slices: [Slice; 3],
    /// Whether `parts` are pinned in RAM; set by the first [`Self::lock`].
    locked: OnceLock<bool>,
}

// A mapped expert's pages belong to the whole file's map, which outlives it: a
// pinned expert must be unpinned, or evicting it frees nothing. Wiring nests
// per map entry on macOS, so a page shared with a neighbour at a slice's edge
// stays pinned until both are dropped; on Linux the first drop unpins it.
#[cfg(unix)]
impl Drop for Expert {
    fn drop(&mut self) {
        if self.locked.get() == Some(&true) {
            self.parts.iter().for_each(Region::unlock);
        }
    }
}

impl Expert {
    /// Pin the parts in RAM, once however often it is called. False if the OS
    /// refused, and then none is pinned.
    fn lock(&self) -> bool {
        *self.locked.get_or_init(|| {
            let n = self.parts.iter().take_while(|p| p.lock()).count();
            let all = n == self.parts.len();
            if !all {
                self.parts[..n].iter().for_each(Region::unlock);
            }
            all
        })
    }

    /// 0 = gate, 1 = up, 2 = down.
    pub fn proj(&self, i: usize) -> QMatrix<'_> {
        let s = self.slices[i];
        QMatrix::new(s.ty, s.rows, s.cols, &self.parts[i])
    }

    /// Elements in the first projection (`rows * cols`).
    pub fn proj_elems(&self) -> usize {
        self.slices[0].rows * self.slices[0].cols
    }

    /// SwiGLU expert on each of `xs`: `down(silu(gate x) * up x)`.
    pub fn forward_batch(&self, xs: &[&[f32]]) -> Vec<Vec<f32>> {
        let mut g = self.proj(0).matmul(xs);
        let u = self.proj(1).matmul(xs);
        for (g, u) in g.iter_mut().flatten().zip(u.iter().flatten()) {
            *g = *g / (1.0 + (-*g).exp()) * u;
        }
        self.proj(2).matmul(&g)
    }

    /// Like [`Self::forward_batch`], running on the caller's thread so outer
    /// `experts.par_iter()` workers do not spawn nested Rayon barriers across
    /// threads blocked in `OnceLock::wait()`.
    pub fn forward_batch_serial(&self, xs: &[&[f32]]) -> Vec<Vec<f32>> {
        let mut g = self.proj(0).matmul_serial(xs);
        let u = self.proj(1).matmul_serial(xs);
        for (g, u) in g.iter_mut().flatten().zip(u.iter().flatten()) {
            *g = *g / (1.0 + (-*g).exp()) * u;
        }
        self.proj(2).matmul_serial(&g)
    }
}

impl ExpertStore {
    pub fn open(g: &Gguf, num_layers: usize) -> io::Result<Self> {
        let files = g
            .shards
            .iter()
            .map(|p| DirectFile::open(p))
            .collect::<io::Result<Vec<_>>>()?;
        let mut layers = Vec::with_capacity(num_layers);
        let mut num_experts = 0;
        for l in 0..num_layers {
            let name = |p: &str| format!("blk.{l}.ffn_{p}_exps.weight");
            let fused = g.tensors.contains_key(&name("gate_up"));
            if !fused && !g.tensors.contains_key(&name("gate")) {
                layers.push(None);
                continue;
            }
            let mut s = [Slice {
                shard: 0,
                base: 0,
                stride: 0,
                ty: GgmlType::F32,
                rows: 0,
                cols: 0,
            }; 3];
            for (i, p) in PROJ.iter().enumerate() {
                let half = fused && i < 2;
                let t = g.get(&name(if half { "gate_up" } else { p }))?;
                num_experts = t.dims[2] as usize;
                s[i] = Slice {
                    shard: t.shard,
                    base: t.offset,
                    stride: t.nbytes / t.dims[2],
                    ty: t.ty,
                    rows: t.dims[1] as usize / if half { 2 } else { 1 },
                    cols: t.dims[0] as usize,
                };
                if half && i == 1 {
                    s[i].base += s[i].len();
                }
            }
            layers.push(Some(s));
        }
        let expert_bytes = layers
            .iter()
            .flatten()
            .map(|s| s.iter().map(|x| x.len() as usize).sum())
            .max()
            .unwrap_or(0);
        Ok(Self {
            files: Arc::new(files),
            layers,
            num_experts,
            expert_bytes,
            direct: !cfg!(unix),
        })
    }

    /// Bytes read from the file for one expert of `layer`.
    pub(crate) fn layer_expert_bytes(&self, layer: usize) -> u64 {
        self.layers[layer].iter().flatten().map(Slice::len).sum()
    }

    /// Bytes of all experts of all layers.
    pub fn total_bytes(&self) -> usize {
        let per_expert: u64 = self
            .layers
            .iter()
            .flatten()
            .map(|s| s.iter().map(Slice::len).sum::<u64>())
            .sum();
        per_expert as usize * self.num_experts
    }

    pub fn has_experts(&self, layer: usize) -> bool {
        self.layers.get(layer).is_some_and(|l| l.is_some())
    }

    /// Whether tensor `name` is read from here, an expert at a time.
    fn streams(&self, name: &str) -> bool {
        name.strip_prefix("blk.")
            .and_then(|n| n.split_once(".ffn_"))
            .is_some_and(|(l, rest)| {
                PROJ.iter()
                    .chain(&["gate_up"])
                    .any(|p| rest == format!("{p}_exps.weight"))
                    && l.parse().is_ok_and(|l| self.has_experts(l))
            })
    }

    fn slices(&self, layer: u16) -> io::Result<[Slice; 3]> {
        self.layers[layer as usize]
            .ok_or_else(|| io::Error::other(format!("layer {layer} has no experts")))
    }

    /// Where part `p` of expert `key` is: (shard, offset, bytes). `key`'s
    /// layer has experts.
    fn range(&self, (layer, e): Key, p: usize) -> (usize, u64, usize) {
        let s = self.layers[layer as usize].expect("a layer with experts")[p];
        (s.shard, s.base + s.stride * e as u64, s.len() as usize)
    }

    pub fn load(&self, key: Key) -> io::Result<Expert> {
        let s = self.slices(key.0)?;
        // ponytail: 3 ranges per expert (gate, up, down), read in turn when mapped.
        // Repacking experts contiguously would make it one.
        let ranges = [0, 1, 2].map(|p| {
            let (shard, off, len) = self.range(key, p);
            (&self.files[shard], off, len)
        });
        let parts = if self.direct {
            read_parts(&ranges)?
        } else {
            ranges
                .iter()
                .map(|&(f, off, len)| f.map(off, len))
                .collect::<io::Result<_>>()?
        };
        Ok(self.expert(key, parts, s))
    }

    /// The expert of `key`, just read into `parts`.
    fn expert(&self, key: Key, parts: Vec<Region>, slices: [Slice; 3]) -> Expert {
        let e = Expert {
            #[cfg(target_os = "macos")]
            gpu: OnceLock::new(),
            key,
            parts,
            slices,
            locked: OnceLock::new(),
        };
        if cfg!(target_os = "macos") && !self.direct {
            e.lock();
        }
        e
    }

    /// The reads of the experts `keys`, in file order (all their gates by
    /// expert, then ups, then downs): each a run of (index in `keys`, part)
    /// whose parts touch in the file, of at most `join` bytes, or one part.
    fn jobs(&self, keys: &[Key], join: usize) -> Vec<Vec<(usize, usize)>> {
        let mut parts: Vec<_> = (keys.iter().enumerate())
            .flat_map(|(i, &k)| (0..3).map(move |p| (self.range(k, p), i, p)))
            .collect();
        parts.sort_unstable();
        let mut jobs: Vec<Vec<(usize, usize)>> = vec![];
        // The last job's shard, start and end.
        let mut run = (usize::MAX, 0, 0);
        for ((shard, off, len), i, p) in parts {
            let end = off + len as u64;
            match jobs.last_mut() {
                Some(job) if (shard, off) == (run.0, run.2) && end - run.1 <= join as u64 => {
                    job.push((i, p));
                    run.2 = end;
                }
                _ => {
                    jobs.push(vec![(i, p)]);
                    run = (shard, off, end);
                }
            }
        }
        jobs
    }

    /// Map the parts of one of the `jobs` of `reading`, reading a run of them
    /// at once; `done` is called for each expert this completes.
    fn run_job(&self, job: &[(usize, usize)], reading: &[Reading], done: impl Fn(&Reading)) {
        let at = |&(i, p): &(usize, usize)| self.range(reading[i].key, p);
        // A panic must still fill the cells, or their waiters hang.
        let map = |shard: usize, off, len| {
            std::panic::catch_unwind(|| self.files[shard].map(off, len))
                .unwrap_or_else(|_| Err(io::Error::other("expert load panicked")))
        };
        if let [first, .., last] = job {
            let ((shard, start, _), (_, off, len)) = (at(first), at(last));
            // Into the page cache; an error shows again in the part it is in.
            let _ = map(shard, start, (off - start) as usize + len);
        }
        for &(i, p) in job {
            let (shard, off, len) = at(&(i, p));
            let r = &reading[i];
            let part = map(shard, off, len).map_err(|e| e.to_string());
            let mut parts = r.parts.lock().unwrap();
            parts[p] = Some(part);
            if parts.iter().any(Option::is_none) {
                continue;
            }
            let all: Result<Vec<Region>, String> =
                parts.iter_mut().map(|p| p.take().unwrap()).collect();
            let _ = r.cell.set(all.and_then(|parts| {
                let slices = self.slices(r.key.0).map_err(|e| e.to_string())?;
                Ok(Arc::new(self.expert(r.key, parts, slices)))
            }));
            drop(parts);
            done(r);
        }
    }
}

/// An expert that `ExpertStore::run_job` reads, part by part.
struct Reading {
    key: Key,
    cell: Cell,
    parts: Mutex<[Option<Result<Region, String>>; 3]>,
}

fn io_pool(threads: usize, name: &'static str) -> rayon::ThreadPool {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .thread_name(move |i| format!("{name}-{i}"))
        .build()
        .unwrap()
}

/// Read expert `key` into `cell`.
fn fill(store: &ExpertStore, key: Key, cell: &Cell) {
    // A panic must still fill the cell, or its waiters hang.
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| store.load(key)))
        .unwrap_or_else(|_| Err(io::Error::other("expert load panicked")));
    let _ = cell.set(r.map(Arc::new).map_err(|e| e.to_string()));
}

type Cell = Arc<OnceLock<Result<Arc<Expert>, String>>>;

/// Parts that touch in the file are read together up to this much.
const JOIN: usize = 4 << 20;

/// Threads of the background load: the drive is at full speed with two reads,
/// and each one more is a longer wait for a requested read.
const BACKGROUND: usize = 4;
/// Neighbouring experts that one of them claims at a time, at most.
const RUN: usize = 8;

/// Requested reads queued or running. The background load and a prompt's
/// guesses start nothing while there are any.
#[derive(Default)]
struct Requested {
    reads: Mutex<usize>,
    /// Signalled when there are none, and by `wake`.
    idle: Condvar,
}

impl Requested {
    fn add(&self, n: usize) {
        *self.reads.lock().unwrap() += n;
    }

    fn done(&self) {
        let mut reads = self.reads.lock().unwrap();
        *reads -= 1;
        if *reads == 0 {
            self.idle.notify_all();
        }
    }

    /// Wait until none is under way, or `stop`.
    fn wait(&self, stop: impl Fn() -> bool) {
        let reads = self.reads.lock().unwrap();
        drop(self.idle.wait_while(reads, |&mut n| n > 0 && !stop()));
    }

    /// Make waiters look at their `stop` again, after `set`.
    fn wake(&self, set: impl FnOnce()) {
        // Under the lock, or a thread about to wait would miss the signal.
        let _reads = self.reads.lock().unwrap();
        set();
        self.idle.notify_all();
    }
}

/// The background load of `prefetch_all`, which gives way to requested reads.
struct Loading {
    requested: Arc<Requested>,
    /// Experts of each layer not read yet.
    left: Vec<AtomicUsize>,
    /// Set once not every expert is to stay: nothing more is loaded or locked.
    stop: AtomicBool,
}

impl Loading {
    /// Lock the expert of `key` in RAM and count it, if its read succeeded.
    fn read(&self, key: Key, cell: &Cell) {
        if let Some(Ok(e)) = cell.get()
            && !self.stop.load(Ordering::Relaxed)
        {
            e.lock();
            // Read again after `forget`, it is counted again: hence checked.
            let _ =
                self.left[key.0 as usize]
                    .try_update(Ordering::Release, Ordering::Relaxed, |n| n.checked_sub(1));
        }
    }

    /// Wait until no requested read is under way; false once stopped.
    fn wait_idle(&self) -> bool {
        let stopped = || self.stop.load(Ordering::Relaxed);
        self.requested.wait(stopped);
        !stopped()
    }

    fn stop(&self) {
        self.requested
            .wake(|| self.stop.store(true, Ordering::Relaxed));
    }
}

/// How an entry read before the router asked for it (`read_ahead`) stands.
///
/// An expert not held is "absent". The states, and who moves an entry:
///
/// - absent or failed -> **queued** (`read_ahead`, if under its cap and there
///   is room): in the map, its task waiting on the read-ahead threads. Counts
///   against the cap. Nothing waits on its cell.
/// - queued -> **reading** (the task claims it): the read counts in
///   `loaded_bytes`. The cell is empty until the read ends, then holds the
///   expert (**done**) or the error (**failed**).
/// - queued -> **dropped** (`get_routed`: the router did not choose it): the entry
///   is removed, so a later request reads it anew. The task finds no entry
///   with its cell and does nothing.
/// - queued -> **promoted** (a request wants it): a normal entry whose read
///   goes to the request threads at once, so it never waits behind read-ahead.
///   The same cell is filled, so there is one read.
/// - reading or done -> **promoted** (a request wants it): a normal entry; it
///   keeps its cell. A failed one is instead replaced by a new read, as any
///   failed load is. A read that fails after a request took its cell fails
///   that request, as for any shared load.
/// - reading, done or failed -> **unneeded** (`get_routed`): evicted before any
///   other entry once its read has ended; a failed one is removed at once. A
///   later request promotes it.
///
/// A read task counts against the cap until it ends, promoted or not.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Ahead {
    /// A normal entry: asked for, or promoted.
    No,
    Queued,
    /// Reading, done or failed, and the router has not run yet.
    Read,
    Unneeded,
}

/// Counts of the reads made ahead of the router, since the cache was made.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EarlyStats {
    /// Guesses queued.
    pub issued: u64,
    /// Reads started.
    pub started: u64,
    /// Of those, asked for by the router of their layer.
    pub used: u64,
    /// Queued reads cancelled before they started.
    pub dropped: u64,
    /// Of those started, not chosen by the router of their layer.
    pub wasted: u64,
}

impl Expert {
    /// An expert held in memory: `parts[i]` is a `shapes[i]` (rows, cols)
    /// matrix of `ty`. For tests and `benches/reply.rs`.
    #[doc(hidden)]
    pub fn in_memory(ty: GgmlType, shapes: [(usize, usize); 3], parts: [Vec<u8>; 3]) -> Self {
        Self {
            #[cfg(target_os = "macos")]
            gpu: OnceLock::new(),
            key: (0, 0),
            locked: OnceLock::new(),
            slices: shapes.map(|(rows, cols)| Slice {
                shard: 0,
                base: 0,
                stride: 0,
                ty,
                rows,
                cols,
            }),
            parts: parts
                .into_iter()
                .map(|p| Region::filled(p.len(), |b| b.copy_from_slice(&p)))
                .collect(),
        }
    }
}

#[cfg(test)]
impl Pending {
    /// A load in flight, and the call that ends it.
    pub fn in_flight() -> (Self, impl FnOnce(Result<Expert, String>) + Send + 'static) {
        let cell: Cell = Arc::default();
        let done = cell.clone();
        (Self(cell), move |r: Result<Expert, String>| {
            let _ = done.set(r.map(Arc::new));
        })
    }
}

/// An expert load in flight; `wait` returns the expert once its read finishes.
pub struct Pending(Cell);

impl Pending {
    /// A load that has finished. For `benches/reply.rs`.
    #[doc(hidden)]
    pub fn loaded(expert: Arc<Expert>) -> Self {
        let cell: Cell = Arc::default();
        let _ = cell.set(Ok(expert));
        Self(cell)
    }

    /// Whether the read has finished, so `wait` returns at once.
    pub fn ready(&self) -> bool {
        self.0.get().is_some()
    }

    pub fn wait(&self) -> io::Result<Arc<Expert>> {
        self.0.wait().clone().map_err(io::Error::other)
    }
}

struct Entry {
    cell: Cell,
    last_used: u64,
    /// 0 = normal; else the id of the sweep that loaded it.
    sweep: u64,
    /// Tokens of sweeps that chose it.
    uses: u32,
    ahead: Ahead,
}

type Rank = (u8, u32, u64);

impl Entry {
    fn failed(&self) -> bool {
        matches!(self.cell.get(), Some(Err(_)))
    }

    /// Eviction order, smallest first: reads ahead that were not needed, then
    /// the loads of sweeps, those the fewest tokens chose first and of those
    /// the newest, then the least recently used.
    fn rank(&self) -> Rank {
        if self.ahead == Ahead::Unneeded {
            (0, 0, self.last_used)
        } else if self.sweep != 0 {
            (1, self.uses, u64::MAX - self.last_used)
        } else {
            (2, 0, self.last_used)
        }
    }
}

#[derive(Default)]
struct Inner {
    map: HashMap<Key, Entry>,
    /// Bytes of the experts in `map`: experts of different layers differ in size.
    bytes: u64,
    tick: u64,
    hits: u64,
    misses: u64,
    loaded_bytes: u64,
    /// Id of the sweep in progress; 0 = none.
    sweep: u64,
    /// Last sweep id handed out.
    sweeps: u64,
    /// The ticks at which the previous and the current pass began.
    pass: [u64; 2],
    /// Keys read ahead whose layer's router has not run.
    ahead: Vec<Key>,
    /// Read-ahead tasks queued or running.
    ahead_out: usize,
    early: EarlyStats,
}

/// Ends its sweep when dropped.
pub struct Sweep<'a>(&'a ExpertCache);

impl Drop for Sweep<'_> {
    fn drop(&mut self) {
        self.0.inner.lock().unwrap().sweep = 0;
    }
}

/// LRU cache of experts with a byte budget. Loads run on a dedicated I/O pool so
/// disk reads overlap compute.
pub struct ExpertCache {
    store: Arc<ExpertStore>,
    /// Bytes the cache may hold now.
    budget: AtomicU64,
    /// Set by `adapt`: the budget moves with what requests need and what the
    /// OS has free.
    adaptive: Option<Mutex<Adaptive>>,
    inner: Arc<Mutex<Inner>>,
    pool: rayon::ThreadPool,
    /// Threads of their own for reads ahead of the router, so that a requested
    /// read never queues behind one; made at the first such read.
    ahead_pool: OnceLock<rayon::ThreadPool>,
    /// Threads of `read_rows`, so that a row never queues behind experts; made
    /// at the first call.
    rows_pool: OnceLock<rayon::ThreadPool>,
    io_threads: usize,
    /// `Inner::ahead.len()`, so that `get_routed` costs nothing extra with none.
    unsettled: AtomicUsize,
    /// Windows only, and only used for direct reads.
    keep_awake: Option<KeepAwake>,
    requested: Arc<Requested>,
    /// Set by `prefetch_all`.
    loading: Option<Arc<Loading>>,
    /// Where removed entries are dropped, made at the first: unlocking an
    /// expert takes too long to do under `inner` on the compute thread.
    #[cfg(target_os = "macos")]
    dropper: OnceLock<std::sync::mpsc::Sender<Cell>>,
}

impl Drop for ExpertCache {
    fn drop(&mut self) {
        if let Some(l) = &self.loading {
            l.stop();
        }
    }
}

/// Free memory in bytes, where the OS says.
pub type FreeMemory = Box<dyn Fn() -> Option<u64> + Send + Sync>;

/// How often a request for experts looks at free memory.
const LOOK: Duration = Duration::from_millis(250);

struct Adaptive {
    /// The budget with nothing to make room for.
    base: u64,
    /// What requests to come take besides the experts.
    need: u64,
    pressure: budget::Pressure,
    free: Option<FreeMemory>,
    looked: Option<Instant>,
    floor: u64,
}

#[derive(Debug, Clone, Copy)]
pub struct Stats {
    pub hits: u64,
    pub misses: u64,
    pub loaded_bytes: u64,
    pub resident: usize,
    pub early: EarlyStats,
}

impl ExpertCache {
    pub fn new(store: Arc<ExpertStore>, budget_bytes: usize, io_threads: usize) -> Self {
        let pool = io_pool(io_threads, "ts-io");
        let keep_awake = cfg!(windows).then(|| KeepAwake::new(store.files.clone()));
        Self {
            store,
            budget: AtomicU64::new(budget_bytes as u64),
            adaptive: None,
            inner: Arc::default(),
            pool,
            ahead_pool: OnceLock::new(),
            rows_pool: OnceLock::new(),
            io_threads,
            unsettled: AtomicUsize::new(0),
            keep_awake,
            requested: Arc::default(),
            loading: None,
            #[cfg(target_os = "macos")]
            dropper: OnceLock::new(),
        }
    }

    /// Resize the cache to `budget_bytes`, before any expert is loaded.
    pub fn set_budget(&mut self, budget_bytes: usize) {
        *self.budget.get_mut() = budget_bytes as u64;
    }

    /// From the budget set now, make room for what `reserve` names and, with
    /// `free`, for whatever else takes the memory.
    pub fn adapt(&mut self, free: Option<FreeMemory>) {
        self.adaptive = Some(Mutex::new(Adaptive {
            base: *self.budget.get_mut(),
            need: 0,
            pressure: Default::default(),
            free,
            looked: None,
            floor: budget::FLOOR,
        }));
    }

    /// A budget far under `budget::FLOOR` that still moves, for tests.
    #[doc(hidden)]
    pub fn set_floor(&mut self, floor: u64) {
        if let Some(a) = &mut self.adaptive {
            a.get_mut().unwrap().floor = floor;
        }
    }

    /// The next requests take `need` bytes besides the experts: give up the
    /// part of the budget that they need. Nothing without `adapt`.
    pub fn reserve(&self, need: u64) {
        if let Some(a) = &self.adaptive {
            let mut a = a.lock().unwrap();
            a.need = need;
            self.apply(&a);
        }
    }

    /// Look at free memory, at most every `LOOK`.
    fn look(&self) {
        let Some(a) = &self.adaptive else { return };
        let mut a = a.lock().unwrap();
        if a.looked.is_some_and(|t| t.elapsed() < LOOK) {
            return;
        }
        a.looked = Some(Instant::now());
        let Some(free) = a.free.as_ref().and_then(|f| f()) else {
            return;
        };
        let used = self.inner.lock().unwrap().bytes;
        let uncapped = budget::limit(a.base, a.need, u64::MAX, a.floor);
        let now = self.budget.load(Ordering::Relaxed);
        a.pressure.observe(free, used, now, uncapped);
        self.apply(&a);
    }

    /// Move the budget to what `a` allows, evicting at once what no longer
    /// fits. Reads in flight and experts in use stay until a later request.
    fn apply(&self, a: &Adaptive) {
        let limit = budget::limit(a.base, a.need, a.pressure.cap, a.floor);
        if let Some(l) = &self.loading
            && limit < self.store.total_bytes() as u64
        {
            l.stop();
        }
        if limit < self.budget.swap(limit, Ordering::Relaxed) {
            let mut inner = self.inner.lock().unwrap();
            let (tick, held) = (inner.tick, inner.bytes);
            self.evict(&mut inner, tick);
            if inner.bytes < held {
                drop(inner);
                drain_pool();
            }
        }
    }

    fn limit(&self) -> u64 {
        self.budget.load(Ordering::Relaxed)
    }

    /// Switch expert loads from file-backed mappings to uncached I/O, before
    /// any expert is loaded.
    /// Whether the cache reads tensor `name` itself (`ExpertStore`), so that
    /// nothing needs it in memory.
    pub fn streams(&self, name: &str) -> bool {
        self.store.streams(name)
    }

    pub fn set_direct(&mut self) {
        Arc::get_mut(&mut self.store)
            .expect("ExpertCache::set_direct must be called before any expert is loaded")
            .direct = true;
    }

    pub fn budget(&self) -> usize {
        self.limit() as usize
    }

    /// Whether every expert of the model fits in the budget at once.
    pub fn holds_all(&self) -> bool {
        self.limit() >= self.store.total_bytes() as u64
    }

    /// Experts of a layer.
    #[cfg(feature = "cuda")]
    pub fn num_experts(&self) -> usize {
        self.store.num_experts
    }

    /// Whether every expert stays in RAM, mapped or loaded: none is read from
    /// disk, and one dropped elsewhere need not come back.
    #[cfg(feature = "cuda")]
    pub fn stays(&self) -> bool {
        self.holds_all() && !self.store.direct
    }

    /// Whether all of `layer`'s expert matrices are Q4_K.
    #[cfg(feature = "cuda")]
    pub fn is_q4k(&self, layer: usize) -> bool {
        self.store.layers[layer].is_some_and(|s| s.iter().all(|s| s.ty == GgmlType::Q4K))
    }

    /// Bytes of all experts of the model.
    pub fn total_bytes(&self) -> usize {
        self.store.total_bytes()
    }

    /// Size the cache for every expert and start reading them all, without
    /// waiting: a token waits only for experts not read yet, and its reads go
    /// before the rest. Each expert is locked in RAM once read (ADR 5); a
    /// failed read is retried on first use.
    /// `then` gets them all, on a thread of its own, once every one is read
    /// and locked.
    pub fn prefetch_all(&mut self, then: impl FnOnce(Vec<Arc<Expert>>) + Send + 'static) {
        let total = self.store.total_bytes() as u64;
        let budget = self.budget.get_mut();
        *budget = total.max(*budget);
        let n = self.store.num_experts;
        let loading = Arc::new(Loading {
            requested: self.requested.clone(),
            left: (0..self.store.layers.len())
                .map(|l| AtomicUsize::new(if self.store.has_experts(l) { n } else { 0 }))
                .collect(),
            stop: AtomicBool::new(false),
        });
        self.loading = Some(loading.clone());
        // Runs of neighbours of one layer, so that the reads stream: up to
        // `RUN` experts, or as many as have `JOIN` bytes a part.
        let part = (self.store.expert_bytes / 3).max(1);
        let run = (JOIN / part).clamp(1, RUN);
        let runs: Arc<Vec<Vec<Key>>> = Arc::new(
            (0..self.store.layers.len())
                .filter(|&l| self.store.has_experts(l))
                .flat_map(|l| {
                    (0..n)
                        .step_by(run)
                        .map(move |a| (a..n.min(a + run)).map(move |e| (l as u16, e as u16)))
                        .map(Iterator::collect)
                })
                .collect(),
        );
        let next = Arc::new(AtomicUsize::new(0));
        let mut readers = Vec::new();
        for _ in 0..self.io_threads.clamp(1, BACKGROUND) {
            let (runs, next, loading) = (runs.clone(), next.clone(), loading.clone());
            let (store, shared) = (self.store.clone(), self.inner.clone());
            let activity = self.keep_awake.as_ref().map(KeepAwake::activity);
            readers.push(std::thread::spawn(move || {
                while loading.wait_idle() {
                    let Some(run) = runs.get(next.fetch_add(1, Ordering::Relaxed)) else {
                        break;
                    };
                    let reading: Vec<Reading> = {
                        let inner = &mut *shared.lock().unwrap();
                        run.iter()
                            .filter_map(|&key| {
                                // Held: its own read locks and counts it.
                                let Vacant(slot) = inner.map.entry(key) else {
                                    return None;
                                };
                                let cell: Cell = Arc::default();
                                slot.insert(Entry {
                                    cell: cell.clone(),
                                    last_used: inner.tick,
                                    sweep: 0,
                                    uses: 0,
                                    ahead: Ahead::No,
                                });
                                let bytes = store.layer_expert_bytes(key.0 as usize);
                                inner.bytes += bytes;
                                inner.loaded_bytes += bytes;
                                Some(Reading {
                                    key,
                                    cell,
                                    parts: Default::default(),
                                })
                            })
                            .collect()
                    };
                    let read_now = || activity.iter().for_each(|a| a.read_now());
                    let done = |r: &Reading| loading.read(r.key, &r.cell);
                    read_now();
                    if store.direct {
                        for r in &reading {
                            fill(&store, r.key, &r.cell);
                            done(r);
                            read_now();
                        }
                    } else {
                        let keys: Vec<Key> = reading.iter().map(|r| r.key).collect();
                        for job in store.jobs(&keys, JOIN) {
                            store.run_job(&job, &reading, done);
                        }
                        read_now();
                    }
                }
            }));
        }
        let shared = self.inner.clone();
        std::thread::spawn(move || {
            for r in readers {
                let _ = r.join();
            }
            // Every expert is claimed: here, or by a request that reads it.
            let keys = || runs.iter().flatten();
            let cells: Vec<Cell> = {
                let inner = shared.lock().unwrap();
                keys()
                    .filter_map(|k| inner.map.get(k).map(|e| e.cell.clone()))
                    .collect()
            };
            let mut locked = Vec::with_capacity(cells.len());
            for c in cells {
                match c.wait() {
                    // Not once stopped: then not every expert is to stay.
                    Ok(e) if !loading.stop.load(Ordering::Relaxed) && e.lock() => {
                        locked.push(e.clone());
                    }
                    _ => return,
                }
            }
            if locked.len() == keys().count() && !loading.stop.load(Ordering::Relaxed) {
                then(locked);
            }
        });
    }

    /// Whether the background load has yet to read some of `layer`'s experts.
    pub fn loading(&self, layer: usize) -> bool {
        self.loading.as_ref().is_some_and(|l| {
            !l.stop.load(Ordering::Relaxed)
                && l.left
                    .get(layer)
                    .is_some_and(|n| n.load(Ordering::Acquire) > 0)
        })
    }

    /// Hold every expert in memory, read now, so decoding never waits on the SSD.
    /// Returns whether the OS agreed to pin them in RAM.
    pub fn load_all(&mut self) -> io::Result<bool> {
        let layers: Vec<usize> = (0..self.store.layers.len())
            .filter(|&l| self.store.has_experts(l))
            .collect();
        let total = self.store.total_bytes() as u64;
        let budget = self.budget.get_mut();
        *budget = total.max(*budget);
        let all: Vec<usize> = (0..self.store.num_experts).collect();
        let cells: Vec<Cell> = layers
            .iter()
            .flat_map(|&l| self.request(l, &all, false).0)
            .collect();
        let mut locked = true;
        for c in cells {
            let e = c.wait().clone().map_err(io::Error::other)?;
            locked &= e.lock();
        }
        Ok(locked)
    }

    /// Start a sweep: one pass over most experts (a big prompt). The sweep keeps
    /// the working set from before the pass and cycles its own loads through the
    /// rest of the cache. Sweeps do not nest.
    pub fn sweep(&self) -> Sweep<'_> {
        let mut i = self.inner.lock().unwrap();
        i.sweeps += 1;
        i.sweep = i.sweeps;
        Sweep(self)
    }

    /// During a sweep, note how many of its tokens chose each of `ids` of
    /// `layer`, just requested: `users[i]` lists those of `ids[i]`. Of the
    /// sweep's loads, those chosen least are evicted first.
    pub fn chosen<T>(&self, layer: usize, ids: &[usize], users: &[Vec<T>]) {
        let mut inner = self.inner.lock().unwrap();
        if inner.sweep == 0 {
            return;
        }
        for (&e, users) in ids.iter().zip(users) {
            if let Some(ent) = inner.map.get_mut(&(layer as u16, e as u16)) {
                ent.uses = ent.uses.saturating_add(users.len() as u32);
            }
        }
    }

    pub fn stats(&self) -> Stats {
        let i = self.inner.lock().unwrap();
        Stats {
            hits: i.hits,
            misses: i.misses,
            loaded_bytes: i.loaded_bytes,
            resident: i.map.len(),
            early: i.early,
        }
    }

    /// Start loads for any of `ids` not already cached or in flight. With the
    /// cells, how many of `ids` a caller of `count` could not have had at
    /// once without reading ahead: not held, still being read, or read ahead.
    fn request(&self, layer: usize, ids: &[usize], count: bool) -> (Vec<Cell>, usize) {
        self.look();
        let mut inner = self.inner.lock().unwrap();
        inner.tick += 1;
        let tick = inner.tick;
        let cur = inner.sweep;
        // The file of an expert that has to be read.
        let mut miss = None;
        let mut slow = 0;
        let mut reads = vec![];
        let cells = ids
            .iter()
            .map(|&e| {
                let key = (layer as u16, e as u16);
                // A failed load is retried, not served from the cache.
                if let Some(ent) = inner.map.get_mut(&key)
                    && !ent.failed()
                {
                    ent.last_used = tick;
                    if ent.sweep != 0 && ent.sweep != cur {
                        ent.sweep = 0;
                    }
                    let ahead = std::mem::replace(&mut ent.ahead, Ahead::No);
                    let cell = ent.cell.clone();
                    slow += usize::from(ahead != Ahead::No || cell.get().is_none());
                    if ahead == Ahead::Queued {
                        // Not started: it becomes an ordinary read now.
                        inner.ahead_out -= 1;
                        inner.loaded_bytes += self.store.layer_expert_bytes(layer);
                        miss = self.store.layers[layer].map(|s| s[0].shard);
                        if count {
                            inner.misses += 1;
                        }
                        reads.push((key, cell.clone()));
                    } else if count {
                        inner.hits += 1;
                        inner.early.used += u64::from(ahead == Ahead::Read);
                    }
                    return cell;
                }
                slow += 1;
                if count {
                    inner.misses += 1;
                }
                inner.loaded_bytes += self.store.layer_expert_bytes(layer);
                miss = self.store.layers[layer].map(|s| s[0].shard);
                let cell: Cell = Arc::default();
                self.insert(
                    &mut inner,
                    key,
                    Entry {
                        cell: cell.clone(),
                        last_used: tick,
                        sweep: cur,
                        uses: 0,
                        ahead: Ahead::No,
                    },
                );
                reads.push((key, cell.clone()));
                cell
            })
            .collect();
        self.spawn_reads(reads);
        self.evict(&mut inner, tick);
        drop(inner);
        self.keep_awake_requested(miss);
        (cells, slow)
    }

    /// Start the requested `reads` on the request threads. Mapped ones go in
    /// file order, the three parts of each expert apart, so that a few are read
    /// at once and many stream from the drive; uncached ones an expert a task.
    fn spawn_reads(&self, reads: Vec<(Key, Cell)>) {
        if reads.is_empty() {
            return;
        }
        self.requested.add(reads.len());
        let (loading, requested) = (self.loading.clone(), self.requested.clone());
        let done = move |key: Key, cell: &Cell| {
            if let Some(l) = &loading {
                l.read(key, cell);
            }
            requested.done();
        };
        if self.store.direct {
            for (key, cell) in reads {
                let (store, done) = (self.store.clone(), done.clone());
                let activity = self.keep_awake.as_ref().map(KeepAwake::activity);
                self.pool.spawn(move || {
                    let read_now = || activity.iter().for_each(|a| a.read_now());
                    read_now();
                    fill(&store, key, &cell);
                    read_now();
                    done(key, &cell);
                });
            }
            return;
        }
        let keys: Vec<Key> = reads.iter().map(|r| r.0).collect();
        let jobs = self.store.jobs(&keys, JOIN);
        let reading: Arc<Vec<Reading>> = Arc::new(
            (reads.into_iter())
                .map(|(key, cell)| Reading {
                    key,
                    cell,
                    parts: Default::default(),
                })
                .collect(),
        );
        for job in jobs {
            let (store, reading, done) = (self.store.clone(), reading.clone(), done.clone());
            self.pool
                .spawn(move || store.run_job(&job, &reading, |r| done(r.key, &r.cell)));
        }
    }

    fn keep_awake_requested(&self, miss: Option<usize>) {
        if self.store.direct
            && let Some(k) = &self.keep_awake
        {
            k.requested(miss);
        }
    }

    /// The threads of `read_ahead`.
    fn ahead_pool(&self) -> &rayon::ThreadPool {
        self.ahead_pool
            .get_or_init(|| io_pool(self.io_threads, "ts-ahead"))
    }

    /// Start reading those of `ids` not held, as a guess at what the router of
    /// `layer` will choose; `get_routed` ends the guess. At most `cap` such reads
    /// are queued or running. It takes only free room, or that of unneeded
    /// guesses and of experts not used in this pass or the one before; else it
    /// reads nothing. An expert already held is left as it is. Nothing for a
    /// layer still loading: the background load reads it.
    pub fn read_ahead(&self, layer: usize, ids: &[usize], cap: usize) {
        self.guess(layer, ids, cap, usize::MAX, false);
    }

    /// `read_ahead` in a prompt pass: up to `most` of `ids`, in their order,
    /// each read once no requested read is under way.
    pub fn read_ahead_prompt(&self, layer: usize, ids: &[usize], most: usize) {
        // Those of the layer before may still be read.
        self.guess(layer, ids, 2 * most, most, true);
    }

    fn guess(&self, layer: usize, ids: &[usize], cap: usize, most: usize, behind: bool) {
        // A guess dropped here would be skipped by the background load for good.
        if !self.store.has_experts(layer) || self.loading(layer) {
            return;
        }
        let keys: Vec<Key> = ids.iter().map(|&e| (layer as u16, e as u16)).collect();
        let bytes = self.store.layer_expert_bytes(layer);
        let mut miss = None;
        let mut inner = self.inner.lock().unwrap();
        let free = cap.saturating_sub(inner.ahead_out);
        let held = |k: &Key| inner.map.get(k).is_some_and(|e| !e.failed());
        let mut wanted: Vec<Key> = keys.iter().filter(|k| !held(k)).copied().collect();
        wanted.truncate(free.min(most));
        if wanted.is_empty() {
            return;
        }
        // Failed loads among them give way to the new reads.
        for &key in &wanted {
            self.remove(&mut inner, key);
        }
        let fit = self.make_room(&mut inner, layer, bytes, wanted.len(), &keys);
        for &key in &wanted[..fit] {
            inner.tick += 1;
            let tick = inner.tick;
            let cell: Cell = Arc::default();
            let sweep = inner.sweep;
            self.insert(
                &mut inner,
                key,
                Entry {
                    cell: cell.clone(),
                    last_used: tick,
                    // A sweep's guess is a load of the sweep.
                    sweep,
                    uses: 0,
                    ahead: Ahead::Queued,
                },
            );
            inner.ahead.push(key);
            inner.ahead_out += 1;
            inner.early.issued += 1;
            miss = self.store.layers[layer].map(|s| s[0].shard);
            let (store, shared) = (self.store.clone(), self.inner.clone());
            let activity = self.keep_awake.as_ref().map(KeepAwake::activity);
            let after = behind.then(|| self.requested.clone());
            self.ahead_pool().spawn(move || {
                // Before the claim: a request takes the entry over meanwhile.
                if let Some(r) = after {
                    r.wait(|| false);
                }
                {
                    let mut inner = shared.lock().unwrap();
                    let inner = &mut *inner;
                    // Dropped or promoted meanwhile: not ours to read.
                    let Some(ent) = inner
                        .map
                        .get_mut(&key)
                        .filter(|e| Arc::ptr_eq(&e.cell, &cell) && e.ahead == Ahead::Queued)
                    else {
                        return;
                    };
                    ent.ahead = Ahead::Read;
                    inner.loaded_bytes += bytes;
                    inner.early.started += 1;
                }
                let read_now = || activity.iter().for_each(|a| a.read_now());
                read_now();
                fill(&store, key, &cell);
                read_now();
                shared.lock().unwrap().ahead_out -= 1;
            });
        }
        self.unsettled.store(inner.ahead.len(), Ordering::Relaxed);
        drop(inner);
        if miss.is_some() {
            self.keep_awake_requested(miss);
        }
    }

    /// The router of `layer` chose `used`: drop the other guesses for this
    /// layer that have not started, and mark the rest as the first to evict.
    /// The caller requests `used` next, which promotes the guesses among them.
    fn settle(&self, layer: usize, used: &[usize]) {
        if self.unsettled.load(Ordering::Relaxed) == 0 {
            return;
        }
        let mut inner = self.inner.lock().unwrap();
        let mut unneeded = vec![];
        inner.ahead.retain(|&key| {
            let here = key.0 as usize == layer;
            if here && !used.contains(&(key.1 as usize)) {
                unneeded.push(key);
            }
            !here
        });
        self.unsettled.store(inner.ahead.len(), Ordering::Relaxed);
        for key in unneeded {
            let Some(ent) = inner.map.get_mut(&key) else {
                continue;
            };
            match ent.ahead {
                Ahead::Queued => {
                    self.remove(&mut inner, key);
                    inner.ahead_out -= 1;
                    inner.early.dropped += 1;
                }
                Ahead::Read => {
                    let failed = ent.failed();
                    ent.ahead = Ahead::Unneeded;
                    inner.early.wasted += 1;
                    if failed {
                        self.remove(&mut inner, key);
                    }
                }
                Ahead::No | Ahead::Unneeded => {}
            }
        }
    }

    /// A pass over the layers begins: experts used in it or in the one before
    /// are not evicted by `read_ahead`.
    pub fn mark_pass(&self) {
        let mut inner = self.inner.lock().unwrap();
        inner.tick += 1;
        inner.pass = [inner.pass[1], inner.tick];
    }

    /// Room for up to `want` experts of `bytes` each without going over the
    /// budget, as `read_ahead` may take it: how many fit, after evicting just
    /// enough for them, the same victims as one at a time. In a sweep only its
    /// loads of other layers than the one before `layer` may go, never what was
    /// in use before it.
    fn make_room(
        &self,
        inner: &mut Inner,
        layer: usize,
        bytes: u64,
        want: usize,
        spare: &[Key],
    ) -> usize {
        let used = inner.bytes;
        let budget = self.limit();
        let over = |n: usize| (used + n as u64 * bytes).saturating_sub(budget);
        let mut need = over(want);
        if need == 0 {
            return want;
        }
        let (old, sweeping) = (inner.pass[0], inner.sweep != 0);
        // One scan for the first victims in eviction order that cover `need`:
        // a max-heap gives up its last while the others still cover it.
        let mut victims = BinaryHeap::new();
        let mut freed = 0;
        let trim = |victims: &mut BinaryHeap<(Rank, Key, u64)>, freed: &mut u64, need| {
            while let Some(&(_, _, size)) = victims.peek()
                && *freed - size >= need
            {
                *freed -= size;
                victims.pop();
            }
        };
        for (&key, e) in &inner.map {
            let evictable = e.cell.get().is_some()
                && !spare.contains(&key)
                && match e.ahead {
                    Ahead::Unneeded => true,
                    Ahead::No if sweeping => e.sweep != 0 && key.0 as usize + 1 != layer,
                    Ahead::No => e.last_used < old,
                    _ => false,
                };
            if evictable {
                let size = self.store.layer_expert_bytes(key.0 as usize);
                victims.push((e.rank(), key, size));
                freed += size;
                trim(&mut victims, &mut freed, need);
            }
        }
        let mut fit = want;
        if freed < need {
            let room = (budget + freed).saturating_sub(used) / bytes;
            fit = want.min(room as usize);
            if fit == 0 {
                return 0;
            }
            need = over(fit);
            trim(&mut victims, &mut freed, need);
        }
        for (_, key, _) in victims {
            self.remove(inner, key);
        }
        fit
    }

    /// Add or replace the entry of `key`.
    fn insert(&self, inner: &mut Inner, key: Key, entry: Entry) {
        if inner.map.insert(key, entry).is_none() {
            inner.bytes += self.store.layer_expert_bytes(key.0 as usize);
        }
    }

    fn remove(&self, inner: &mut Inner, key: Key) {
        if let Some(_entry) = inner.map.remove(&key) {
            inner.bytes -= self.store.layer_expert_bytes(key.0 as usize);
            #[cfg(target_os = "macos")]
            let _ = self.dropper().send(_entry.cell);
        }
    }

    /// The thread that drops what it is sent; it ends with the cache.
    #[cfg(target_os = "macos")]
    fn dropper(&self) -> &std::sync::mpsc::Sender<Cell> {
        self.dropper.get_or_init(|| {
            let (tx, rx) = std::sync::mpsc::channel();
            std::thread::spawn(move || rx.into_iter().for_each(drop));
            tx
        })
    }

    /// Evict finished entries not used at `tick`, unneeded reads ahead first.
    /// Its loads go next, in the order of [`Entry::rank`], so the older working
    /// set survives a sweep. With no sweep and no unneeded guess this is plain
    /// LRU.
    // ponytail: O(n) scan per eviction over ~2k entries; a linked LRU if profiles show it.
    fn evict(&self, inner: &mut Inner, tick: u64) {
        while inner.bytes > self.limit() {
            let ok = |e: &Entry| e.last_used < tick && e.cell.get().is_some();
            let victim = inner
                .map
                .iter()
                .filter(|(_, e)| ok(e))
                .min_by_key(|(_, e)| e.rank())
                .map(|(k, _)| *k);
            match victim {
                Some(k) => self.remove(inner, k),
                None => break, // everything is in flight or in use: overshoot briefly
            }
        }
    }

    /// Drop expert `key`, now held elsewhere (the CUDA GPU's memory).
    /// Direct I/O only; mapped experts stay in the page cache.
    pub fn forget(&self, key: Key) {
        if !self.store.direct {
            return;
        }
        let mut inner = self.inner.lock().unwrap();
        if inner.map.get(&key).is_some_and(|e| e.cell.get().is_some()) {
            self.remove(&mut inner, key);
        }
    }

    /// Take expert `key` back as most recently used, its gate, up and down
    /// bytes written by `fill(i, bytes)` (from the CUDA GPU's memory).
    /// Direct I/O only; mapped experts stay in the page cache.
    pub fn give(&self, key: Key, fill: impl Fn(usize, &mut [u8])) {
        if !self.store.direct {
            return;
        }
        let Some(s) = self.store.layers[key.0 as usize] else {
            return;
        };
        let parts = (0..3)
            .map(|i| Region::filled(s[i].stride as usize, |b| fill(i, b)))
            .collect();
        let e = Expert {
            #[cfg(target_os = "macos")]
            gpu: OnceLock::new(),
            key,
            parts,
            slices: s,
            locked: OnceLock::new(),
        };
        let cell: Cell = Arc::default();
        let _ = cell.set(Ok(Arc::new(e)));
        let mut inner = self.inner.lock().unwrap();
        inner.tick += 1;
        let tick = inner.tick;
        self.insert(
            &mut inner,
            key,
            Entry {
                cell,
                last_used: tick,
                sweep: 0,
                uses: 0,
                ahead: Ahead::No,
            },
        );
        self.evict(&mut inner, tick);
    }

    /// `f` of each of `rows` (`row_bytes` each, from `base` in file `shard`),
    /// read uncached in parallel on I/O threads of their own. For big tables
    /// outside the experts, which through mmap would fill the page cache.
    pub fn read_rows<T: Send>(
        &self,
        shard: usize,
        base: u64,
        row_bytes: usize,
        rows: &[usize],
        f: impl Fn(&[u8]) -> T + Sync,
    ) -> io::Result<Vec<T>> {
        let file = &self.store.files[shard];
        let pool = self
            .rows_pool
            .get_or_init(|| io_pool(self.io_threads, "ts-rows"));
        pool.install(|| {
            rows.par_iter()
                .map(|&r| Ok(f(&file.read(base + (r * row_bytes) as u64, row_bytes)?)))
                .collect()
        })
    }

    /// Start fetching experts for one layer without waiting for them to finish.
    pub fn get_pending(&self, layer: usize, ids: &[usize]) -> Vec<Pending> {
        let (cells, _) = self.request(layer, ids, true);
        cells.into_iter().map(Pending).collect()
    }

    /// `get_pending` for all the experts a router of `layer` chose, ending
    /// the guesses of `read_ahead` for that layer, and how many of `ids` were
    /// not there to be had: not held, still being read, or read ahead.
    pub fn get_routed(&self, layer: usize, ids: &[usize]) -> (Vec<Pending>, usize) {
        // First, so that unneeded guesses make way for these reads.
        self.settle(layer, ids);
        let (cells, slow) = self.request(layer, ids, true);
        (cells.into_iter().map(Pending).collect(), slow)
    }

    /// The gate, up and down matrices of `layer`'s experts as (type, rows,
    /// cols); None for a layer without experts.
    #[cfg(feature = "vulkan")]
    pub(crate) fn shapes(&self, layer: usize) -> Option<[(GgmlType, usize, usize); 3]> {
        let s = self.store.layers.get(layer)?.as_ref()?;
        Some(s.map(|s| (s.ty, s.rows, s.cols)))
    }

    /// Fetch experts for one layer, loading misses in parallel.
    pub fn get(&self, layer: usize, ids: &[usize]) -> io::Result<Vec<Arc<Expert>>> {
        self.get_pending(layer, ids)
            .into_iter()
            .map(|p| p.wait())
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `layers` layers of `n` random Q4_K experts (`ff` x `d`) in a file of
    /// their own.
    #[cfg(feature = "cuda")]
    fn q4k_store(
        name: &str,
        (layers, n): (usize, usize),
        (d, ff): (usize, usize),
        direct: bool,
        rand: &mut impl FnMut() -> u32,
    ) -> (Arc<ExpertStore>, std::path::PathBuf) {
        let slice = |base: usize, rows: usize, cols: usize| Slice {
            shard: 0,
            base: base as u64,
            stride: (rows * cols / 256 * 144) as u64,
            ty: GgmlType::Q4K,
            rows,
            cols,
        };
        // Gate and up (ff x d), then down (d x ff), expert after expert.
        let one = ff * d / 256 * 144;
        let bytes: Vec<u8> = (0..layers * 3 * n * one)
            .map(|i| match i % 144 {
                // d and dmin small and finite.
                1 | 3 => 0x10 + (rand() % 8) as u8,
                _ => rand() as u8,
            })
            .collect();
        let path = std::env::temp_dir().join(format!("thetaspool-{name}-{}", std::process::id()));
        std::fs::write(&path, &bytes).unwrap();
        let store = ExpertStore {
            files: Arc::new(vec![DirectFile::open(&path).unwrap()]),
            layers: (0..layers)
                .map(|l| {
                    let at = l * 3 * n * one;
                    Some([
                        slice(at, ff, d),
                        slice(at + n * one, ff, d),
                        slice(at + 2 * n * one, d, ff),
                    ])
                })
                .collect(),
            num_experts: n,
            expert_bytes: 3 * one,
            direct,
        };
        (Arc::new(store), path)
    }

    /// Experts copied ahead while VRAM is short: chunks of slots are given up
    /// right after the copies start, and results stay the CPU's.
    #[cfg(feature = "cuda")]
    #[test]
    fn prefetch_survives_full_vram() {
        use crate::cuda::{Cuda, Glu, split};
        if !split::available() {
            return;
        }
        let (layers, n, d, ff, t) = (6usize, 64usize, 512, 256, 16);
        let mut seed = 2u32;
        let mut rand = move || {
            seed = seed.wrapping_mul(48271) % 0x7fffffff;
            seed >> 3
        };
        let (store, path) = q4k_store("ahead", (layers, n), (d, ff), false, &mut rand);
        let x: Vec<f32> = (0..t * d)
            .map(|_| (rand() % 2001) as f32 / 1000.0 - 1.0)
            .collect();
        let users: Vec<Vec<usize>> = (0..n).map(|k| (0..1 + k % t).collect()).collect();
        let cache = ExpertCache::new(store.clone(), 256 << 20, 1);
        assert!(cache.stays());
        let Some(g) = Cuda::new(store.expert_bytes, None, 0) else {
            eprintln!("no CUDA GPU; skipped");
            return;
        };
        let g = Arc::new(g);
        let xb = g.upload(&x);
        // What the CPU gets for each layer's experts.
        let want: Vec<Vec<Vec<f32>>> = (0..layers)
            .map(|l| {
                let all: Vec<usize> = (0..n).collect();
                let exs = cache.get(l, &all).unwrap();
                exs.iter()
                    .zip(&users)
                    .map(|(ex, u)| {
                        let xs: Vec<&[f32]> = u.iter().map(|&t| &x[t * d..][..d]).collect();
                        split::forward(ex, &xs)
                    })
                    .collect()
            })
            .collect();
        for round in 0..20 {
            // Room for a layer and a half, in chunks of 8.
            g.test_slots(96, 8);
            for l in 0..layers {
                // A different half of the experts each time, or so.
                let ids: Vec<usize> = (0..n).filter(|_| rand() % 2 == 0).collect();
                let us: Vec<Vec<usize>> = ids.iter().map(|&e| users[e].clone()).collect();
                g.test_full(if round % 4 == 3 { 0 } else { 2 });
                let y = g
                    .experts(l, &ids, &cache, &us, xb.ptr(), Glu::SwiGlu, None, 0)
                    .unwrap();
                g.test_full(0);
                let y = y.expect("run on the GPU");
                let got = g.read(y.ptr(), us.iter().map(Vec::len).sum::<usize>() * d);
                let want = ids.iter().flat_map(|&e| &want[l][e]);
                let same = got
                    .iter()
                    .zip(want)
                    .all(|(a, b)| a.to_bits() == b.to_bits());
                assert!(same, "round {round} layer {l}");
                g.prefetch((l + 1) % layers, &cache, 48, t * n / 2, true)
                    .unwrap();
                // As the routes would end it: at once, part sent, or let be.
                if rand() % 3 != 0 {
                    std::thread::sleep(std::time::Duration::from_micros(rand() as u64 % 2000));
                    g.stop_prefetch();
                }
            }
        }
        // Joins the last copy thread: the process may exit under it.
        g.test_full(0);
        std::fs::remove_file(path).ok();
    }

    /// A reply's calls (one token, or a few drafts): misses go to the CPU or
    /// are copied, and the CPU's go up for later, with no wait in between. Some
    /// calls are a prompt's, or follow `prefetch`. Same bits wherever each ran.
    #[cfg(feature = "cuda")]
    #[test]
    fn reply_split_matches_cpu() {
        use crate::cuda::{Cuda, Glu, split};
        if !split::available() {
            return;
        }
        let (layers, n, d, ff, t) = (3usize, 32usize, 512, 256, 4);
        let mut seed = 3u32;
        let mut rand = move || {
            seed = seed.wrapping_mul(48271) % 0x7fffffff;
            seed >> 3
        };
        let (store, path) = q4k_store("reply", (layers, n), (d, ff), false, &mut rand);
        let x: Vec<f32> = (0..t * d)
            .map(|_| (rand() % 2001) as f32 / 1000.0 - 1.0)
            .collect();
        let cache = ExpertCache::new(store.clone(), 256 << 20, 1);
        // Few slots: copies to a slot still in flight. More: experts stay.
        for slots in [6, n] {
            let Some(g) = Cuda::new(store.expert_bytes, None, 0) else {
                eprintln!("no CUDA GPU; skipped");
                return;
            };
            let g = std::sync::Arc::new(g);
            let xb = g.upload(&x);
            g.test_slots(slots, 2);
            g.test_dear_copies();
            // Outputs not read yet: a read would wait for the GPU.
            let mut calls = Vec::new();
            let (mut last, mut on_cpu) = ((0, vec![]), 0);
            for step in 0..600 {
                let tokens = if step % 2 == 0 { 1 } else { t };
                // Often the last call's experts again, their copies just queued.
                let (l, mut ids) = if step % 3 == 2 {
                    last.clone()
                } else {
                    let mut ids: Vec<usize> = (0..4).map(|_| rand() as usize % n).collect();
                    ids.sort_unstable();
                    ids.dedup();
                    (step % layers, ids)
                };
                last = (l, ids.clone());
                let prompt = step % 37 == 36;
                let mut users: Vec<Vec<usize>> = ids
                    .iter()
                    .map(|_| match prompt {
                        true => (0..150).map(|i| i % t).collect(),
                        false => (0..1 + rand() as usize % tokens).collect(),
                    })
                    .collect();
                if step % 23 == 22 {
                    g.prefetch((l + 1) % layers, &cache, slots, 8, false)
                        .unwrap();
                }
                let cpu = g.plan_experts(l, &mut ids, &mut users, true);
                on_cpu += cpu;
                let y = g
                    .experts(l, &ids, &cache, &users, xb.ptr(), Glu::SwiGlu, None, cpu)
                    .unwrap()
                    .expect("run on the GPU");
                g.copy_later(l, &ids, &cache, &users, cpu).unwrap();
                calls.push((step, l, ids, users, cpu, y));
                if calls.len() < 7 {
                    continue;
                }
                for (step, l, ids, users, cpu, y) in calls.drain(..) {
                    let got = g.read(y.ptr(), users.iter().map(Vec::len).sum::<usize>() * d);
                    let want: Vec<f32> = cache
                        .get(l, &ids)
                        .unwrap()
                        .iter()
                        .zip(&users)
                        .flat_map(|(ex, u)| {
                            let xs: Vec<&[f32]> = u.iter().map(|&t| &x[t * d..][..d]).collect();
                            split::forward(ex, &xs)
                        })
                        .collect();
                    let same = got
                        .iter()
                        .zip(&want)
                        .all(|(a, b)| a.to_bits() == b.to_bits());
                    let of = ids.len();
                    assert!(same, "{slots} slots, step {step}: {cpu} of {of} on the CPU");
                }
            }
            assert!(on_cpu > 100, "{on_cpu} on the CPU");
            // Dropped with copies still queued or in flight.
        }
        std::fs::remove_file(path).ok();
    }

    /// A prompt's experts with some computed on the CPU, as when they are not
    /// in VRAM, against all of them on the GPU: the same bits, for 1 to 70
    /// users of an expert.
    #[cfg(feature = "cuda")]
    #[test]
    fn cpu_split_matches_gpu() {
        use crate::cuda::{Cuda, Glu, split};
        if !split::available() {
            return;
        }
        let (n, d, ff, t) = (71usize, 512, 256, 70);
        let mut seed = 1u32;
        let mut rand = move || {
            seed = seed.wrapping_mul(48271) % 0x7fffffff;
            seed >> 3
        };
        let (store, path) = q4k_store("split", (1, n), (d, ff), true, &mut rand);
        // Activations of sizes from 1e-4 to 1e2, some rows zero.
        let x: Vec<f32> = (0..t * d)
            .map(|i| {
                let size = 10f32.powi((i / d % 7) as i32 - 4);
                let v = ((rand() % 2001) as f32 / 1000.0 - 1.0) * size;
                if i / d == 5 { 0.0 } else { v }
            })
            .collect();
        // Expert `k` has `k` users; expert 0, which stays on the GPU, one.
        let users: Vec<Vec<usize>> = (0..n).map(|k| (0..k.max(1)).collect()).collect();
        let total: usize = users.iter().map(Vec::len).sum();
        let ids: Vec<usize> = (0..n).collect();
        let run = |cpu: usize| {
            let g = std::sync::Arc::new(Cuda::new(store.expert_bytes, None, 0)?);
            let cache = ExpertCache::new(store.clone(), 64 << 20, 1);
            let xb = g.upload(&x);
            let y = g
                .experts(0, &ids, &cache, &users, xb.ptr(), Glu::SwiGlu, None, cpu)
                .unwrap()
                .unwrap();
            Some(g.read(y.ptr(), total * d))
        };
        let Some(want) = run(0) else {
            eprintln!("no CUDA GPU; skipped");
            return;
        };
        let got = run(n - 1).unwrap();
        let differ = got
            .iter()
            .zip(&want)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        assert_eq!(differ, 0, "of {}", want.len());
        assert!(want.iter().any(|&v| v != 0.0));
        std::fs::remove_file(path).ok();
    }

    /// After a sweep, its loads go fewest tokens first, then newest first.
    #[test]
    fn a_sweeps_loads_are_evicted_fewest_tokens_first() {
        let cache = small_cache("uses", 1, 8, 4 * 96, 1);
        let held = || {
            let inner = cache.inner.lock().unwrap();
            let mut held: Vec<u16> = inner.map.keys().map(|k| k.1).collect();
            held.sort_unstable();
            held
        };
        let get = |e: usize| drop(cache.get(0, &[e]).unwrap());
        {
            let _sweep = cache.sweep();
            for (e, tokens) in [(0, 3), (1, 1), (2, 2), (3, 1)] {
                get(e);
                cache.chosen(0, &[e], &[vec![(); tokens]]);
            }
        }
        // Not counted outside a sweep.
        cache.chosen(0, &[1], &[vec![(); 9]]);
        for (new, left) in [
            (4, [0, 1, 2, 4]),
            (5, [0, 2, 4, 5]),
            (6, [0, 4, 5, 6]),
            (7, [4, 5, 6, 7]),
        ] {
            get(new);
            assert_eq!(held(), left, "after {new}");
        }
    }

    /// `layers` layers of `n` experts of three 1 x 8 F32 parts (96 bytes) in a
    /// file of their own; every byte of a part tells layer, expert and part.
    /// Layer `layers` lies past the end of the file, so its loads fail.
    fn small_cache(
        name: &str,
        layers: usize,
        n: usize,
        budget: usize,
        threads: usize,
    ) -> ExpertCache {
        let byte = |l: usize, e: usize, p: usize| (l * 97 + e * 7 + p) as u8;
        let mut bytes = vec![];
        for l in 0..layers {
            for p in 0..3 {
                for e in 0..n {
                    bytes.extend([byte(l, e, p); 32]);
                }
            }
        }
        let path = std::env::temp_dir().join(format!("thetaspool-{name}-{}", std::process::id()));
        std::fs::write(&path, &bytes).unwrap();
        let store = ExpertStore {
            files: Arc::new(vec![DirectFile::open(&path).unwrap()]),
            layers: (0..=layers)
                .map(|l| {
                    Some(std::array::from_fn(|p| Slice {
                        shard: 0,
                        base: ((l * 3 + p) * n * 32) as u64,
                        stride: 32,
                        ty: GgmlType::F32,
                        rows: 1,
                        cols: 8,
                    }))
                })
                .collect(),
            num_experts: n,
            expert_bytes: 96,
            direct: true,
        };
        ExpertCache::new(Arc::new(store), budget, threads)
    }

    /// `cache` reading through the mapping.
    fn mapped(mut cache: ExpertCache) -> ExpertCache {
        Arc::get_mut(&mut cache.store).unwrap().direct = false;
        cache
    }

    #[test]
    fn jobs_are_in_file_order_and_join_what_touches() {
        let cache = small_cache("jobs", 1, 4, 1 << 20, 1);
        let keys = [(0, 2), (0, 0), (0, 3)];
        // Gates, ups, downs; expert 1 is a gap, and each stack's experts 2
        // and 3 touch, as does expert 3 with the next stack's expert 0.
        let want: Vec<Vec<(usize, usize)>> = vec![
            vec![(1, 0)],
            vec![(0, 0), (2, 0), (1, 1)],
            vec![(0, 1), (2, 1), (1, 2)],
            vec![(0, 2), (2, 2)],
        ];
        assert_eq!(cache.store.jobs(&keys, 1 << 20), want);
        let lens: Vec<usize> = cache.store.jobs(&keys, 64).iter().map(Vec::len).collect();
        assert_eq!(lens, [1, 2, 1, 2, 1, 2]);
        assert!(cache.store.jobs(&keys, 0).iter().all(|j| j.len() == 1));
    }

    #[cfg(unix)]
    #[test]
    fn mapped_reads_join_and_fail_by_expert() {
        let cache = mapped(small_cache("joined", 1, 8, 1 << 20, 3));
        get_soon(&cache, 0, &[5, 0, 1, 2, 7]);
        // Layer 1 lies past the end of the file; again: a retry.
        for misses in [3, 6] {
            for p in cache.get_pending(1, &[0, 1, 2]) {
                assert!(p.wait().is_err());
            }
            assert_eq!(cache.stats().misses, 5 + misses);
        }
        assert_eq!(cache.stats().loaded_bytes, 11 * 96);
    }

    /// Occupy the only read-ahead thread until the sender is dropped.
    fn hold(cache: &ExpertCache) -> std::sync::mpsc::Sender<()> {
        assert_eq!(cache.io_threads, 1);
        let (tx, rx) = std::sync::mpsc::channel();
        cache.ahead_pool().spawn(move || {
            rx.recv().ok();
        });
        tx
    }

    /// Wait until every read-ahead task has ended.
    fn idle(cache: &ExpertCache) {
        let start = std::time::Instant::now();
        while cache.inner.lock().unwrap().ahead_out > 0 {
            assert!(start.elapsed().as_secs() < 20, "read-ahead hangs");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    fn state(cache: &ExpertCache, layer: u16, e: u16) -> Option<Ahead> {
        cache
            .inner
            .lock()
            .unwrap()
            .map
            .get(&(layer, e))
            .map(|x| x.ahead)
    }

    fn right_bytes(e: &Expert) {
        let (l, x) = (e.key.0 as usize, e.key.1 as usize);
        for p in 0..3 {
            assert!(
                e.parts[p].iter().all(|&b| b == (l * 97 + x * 7 + p) as u8),
                "{:?}",
                e.key
            );
        }
    }

    /// `get` with a limit on the wait.
    fn get_soon(cache: &ExpertCache, layer: usize, ids: &[usize]) {
        wait_for(cache.get_pending(layer, ids));
    }

    fn wait_for(pending: Vec<Pending>) {
        let start = std::time::Instant::now();
        for p in pending {
            while !p.ready() {
                assert!(start.elapsed().as_secs() < 20, "a read never ends");
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            right_bytes(&p.wait().unwrap());
        }
    }

    #[test]
    fn queued_read_ahead_is_promoted_by_a_request() {
        let cache = small_cache("promote", 1, 4, 1 << 20, 1);
        let held = hold(&cache);
        cache.read_ahead(0, &[0, 1], 8);
        assert_eq!(state(&cache, 0, 0), Some(Ahead::Queued));
        // It does not wait behind the held read-ahead thread.
        get_soon(&cache, 0, &[0]);
        assert_eq!(state(&cache, 0, 0), Some(Ahead::No));
        let s = cache.stats();
        assert_eq!((s.hits, s.misses, s.loaded_bytes), (0, 1, 96));
        drop(held);
        idle(&cache);
        // The other one was read ahead: a hit.
        get_soon(&cache, 0, &[1]);
        let s = cache.stats();
        assert_eq!((s.hits, s.misses, s.loaded_bytes), (1, 1, 192));
        assert_eq!((s.early.started, s.early.used), (1, 1));
    }

    #[test]
    fn dropped_read_ahead_leaves_nothing_to_wait_for() {
        let cache = small_cache("drop", 1, 4, 1 << 20, 1);
        let held = hold(&cache);
        cache.read_ahead(0, &[0, 1, 2], 8);
        cache.settle(0, &[1]);
        assert_eq!(state(&cache, 0, 0), None);
        assert_eq!(state(&cache, 0, 1), Some(Ahead::Queued));
        assert_eq!(cache.stats().early.dropped, 2);
        assert_eq!(cache.inner.lock().unwrap().bytes, 96);
        // Read anew, and again as a guess: the first task finds nothing to do.
        get_soon(&cache, 0, &[0, 1]);
        cache.read_ahead(0, &[2], 8);
        drop(held);
        idle(&cache);
        get_soon(&cache, 0, &[2]);
        let s = cache.stats();
        assert_eq!((s.loaded_bytes, s.early.started), (288, 1));
    }

    #[test]
    fn read_ahead_keeps_to_its_cap() {
        let cache = small_cache("cap", 1, 8, 1 << 20, 1);
        let held = hold(&cache);
        cache.read_ahead(0, &[0, 1, 2, 3], 3);
        cache.read_ahead(0, &[4, 5], 3);
        assert_eq!(cache.stats().resident, 3);
        cache.settle(0, &[]);
        assert_eq!(cache.inner.lock().unwrap().ahead_out, 0);
        drop(held);
    }

    #[test]
    fn failed_read_ahead_is_retried_by_a_request() {
        let cache = small_cache("failed", 1, 4, 1 << 20, 1);
        // Layer 1 lies past the end of the file.
        cache.read_ahead(1, &[0, 1], 8);
        idle(&cache);
        let failed = cache.inner.lock().unwrap().map[&(1, 0)].cell.clone();
        assert!(matches!(failed.get(), Some(Err(_))));
        let p = cache.get_pending(1, &[0]);
        assert!(p[0].wait().is_err());
        assert!(!Arc::ptr_eq(&p[0].0, &failed));
        assert_eq!(cache.stats().misses, 1);
        // An unneeded failed one goes at once.
        assert_eq!(state(&cache, 1, 1), Some(Ahead::Read));
        cache.settle(1, &[0]);
        assert_eq!(state(&cache, 1, 1), None);
        assert_eq!(cache.stats().early.wasted, 1);
    }

    #[test]
    fn read_ahead_never_evicts_experts_of_two_passes() {
        // Room for three.
        let cache = small_cache("protect", 1, 8, 288, 1);
        cache.mark_pass();
        get_soon(&cache, 0, &[0]);
        cache.mark_pass();
        get_soon(&cache, 0, &[1]);
        cache.get(0, &[2]).unwrap();
        // All three are of this pass or the last: the guess is skipped.
        cache.read_ahead(0, &[3, 4], 8);
        assert_eq!((state(&cache, 0, 3), cache.stats().resident), (None, 3));
        cache.mark_pass();
        // Now expert 0 is old enough, and only it: one guess fits.
        cache.read_ahead(0, &[3, 4], 8);
        idle(&cache);
        assert_eq!(state(&cache, 0, 0), None);
        assert_eq!(state(&cache, 0, 3), Some(Ahead::Read));
        assert_eq!(state(&cache, 0, 4), None);
        assert_eq!(cache.inner.lock().unwrap().bytes, 288);
    }

    #[test]
    fn a_guess_neither_refreshes_nor_evicts_what_it_names() {
        // Room for two.
        let cache = small_cache("age", 1, 8, 192, 1);
        get_soon(&cache, 0, &[0]);
        get_soon(&cache, 0, &[1]);
        cache.mark_pass();
        cache.mark_pass();
        // Expert 0, the oldest, is named: expert 1 makes the room.
        cache.read_ahead(0, &[0, 2], 8);
        idle(&cache);
        assert_eq!(state(&cache, 0, 0), Some(Ahead::No));
        assert_eq!(state(&cache, 0, 1), None);
        cache.settle(0, &[2]);
        get_soon(&cache, 0, &[2]);
        // Naming expert 0 left it the oldest: it is the one to go.
        get_soon(&cache, 0, &[3]);
        assert_eq!(state(&cache, 0, 0), None);
    }

    #[test]
    fn unneeded_guesses_are_evicted_first() {
        // Room for three.
        let cache = small_cache("unneeded", 1, 8, 288, 1);
        get_soon(&cache, 0, &[0]);
        get_soon(&cache, 0, &[1]);
        cache.read_ahead(0, &[2], 8);
        idle(&cache);
        cache.settle(0, &[0, 1]);
        assert_eq!(state(&cache, 0, 2), Some(Ahead::Unneeded));
        get_soon(&cache, 0, &[3]);
        assert_eq!(state(&cache, 0, 2), None);
        assert_eq!(state(&cache, 0, 0), Some(Ahead::No));
        let s = cache.stats();
        assert_eq!((s.early.wasted, s.early.used), (1, 0));
    }

    /// Two threads at random: every read ends with the right bytes, the byte
    /// count stays true and the budget is passed only by what may not go.
    #[test]
    fn random_reads_and_guesses_from_two_threads() {
        const SIZE: u64 = 96;
        const CAP: usize = 4;
        for (budget, threads, direct) in [
            (1, 1, true),
            (5 * 96, 2, false),
            (12 * 96, 4, true),
            (1 << 20, 2, false),
        ] {
            let mut cache = small_cache(&format!("random{budget}"), 3, 8, budget, threads);
            if cfg!(unix) && !direct {
                cache = mapped(cache);
            }
            let cache = Arc::new(cache);
            let (done, finished) = std::sync::mpsc::channel();
            for t in 0..2u64 {
                let (cache, done) = (cache.clone(), done.clone());
                std::thread::spawn(move || {
                    let mut seed = 0x9E37_79B9_7F4A_7C15u64 + t;
                    let mut rand = move |n: usize| {
                        seed ^= seed << 13;
                        seed ^= seed >> 7;
                        seed ^= seed << 17;
                        (seed % n as u64) as usize
                    };
                    for _ in 0..1500 {
                        let l = rand(3);
                        let mut ids: Vec<usize> = (0..1 + rand(3)).map(|_| rand(8)).collect();
                        ids.sort_unstable();
                        ids.dedup();
                        match rand(5) {
                            0 | 1 => cache.read_ahead(l, &ids, CAP),
                            2 => cache.mark_pass(),
                            3 => wait_for(cache.get_routed(l, &ids).0),
                            _ => get_soon(&cache, l, &ids),
                        }
                        let i = cache.inner.lock().unwrap();
                        assert_eq!(i.bytes, i.map.len() as u64 * SIZE);
                        assert!(i.ahead_out <= CAP, "{} guesses", i.ahead_out);
                        // Over the budget only by reads in flight or in use.
                        assert!(i.bytes <= budget as u64 + (2 * 3 + CAP as u64) * SIZE);
                    }
                    done.send(()).unwrap();
                });
            }
            drop(done);
            for _ in 0..2 {
                finished
                    .recv_timeout(std::time::Duration::from_secs(60))
                    .expect("a thread hangs or failed");
            }
            idle(&cache);
            (0..3).for_each(|l| cache.settle(l, &[]));
            let entries: Vec<Cell> = {
                let i = cache.inner.lock().unwrap();
                assert!(i.ahead.is_empty());
                assert!(
                    i.map
                        .values()
                        .all(|e| e.ahead != Ahead::Queued && e.ahead != Ahead::Read)
                );
                i.map.values().map(|e| e.cell.clone()).collect()
            };
            for c in entries {
                right_bytes(c.wait().as_ref().unwrap());
            }
        }
    }

    /// Layer `l` has `n` experts of three 1 x `cols[l]` F32 parts, all zero.
    fn sized_cache(name: &str, cols: &[usize], n: usize, budget: usize) -> ExpertCache {
        let total: usize = cols.iter().map(|c| 3 * n * c * 4).sum();
        let path = std::env::temp_dir().join(format!("thetaspool-{name}-{}", std::process::id()));
        std::fs::write(&path, vec![0u8; total]).unwrap();
        let mut at = 0;
        let layers = cols
            .iter()
            .map(|&c| {
                Some(std::array::from_fn(|_| {
                    at += n * c * 4;
                    Slice {
                        shard: 0,
                        base: (at - n * c * 4) as u64,
                        stride: c as u64 * 4,
                        ty: GgmlType::F32,
                        rows: 1,
                        cols: c,
                    }
                }))
            })
            .collect();
        let store = ExpertStore {
            files: Arc::new(vec![DirectFile::open(&path).unwrap()]),
            layers,
            num_experts: n,
            expert_bytes: 12 * cols.iter().max().unwrap(),
            direct: true,
        };
        ExpertCache::new(Arc::new(store), budget, 1)
    }

    /// The batched `read_ahead` of one layer evicts and reads what one expert
    /// at a time does, with experts of several sizes.
    #[test]
    fn batched_room_evicts_as_one_at_a_time() {
        let (mut evicted, mut short) = (0, 0);
        for round in 0..300u64 {
            let run = |batched: bool| {
                let mut seed = 0x2545_F491_4F6C_DD1Du64 ^ (round + 1);
                let mut rand = move |n: usize| {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    (seed % n as u64) as usize
                };
                // Experts of 96, 192 and 384 bytes.
                let budget = 400 + rand(2000);
                let cache = sized_cache(&format!("batch{batched}"), &[8, 16, 32], 8, budget);
                for _ in 0..12 {
                    if rand(3) == 0 {
                        cache.mark_pass();
                    }
                    let (l, e) = (rand(3), rand(6));
                    cache.get(l, &[e]).unwrap();
                    if rand(4) == 0 {
                        cache.read_ahead(l, &[rand(6)], 8);
                        idle(&cache);
                        cache.settle(l, &[]);
                    }
                }
                cache.mark_pass();
                let held = hold(&cache);
                // Experts 6 and 7 are never held.
                let (l, ids) = (rand(3), [6, 7]);
                let before = cache.stats().resident;
                let issued = cache.stats().early.issued;
                if batched {
                    cache.read_ahead(l, &ids, 8);
                } else {
                    ids.iter().for_each(|&e| cache.read_ahead(l, &[e], 8));
                }
                let n = (cache.stats().early.issued - issued) as usize;
                let mut keys: Vec<Key> = cache.inner.lock().unwrap().map.keys().copied().collect();
                keys.sort_unstable();
                drop(held);
                (keys, before + n, n)
            };
            let (a, b) = (run(true), run(false));
            assert_eq!(a, b, "round {round}");
            evicted += usize::from(a.0.len() < a.1);
            short += usize::from(a.2 < 2);
        }
        assert!(evicted > 0 && short > 0, "{evicted} {short}");
    }

    #[test]
    fn the_budget_shrinks_while_reads_are_in_flight() {
        let ids: Vec<usize> = (0..8).collect();
        let mut cache = sized_cache("shrink", &[8], 8, 1 << 20);
        let whole = cache.total_bytes() as u64;
        cache.adapt(None);
        cache.set_floor(0);
        let want: Vec<Vec<u8>> = (cache.get(0, &ids).unwrap().iter())
            .map(|e| e.proj(0).data.to_vec())
            .collect();
        let loaded = cache.stats().loaded_bytes;
        // All but the latest request's expert goes at once.
        cache.get(0, &ids[7..]).unwrap();
        cache.reserve(budget::ALLOWANCE + (1 << 20));
        assert_eq!(cache.budget(), 0);
        assert_eq!(cache.stats().resident, 1);
        let pending = cache.get_pending(0, &ids);
        // A shortage seen with those reads under way, then none.
        cache.reserve(0);
        cache.reserve(budget::ALLOWANCE + (1 << 20) - whole / 4);
        for (p, want) in pending.iter().zip(&want) {
            assert_eq!(p.wait().unwrap().proj(0).data, want.as_slice());
        }
        assert_eq!(cache.stats().loaded_bytes, loaded + 7 * loaded / 8);
        let again = cache.get(0, &ids[..1]).unwrap();
        assert_eq!(again[0].proj(0).data, want[0].as_slice());
        assert!(cache.stats().resident <= 3);
    }

    #[test]
    fn low_memory_shrinks_the_cache() {
        let mut cache = sized_cache("low", &[8], 8, 1 << 20);
        let ids: Vec<usize> = (0..8).collect();
        cache.adapt(Some(Box::new(|| Some(budget::LOW - 1))));
        cache.set_floor(1);
        cache.get(0, &ids).unwrap();
        std::thread::sleep(LOOK);
        cache.get(0, &ids[..1]).unwrap();
        // Shrunk to what was held less a step: here, the floor.
        assert_eq!(cache.budget(), 1);
        assert!(cache.stats().resident <= 1);
    }

    #[test]
    fn rows_do_not_queue_behind_experts() {
        let cache = small_cache("rows", 1, 4, 1 << 20, 1);
        let (held, rx) = std::sync::mpsc::channel::<()>();
        cache.pool.spawn(move || {
            rx.recv_timeout(Duration::from_secs(20)).ok();
        });
        let start = Instant::now();
        let got = cache.read_rows(0, 0, 32, &[1], |b| b[0]).unwrap();
        assert!(start.elapsed().as_secs() < 10, "waited for the experts");
        assert_eq!(got, [7]);
        drop(held);
    }

    fn loaded(cache: &ExpertCache, layer: usize) {
        let start = Instant::now();
        while cache.loading(layer) {
            assert!(start.elapsed().as_secs() < 20, "never loaded");
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    /// Requests from two threads during `prefetch_all`: every expert is read
    /// once, and a layer whose reads fail stays loading.
    #[test]
    fn background_load_reads_every_expert_once() {
        // Room for nothing at first: `prefetch_all` sizes the cache.
        let mut cache = small_cache("background", 2, 32, 1, 2);
        if cfg!(unix) {
            cache = mapped(cache);
        }
        let (tx, all) = std::sync::mpsc::channel();
        cache.prefetch_all(move |experts| tx.send(experts.len()).unwrap());
        std::thread::scope(|s| {
            for t in 0..2 {
                let cache = &cache;
                s.spawn(move || {
                    for e in (t..32).step_by(3) {
                        get_soon(cache, 1, &[e, 31 - e]);
                        get_soon(cache, 0, &[e]);
                    }
                });
            }
        });
        loaded(&cache, 0);
        loaded(&cache, 1);
        assert!(cache.get(2, &[0]).is_err());
        assert!(cache.loading(2));
        // Layer 2's failed reads: one each, and one retry.
        let start = Instant::now();
        while cache.stats().resident < 96 {
            assert!(start.elapsed().as_secs() < 20, "not all claimed");
            std::thread::sleep(Duration::from_millis(1));
        }
        // Not all could be read, so `then` never runs.
        assert!(all.recv_timeout(Duration::from_secs(20)).is_err());
        let s = cache.stats();
        assert!((96 * 96..=97 * 96).contains(&s.loaded_bytes), "{s:?}");
        assert_eq!(cache.inner.lock().unwrap().bytes, 96 * 96);
    }

    #[test]
    fn background_load_waits_for_requested_reads() {
        let mut cache = small_cache("yield", 1, 32, 1 << 20, 1);
        let shared = cache.inner.clone();
        // Holds the background thread before its first claim.
        let inner = shared.lock().unwrap();
        cache.prefetch_all(|_| {});
        // A requested read under way.
        cache.requested.add(1);
        drop(inner);
        // It does not wait for the load.
        get_soon(&cache, 0, &[31]);
        std::thread::sleep(Duration::from_millis(50));
        // At most the run claimed before the request, and the request's.
        assert!(cache.stats().resident <= RUN + 1);
        assert!(cache.loading(0));
        cache.requested.done();
        loaded(&cache, 0);
    }

    /// `then` gets every expert, also those that requests read.
    #[cfg(unix)]
    #[test]
    fn background_load_hands_over_every_expert() {
        let mut cache = small_cache("then", 2, 32, 1, 2);
        // Without the layer whose reads fail.
        Arc::get_mut(&mut cache.store).unwrap().layers.pop();
        let (tx, all) = std::sync::mpsc::channel();
        cache.prefetch_all(move |experts| tx.send(experts.len()).unwrap());
        get_soon(&cache, 1, &[3, 31]);
        assert_eq!(all.recv_timeout(Duration::from_secs(20)), Ok(64));
        assert!(!cache.loading(0) && !cache.loading(1));
    }

    /// The file's map outlives the expert, so dropping it must unlock it.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_dropped_mapped_expert_is_unlocked() {
        let locked = |at: usize| {
            let maps = std::fs::read_to_string("/proc/self/smaps").unwrap();
            let mut here = false;
            for line in maps.lines() {
                let range = line.split_once(' ').and_then(|l| l.0.split_once('-'));
                if let Some((a, b)) = range {
                    let hex = |s| usize::from_str_radix(s, 16).unwrap();
                    here = (hex(a)..hex(b)).contains(&at);
                } else if here && line.starts_with("VmFlags:") {
                    return line.split(' ').any(|f| f == "lo");
                }
            }
            panic!("{at:#x} is not mapped");
        };
        let cache = mapped(small_cache("unlocked", 1, 1, 1 << 20, 1));
        let e = cache.store.load((0, 0)).unwrap();
        let at = e.parts[0].as_ptr() as usize;
        assert!(e.lock() && locked(at));
        drop(e);
        assert!(!locked(at));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn mapped_experts_are_locked_and_evicted_ones_dropped() {
        // Room for one.
        let cache = mapped(small_cache("locked", 1, 4, 96, 1));
        let first = cache.get(0, &[0]).unwrap().remove(0);
        assert_eq!(first.locked.get(), Some(&true));
        let gone = Arc::downgrade(&first);
        drop(first);
        get_soon(&cache, 0, &[1]);
        let start = Instant::now();
        while gone.strong_count() > 0 {
            assert!(start.elapsed().as_secs() < 20, "never dropped");
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    /// A sweep's guesses make room from its loads of earlier layers only, and
    /// wait for requested reads.
    #[test]
    fn a_sweeps_guesses_spare_the_working_set() {
        // Room for three; expert 0 of layer 0 was in use before the sweep.
        let cache = small_cache("guessroom", 3, 8, 288, 1);
        cache.mark_pass();
        get_soon(&cache, 0, &[0]);
        cache.mark_pass();
        cache.mark_pass();
        let _sweep = cache.sweep();
        get_soon(&cache, 0, &[1]);
        get_soon(&cache, 1, &[0]);
        cache.requested.add(1);
        // Room only from layer 0's sweep load: not the current layer's (1).
        cache.read_ahead_prompt(2, &[0, 1], 8);
        assert_eq!(state(&cache, 0, 0), Some(Ahead::No));
        assert_eq!(state(&cache, 0, 1), None);
        assert_eq!(state(&cache, 1, 0), Some(Ahead::No));
        assert_eq!(state(&cache, 2, 0), Some(Ahead::Queued));
        assert_eq!(state(&cache, 2, 1), None);
        std::thread::sleep(Duration::from_millis(50));
        assert_eq!(cache.stats().early.started, 0, "did not wait");
        cache.requested.done();
        idle(&cache);
        assert_eq!(cache.stats().early.started, 1);
        assert_ne!(cache.inner.lock().unwrap().map[&(2, 0)].sweep, 0);
        // No more than asked for.
        cache.read_ahead_prompt(2, &[2, 3], 0);
        assert_eq!(cache.stats().early.issued, 1);
    }

    #[test]
    fn budget_is_in_bytes() {
        let path = std::env::temp_dir().join(format!("thetaspool-budget-{}", std::process::id()));
        std::fs::write(&path, vec![0u8; 1024]).unwrap();
        // Two experts a layer, of 96 bytes (layer 0) and 192 (layer 1); layer
        // 2's lie past the end of the file, so their loads fail.
        let layer = |base, cols: usize| {
            Some(
                [Slice {
                    shard: 0,
                    base,
                    stride: cols as u64 * 4,
                    ty: GgmlType::F32,
                    rows: 1,
                    cols,
                }; 3],
            )
        };
        let store = ExpertStore {
            files: Arc::new(vec![DirectFile::open(&path).unwrap()]),
            layers: vec![layer(0, 8), layer(256, 16), layer(4096, 8)],
            num_experts: 2,
            expert_bytes: 192,
            direct: true,
        };
        let cache = ExpertCache::new(Arc::new(store), 384, 1);
        let held = || {
            let i = cache.inner.lock().unwrap();
            let sum: u64 = i
                .map
                .keys()
                .map(|k| cache.store.layer_expert_bytes(k.0 as usize))
                .sum();
            assert_eq!(i.bytes, sum);
            (i.map.len(), i.bytes)
        };
        cache.get(0, &[0, 1]).unwrap();
        assert_eq!(held(), (2, 192));
        cache.get(1, &[0]).unwrap();
        assert_eq!(held(), (3, 384));
        // A second large expert takes the room of both small ones.
        cache.get(1, &[1]).unwrap();
        assert_eq!(held(), (2, 384));
        // A retried failed load replaces its entry.
        for _ in 0..2 {
            assert!(cache.get(2, &[0]).is_err());
            assert_eq!(held(), (2, 288));
        }
        // Back from the GPU (`give`, twice: a replacement), and away again.
        for _ in 0..2 {
            cache.give((0, 0), |_, b| b.fill(0));
            assert_eq!(held(), (3, 384));
        }
        cache.forget((0, 0));
        assert_eq!(held(), (2, 288));
        assert!(!cache.holds_all());
        std::fs::remove_file(path).ok();
    }
}
