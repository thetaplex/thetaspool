//! Routed-expert streaming: per-expert byte ranges, mapped or uncached reads,
//! and an LRU cache with a byte budget and background prefetch.
//!
//! GGUF stores a layer's experts stacked: `blk.L.ffn_{gate,up,down}_exps.weight`
//! with ggml dims `[cols, rows, n_expert]`, so one expert is one contiguous
//! slice of each of the 3 tensors.

use crate::gguf::{GgmlType, Gguf};
use crate::io::{DirectFile, Region};
use crate::quant::QMatrix;
use rayon::prelude::*;
use std::collections::HashMap;
use std::io;
use std::sync::{Arc, Mutex, OnceLock};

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

/// Where each expert of each layer lives on disk.
pub struct ExpertStore {
    files: Vec<DirectFile>,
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
}

impl Expert {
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
            if !g.tensors.contains_key(&name("gate")) {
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
                let t = g.get(&name(p))?;
                num_experts = t.dims[2] as usize;
                s[i] = Slice {
                    shard: t.shard,
                    base: t.offset,
                    stride: t.nbytes / t.dims[2],
                    ty: t.ty,
                    rows: t.dims[1] as usize,
                    cols: t.dims[0] as usize,
                };
            }
            layers.push(Some(s));
        }
        let expert_bytes = layers
            .iter()
            .flatten()
            .map(|s| s.iter().map(|x| x.stride as usize).sum())
            .max()
            .unwrap_or(0);
        Ok(Self {
            files,
            layers,
            num_experts,
            expert_bytes,
            direct: !cfg!(unix),
        })
    }

    /// Bytes read from the file for one expert of `layer`.
    pub(crate) fn layer_expert_bytes(&self, layer: usize) -> u64 {
        self.layers[layer].iter().flatten().map(|x| x.stride).sum()
    }

    /// Bytes of all experts of all layers.
    pub fn total_bytes(&self) -> usize {
        let per_expert: u64 = self
            .layers
            .iter()
            .flatten()
            .map(|s| s.iter().map(|x| x.stride).sum::<u64>())
            .sum();
        per_expert as usize * self.num_experts
    }

    pub fn has_experts(&self, layer: usize) -> bool {
        self.layers.get(layer).is_some_and(|l| l.is_some())
    }

    pub fn load(&self, (layer, e): Key) -> io::Result<Expert> {
        let s = self.layers[layer as usize]
            .ok_or_else(|| io::Error::other(format!("layer {layer} has no experts")))?;
        // ponytail: 3 reads per expert (gate, up, down). Repacking experts contiguously makes it one.
        let parts = s
            .iter()
            .map(|s| {
                let f = &self.files[s.shard];
                let (off, len) = (s.base + s.stride * e as u64, s.stride as usize);
                if self.direct {
                    f.read(off, len)
                } else {
                    f.map(off, len)
                }
            })
            .collect::<io::Result<_>>()?;
        Ok(Expert {
            #[cfg(target_os = "macos")]
            gpu: OnceLock::new(),
            key: (layer, e),
            parts,
            slices: s,
        })
    }
}

type Cell = Arc<OnceLock<Result<Arc<Expert>, String>>>;

/// An expert load in flight; `wait` returns the expert once its read finishes.
pub struct Pending(Cell);

impl Pending {
    pub fn wait(&self) -> io::Result<Arc<Expert>> {
        self.0.wait().clone().map_err(io::Error::other)
    }
}

struct Entry {
    cell: Cell,
    last_used: u64,
    /// 0 = normal; else the id of the sweep that loaded it.
    sweep: u64,
    /// Loaded ahead by a prefetch during a sweep and not used yet.
    waiting: bool,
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
}

/// Ends its sweep when dropped.
pub struct Sweep<'a>(&'a ExpertCache);

impl Drop for Sweep<'_> {
    fn drop(&mut self) {
        let mut inner = self.0.inner.lock().unwrap();
        inner.sweep = 0;
        // A sweep that ends early (error path) must not leave entries protected forever.
        for e in inner.map.values_mut() {
            e.waiting = false;
        }
    }
}

/// LRU cache of experts with a byte budget. Loads run on a dedicated I/O pool so
/// `prefetch` overlaps disk reads with compute.
pub struct ExpertCache {
    store: Arc<ExpertStore>,
    budget: u64,
    inner: Mutex<Inner>,
    pool: rayon::ThreadPool,
}

#[derive(Debug, Clone, Copy)]
pub struct Stats {
    pub hits: u64,
    pub misses: u64,
    pub loaded_bytes: u64,
    pub resident: usize,
}

impl ExpertCache {
    pub fn new(store: Arc<ExpertStore>, budget_bytes: usize, io_threads: usize) -> Self {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(io_threads)
            .thread_name(|i| format!("ts-io-{i}"))
            .build()
            .unwrap();
        Self {
            store,
            budget: budget_bytes as u64,
            inner: Mutex::default(),
            pool,
        }
    }

    /// Resize the cache to `budget_bytes`, before any expert is loaded.
    pub fn set_budget(&mut self, budget_bytes: usize) {
        self.budget = budget_bytes as u64;
    }

    /// Switch expert loads from file-backed mappings to uncached I/O, before
    /// any expert is loaded.
    pub fn set_direct(&mut self) {
        Arc::get_mut(&mut self.store)
            .expect("ExpertCache::set_direct must be called before any expert is loaded")
            .direct = true;
    }

    pub fn budget(&self) -> usize {
        self.budget as usize
    }

    /// Whether every expert of the model fits in the budget at once.
    pub fn holds_all(&self) -> bool {
        self.budget >= self.store.total_bytes() as u64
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
    /// waiting: a token waits only for experts not read yet. Each expert is
    /// locked in RAM once read (ADR 5); a failed read is retried on first use.
    pub fn prefetch_all(&mut self) {
        let layers: Vec<usize> = (0..self.store.layers.len())
            .filter(|&l| self.store.has_experts(l))
            .collect();
        self.budget = self.store.total_bytes() as u64;
        let all: Vec<usize> = (0..self.store.num_experts).collect();
        let cells: Vec<Cell> = layers
            .iter()
            .flat_map(|&l| self.request(l, &all, false))
            .collect();
        std::thread::spawn(move || {
            for c in cells {
                if let Ok(e) = c.wait() {
                    e.parts.iter().for_each(|p| {
                        p.lock();
                    });
                }
            }
        });
    }

    /// Hold every expert in memory, read now, so decoding never waits on the SSD.
    /// Returns whether the OS agreed to pin them in RAM.
    pub fn load_all(&mut self) -> io::Result<bool> {
        let layers: Vec<usize> = (0..self.store.layers.len())
            .filter(|&l| self.store.has_experts(l))
            .collect();
        self.budget = self.store.total_bytes() as u64;
        let all: Vec<usize> = (0..self.store.num_experts).collect();
        let cells: Vec<Cell> = layers
            .iter()
            .flat_map(|&l| self.request(l, &all, false))
            .collect();
        let mut locked = true;
        for c in cells {
            let e = c.wait().clone().map_err(io::Error::other)?;
            locked &= e.parts.iter().all(|p| p.lock());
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

    pub fn stats(&self) -> Stats {
        let i = self.inner.lock().unwrap();
        Stats {
            hits: i.hits,
            misses: i.misses,
            loaded_bytes: i.loaded_bytes,
            resident: i.map.len(),
        }
    }

    /// Start loads for any of `ids` not already cached or in flight.
    fn request(&self, layer: usize, ids: &[usize], count: bool) -> Vec<Cell> {
        let mut inner = self.inner.lock().unwrap();
        inner.tick += 1;
        let tick = inner.tick;
        let cur = inner.sweep;
        let cells = ids
            .iter()
            .map(|&e| {
                let key = (layer as u16, e as u16);
                // A failed load is retried, not served from the cache.
                if let Some(ent) = inner.map.get_mut(&key)
                    && !matches!(ent.cell.get(), Some(Err(_)))
                {
                    ent.last_used = tick;
                    if count {
                        ent.waiting = false;
                    }
                    if ent.sweep != 0 && ent.sweep != cur {
                        ent.sweep = 0;
                    }
                    let cell = ent.cell.clone();
                    if count {
                        inner.hits += 1;
                    }
                    return cell;
                }
                if count {
                    inner.misses += 1;
                }
                inner.loaded_bytes += self.store.layer_expert_bytes(layer);
                let cell: Cell = Arc::default();
                self.insert(
                    &mut inner,
                    key,
                    Entry {
                        cell: cell.clone(),
                        last_used: tick,
                        sweep: cur,
                        waiting: cur != 0 && !count,
                    },
                );
                let (store, c) = (self.store.clone(), cell.clone());
                self.pool.spawn(move || {
                    // A panic must still fill the cell, or its waiters hang.
                    let r =
                        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| store.load(key)))
                            .unwrap_or_else(|_| Err(io::Error::other("expert load panicked")));
                    let _ = c.set(r.map(Arc::new).map_err(|e| e.to_string()));
                });
                cell
            })
            .collect();
        self.evict(&mut inner, tick);
        cells
    }

    /// Add or replace the entry of `key`.
    fn insert(&self, inner: &mut Inner, key: Key, entry: Entry) {
        if inner.map.insert(key, entry).is_none() {
            inner.bytes += self.store.layer_expert_bytes(key.0 as usize);
        }
    }

    fn remove(&self, inner: &mut Inner, key: Key) {
        if inner.map.remove(&key).is_some() {
            inner.bytes -= self.store.layer_expert_bytes(key.0 as usize);
        }
    }

    /// Evict finished entries not used at `tick`. During a sweep, its own loads
    /// go first, newest first, so the older working set survives; entries
    /// prefetched but not yet used are kept so a prefetched layer is not evicted
    /// before use. With no sweep this is plain LRU.
    // ponytail: O(n) scan per eviction over ~2k entries; a linked LRU if profiles show it.
    fn evict(&self, inner: &mut Inner, tick: u64) {
        while inner.bytes > self.budget {
            let ok = |e: &Entry| e.last_used < tick && e.cell.get().is_some() && !e.waiting;
            let victim = inner
                .map
                .iter()
                .filter(|(_, e)| ok(e) && e.sweep != 0)
                .max_by_key(|(_, e)| e.last_used)
                .or_else(|| {
                    inner
                        .map
                        .iter()
                        .filter(|(_, e)| ok(e))
                        .min_by_key(|(_, e)| e.last_used)
                })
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
                waiting: false,
            },
        );
        self.evict(&mut inner, tick);
    }

    /// Warm the cache without waiting (e.g. the next layer's predicted experts).
    pub fn prefetch(&self, layer: usize, ids: &[usize]) {
        if self.store.has_experts(layer) {
            self.request(layer, ids, false);
        }
    }

    /// `f` of each of `rows` (`row_bytes` each, from `base` in file `shard`),
    /// read uncached in parallel on the I/O pool. For big tables outside the
    /// experts, which through mmap would fill the page cache.
    pub fn read_rows<T: Send>(
        &self,
        shard: usize,
        base: u64,
        row_bytes: usize,
        rows: &[usize],
        f: impl Fn(&[u8]) -> T + Sync,
    ) -> io::Result<Vec<T>> {
        let file = &self.store.files[shard];
        self.pool.install(|| {
            rows.par_iter()
                .map(|&r| Ok(f(&file.read(base + (r * row_bytes) as u64, row_bytes)?)))
                .collect()
        })
    }

    /// Start fetching experts for one layer without waiting for them to finish.
    pub fn get_pending(&self, layer: usize, ids: &[usize]) -> Vec<Pending> {
        self.request(layer, ids, true)
            .into_iter()
            .map(Pending)
            .collect()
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
            files: vec![DirectFile::open(&path).unwrap()],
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
    /// are copied, and the CPU's go up for later. Same bits wherever each ran.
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
        let Some(g) = Cuda::new(store.expert_bytes, None, 0) else {
            eprintln!("no CUDA GPU; skipped");
            return;
        };
        let g = std::sync::Arc::new(g);
        let xb = g.upload(&x);
        // Room for a third of them: the rest are misses again and again.
        g.test_slots(n, 8);
        for step in 0..200 {
            let l = step % layers;
            let tokens = if step % 2 == 0 { 1 } else { t };
            let mut ids: Vec<usize> = (0..4).map(|_| rand() as usize % n).collect();
            ids.sort_unstable();
            ids.dedup();
            let mut users: Vec<Vec<usize>> = ids
                .iter()
                .map(|_| (0..1 + rand() as usize % tokens).collect())
                .collect();
            let cpu = g.plan_experts(l, &mut ids, &mut users, true);
            let y = g
                .experts(l, &ids, &cache, &users, xb.ptr(), Glu::SwiGlu, None, cpu)
                .unwrap()
                .expect("run on the GPU");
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
            assert!(same, "step {step}, {cpu} of {} on the CPU", ids.len());
        }
        g.test_full(0);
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
            files: vec![DirectFile::open(&path).unwrap()],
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
