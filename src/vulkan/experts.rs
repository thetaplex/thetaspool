//! Routed experts on the GPU (ADR 50): a cache of expert weights in the GPU's
//! memory, and one submission for all the experts of a layer, with their
//! activation and each token's weighted sum in the shaders.
//!
//! Experts are copied in as they are first used and stay. A slot is given to
//! another expert only when its own has been idle for several passes over the
//! layers: replacing the least recently used one would, with layers visited in
//! order, copy every expert each time once the model does not fit. An expert
//! without a slot runs on the CPU while the GPU computes the others.

use super::{Buf, Kind, NONE, PAD, State, Vulkan};
use crate::experts::ExpertCache;
use crate::gguf::GgmlType;
use crate::model::ops::{Act, expert_on};
use crate::model::{tally, timed};
use ash::vk;
use rayon::prelude::*;
use std::collections::HashMap;
use std::io;

/// Most bytes of one allocation of expert slots, and of one staging copy:
/// small enough to stay under every driver's largest allocation, large enough
/// for few allocations (64 for 16 GB).
const CHUNK: usize = 256 << 20;
/// A slot may be given away after this many layers' calls without a use.
const IDLE_PASSES: u64 = 4;

/// (layer, expert).
type Key = (u32, u32);

#[derive(Default)]
pub(super) struct Slots {
    chunks: Vec<Buf>,
    /// Bytes of a slot, the largest expert of the model; 0 before `plan`.
    size: usize,
    per_chunk: usize,
    /// Most slots the budget holds, and slots allocated so far.
    most: usize,
    allocated: usize,
    free: Vec<usize>,
    /// The expert's slot and the call that last used it.
    map: HashMap<Key, (usize, u64)>,
    calls: u64,
    idle: u64,
}

impl Slots {
    pub(super) fn bytes(&self) -> usize {
        self.allocated * self.size
    }

    pub(super) fn drain(&mut self) -> std::vec::Drain<'_, Buf> {
        self.chunks.drain(..)
    }
}

/// The experts of one layer, for some tokens.
pub(crate) struct Moe<'a> {
    pub layer: usize,
    /// The experts some token routed to.
    pub ids: &'a [usize],
    /// Per expert of `ids`: its (token, weight) pairs.
    pub users: &'a [Vec<(usize, f32)>],
    /// The tokens' inputs.
    pub xs: &'a [Vec<f32>],
    pub act: Act,
    /// The layer's gate, up and down biases, expert after expert. Copied to the
    /// GPU on first use.
    pub bias: Option<[&'a [f32]; 3]>,
}

/// A layer's matrices: gate, up and down as (type, rows, cols), with where
/// each starts in a slot.
struct Shapes {
    ty: [GgmlType; 3],
    rows: [usize; 3],
    cols: [usize; 3],
    bytes: [usize; 3],
    at: [usize; 3],
    size: usize,
}

impl Shapes {
    fn of(cache: &ExpertCache, layer: usize) -> Option<Self> {
        let s = cache.shapes(layer)?;
        let (ty, rows, cols) = (s.map(|s| s.0), s.map(|s| s.1), s.map(|s| s.2));
        let bytes = s.map(|(ty, rows, cols)| {
            let (be, bb) = ty.block().expect("a supported type");
            rows * cols / be * bb
        });
        let mut size = 0;
        let at = bytes.map(|b| {
            let at = size;
            size += (b + PAD).next_multiple_of(16);
            at
        });
        Some(Self {
            ty,
            rows,
            cols,
            bytes,
            at,
            size,
        })
    }

    fn row_bytes(&self, p: usize) -> usize {
        self.bytes[p] / self.rows[p]
    }
}

impl Vulkan {
    /// Set the expert slots: their size from the experts of the first
    /// `layers` layers, their number from what the budget leaves after the
    /// `trunk` bytes of the other weights. A larger expert, as in an MTP
    /// block, stays on the CPU.
    /// ponytail: one slot size; size classes if a model's layers differ much.
    pub(crate) fn plan(&self, cache: &ExpertCache, layers: usize, trunk: usize) {
        let size = (0..layers)
            .filter_map(|l| Shapes::of(cache, l))
            .map(|s| s.size)
            .max()
            .unwrap_or(0);
        let mut st = self.st.lock().unwrap();
        let s = &mut st.slots;
        if size == 0 || size > self.max_range {
            return;
        }
        s.size = size;
        s.per_chunk = (CHUNK.min(self.max_range) / size).max(1);
        s.most = self.budget.saturating_sub(trunk) / size;
        s.idle = IDLE_PASSES * layers as u64;
        if std::env::var_os("THETASPOOL_PROFILE").is_some() {
            eprintln!(
                "vulkan: {} expert slots of {:.1} MB, all experts {:.1} GB, trunk {:.1} GB",
                s.most,
                size as f64 / 1e6,
                cache.total_bytes() as f64 / 1e9,
                trunk as f64 / 1e9,
            );
        }
    }

    /// Run one-token work here too, with at most `slots` expert slots,
    /// buffers of at most `range` bytes and, if `staged`, every weight copied
    /// through a staging buffer, for tests.
    pub(crate) fn force(&mut self, slots: usize, range: usize, staged: bool) {
        self.single = true;
        self.staged = staged;
        self.max_range = self.max_range.min(range);
        let s = &mut self.st.get_mut().unwrap().slots;
        s.most = s.most.min(slots);
    }

    /// Experts held in the GPU's memory.
    pub(crate) fn held_experts(&self) -> usize {
        self.st.lock().unwrap().slots.map.len()
    }

    /// Whether [`Self::experts`] takes a pass of `tokens` tokens in `layer`.
    pub(crate) fn takes_experts(&self, cache: &ExpertCache, layer: usize, tokens: usize) -> bool {
        let Some(s) = Shapes::of(cache, layer) else {
            return false;
        };
        // Kernels first: timing one takes the state's lock.
        let kernels = self.takes(tokens)
            && (0..3).all(|p| {
                self.kernel(s.ty[p], s.cols[p], s.bytes[p], tokens)
                    .is_some()
            });
        let st = self.st.lock().unwrap();
        kernels && st.slots.most > 0 && s.size <= st.slots.size
    }

    /// Each token's weighted sum of its experts' outputs. Experts that are not
    /// on the GPU, and all of them if it fails, are computed on the CPU. Only
    /// after [`Self::takes_experts`].
    pub(crate) fn experts(&self, job: &Moe, cache: &ExpertCache) -> io::Result<Vec<Vec<f32>>> {
        let s = Shapes::of(cache, job.layer).expect("a layer with experts");
        let (t, ff, d) = (job.xs.len(), s.rows[0], s.rows[2]);
        let total: usize = job.users.iter().map(Vec::len).sum();
        // The work buffer of a long batch may pass the largest buffer a shader
        // can see: run it in halves.
        let words = t * (2 * d + 2) + total * (2 * ff + d + 4);
        if words * 4 > self.max_range && t > 1 {
            let half = t / 2;
            let mut out = vec![];
            for (from, to) in [(0, half), (half, t)] {
                let (mut ids, mut users) = (vec![], vec![]);
                for (&e, us) in job.ids.iter().zip(job.users) {
                    let us: Vec<_> = us
                        .iter()
                        .filter(|u| (from..to).contains(&u.0))
                        .map(|&(r, w)| (r - from, w))
                        .collect();
                    if !us.is_empty() {
                        ids.push(e);
                        users.push(us);
                    }
                }
                let part = Moe {
                    ids: &ids,
                    users: &users,
                    xs: &job.xs[from..to],
                    ..*job
                };
                out.extend(self.experts(&part, cache)?);
            }
            return Ok(out);
        }

        let mut st = self.st.lock().unwrap();
        let st = &mut *st;
        let (mut gpu, mut cpu) = self.place(st, job, cache, &s)?;
        let mut out = None;
        let mut started = false;
        // Without room for its biases, a layer stays on the CPU.
        let biases = match job.bias {
            Some(b) => self.biases(st, job.layer, b),
            None => None,
        };
        if !gpu.is_empty()
            && words * 4 <= self.max_range
            && (job.bias.is_none() || biases.is_some())
        {
            match timed(". vk submit", || self.start(st, job, &s, &gpu, biases)) {
                Ok(at) => (out, started) = (Some(at), true),
                Err(e) => eprintln!("vulkan: {e}; running these experts on the CPU"),
            }
        }
        if !started {
            cpu.extend(gpu.drain(..).map(|g| g.0));
        }
        let sent = std::time::Instant::now();
        // On the CPU while the GPU works.
        let theirs = timed(". vk cpu experts", || self.on_cpu(job, cache, &cpu));
        let mut sums = vec![vec![0.0f32; d]; t];
        if let Some(out) = out {
            let since = std::time::Instant::now();
            if let Err(e) = timed(". vk wait", || self.wait()) {
                return Err(io::Error::other(format!("vulkan: {e}")));
            }
            // One line a layer of a prompt, to see which layers and which
            // pass are slow.
            if t > 1 && std::env::var_os("THETASPOOL_PROFILE").is_some() {
                let gpu_time = self.stamped_ms();
                eprintln!(
                    "vulkan: {:.1} s: layer {}: {t} tokens, {} experts here and {} on the CPU, GPU {} ms, done {:.1} ms after the submission, waited {:.1} ms",
                    self.opened.elapsed().as_secs_f64(),
                    job.layer,
                    gpu.len(),
                    cpu.len(),
                    gpu_time.map_or("?".into(), |ms| format!("{ms:.1}")),
                    sent.elapsed().as_secs_f64() * 1e3,
                    since.elapsed().as_secs_f64() * 1e3
                );
            }
            let p = st.down.as_ref().expect("read back").ptr.cast::<f32>();
            let y = unsafe { std::slice::from_raw_parts(p, out) };
            for (sum, y) in sums.iter_mut().zip(y.chunks(d)) {
                sum.copy_from_slice(y);
            }
        }
        for (&i, ys) in cpu.iter().zip(theirs?) {
            for (&(row, w), y) in job.users[i].iter().zip(ys) {
                sums[row].iter_mut().zip(y).for_each(|(s, y)| *s += y * w);
            }
        }
        Ok(sums)
    }

    /// The experts `ids[i]` for `i` in `which`, per user, on the CPU.
    fn on_cpu(
        &self,
        job: &Moe,
        cache: &ExpertCache,
        which: &[usize],
    ) -> io::Result<Vec<Vec<Vec<f32>>>> {
        if which.is_empty() {
            return Ok(vec![]);
        }
        tally(". vk on cpu", 0.0, which.len() as u64);
        let ids: Vec<usize> = which.iter().map(|&i| job.ids[i]).collect();
        cache
            .get_pending(job.layer, &ids)
            .par_iter()
            .zip(which)
            .map(|(p, &i)| {
                let ex = p.wait()?;
                let xe: Vec<&[f32]> = job.users[i]
                    .iter()
                    .map(|u| job.xs[u.0].as_slice())
                    .collect();
                Ok(expert_on(
                    &ex,
                    &xe,
                    job.act,
                    job.bias.map(|b| (b, job.ids[i])),
                ))
            })
            .collect()
    }

    /// The descriptor set of the biases of `layer` in the GPU's memory: gate,
    /// up, then down, each expert after expert.
    fn biases(&self, st: &mut State, layer: usize, b: [&[f32]; 3]) -> Option<vk::DescriptorSet> {
        if !st.biases.contains_key(&layer) {
            let bytes: Vec<u8> = b
                .iter()
                .flat_map(|b| b.iter().flat_map(|v| v.to_le_bytes()))
                .collect();
            let buf = self.upload(st, &bytes);
            st.biases.insert(layer, buf);
        }
        st.biases[&layer].as_ref().map(|b| b.set)
    }

    /// Give each expert a slot, copying in those that are new: (index in
    /// `ids`, slot) of those on the GPU, and the indices of the others.
    #[allow(clippy::type_complexity)]
    fn place(
        &self,
        st: &mut State,
        job: &Moe,
        cache: &ExpertCache,
        s: &Shapes,
    ) -> io::Result<(Vec<(usize, usize)>, Vec<usize>)> {
        let other = st.weight_bytes;
        let slots = &mut st.slots;
        slots.calls += 1;
        let now = slots.calls;
        let (mut gpu, mut cpu, mut new) = (vec![], vec![], vec![]);
        let key = |i: usize| (job.layer as u32, job.ids[i] as u32);
        // Held ones first, so that none of them is taken for a new one.
        let mut missing = vec![];
        for i in 0..job.ids.len() {
            match slots.map.get_mut(&key(i)) {
                Some(e) => {
                    e.1 = now;
                    gpu.push((i, e.0));
                }
                None => missing.push(i),
            }
        }
        tally(". vk hit", 0.0, gpu.len() as u64);
        for i in missing {
            match self.slot(slots, other) {
                Some(slot) => new.push((i, slot)),
                None => cpu.push(i),
            }
        }
        if new.is_empty() {
            return Ok((gpu, cpu));
        }
        tally(". vk miss", 0.0, new.len() as u64);
        let ids: Vec<usize> = new.iter().map(|n| job.ids[n.0]).collect();
        let loaded = timed(". vk expert read", || cache.get(job.layer, &ids));
        let loaded = loaded.inspect_err(|_| slots.free.extend(new.iter().map(|n| n.1)))?;
        let copied = timed(". vk upload", || {
            // In parts of what one staging buffer holds.
            let per = (CHUNK / s.size).max(1);
            for (new, loaded) in new.chunks(per).zip(loaded.chunks(per)) {
                let mapped = self.mapped(&slots.chunks[0]);
                let (staging, _, sp) = if mapped {
                    Default::default()
                } else {
                    self.grow(&mut st.up, new.len() * s.size, Kind::Up)
                        .ok_or(vk::Result::ERROR_OUT_OF_HOST_MEMORY)?
                };
                let mut regions = vec![];
                for (n, (&(_, slot), ex)) in new.iter().zip(loaded).enumerate() {
                    let chunk = &slots.chunks[slot / slots.per_chunk];
                    let at = slot % slots.per_chunk * slots.size;
                    let to = if mapped {
                        unsafe { chunk.ptr.add(at) }
                    } else {
                        regions.push((chunk.buf, n * s.size, at));
                        unsafe { sp.add(n * s.size) }
                    };
                    for p in 0..3 {
                        let data = ex.proj(p).data;
                        assert_eq!(data.len(), s.bytes[p], "an expert of another shape");
                        unsafe {
                            let to = to.add(s.at[p]);
                            std::ptr::copy_nonoverlapping(data.as_ptr(), to, data.len());
                        }
                    }
                }
                if !mapped {
                    self.submit(|_| {
                        for &(chunk, from, at) in &regions {
                            self.copy(staging, from, chunk, at, s.size);
                        }
                    })?;
                    self.wait()?;
                }
            }
            Ok::<_, vk::Result>(())
        });
        tally(
            ". vk upload MB",
            0.0,
            (new.len() * s.bytes.iter().sum::<usize>()) as u64 >> 20,
        );
        match copied {
            Ok(()) => {
                for &(i, slot) in &new {
                    slots.map.insert(key(i), (slot, now));
                }
                gpu.extend(new);
            }
            Err(e) => {
                eprintln!("vulkan: copying experts: {e}");
                slots.free.extend(new.iter().map(|n| n.1));
                cpu.extend(new.iter().map(|n| n.0));
            }
        }
        Ok((gpu, cpu))
    }

    /// A free slot: one not used yet, a new one while the budget and `other`
    /// weights allow, or that of the longest idle expert.
    fn slot(&self, s: &mut Slots, other: usize) -> Option<usize> {
        if let Some(slot) = s.free.pop() {
            return Some(slot);
        }
        let room = (s.most - s.allocated.min(s.most))
            .min(self.budget.saturating_sub(other + s.bytes()) / s.size);
        if room > 0 {
            // Every chunk but the last is whole, so a slot's number gives its
            // chunk.
            let n = s.per_chunk.min(room);
            if s.allocated.is_multiple_of(s.per_chunk)
                && let Ok(chunk) = self.alloc(n * s.size, Kind::Local)
            {
                s.chunks.push(chunk);
                s.free.extend((s.allocated + 1..s.allocated + n).rev());
                s.allocated += n;
                return Some(s.allocated - n);
            }
            // No more memory, whatever the budget says.
            s.most = s.allocated;
        }
        let (&key, &(slot, used)) = s.map.iter().min_by_key(|e| (e.1.1, *e.0))?;
        (s.calls - used > s.idle).then(|| {
            s.map.remove(&key);
            slot
        })
    }

    /// Submit the experts `gpu`, (index in `ids`, slot), of `job`; returns the
    /// floats of the sums to read back.
    fn start(
        &self,
        st: &mut State,
        job: &Moe,
        s: &Shapes,
        gpu: &[(usize, usize)],
        biases: Option<vk::DescriptorSet>,
    ) -> Result<usize, vk::Result> {
        let (t, ff, d) = (job.xs.len(), s.rows[0], s.rows[2]);
        let users: usize = gpu.iter().map(|&(i, _)| job.users[i].len()).sum();
        // Word offsets in the work buffer: what is copied in, then the rest.
        let index = t * d;
        let table = index + users;
        let entries = table + 2 * t;
        // x rows for a product start at a multiple of 4.
        let g = (entries + 3 * users).next_multiple_of(4);
        let u = g + users * ff;
        let y = u + users * ff;
        let out = y + users * d;
        let words = out + t * d;
        let oom = vk::Result::ERROR_OUT_OF_DEVICE_MEMORY;
        let (up, _, upp) = self.grow(&mut st.up, g * 4, Kind::Up).ok_or(oom)?;
        let (work, set, _) = self.grow(&mut st.work, words * 4, Kind::Local).ok_or(oom)?;
        let (down, _, _) = self.grow(&mut st.down, t * d * 4, Kind::Down).ok_or(oom)?;

        let input = unsafe { std::slice::from_raw_parts_mut(upp.cast::<u32>(), g) };
        for (to, x) in input.chunks_mut(d).zip(job.xs) {
            assert_eq!(x.len(), s.cols[0]);
            to.iter_mut().zip(x).for_each(|(to, x)| *to = x.to_bits());
        }
        // Per token: (output row, weight, bias row).
        let mut mine: Vec<Vec<[u32; 3]>> = vec![vec![]; t];
        // The layer's experts, from the sizes of its bias tensors.
        let experts = job.bias.map_or(0, |b| b[0].len() / ff);
        let mut first = 0;
        for &(i, _) in gpu {
            let bd = match job.bias {
                Some(_) => (2 * experts * ff + job.ids[i] * d) as u32,
                None => NONE,
            };
            for &(row, w) in &job.users[i] {
                input[index + first] = row as u32;
                mine[row].push([(y + first * d) as u32, w.to_bits(), bd]);
                first += 1;
            }
        }
        let mut n = 0;
        for (tok, mine) in mine.iter().enumerate() {
            input[table + 2 * tok] = n as u32;
            input[table + 2 * tok + 1] = mine.len() as u32;
            for e in mine {
                input[entries + 3 * n..][..3].copy_from_slice(e);
                n += 1;
            }
        }

        let kernel = |p: usize, tokens: usize| {
            self.kernel(s.ty[p], s.cols[p], s.bytes[p], tokens)
                .expect("checked by takes_experts")
        };
        let slots = &st.slots;
        let weights = |slot: usize, p: usize| {
            let set = slots.chunks[slot / slots.per_chunk].set;
            (set, slot % slots.per_chunk * slots.size + s.at[p])
        };
        let none = NONE as usize;
        // Expert `n`'s product by matrix `p`.
        let product = |slot, p: usize, n_users: usize, x_off, idx_off, y_off| {
            let (w, at) = weights(slot, p);
            self.bind(0, w);
            let push = [
                at,
                s.rows[p],
                s.cols[p],
                s.row_bytes(p),
                n_users,
                x_off,
                idx_off,
                y_off,
                s.rows[p],
            ]
            .map(|v| v as u32);
            let kernel = kernel(p, n_users);
            self.dispatch(
                kernel.pipeline,
                &push,
                kernel.threads(s.rows[p]),
                n_users.div_ceil(kernel.nt),
            );
        };
        // Each expert with its users and the users before it.
        let each = || {
            gpu.iter().enumerate().scan(0, |first, (n, &(i, slot))| {
                let from = *first;
                *first += job.users[i].len();
                Some((n, slot, job.users[i].len(), from))
            })
        };
        let (kind, a, b) = match job.act {
            Act::SwiGlu => (0, 0.0, 0.0),
            Act::SwiGluOai { alpha, limit } => (1, alpha, limit),
            Act::Gelu => (2, 0.0, 0.0),
            Act::Situ { beta, linear } => (3, beta, linear),
        };
        self.submit(|_| {
            self.stamp(false);
            self.copy(up, 0, work, 0, g * 4);
            self.barrier();
            self.bind(1, set);
            for (_, slot, users, from) in each() {
                product(slot, 0, users, 0, index + from, g + from * ff);
                product(slot, 1, users, 0, index + from, u + from * ff);
            }
            self.barrier();
            // Bound even without biases: some set must be there.
            let biases = biases.unwrap_or(set);
            self.bind(0, biases);
            for (n, _, users, from) in each() {
                let (bg, bu) = match job.bias {
                    Some(_) => (job.ids[gpu[n].0] * ff, (experts + job.ids[gpu[n].0]) * ff),
                    None => (none, none),
                };
                let push = [
                    kind,
                    a.to_bits(),
                    b.to_bits(),
                    ff as u32,
                    (g + from * ff) as u32,
                    (u + from * ff) as u32,
                    bg as u32,
                    bu as u32,
                ];
                self.dispatch(self.act, &push, ff, users);
            }
            self.barrier();
            for (_, slot, users, from) in each() {
                product(slot, 2, users, g + from * ff, none, y + from * d);
            }
            self.barrier();
            self.bind(0, biases);
            let push = [d, table, entries, out].map(|v| v as u32);
            self.dispatch(self.sum, &push, d, t);
            self.barrier();
            self.copy(work, out * 4, down, 0, t * d * 4);
            self.stamp(true);
        })?;
        Ok(t * d)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// act.comp against [`Act::apply`], with arguments that overflow a tanh
    /// computed from exp. Skipped (passes) without a Vulkan device.
    #[test]
    fn activations_match_cpu_on_large_inputs() {
        let Some(v) = Vulkan::new() else {
            eprintln!("no Vulkan device, skipping");
            return;
        };
        let large = [-1e12f32, -1e4, -200.0, -20.0, -2.0, -0.5, 0.0];
        let large: Vec<f32> = large.iter().flat_map(|&v| [v, -v]).collect();
        let pairs: Vec<(f32, f32)> = large
            .iter()
            .flat_map(|&g| large.iter().map(move |&u| (g, u)))
            .collect();
        let ff = pairs.len();
        let up = v.alloc(8 * ff, Kind::Up).unwrap();
        let work = v.alloc(8 * ff, Kind::Local).unwrap();
        let down = v.alloc(4 * ff, Kind::Down).unwrap();
        let input = unsafe { std::slice::from_raw_parts_mut(up.ptr.cast::<f32>(), 2 * ff) };
        for (i, &(g, u)) in pairs.iter().enumerate() {
            (input[i], input[ff + i]) = (g, u);
        }
        let acts = [
            (0, Act::SwiGlu),
            (
                1,
                Act::SwiGluOai {
                    alpha: 1.702,
                    limit: 7.0,
                },
            ),
            (2, Act::Gelu),
            (
                3,
                Act::Situ {
                    beta: 0.5,
                    linear: 2.0,
                },
            ),
        ];
        for (kind, act) in acts {
            let (a, b) = match act {
                Act::SwiGluOai { alpha, limit } => (alpha, limit),
                Act::Situ { beta, linear } => (beta, linear),
                _ => (0.0, 0.0),
            };
            let push = [
                kind,
                a.to_bits(),
                b.to_bits(),
                ff as u32,
                0,
                ff as u32,
                NONE,
                NONE,
            ];
            v.submit(|_| {
                v.copy(up.buf, 0, work.buf, 0, 8 * ff);
                v.barrier();
                v.bind(0, work.set);
                v.bind(1, work.set);
                v.dispatch(v.act, &push, ff, 1);
                v.barrier();
                v.copy(work.buf, 0, down.buf, 0, 4 * ff);
            })
            .and_then(|()| v.wait())
            .unwrap();
            let got = unsafe { std::slice::from_raw_parts(down.ptr.cast::<f32>(), ff) };
            for (&(g, u), &got) in pairs.iter().zip(got) {
                let mut want = [g];
                act.apply(&mut want, &[u]);
                let want = want[0];
                assert!(
                    got == want || (got - want).abs() <= 1e-3 * want.abs() + 1e-6,
                    "kind {kind}, gate {g}, up {u}: {got} vs {want}"
                );
            }
        }
        [up, work, down].into_iter().for_each(|b| v.free(b));
    }
}
