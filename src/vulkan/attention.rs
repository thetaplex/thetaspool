//! Attention on the GPU (ADR 50). The CPU's f16 keys and values stay the
//! sequence state; the GPU holds a copy of each layer's and takes the new rows
//! with every submission.

use super::tune::best;
use super::{Buf, Kind, NONE, State, Vulkan, pipeline, spv};
use crate::kv::Half;
use crate::model::attend::{Heads, Keys, attend};
use crate::model::timed;
use ash::vk;

/// The (FETCH, BLOCKS) shapes of attention.comp.
pub(super) const SHAPES: [(u32, u32); 6] = [(0, 1), (1, 1), (2, 1), (0, 4), (1, 4), (2, 4)];
/// Queries of the timing runs, one and more, and the positions before them.
/// More: enough to keep a GPU's cores busy, or its rate would look low.
const QUERIES: [usize; 2] = [1, 256];
const BEFORE: usize = 1024;

/// The attention pipeline for a head size, with the seconds a query value and
/// key take here and on the CPU, for one query and for more.
#[derive(Clone, Copy)]
pub(super) struct Tuned {
    pub pipeline: vk::Pipeline,
    gpu: [f64; 2],
    cpu: [f64; 2],
}

/// Query values times keys of `t` queries of `width` values from `pos`, with
/// the causal mask and `window`.
fn work(t: usize, width: usize, pos: usize, window: usize) -> f64 {
    let keys = pos + t / 2 + 1;
    let keys = if window > 0 { keys.min(window) } else { keys };
    (t * width * keys) as f64
}

/// A layer's keys and values in the GPU's memory.
pub(super) struct Mirror {
    pub(super) buf: Buf,
    /// Positions `buf` holds: keys from 0, values from `cap` rows on.
    cap: usize,
    /// What `buf` holds, to tell whether a sequence still starts with it: keys
    /// and values in turn, row by row.
    /// ponytail: a second copy in RAM; hashes per block if long contexts matter.
    held: [Vec<u16>; 2],
    /// The cache it was copied from.
    from: usize,
}

/// One attention call's cache and heads.
pub(crate) struct Attention<'a> {
    pub layer: usize,
    /// Keys and values of every position, the queries' own included.
    pub k: &'a [Half],
    pub v: &'a [Half],
    /// Position of the first query.
    pub pos: usize,
    pub nh: usize,
    pub nkv: usize,
    pub hd: usize,
    pub window: usize,
    pub sinks: Option<&'a [f32]>,
    pub scale: f32,
}

fn bits(x: &[Half]) -> &[u16] {
    // SAFETY: a `Half` is a `u16` by another name.
    unsafe { std::slice::from_raw_parts(x.as_ptr().cast(), x.len()) }
}

/// How many of the first `pos` rows of `w` values a mirror made from `from`
/// still shares with `now`.
fn shared_rows(held: &[Vec<u16>; 2], from: usize, now: [&[u16]; 2], pos: usize, w: usize) -> usize {
    let have = held[0].len() / w;
    let row = |i: usize| (0..2).all(|s| held[s][i * w..(i + 1) * w] == now[s][i * w..(i + 1) * w]);
    // A reply's next token, or a rewind, of the sequence the mirror follows:
    // two rows tell. Anything else is compared row by row.
    if now[0].as_ptr() as usize == from && pos <= have && pos > 0 && row(pos - 1) && row(pos / 2) {
        return pos;
    }
    (0..have.min(pos))
        .find(|&i| !row(i))
        .unwrap_or(have.min(pos))
}

impl Vulkan {
    /// Each row of `q` (`nh` heads of `hd`) attending causally; None when it
    /// cannot run here or the CPU is faster.
    pub(crate) fn attention(&self, a: &Attention, q: &[Vec<f32>]) -> Option<Vec<Vec<f32>>> {
        let t = q.len();
        if t == 0 || ![16, 32, 64, 128, 256].contains(&a.hd) || !self.takes(t) {
            return None;
        }
        let tuned = self.attention_tuned(a.hd)?;
        if !self.single {
            let class = usize::from(t > 1);
            let work = work(t, a.nh * a.hd, a.pos, a.window);
            if self.latency() + work * tuned.gpu[class] >= work * tuned.cpu[class] {
                return None;
            }
        }
        let mut st = self.st.lock().unwrap();
        timed(". vk attention", || {
            self.attention_run(&mut st, a, q, tuned.pipeline)
        })
    }

    /// One submission of [`Self::attention`] by `pipeline`.
    fn attention_run(
        &self,
        st: &mut State,
        a: &Attention,
        q: &[Vec<f32>],
        pipeline: vk::Pipeline,
    ) -> Option<Vec<Vec<f32>>> {
        let (t, w) = (q.len(), a.nkv * a.hd);
        let rows = a.pos + t;
        let (k, v) = (bits(a.k), bits(a.v));
        assert_eq!((k.len(), v.len()), (rows * w, rows * w));
        let width = a.nh * a.hd;
        let qn = t * width;
        let sinks = a.sinks.map_or(0, <[f32]>::len);
        let words = 2 * qn + sinks;
        if words * 4 > self.max_range {
            return None;
        }
        let mut mirror = self.mirror(st, a.layer, rows, w)?;
        let from = shared_rows(&mirror.held, mirror.from, [k, v], a.pos, w);
        let new = (rows - from) * w * 2;
        let upload = qn * 4 + sinks * 4 + 2 * new;
        let out = (|| {
            let (up, _, upp) = self.grow(&mut st.up, upload, Kind::Up)?;
            let (work, set, _) = self.grow(&mut st.work, words * 4, Kind::Local)?;
            let (down, _, downp) = self.grow(&mut st.down, qn * 4, Kind::Down)?;
            let mut at = upp;
            let mut put = |bytes: *const u8, len: usize| unsafe {
                std::ptr::copy_nonoverlapping(bytes, at, len);
                at = at.add(len);
            };
            for q in q {
                assert_eq!(q.len(), width);
                put(q.as_ptr().cast(), width * 4);
            }
            if let Some(s) = a.sinks {
                put(s.as_ptr().cast(), sinks * 4);
            }
            let direct = self.mapped(&mirror.buf);
            for (side, x) in [k, v].into_iter().enumerate() {
                let tail = &x[from * w..];
                if direct {
                    let to = (side * mirror.cap + from) * w * 2;
                    let tail_bytes = tail.as_ptr().cast::<u8>();
                    unsafe {
                        std::ptr::copy_nonoverlapping(tail_bytes, mirror.buf.ptr.add(to), new);
                    }
                } else {
                    put(tail.as_ptr().cast(), new);
                }
            }
            let push = [
                0,
                (qn + sinks) as u32,
                if sinks > 0 { qn as u32 } else { NONE },
                a.nh as u32,
                a.nkv as u32,
                a.pos as u32,
                a.window as u32,
                a.scale.to_bits(),
                (mirror.cap * w / 2) as u32,
            ];
            let done = self
                .submit(|_| {
                    let input = (qn + sinks) * 4;
                    self.copy(up, 0, work, 0, input);
                    if !direct {
                        for side in 0..2 {
                            let to = (side * mirror.cap + from) * w * 2;
                            self.copy(up, input + side * new, mirror.buf.buf, to, new);
                        }
                    }
                    self.barrier();
                    self.bind(0, mirror.buf.set);
                    self.bind(1, set);
                    self.dispatch(pipeline, &push, a.nh * 64, t);
                    self.barrier();
                    self.copy(work, (qn + sinks) * 4, down, 0, qn * 4);
                })
                .and_then(|()| self.wait());
            if let Err(e) = done {
                eprintln!("vulkan: {e}; running this attention on the CPU");
                return None;
            }
            let y = unsafe { std::slice::from_raw_parts(downp.cast::<f32>(), qn) };
            Some(y.chunks(width).map(<[f32]>::to_vec).collect::<Vec<_>>())
        })();
        if out.is_some() {
            for (held, x) in mirror.held.iter_mut().zip([k, v]) {
                held.truncate(from * w);
                held.extend_from_slice(&x[from * w..]);
            }
            mirror.from = k.as_ptr() as usize;
        } else {
            mirror.held = Default::default();
        }
        st.mirrors.insert(a.layer, mirror);
        out
    }

    /// Layer `layer`'s mirror, taken out of `st`, with room for `rows`
    /// positions of `w` values; None when the budget has none.
    fn mirror(&self, st: &mut State, layer: usize, rows: usize, w: usize) -> Option<Mirror> {
        let old = st.mirrors.remove(&layer);
        if let Some(m) = old {
            if m.cap >= rows && m.buf.size >= 4 * m.cap * w {
                return Some(m);
            }
            st.weight_bytes -= m.buf.size;
            self.free(m.buf);
        }
        let cap = rows.next_power_of_two().max(1024);
        let size = 4 * cap * w;
        if size > self.max_range || st.weight_bytes + st.slots.bytes() + size > self.budget {
            return None;
        }
        let buf = self.alloc(size, Kind::Local).ok()?;
        st.weight_bytes += size;
        Some(Mirror {
            buf,
            cap,
            held: Default::default(),
            from: 0,
        })
    }

    /// The pipeline for head size `hd`, timed on the first call. A failure is
    /// kept too, so that it is not timed again.
    fn attention_tuned(&self, hd: usize) -> Option<Tuned> {
        if let Some(t) = self.st.lock().unwrap().attention.iter().find(|t| t.0 == hd) {
            return t.1;
        }
        let tuned = self.tune_attention(hd);
        self.st.lock().unwrap().attention.push((hd, tuned));
        tuned
    }

    fn tune_attention(&self, hd: usize) -> Option<Tuned> {
        // Before the lock, which timing it takes too.
        let latency = if self.single { 0.0 } else { self.latency() };
        let mut st = self.st.lock().unwrap();
        let st = &mut *st;
        let make = |(fetch, blocks): (u32, u32)| {
            let constants = [hd as u32, fetch, blocks];
            pipeline(&self.device, self.layout, spv!("attention"), &constants)
                .inspect_err(|e| eprintln!("vulkan: {e}"))
                .ok()
        };
        let mut tuned = Tuned {
            pipeline: vk::Pipeline::null(),
            gpu: [0.0; 2],
            cpu: [0.0; 2],
        };
        // Tests time nothing: the forced shape or the first.
        if self.single {
            tuned.pipeline = make(self.attention_shape.unwrap_or(SHAPES[0]))?;
            return Some(tuned);
        }
        // gpt-oss's 8 query heads a key head, fewer of both.
        let heads = (2, 4, hd);
        let mut chosen = (0, 0);
        let mut least = f64::MAX;
        for shape in SHAPES {
            if self.attention_shape.is_some_and(|s| s != shape) {
                continue;
            }
            let p = make(shape)?;
            match self.attention_time(st, heads, QUERIES[1], BEFORE, 0, p) {
                Some(time) if time < least => {
                    if tuned.pipeline != vk::Pipeline::null() {
                        unsafe { self.device.destroy_pipeline(tuned.pipeline, None) };
                    }
                    (tuned.pipeline, chosen, least) = (p, shape, time);
                }
                _ => unsafe { self.device.destroy_pipeline(p, None) },
            }
        }
        if tuned.pipeline == vk::Pipeline::null() {
            return None;
        }
        let (nkv, group, _) = heads;
        for (class, t) in QUERIES.into_iter().enumerate() {
            let time = self.attention_time(st, heads, t, BEFORE, 0, tuned.pipeline)?;
            let amount = work(t, nkv * group * hd, BEFORE, 0);
            tuned.gpu[class] = (time - latency).max(time / 10.0) / amount;
            let kv = vec![Half(0x3400); (BEFORE + t) * nkv * hd];
            let q = vec![vec![0.01f32; nkv * group * hd]; t];
            let q: Vec<&[f32]> = q.iter().map(Vec::as_slice).collect();
            let keys: Vec<Keys> = (BEFORE..BEFORE + t).map(|p| Keys::Span(0, p + 1)).collect();
            let heads = Heads {
                nkv,
                group,
                hd,
                scale: 0.1,
            };
            let on_cpu = best(|| {
                let kv = crate::kv::KvRef::Half(&kv);
                std::hint::black_box(attend(heads, &q, kv, kv, &keys, None, None));
                Some(())
            });
            tuned.cpu[class] = on_cpu.expect("the CPU runs it") / amount;
        }
        if std::env::var_os("THETASPOOL_PROFILE").is_some() {
            for (class, what) in ["1 token", "more tokens"].into_iter().enumerate() {
                eprintln!(
                    "vulkan: attention of head size {hd}, {what}: fetch {} blocks {}, {:.1} GMAC/s, CPU {:.1} GMAC/s",
                    chosen.0,
                    chosen.1,
                    2e-9 / tuned.gpu[class],
                    2e-9 / tuned.cpu[class],
                );
            }
        }
        Some(tuned)
    }

    /// The seconds `t` queries at position `pos` take, keys and values already
    /// on the GPU.
    fn attention_time(
        &self,
        st: &mut State,
        (nkv, group, hd): (usize, usize, usize),
        t: usize,
        pos: usize,
        window: usize,
        pipeline: vk::Pipeline,
    ) -> Option<f64> {
        let kv = vec![Half(0x3400); (pos + t) * nkv * hd];
        let q = vec![vec![0.01f32; nkv * group * hd]; t];
        // A layer of its own, whose mirror goes again.
        let job = Attention {
            layer: usize::MAX,
            k: &kv,
            v: &kv,
            pos,
            nh: nkv * group,
            nkv,
            hd,
            window,
            sinks: None,
            scale: 0.1,
        };
        let time = best(|| self.attention_run(st, &job, &q, pipeline).map(drop));
        if let Some(m) = st.mirrors.remove(&usize::MAX) {
            st.weight_bytes -= m.buf.size;
            self.free(m.buf);
        }
        time
    }

    /// Seconds `t` queries at `pos` take over gpt-oss-like heads (8 of keys,
    /// 64 of queries, 64 wide) by `shape`; for `examples/vkbench.rs`.
    #[doc(hidden)]
    pub fn bench_attention(
        &mut self,
        shape: (u32, u32),
        t: usize,
        pos: usize,
        window: usize,
    ) -> Option<f64> {
        self.force_attention(shape);
        let p = self.attention_tuned(64)?.pipeline;
        let mut st = self.st.lock().unwrap();
        self.attention_time(&mut st, (8, 8, 64), t, pos, window, p)
    }

    /// Attention by `shape` from now on, for tests and benchmarks.
    fn force_attention(&mut self, shape: (u32, u32)) {
        self.attention_shape = Some(shape);
        for (_, t) in self.st.get_mut().unwrap().attention.drain(..) {
            if let Some(t) = t {
                unsafe { self.device.destroy_pipeline(t.pipeline, None) };
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The timing outside tests leaves no mirror behind. Skipped (passes)
    /// without a Vulkan device.
    #[test]
    fn attention_is_timed_once() {
        let Some(v) = Vulkan::new() else {
            eprintln!("no Vulkan device, skipping");
            return;
        };
        let bytes = v.st.lock().unwrap().weight_bytes;
        let t = v.attention_tuned(64).expect("a shape");
        assert_eq!(v.attention_tuned(64).map(|t| t.pipeline), Some(t.pipeline));
        assert!(t.gpu.iter().chain(&t.cpu).all(|&s| s > 0.0));
        let st = v.st.lock().unwrap();
        assert!(st.mirrors.is_empty() && st.weight_bytes == bytes);
    }

    #[test]
    fn a_mirror_keeps_only_the_shared_start() {
        let w = 2;
        let k: Vec<u16> = (0..8).collect();
        let held = [k.clone(), k.clone()];
        let from = k.as_ptr() as usize;
        // The next token and a rewind of the same cache.
        assert_eq!(shared_rows(&held, from, [&k, &k], 4, w), 4);
        assert_eq!(shared_rows(&held, from, [&k, &k], 2, w), 2);
        // Another sequence that parts at row 2, and rows the mirror lacks.
        let mut other = k.clone();
        other[5] = 99;
        other.extend([1, 2]);
        assert_eq!(shared_rows(&held, from, [&other, &other], 5, w), 2);
        assert_eq!(shared_rows(&held, 0, [&k, &k], 4, w), 4);
        assert_eq!(shared_rows(&Default::default(), 0, [&k, &k], 4, w), 0);
    }

    /// The shader against the CPU's attention: windows, sinks, grouped heads,
    /// a prompt then single tokens, a rewind and another sequence. Skipped
    /// (passes) without a Vulkan device.
    #[test]
    fn attention_matches_cpu() {
        use crate::kv::Kv;
        let Some(mut v) = Vulkan::with_shape(1, 1) else {
            eprintln!("no Vulkan device, skipping");
            return;
        };
        let value = |i: usize| ((i * 2654435761) % 1000) as f32 / 250.0 - 2.0;
        for shape in SHAPES {
            v.force_attention(shape);
            for (layer, (nkv, group, hd, window)) in [
                (2, 4, 16, 0),
                (1, 8, 64, 0),
                (2, 2, 32, 100),
                (1, 1, 256, 0),
            ]
            .into_iter()
            .enumerate()
            {
                let nh = nkv * group;
                let sinks: Vec<f32> = (0..nh).map(|h| value(h) + 1.0).collect();
                for sinks in [None, Some(sinks.as_slice())] {
                    // Two sequences; the first is rewound and resumed.
                    let mut kc = [Kv::Half(vec![]), Kv::Half(vec![])];
                    let mut vc = [Kv::Half(vec![]), Kv::Half(vec![])];
                    let steps = [
                        (0, 0, 70),
                        (0, 70, 1),
                        (0, 71, 1),
                        (0, 68, 2),
                        (1, 0, 300),
                        (0, 70, 1),
                    ];
                    for (seq, pos, t) in steps {
                        let (kc, vc) = (&mut kc[seq], &mut vc[seq]);
                        kc.truncate(pos * nkv * hd);
                        vc.truncate(pos * nkv * hd);
                        let row = |p: usize, salt: usize| -> Vec<f32> {
                            (0..nkv * hd)
                                .map(|d| value(salt + seq * 7919 + p * 131 + d))
                                .collect()
                        };
                        for p in pos..pos + t {
                            kc.extend_from_slice(&row(p, 1));
                            vc.extend_from_slice(&row(p, 2));
                        }
                        let q: Vec<Vec<f32>> = (0..t)
                            .map(|i| (0..nh * hd).map(|d| value(i * 997 + d + pos)).collect())
                            .collect();
                        let (crate::kv::KvRef::Half(k), crate::kv::KvRef::Half(val)) =
                            (kc.view(), vc.view())
                        else {
                            unreachable!()
                        };
                        let job = Attention {
                            layer,
                            k,
                            v: val,
                            pos,
                            nh,
                            nkv,
                            hd,
                            window,
                            sinks,
                            scale: 0.25,
                        };
                        let got = v.attention(&job, &q).expect("vulkan attention");
                        let keys: Vec<Keys> = (pos..pos + t)
                            .map(|p| {
                                let lo = if window > 0 {
                                    (p + 1).saturating_sub(window)
                                } else {
                                    0
                                };
                                Keys::Span(lo, p + 1)
                            })
                            .collect();
                        let heads = Heads {
                            nkv,
                            group,
                            hd,
                            scale: 0.25,
                        };
                        let qs: Vec<&[f32]> = q.iter().map(Vec::as_slice).collect();
                        let want = attend(heads, &qs, kc.view(), vc.view(), &keys, sinks, None);
                        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                            for (d, (g, w)) in g.iter().zip(w).enumerate() {
                                assert!(
                                    (g - w).abs() < 2e-3,
                                    "{nkv}x{group}x{hd} seq {seq} pos {pos} token {i} at {d}: {g} vs {w}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}
