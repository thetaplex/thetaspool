//! The matrix kernels, chosen by timing them on this GPU the first time a
//! weight type is used (ADR 50): no list of vendors or models. One shape for
//! one token and one for more, and the rates that say when a product is faster
//! on the CPU than a submission is.

use super::{Kind, State, TYPES, Vulkan, pipeline};
use crate::gguf::GgmlType;
use crate::model::timed;
use crate::quant::QMatrix;
use ash::vk;
use std::sync::OnceLock;
use std::time::Instant;

/// A matrix pipeline and its shape (matvec.comp).
#[derive(Clone, Copy)]
pub(super) struct Kernel {
    pub pipeline: vk::Pipeline,
    pub lanes: u32,
    pub tile: u32,
    /// Tokens a workgroup takes.
    pub nt: usize,
}

impl Kernel {
    /// Threads across for a matrix of `rows`.
    pub fn threads(self, rows: usize) -> usize {
        rows.div_ceil(self.tile as usize) * self.lanes as usize
    }
}

/// One weight type's kernels, for one token and for more, with the seconds a
/// byte of weights and token takes here and on the CPU.
#[derive(Clone, Copy)]
pub(super) struct Tuned {
    pub kernels: [Kernel; 2],
    gpu: [f64; 2],
    cpu: [f64; 2],
}

/// The (lanes, tile) shapes timed for one token and for more.
const SHAPES: [&[(u32, u32)]; 2] = [
    &[(1, 1), (4, 1), (16, 1)],
    &[(1, 1), (1, 4), (4, 4), (16, 4)],
];
/// Tokens whose rows the timing run for more than one token picks from: more
/// than a GPU's cache holds.
const POOL: usize = 512;
/// How many of them each matrix takes, as experts do: uneven, not multiples of
/// a workgroup's tokens, from all over.
const USERS: [usize; MATRICES] = [29, 67, 165, 379];
/// The timed matrices: together more than a CPU's inner caches hold.
const MATRICES: usize = 4;
const ROWS: usize = 1024;
const COLS: usize = 2048;

/// The seconds of the fastest of 3 runs of `f`, after one more to warm up.
pub(super) fn best(mut f: impl FnMut() -> Option<()>) -> Option<f64> {
    f()?;
    (0..3).try_fold(f64::MAX, |best, _| {
        let t = Instant::now();
        f()?;
        Some(best.min(t.elapsed().as_secs_f64()))
    })
}

/// Bytes that are ordinary numbers in every weight type.
fn weights() -> &'static [u8] {
    static DATA: OnceLock<Vec<u8>> = OnceLock::new();
    // Q8_0's 34 bytes for 32 weights are the most a type here takes.
    DATA.get_or_init(|| vec![0x3c; MATRICES * ROWS * COLS / 32 * 34])
}

impl Vulkan {
    /// Type `ty`'s kernels, timed on the first call. Not to be called with
    /// `st` locked until then.
    pub(super) fn tuned(&self, ty: GgmlType) -> Option<&Tuned> {
        let i = TYPES.iter().position(|t| t.0 == ty)?;
        self.tuned[i]
            .get_or_init(|| self.tune(i).inspect_err(|e| eprintln!("vulkan: {e}")).ok())
            .as_ref()
    }

    /// Whether `bytes` of weights of the types `of`, times `tokens` tokens, are
    /// done sooner in one submission than on the CPU.
    pub(super) fn faster(&self, of: &[(GgmlType, usize)], tokens: usize) -> bool {
        if self.single {
            return true;
        }
        let class = usize::from(tokens > 1);
        let (mut gpu, mut cpu) = (self.latency(), 0.0);
        for &(ty, bytes) in of {
            let Some(t) = self.tuned(ty) else {
                return false;
            };
            gpu += (bytes * tokens) as f64 * t.gpu[class];
            cpu += (bytes * tokens) as f64 * t.cpu[class];
        }
        gpu < cpu
    }

    /// Seconds an empty submission and its wait take.
    pub(super) fn latency(&self) -> f64 {
        *self.latency.get_or_init(|| {
            let _st = self.st.lock().unwrap();
            let empty = || self.submit(|_| ()).and_then(|()| self.wait()).ok();
            let s = best(empty).unwrap_or(f64::MAX);
            if std::env::var_os("THETASPOOL_PROFILE").is_some() {
                eprintln!("vulkan: an empty submission takes {:.3} ms", s * 1e3);
            }
            s
        })
    }

    fn kernel_of(
        &self,
        type_: usize,
        (lanes, tile): (u32, u32),
        one: bool,
    ) -> Result<Kernel, String> {
        // A tile takes 4 tokens at once, so it keeps all 8.
        let nt = if one && tile == 1 { 1 } else { super::NT };
        let spv = TYPES[type_].1;
        let pipeline = pipeline(&self.device, self.layout, spv, &[lanes, tile, nt as u32])?;
        Ok(Kernel {
            pipeline,
            lanes,
            tile,
            nt,
        })
    }

    fn tune(&self, type_: usize) -> Result<Tuned, String> {
        let ty = TYPES[type_].0;
        // Tests time nothing: one shape, the forced one or the first.
        if self.single {
            let shape = |class: usize| self.forced[class].unwrap_or(SHAPES[class][0]);
            return Ok(Tuned {
                kernels: [
                    self.kernel_of(type_, shape(0), true)?,
                    self.kernel_of(type_, shape(1), false)?,
                ],
                gpu: [0.0; 2],
                cpu: [0.0; 2],
            });
        }
        let (be, bb) = ty.block().ok_or("no blocks")?;
        let size = ROWS * COLS / be * bb;
        let datas = weights().chunks(size).take(MATRICES);
        let ms: Vec<QMatrix> = datas.map(|d| QMatrix::new(ty, ROWS, COLS, d)).collect();
        let latency = self.latency();
        let mut st = self.st.lock().unwrap();
        let st: &mut State = &mut st;
        let mut bufs = vec![];
        let timing = (|| {
            for m in &ms {
                let bytes = (m.data.len() + super::PAD).next_multiple_of(16);
                let b = self.alloc(bytes, Kind::Local).map_err(|e| e.to_string())?;
                bufs.push(b);
                let b = &bufs[bufs.len() - 1];
                self.fill(b, m.data).map_err(|e| e.to_string())?;
            }
            let sets: Vec<_> = bufs.iter().map(|b| b.set).collect();
            let mut kernels = [None; 2];
            let (mut gpu, mut cpu) = ([0.0; 2], [0.0; 2]);
            for class in 0..2 {
                // One token: the matrices times it. More: each times its own
                // rows of the pool, as the experts of a prompt.
                let xs = vec![vec![0.5f32; COLS]; [1, POOL][class]];
                let users: Vec<Vec<u32>> = USERS
                    .iter()
                    .enumerate()
                    .map(|(m, &n)| (0..n).map(|i| ((i * 131 + m * 7) % POOL) as u32).collect())
                    .collect();
                let users = (class == 1).then_some(users.as_slice());
                // Matrix and token pairs: on the CPU 16 tokens stand for more.
                let cpu_xs = &xs[..[1, 16][class]];
                let pairs = users.map_or(MATRICES, |u| u.iter().map(Vec::len).sum());
                let amount = (size * pairs) as f64;
                let shapes = match &self.forced[class] {
                    Some(s) => std::slice::from_ref(s),
                    None => SHAPES[class],
                };
                let mut fastest: Option<(f64, Kernel)> = None;
                for &shape in shapes {
                    let k = self.kernel_of(type_, shape, class == 0)?;
                    let time = best(|| {
                        let jobs: Vec<_> = sets.iter().map(|&s| (k, s)).collect();
                        self.products(st, &ms, &jobs, &xs, users).map(drop)
                    });
                    match (time, fastest) {
                        (Some(t), Some((least, _))) if t < least => {
                            let old = fastest.replace((t, k)).expect("just seen").1;
                            unsafe { self.device.destroy_pipeline(old.pipeline, None) };
                        }
                        (Some(t), None) => fastest = Some((t, k)),
                        _ => unsafe { self.device.destroy_pipeline(k.pipeline, None) },
                    }
                }
                let (time, k) = fastest.ok_or("no matrix kernel ran")?;
                kernels[class] = Some(k);
                gpu[class] = (time - latency).max(time / 10.0) / amount;
                let on_cpu = best(|| {
                    for m in &ms {
                        std::hint::black_box(m.matmul(cpu_xs));
                    }
                    Some(())
                });
                cpu[class] =
                    on_cpu.expect("the CPU runs it") / (MATRICES * size * cpu_xs.len()) as f64;
            }
            let [Some(one), Some(many)] = kernels else {
                unreachable!("both classes were timed")
            };
            Ok::<_, String>(Tuned {
                kernels: [one, many],
                gpu,
                cpu,
            })
        })();
        for b in bufs {
            self.free(b);
        }
        let t = timing?;
        if std::env::var_os("THETASPOOL_PROFILE").is_some() {
            for (class, k) in t.kernels.iter().enumerate() {
                eprintln!(
                    "vulkan: {ty:?}, {}: lanes {} tile {}, {:.1} GB/s, CPU {:.1} GB/s",
                    ["1 token", "more tokens"][class],
                    k.lanes,
                    k.tile,
                    1e-9 / t.gpu[class],
                    1e-9 / t.cpu[class],
                );
            }
        }
        timed(". vk tuned", || ());
        Ok(t)
    }
}
