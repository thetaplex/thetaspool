//! Metal (Apple GPU) backend for the matrix products.
//!
//! Weights are not copied: each matrix's pages (the mmapped trunk, or an expert
//! buffer from the expert cache) are wrapped in a no-copy Metal buffer, which
//! unified memory lets the GPU read in place. Activations live in shared
//! buffers that the CPU reads after a batch of GPU work completes.
//!
//! Talks to Metal through the Objective-C runtime (`objc2`'s `msg_send!`), so
//! no generated bindings are needed for the dozen calls used here.

use crate::experts::Expert;
use crate::gguf::GgmlType;
use crate::quant::QMatrix;
use objc2::encode::{Encode, Encoding, RefEncode};
use objc2::rc::Retained;
use objc2::runtime::{AnyClass, AnyObject};
use objc2::{msg_send, rc::autoreleasepool};
use std::collections::HashMap;
use std::ffi::{CStr, CString, c_void};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

type Id = Retained<AnyObject>;

#[link(name = "Metal", kind = "framework")]
unsafe extern "C" {
    fn MTLCreateSystemDefaultDevice() -> *mut AnyObject;
}
#[link(name = "Foundation", kind = "framework")]
unsafe extern "C" {}

#[repr(C)]
#[derive(Clone, Copy)]
struct MTLSize {
    width: usize,
    height: usize,
    depth: usize,
}
unsafe impl Encode for MTLSize {
    const ENCODING: Encoding =
        Encoding::Struct("?", &[usize::ENCODING, usize::ENCODING, usize::ENCODING]);
}

/// A nil block argument (no deallocator for no-copy buffers).
#[repr(transparent)]
struct NilBlock(*const c_void);
unsafe impl Encode for NilBlock {
    const ENCODING: Encoding = Encoding::Block;
}
unsafe impl RefEncode for NilBlock {
    const ENCODING_REF: Encoding = Encoding::Pointer(&Encoding::Block);
}

const PAGE: usize = 16384;

static GPU_BUSY: Mutex<(f64, u64)> = Mutex::new((0.0, 0));
static TRACE_TIMES: Mutex<std::collections::BTreeMap<String, (f64, u64)>> =
    Mutex::new(std::collections::BTreeMap::new());

/// GPU seconds and dispatch counts per kernel, under `THETASPOOL_GPU_TRACE`.
pub fn trace() -> Vec<(String, f64, u64)> {
    TRACE_TIMES
        .lock()
        .unwrap()
        .iter()
        .map(|(k, v)| (k.clone(), v.0, v.1))
        .collect()
}

/// Seconds the GPU spent running submitted work, and the number of submissions.
pub fn busy() -> (f64, u64) {
    *GPU_BUSY.lock().unwrap()
}
/// Batches of at least this many tokens use the tiled kernel.
const MMT_MIN: usize = 8;
/// Submitted command buffers a batch may have running before `flush` waits.
const MAX_IN_FLIGHT: usize = 2;
/// Rows per threadgroup of `mmt` and of 32-user `mmtid` tiles (128 for 16-user ones).
const MMT_ROWS: usize = 64;

fn nsstring(s: &str) -> Id {
    let c = CString::new(s).unwrap();
    let cls = AnyClass::get(c"NSString").unwrap();
    unsafe { msg_send![cls, stringWithUTF8String: c.as_ptr()] }
}

fn describe(err: *mut AnyObject) -> String {
    if err.is_null() {
        return "unknown error".into();
    }
    unsafe {
        let d: *mut AnyObject = msg_send![err, localizedDescription];
        let p: *const std::ffi::c_char = msg_send![d, UTF8String];
        CStr::from_ptr(p).to_string_lossy().into_owned()
    }
}

/// A shared (CPU- and GPU-visible) buffer. Clones share the memory, which
/// goes back to the GPU's pool when the last clone is dropped.
#[derive(Clone)]
pub struct Buf {
    id: Arc<Pooled>,
    ptr: *mut u8,
    bytes: usize,
}

/// Reused buffers: fresh Metal memory costs a page fault per page, which made
/// the kernel's zero-filling most of prompt processing.
#[derive(Default)]
struct Pool {
    /// Ready for reuse, by size class.
    free: HashMap<usize, Vec<Id>>,
    /// Dropped, but submitted work may still use them, with the number of
    /// command buffers committed when dropped: free once that many and one
    /// more have completed, if no other batch is open.
    pending: Vec<(usize, Id, u64)>,
    /// Command buffers committed and completed (in order) so far.
    committed: u64,
    completed: u64,
    /// CPU memory the GPU saw through no-copy buffers (see `Reclaim`), freed
    /// with `pending`.
    retired: Vec<crate::io::AlignedBuf>,
}
// Buffers are only handed between threads under the mutex.
unsafe impl Send for Pool {}

unsafe impl Send for Pooled {}
unsafe impl Sync for Pooled {}

struct Pooled {
    id: Id,
    class: usize,
    pool: Arc<Mutex<Pool>>,
}

impl Drop for Pooled {
    fn drop(&mut self) {
        let mut p = self.pool.lock().unwrap();
        let tag = p.committed;
        p.pending.push((self.class, self.id.clone(), tag));
    }
}
unsafe impl Send for Buf {}
unsafe impl Sync for Buf {}

impl Buf {
    /// The place `i` f32s into this buffer.
    pub fn at(&self, i: usize) -> Ref<'_> {
        Ref(&self.id.id, i * 4)
    }
    pub fn f32s(&self) -> &[f32] {
        unsafe { std::slice::from_raw_parts(self.ptr.cast(), self.bytes / 4) }
    }
    pub fn f32s_mut(&mut self) -> &mut [f32] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr.cast(), self.bytes / 4) }
    }
    pub fn u64s_mut(&mut self) -> &mut [u64] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr.cast(), self.bytes / 8) }
    }
    pub fn u32s_mut(&mut self) -> &mut [u32] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr.cast(), self.bytes / 4) }
    }
}

pub struct Gpu {
    device: Id,
    queue: Id,
    /// Few-token kernels, by type and tokens per threadgroup (1, 2, 4, 8).
    mv: HashMap<(GgmlType, usize), Id>,
    /// `mv` over several matrices (the routed experts), by type and tokens.
    mvid: HashMap<(GgmlType, usize), Id>,
    /// Tiled kernels for batches of tokens.
    mmt: HashMap<GgmlType, Id>,
    /// `mmt` over several matrices (the routed experts), by type and users per tile (16, 32).
    mmtid: HashMap<(GgmlType, usize), Id>,
    swiglu: Id,
    lib: Id,
    /// Other kernels by name, made on first use.
    pipes: Mutex<HashMap<&'static str, Id>>,
    /// No-copy buffers over long-lived weights (the mmapped model), by address.
    weights: Mutex<HashMap<(usize, usize), Wrapped>>,
    /// Small f32 tensors copied to the GPU, by name.
    consts: Mutex<HashMap<String, Wrapped>>,
    pool: Arc<Mutex<Pool>>,
    /// Batches not yet dropped.
    open: Arc<AtomicUsize>,
    /// The residency set on `queue`, and the experts in it: held here, so
    /// that no buffer of the set is freed while the set can be used.
    resident: OnceLock<(Id, Vec<Arc<Expert>>)>,
    /// `expert_tables` of each layer whose experts are all in the set.
    tables: Mutex<HashMap<usize, [Buf; 3]>>,
}
// Metal devices, queues and pipeline states are thread-safe.
unsafe impl Send for Gpu {}
unsafe impl Sync for Gpu {}

/// A place in a Metal buffer: the buffer and a byte offset.
#[derive(Clone, Copy)]
pub struct Ref<'a>(&'a AnyObject, usize);

impl Ref<'_> {
    /// Which buffer this is in (for hazard tracking).
    pub fn buffer(&self) -> usize {
        self.0 as *const AnyObject as usize
    }
}

/// An argument of `Batch::call`.
pub enum Arg<'a> {
    Buf(Ref<'a>),
    U32(u32),
    F32(f32),
}

impl<'a> From<Ref<'a>> for Arg<'a> {
    fn from(r: Ref<'a>) -> Self {
        Arg::Buf(r)
    }
}
impl From<u32> for Arg<'_> {
    fn from(v: u32) -> Self {
        Arg::U32(v)
    }
}
impl From<usize> for Arg<'_> {
    fn from(v: usize) -> Self {
        Arg::U32(v as u32)
    }
}
impl From<f32> for Arg<'_> {
    fn from(v: f32) -> Self {
        Arg::F32(v)
    }
}

/// Frees memory a no-copy buffer covered only once submitted work is done.
#[derive(Clone)]
pub struct Reclaim(Arc<Mutex<Pool>>);

impl Reclaim {
    /// Free `b` at the next point no submitted work can still use it.
    pub fn later(&self, b: crate::io::AlignedBuf) {
        let mut p = self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        p.retired.push(b);
    }
}

/// A matrix's bytes as a Metal buffer and offset.
pub struct Wrapped(
    Id,
    usize,
    /// The buffer is in the queue's residency set (`Gpu::keep_resident`).
    AtomicBool,
);
impl Clone for Wrapped {
    fn clone(&self) -> Self {
        let resident = AtomicBool::new(self.resident());
        Wrapped(self.0.clone(), self.1, resident)
    }
}
unsafe impl Send for Wrapped {}
unsafe impl Sync for Wrapped {}

impl Wrapped {
    fn new(id: Id, offset: usize) -> Self {
        Wrapped(id, offset, AtomicBool::new(false))
    }

    fn resident(&self) -> bool {
        self.2.load(Ordering::Acquire)
    }

    /// The place `i` f32s into the wrapped data.
    pub fn at(&self, i: usize) -> Ref<'_> {
        Ref(&self.0, self.1 + i * 4)
    }

    /// The place `i` f16s into the wrapped data.
    pub fn half(&self, i: usize) -> Ref<'_> {
        Ref(&self.0, self.1 + i * 2)
    }

    /// The GPU address of the wrapped data.
    pub fn address(&self) -> u64 {
        let base: u64 = unsafe { msg_send![&self.0, gpuAddress] };
        base + self.1 as u64
    }
}

/// Values per lane piece in `mv`/`mvid` (`PIECE` in kernels.metal).
fn piece(ty: GgmlType) -> usize {
    if ty == GgmlType::Q4K { 64 } else { 32 }
}

/// Rows each lane group of `mv`/`mvid` computes (`MV_R` in kernels.metal).
fn mv_r(ty: GgmlType) -> usize {
    use GgmlType::*;
    match ty {
        MXFP4 => 4,
        F32 | F16 | BF16 | Q8_0 => 1,
        _ => 2,
    }
}

#[repr(C)]
#[derive(Default)]
struct MmArgs {
    rows: u32,
    cols: u32,
    row_bytes: u32,
    ntok: u32,
    x_stride: u32,
    use_idx: u32,
    has_bias: u32,
    glu: u32,
    alpha: f32,
    limit: f32,
    silu_rows: u32,
    silu_scale: f32,
    split: u32,
}

/// Extra work at the end of a few-token product (`mv`/`mvid` kernels, so at
/// most 8 tokens a matrix), which saves a dispatch and a barrier.
#[derive(Clone, Copy, Default)]
pub struct Epilogue<'a> {
    /// `y = act(W x + bias, W2 x + bias2)`: W2's bytes (for `matmul_id_tab`,
    /// its address table), bias2 (laid out as bias), and the activation.
    pub glu: Option<(Ref<'a>, Option<Ref<'a>>, Glu)>,
    /// Also `y2[t][r] = silu(y[t][r] * scale)` for `r < rows` (`matmul` only).
    pub silu: Option<(Ref<'a>, usize, f32)>,
}

/// Gated activations an `Epilogue` applies.
#[derive(Clone, Copy)]
pub enum Glu {
    SwiGlu,
    /// `gelu(g) * u` (Gemma 4).
    Gelu,
    /// gpt-oss: `min(g, limit) * sigmoid(alpha * min(g, limit)) * (clamp(u, ±limit) + 1)`.
    SwiGluOai {
        alpha: f32,
        limit: f32,
    },
}

impl Epilogue<'_> {
    fn args(&self, a: &mut MmArgs) {
        if let Some((_, _, act)) = self.glu {
            (a.glu, a.alpha, a.limit) = match act {
                Glu::SwiGlu => (1, 0.0, 0.0),
                Glu::SwiGluOai { alpha, limit } => (2, alpha, limit),
                Glu::Gelu => (3, 0.0, 0.0),
            };
        }
        if let Some((_, rows, scale)) = self.silu {
            (a.silu_rows, a.silu_scale) = (rows as u32, scale);
        }
    }
}

impl Gpu {
    /// The system's default GPU, or `None` where Metal is unavailable.
    pub fn new() -> Option<Self> {
        autoreleasepool(|_| unsafe {
            let device = Retained::from_raw(MTLCreateSystemDefaultDevice())?;
            // Without unified memory (Intel Macs with a discrete GPU) weights
            // would cross the bus every token: the CPU path is faster there.
            let unified: bool = msg_send![&device, hasUnifiedMemory];
            if !unified {
                return None;
            }
            let queue: Id = msg_send![&device, newCommandQueue];
            let src = nsstring(include_str!("kernels.metal"));
            let mut err: *mut AnyObject = std::ptr::null_mut();
            let opts: *mut AnyObject = std::ptr::null_mut();
            let lib: Option<Id> =
                msg_send![&device, newLibraryWithSource: &*src, options: opts, error: &mut err];
            let lib = lib.unwrap_or_else(|| panic!("Metal kernels: {}", describe(err)));
            let pipe = |name: &str| -> Id {
                let f: Option<Id> = msg_send![&lib, newFunctionWithName: &*nsstring(name)];
                let f = f.unwrap_or_else(|| panic!("no Metal kernel {name}"));
                let mut err: *mut AnyObject = std::ptr::null_mut();
                let p: Option<Id> =
                    msg_send![&device, newComputePipelineStateWithFunction: &*f, error: &mut err];
                p.unwrap_or_else(|| panic!("Metal pipeline {name}: {}", describe(err)))
            };
            use GgmlType::*;
            let types = [
                (F32, "f32"),
                (F16, "f16"),
                (BF16, "bf16"),
                (Q8_0, "q8_0"),
                (Q4K, "q4_k"),
                (IQ4NL, "iq4_nl"),
                (MXFP4, "mxfp4"),
                (Q4_0, "q4_0"),
                (Q5_0, "q5_0"),
                (Q6K, "q6_k"),
                (Q5K, "q5_k"),
            ];
            let kernels = |prefix: &str| -> HashMap<GgmlType, Id> {
                types
                    .iter()
                    .map(|&(t, n)| (t, pipe(&format!("{prefix}_{n}"))))
                    .collect()
            };
            let mmt = kernels("mmt");
            let mmtid = types
                .iter()
                .flat_map(|&(t, n)| [16, 32].map(|k| ((t, k), pipe(&format!("mmtid_{n}_{k}")))))
                .collect();
            let per_n = |prefix: &str| -> HashMap<(GgmlType, usize), Id> {
                types
                    .iter()
                    .flat_map(|&(t, n)| {
                        [1, 2, 3, 4, 8].map(|k| ((t, k), pipe(&format!("{prefix}_{n}_{k}"))))
                    })
                    .collect()
            };
            let (mv, mvid) = (per_n("mv"), per_n("mvid"));
            Some(Self {
                swiglu: pipe("swiglu"),
                pipes: Mutex::default(),
                device,
                queue,
                mv,
                mvid,
                mmt,
                mmtid,
                lib,
                weights: Mutex::default(),
                consts: Mutex::default(),
                pool: Arc::default(),
                open: Arc::default(),
                resident: OnceLock::new(),
                tables: Mutex::default(),
            })
        })
    }

    /// Put the buffers of `experts` in a residency set on the queue, so that
    /// later batches need not declare them one by one (`Batch::reads`, ADR
    /// 35). `bytes` is what the model keeps in memory: nothing is done when
    /// the device cannot keep that much resident, or has no residency sets
    /// (before macOS 15). Call it once, from one thread: the set is not
    /// thread-safe until it is on the queue. Returns whether it was done.
    pub fn keep_resident(&self, experts: Vec<Arc<Expert>>, bytes: u64) -> bool {
        let Some(class) = AnyClass::get(c"MTLResidencySetDescriptor") else {
            return false;
        };
        autoreleasepool(|_| unsafe {
            let max: u64 = msg_send![&self.device, recommendedMaxWorkingSetSize];
            let new = objc2::sel!(newResidencySetWithDescriptor:error:);
            let can: bool = msg_send![&self.device, respondsToSelector: new];
            if !can || bytes > max || self.resident.get().is_some() {
                return false;
            }
            let desc: Id = msg_send![class, new];
            let mut err: *mut AnyObject = std::ptr::null_mut();
            let set: Option<Id> = msg_send![&self.device,
                newResidencySetWithDescriptor: &*desc, error: &mut err];
            let Some(set) = set else {
                return false;
            };
            for e in &experts {
                for w in self.wrap_expert(e) {
                    let () = msg_send![&set, addAllocation: &*w.0];
                }
            }
            let () = msg_send![&set, commit];
            let () = msg_send![&set, requestResidency];
            let () = msg_send![&self.queue, addResidencySet: &*set];
            let (_, experts) = self.resident.get_or_init(|| (set, experts));
            // Last: from here on, batches skip `useResource` for these.
            for w in experts.iter().flat_map(|e| self.wrap_expert(e)) {
                w.2.store(true, Ordering::Release);
            }
            true
        })
    }

    /// The Metal buffers over an expert's matrices, made once.
    pub fn wrap_expert<'e>(&self, e: &'e Expert) -> &'e [Wrapped; 3] {
        e.gpu
            .get_or_init(|| [0, 1, 2].map(|i| self.wrap_matrix(&e.proj(i))))
    }

    /// The GPU addresses of the gate, up and down matrices of `ws`, all the
    /// experts of `layer`. Made once when they are all resident: the set
    /// holds them, so the addresses stay.
    pub fn expert_tables(&self, layer: usize, ws: &[&[Wrapped; 3]]) -> [Buf; 3] {
        if let Some(t) = self.tables.lock().unwrap().get(&layer) {
            return t.clone();
        }
        // Before the addresses: an expert that joins later is not cached.
        let resident = ws.iter().flat_map(|w| w.iter()).all(Wrapped::resident);
        let tabs = [0, 1, 2].map(|i| {
            let mut b = self.buf(ws.len() * 8);
            b.u64s_mut()
                .iter_mut()
                .zip(ws)
                .for_each(|(o, w)| *o = w[i].address());
            b
        });
        if resident {
            self.tables.lock().unwrap().insert(layer, tabs.clone());
        }
        tabs
    }

    fn pipe(&self, name: &'static str) -> Id {
        self.pipes
            .lock()
            .unwrap()
            .entry(name)
            .or_insert_with(|| {
                autoreleasepool(|_| unsafe {
                    let f: Option<Id> = msg_send![&self.lib, newFunctionWithName: &*nsstring(name)];
                    let f = f.unwrap_or_else(|| panic!("no Metal kernel {name}"));
                    let mut err: *mut AnyObject = std::ptr::null_mut();
                    let p: Option<Id> = msg_send![&self.device,
                        newComputePipelineStateWithFunction: &*f, error: &mut err];
                    p.unwrap_or_else(|| panic!("Metal pipeline {name}: {}", describe(err)))
                })
            })
            .clone()
    }

    /// Whether the GPU runs kernel `name` with `threads` threads a threadgroup.
    /// The limit depends on the GPU and on the kernel's size.
    pub fn allows(&self, name: &'static str, threads: usize) -> bool {
        threads <= max_threads(&self.pipe(name))
    }

    /// The memory the GPU can keep resident without slowing down
    /// (`recommendedMaxWorkingSetSize`), in bytes.
    pub fn recommended_working_set(&self) -> u64 {
        unsafe { msg_send![&self.device, recommendedMaxWorkingSetSize] }
    }

    /// Whether the GPU has a kernel for this matrix.
    pub fn supports(&self, m: &QMatrix) -> bool {
        self.fits(m.ty, m.cols)
    }

    /// Whether a `ty` matrix with rows of `cols` has a kernel.
    pub fn fits(&self, ty: GgmlType, cols: usize) -> bool {
        self.mmt.contains_key(&ty) && cols.is_multiple_of(32)
    }

    /// A shared buffer of at least `bytes` bytes, zeroed.
    pub fn buf(&self, bytes: usize) -> Buf {
        let (b, fresh) = self.alloc(bytes);
        if !fresh {
            // Callers may rely on zeroed memory, as from a new buffer.
            unsafe { b.ptr.write_bytes(0, b.bytes) };
        }
        b
    }

    /// `buf` without the zeroing: for one the GPU writes before anything reads it.
    pub fn buf_dirty(&self, bytes: usize) -> Buf {
        self.alloc(bytes).0
    }

    /// A buffer from the pool, or a new one (then true).
    fn alloc(&self, bytes: usize) -> (Buf, bool) {
        let bytes = bytes.max(16);
        // ponytail: power-of-two classes waste up to half; finer classes if memory matters.
        let class = bytes.next_power_of_two().max(4096);
        let reused = self
            .pool
            .lock()
            .unwrap()
            .free
            .get_mut(&class)
            .and_then(Vec::pop);
        let fresh = reused.is_none();
        let id = reused.unwrap_or_else(|| unsafe {
            msg_send![&self.device, newBufferWithLength: class, options: 0usize]
        });
        let ptr: *mut u8 = unsafe { msg_send![&id, contents] };
        let b = Buf {
            id: Arc::new(Pooled {
                id,
                class,
                pool: self.pool.clone(),
            }),
            ptr,
            bytes,
        };
        (b, fresh)
    }

    /// Rows of f32 packed one after another in a new buffer.
    pub fn upload(&self, rows: &[impl AsRef<[f32]>]) -> Buf {
        let n: usize = rows.iter().map(|r| r.as_ref().len()).sum();
        let mut b = self.buf(n * 4);
        let mut o = 0;
        let dst = b.f32s_mut();
        for r in rows {
            let r = r.as_ref();
            dst[o..o + r.len()].copy_from_slice(r);
            o += r.len();
        }
        b
    }

    /// A Metal buffer over `m`'s bytes, for a caller that keeps both alive
    /// together (an expert holds the wrap of its own buffers).
    pub fn wrap_matrix(&self, m: &QMatrix) -> Wrapped {
        let (id, off) = self.wrap(m.data);
        Wrapped::new(id, off)
    }

    /// Frees CPU memory wrapped by `wrap_bytes` once no GPU work can use it.
    pub fn reclaim(&self) -> Reclaim {
        Reclaim(self.pool.clone())
    }

    /// A Metal buffer over `data`, for a caller that keeps both alive together.
    pub fn wrap_bytes(&self, data: &[u8]) -> Wrapped {
        let (id, off) = self.wrap(data);
        Wrapped::new(id, off)
    }

    /// The GPU copy of a small tensor named `key`, made by `f` on first use.
    pub fn consts(&self, key: &str, f: impl FnOnce() -> Vec<f32>) -> Wrapped {
        if let Some(w) = self.consts.lock().unwrap().get(key) {
            return w.clone();
        }
        // Its own buffer, kept for good: never from or back to the pool.
        let v = f();
        let id: Id = unsafe {
            msg_send![&self.device, newBufferWithLength: (v.len() * 4).max(16), options: 0usize]
        };
        unsafe {
            let p: *mut f32 = msg_send![&id, contents];
            p.copy_from_nonoverlapping(v.as_ptr(), v.len());
        }
        let w = Wrapped::new(id, 0);
        self.consts
            .lock()
            .unwrap()
            .insert(key.to_string(), w.clone());
        w
    }

    /// The Metal buffer over a matrix of the mmapped model, made once and kept.
    pub fn weight(&self, m: &QMatrix) -> Wrapped {
        let key = (m.data.as_ptr() as usize, m.data.len());
        self.weights
            .lock()
            .unwrap()
            .entry(key)
            .or_insert_with(|| self.wrap_matrix(m))
            .clone()
    }

    /// A no-copy buffer over the pages holding `data`, and `data`'s offset in it.
    /// Metal wants whole pages from `mmap` or `vm_allocate`: `data` must lie in
    /// the mapped model or an `AlignedBuf`, never on the heap, where the
    /// rounded-out pages would cover other allocations.
    fn wrap(&self, data: &[u8]) -> (Id, usize) {
        let p = data.as_ptr() as usize;
        let base = p / PAGE * PAGE;
        let len = (p + data.len() - base).div_ceil(PAGE) * PAGE;
        let new = || -> Option<Id> {
            unsafe {
                msg_send![&self.device, newBufferWithBytesNoCopy: base as *mut c_void,
                    length: len, options: 0usize, deallocator: NilBlock(std::ptr::null())]
            }
        };
        // Refused while another thread pins pages of it: again with none able to.
        let id = new().or_else(|| {
            let _wiring = crate::io::wiring();
            new()
        });
        (
            id.unwrap_or_else(|| panic!("Metal: cannot wrap {len} bytes of weights")),
            p - base,
        )
    }

    pub fn batch(&self) -> Batch<'_> {
        // Read before the command buffer is made.
        let resident = self.resident.get().is_some();
        autoreleasepool(|_| unsafe {
            let cmd: Id = msg_send![&self.queue, commandBuffer];
            // Concurrent: dispatches may overlap unless separated by `barrier`.
            let enc: Id = msg_send![&cmd, computeCommandEncoderWithDispatchType: 1usize];
            self.open.fetch_add(1, Ordering::SeqCst);
            Batch {
                gpu: self,
                resident,
                cmd,
                enc,
                hold: vec![],
                sent: vec![],
                open: true,
            }
        })
    }

    /// `m` times each of `xs`, on the GPU, waiting for the result.
    pub fn matmul(&self, m: &QMatrix, xs: &[impl AsRef<[f32]>]) -> Vec<Vec<f32>> {
        let x = self.upload(xs);
        let y = self.buf(xs.len() * m.rows * 4);
        let mut b = self.batch();
        b.matmul(m, &self.weight(m), x.at(0), None, xs.len(), y.at(0));
        b.run();
        y.f32s()[..xs.len() * m.rows]
            .chunks(m.rows)
            .map(<[f32]>::to_vec)
            .collect()
    }
}

/// The most threads a threadgroup of `pipe` may have.
fn max_threads(pipe: &AnyObject) -> usize {
    unsafe { msg_send![pipe, maxTotalThreadsPerThreadgroup] }
}

/// GPU work recorded into one command buffer; `run` submits it and waits.
pub struct Batch<'g> {
    gpu: &'g Gpu,
    /// The residency set was on the queue when this batch began. An older
    /// batch still declares all it reads.
    resident: bool,
    cmd: Id,
    enc: Id,
    /// Memory the recorded work reads, held until it has run.
    hold: Vec<Box<dyn std::any::Any>>,
    /// Command buffers already submitted by `flush`, with what they hold.
    sent: Vec<(Id, Vec<Box<dyn std::any::Any>>)>,
    /// The encoder still needs `endEncoding`.
    open: bool,
}

impl Batch<'_> {
    fn set(&self, r: Ref, i: usize) {
        unsafe { msg_send![&self.enc, setBuffer: r.0, offset: r.1, atIndex: i] }
    }

    fn bytes<T>(&self, v: &T, i: usize) {
        unsafe {
            msg_send![&self.enc, setBytes: (v as *const T).cast::<c_void>(),
                length: size_of::<T>(), atIndex: i]
        }
    }

    fn dispatch(
        &mut self,
        label: impl Fn() -> String,
        pipe: &AnyObject,
        groups: [usize; 3],
        threads: usize,
    ) {
        // Metal does not report this without its validation layer: the kernel
        // then writes nothing, or wrong values.
        let max = max_threads(pipe);
        assert!(
            threads <= max,
            "Metal kernel {}: {threads} threads a threadgroup, the GPU allows {max}",
            label()
        );
        let g = MTLSize {
            width: groups[0],
            height: groups[1],
            depth: groups[2],
        };
        let t = MTLSize {
            width: threads,
            height: 1,
            depth: 1,
        };
        unsafe {
            let () = msg_send![&self.enc, setComputePipelineState: pipe];
            let () = msg_send![&self.enc, dispatchThreadgroups: g, threadsPerThreadgroup: t];
        }
        // THETASPOOL_GPU_TRACE: run each dispatch alone and total GPU time per label.
        static TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *TRACE.get_or_init(|| std::env::var_os("THETASPOOL_GPU_TRACE").is_some()) {
            let before = busy().0;
            self.sync();
            let dt = busy().0 - before;
            let mut tr = TRACE_TIMES.lock().unwrap();
            let e = tr.entry(label()).or_default();
            e.0 += dt;
            e.1 += 1;
        }
    }

    /// Keep `x` alive until this batch has run.
    pub fn keep(&mut self, x: Box<dyn std::any::Any>) {
        self.hold.push(x);
    }

    /// Wait for all earlier dispatches of this batch before later ones start.
    pub fn barrier(&mut self) {
        // MTLBarrierScopeBuffers
        unsafe { msg_send![&self.enc, memoryBarrierWithScope: 1usize] }
    }

    /// `y[t] = m x[t]` for `ntok` tokens, `w` being `m`'s bytes on the GPU.
    /// Token `t` reads `x` row `idx[t]` when `idx` (u32s) is given.
    pub fn matmul(
        &mut self,
        m: &QMatrix,
        w: &Wrapped,
        x: Ref,
        idx: Option<Ref>,
        ntok: usize,
        y: Ref,
    ) {
        self.matmul_ex(m, w, x, idx, ntok, y, None, Epilogue::default());
    }

    /// `matmul`, plus `bias` (`m.rows` f32s) on every row of `y`.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_bias(
        &mut self,
        m: &QMatrix,
        w: &Wrapped,
        x: Ref,
        idx: Option<Ref>,
        ntok: usize,
        y: Ref,
        bias: Option<Ref>,
    ) {
        self.matmul_ex(m, w, x, idx, ntok, y, bias, Epilogue::default());
    }

    /// `matmul_bias` with an epilogue (`ntok` at most 8 then).
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_ex(
        &mut self,
        m: &QMatrix,
        w: &Wrapped,
        x: Ref,
        idx: Option<Ref>,
        ntok: usize,
        y: Ref,
        bias: Option<Ref>,
        epi: Epilogue,
    ) {
        if ntok == 0 {
            return;
        }
        let mut args = MmArgs {
            rows: m.rows as u32,
            cols: m.cols as u32,
            row_bytes: m.row_bytes() as u32,
            ntok: ntok as u32,
            x_stride: m.cols as u32,
            use_idx: idx.is_some() as u32,
            has_bias: bias.is_some() as u32,
            ..Default::default()
        };
        epi.args(&mut args);
        self.set(w.at(0), 0);
        self.set(x, 1);
        self.set(y, 2);
        self.set(idx.unwrap_or(x), 3);
        self.bytes(&args, 4);
        self.set(bias.unwrap_or(x), 7);
        self.set(epi.glu.map_or(x, |g| g.0), 9);
        self.set(epi.glu.and_then(|g| g.1).unwrap_or(x), 10);
        self.set(epi.silu.map_or(x, |s| s.0), 11);
        if ntok >= MMT_MIN {
            assert!(
                epi.glu.is_none() && epi.silu.is_none(),
                "epilogue needs <= 8 tokens"
            );
            let gpu = self.gpu;
            self.dispatch(
                || format!("mmt {:?} {}x{}", m.ty, m.rows, m.cols),
                &gpu.mmt[&m.ty],
                [m.rows.div_ceil(MMT_ROWS), ntok.div_ceil(32), 1],
                128,
            );
        } else {
            let n = if ntok == 3 {
                3
            } else {
                ntok.next_power_of_two().min(8)
            };
            let pieces = m.cols / piece(m.ty);
            let lpr = pieces.next_power_of_two().clamp(1, 32);
            self.bytes(&(lpr as u32), 5);
            // Few long rows: let simdgroups share a row, for more threadgroups.
            let mut split = 1;
            let rpg = |sp: usize| (8 / sp) * (32 / lpr) * mv_r(m.ty);
            while lpr == 32
                && split < 8
                && m.rows.div_ceil(rpg(split)) < 128
                && pieces >= 32 * split
            {
                split *= 2;
            }
            if split > 1 {
                args.split = split as u32;
                self.bytes(&args, 4);
            }
            let rows_per_group = rpg(split);
            let gpu = self.gpu;
            self.dispatch(
                || format!("mv{n} {:?} {}x{}", m.ty, m.rows, m.cols),
                &gpu.mv[&(m.ty, n)],
                [m.rows.div_ceil(rows_per_group), ntok.div_ceil(n), 1],
                256,
            );
        }
    }

    /// `matmul` for several matrices of one shape (`m` gives type and shape;
    /// `ws` their bytes). Matrix `e` serves `counts[e]` consecutive users of
    /// `y` (rows), reading `x` row `idx[u]` (or `u`).
    pub fn matmul_id(
        &mut self,
        m: &QMatrix,
        ws: &[&Wrapped],
        counts: &[usize],
        x: Ref,
        idx: Option<Ref>,
        y: Ref,
    ) {
        self.matmul_id_bias(m, ws, counts, x, idx, y, None);
    }

    /// `matmul_id`, plus for matrix `e` row `bid[e]` of the bias table `bias`
    /// (`m.rows` f32s per row): `bias` is (table, bid as u32s).
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_id_bias(
        &mut self,
        m: &QMatrix,
        ws: &[&Wrapped],
        counts: &[usize],
        x: Ref,
        idx: Option<Ref>,
        y: Ref,
        bias: Option<(Ref, Ref)>,
    ) {
        let most = counts.iter().copied().max().unwrap_or(0);
        if most == 0 {
            return;
        }
        let tab = self.gpu.buf(ws.len() * 8);
        let mut off = self.gpu.buf((ws.len() + 1) * 4);
        {
            let t: &mut [u64] = unsafe { std::slice::from_raw_parts_mut(tab.ptr.cast(), ws.len()) };
            for (dst, w) in t.iter_mut().zip(ws) {
                *dst = w.address();
            }
            let o = off.u32s_mut();
            let mut acc = 0;
            for (i, &c) in counts.iter().enumerate() {
                o[i] = acc;
                acc += c as u32;
            }
            o[counts.len()] = acc;
        }
        for w in ws {
            self.reads(w);
        }
        if most > 8 {
            // Tiled: one threadgroup row per 16 or 32 users of a matrix,
            // whichever pads fewer users.
            let pad = |k: usize| counts.iter().map(|c| c.div_ceil(k) * k).sum::<usize>();
            let nt = if pad(16) < pad(32) { 16 } else { 32 };
            let tiles: Vec<[u32; 2]> = counts
                .iter()
                .enumerate()
                .flat_map(|(e, &c)| (0..c).step_by(nt).map(move |t| [e as u32, t as u32]))
                .collect();
            let mut tb = self.gpu.buf(tiles.len() * 8);
            tb.u32s_mut()
                .chunks_mut(2)
                .zip(&tiles)
                .for_each(|(o, t)| o.copy_from_slice(t));
            self.matmul_tiles(
                m,
                tab.at(0),
                off.at(0),
                tb.at(0),
                tiles.len(),
                nt,
                x,
                idx,
                y,
                bias,
            );
            self.hold.push(Box::new((tab, off, tb)));
            return;
        }
        let e = Epilogue::default();
        self.matmul_id_tab(m, tab.at(0), off.at(0), ws.len(), most, x, idx, y, bias, e);
        self.hold.push(Box::new((tab, off)));
    }

    /// The tiled `mmtid` products: threadgroup row `i` of `ntiles` takes the
    /// tile `tiles[i]` (u32 pairs: matrix, first user from `off[matrix]`) of
    /// `nt` (16 or 32) users; a matrix number of `u32::MAX` skips the row.
    /// Other arguments as for `matmul_id_tab`, without an epilogue.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_tiles(
        &mut self,
        m: &QMatrix,
        tab: Ref,
        off: Ref,
        tiles: Ref,
        ntiles: usize,
        nt: usize,
        x: Ref,
        idx: Option<Ref>,
        y: Ref,
        bias: Option<(Ref, Ref)>,
    ) {
        let args = MmArgs {
            rows: m.rows as u32,
            cols: m.cols as u32,
            row_bytes: m.row_bytes() as u32,
            x_stride: m.cols as u32,
            use_idx: idx.is_some() as u32,
            has_bias: bias.is_some() as u32,
            ..Default::default()
        };
        self.set(tab, 0);
        self.set(x, 1);
        self.set(y, 2);
        self.set(idx.unwrap_or(x), 3);
        self.bytes(&args, 4);
        self.set(tiles, 5);
        self.set(off, 6);
        self.set(bias.map_or(x, |b| b.0), 7);
        self.set(bias.map_or(x, |b| b.1), 8);
        let pipe = self.gpu.mmtid[&(m.ty, nt)].clone();
        let rows_per_group = MMT_ROWS * 32 / nt;
        self.dispatch(
            || format!("mmtid{nt} {:?} {}x{}", m.ty, m.rows, m.cols),
            &pipe,
            [m.rows.div_ceil(rows_per_group), ntiles, 1],
            128,
        );
    }

    /// Let this batch's kernels read `w` through its GPU address.
    pub fn reads(&mut self, w: &Wrapped) {
        if self.resident && w.resident() {
            return;
        }
        // MTLResourceUsageRead
        unsafe { msg_send![&self.enc, useResource: &*w.0, usage: 1usize] }
    }

    /// `matmul_id_bias` with the matrix address table `tab` (u64s) and user
    /// offsets `off` (u32s, `nmat + 1`) already on the GPU; at most `most`
    /// users per matrix. The caller makes the matrices readable (`reads`).
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_id_tab(
        &mut self,
        m: &QMatrix,
        tab: Ref,
        off: Ref,
        nmat: usize,
        most: usize,
        x: Ref,
        idx: Option<Ref>,
        y: Ref,
        bias: Option<(Ref, Ref)>,
        epi: Epilogue,
    ) {
        assert!((1..=8).contains(&most));
        assert!(epi.silu.is_none());
        let mut args = MmArgs {
            rows: m.rows as u32,
            cols: m.cols as u32,
            row_bytes: m.row_bytes() as u32,
            ntok: 0,
            x_stride: m.cols as u32,
            use_idx: idx.is_some() as u32,
            has_bias: bias.is_some() as u32,
            ..Default::default()
        };
        epi.args(&mut args);
        self.set(tab, 0);
        self.set(x, 1);
        self.set(y, 2);
        self.set(idx.unwrap_or(x), 3);
        self.bytes(&args, 4);
        self.set(off, 6);
        self.set(bias.map_or(x, |b| b.0), 7);
        self.set(bias.map_or(x, |b| b.1), 8);
        self.set(epi.glu.map_or(x, |g| g.0), 9);
        self.set(epi.glu.and_then(|g| g.1).unwrap_or(x), 10);
        let n = most.next_power_of_two();
        let lpr = (m.cols / piece(m.ty)).next_power_of_two().clamp(1, 32);
        self.bytes(&(lpr as u32), 5);
        let pipe = self.gpu.mvid[&(m.ty, n)].clone();
        let rows_per_group = 8 * (32 / lpr) * mv_r(m.ty);
        self.dispatch(
            || format!("mvid{n} {:?} {}x{}", m.ty, m.rows, m.cols),
            &pipe,
            [m.rows.div_ceil(rows_per_group), 1, nmat],
            256,
        );
    }

    /// Run kernel `name` with `args` at buffer indices 0.., on a grid of
    /// `groups` threadgroups of `threads` threads.
    pub fn call(&mut self, name: &'static str, args: &[Arg], groups: [usize; 3], threads: usize) {
        for (i, a) in args.iter().enumerate() {
            match a {
                Arg::Buf(r) => self.set(*r, i),
                Arg::U32(v) => self.bytes(v, i),
                Arg::F32(v) => self.bytes(v, i),
            }
        }
        let pipe = self.gpu.pipe(name);
        self.dispatch(|| name.to_string(), &pipe, groups, threads);
    }

    /// `g = silu(g) * u` over `n` values; offsets count f32s.
    pub fn swiglu(&mut self, g: Ref, u: Ref, n: usize) {
        if n == 0 {
            return;
        }
        self.set(g, 0);
        self.set(u, 1);
        self.bytes(&(n as u32), 2);
        let gpu = self.gpu;
        self.dispatch(
            || "swiglu".into(),
            &gpu.swiglu,
            [n.div_ceil(256), 1, 1],
            256,
        );
    }

    /// Submit and wait.
    pub fn run(mut self) {
        self.sync();
    }

    /// Submit what is recorded so far without waiting; recording continues
    /// in a fresh command buffer that the GPU runs after this one.
    pub fn flush(&mut self) {
        let next = self.gpu.batch();
        let mut old = std::mem::replace(self, next);
        unsafe {
            let () = msg_send![&old.enc, endEncoding];
            let () = msg_send![&old.cmd, commit];
        }
        old.open = false;
        self.sent = std::mem::take(&mut old.sent);
        self.sent
            .push((old.cmd.clone(), std::mem::take(&mut old.hold)));
        drop(old);
        self.gpu.pool.lock().unwrap().committed += 1;
        // Bound the work in flight, and with it the buffers it holds: wait
        // for the oldest command buffers past MAX_IN_FLIGHT.
        let excess = self.sent.len().saturating_sub(MAX_IN_FLIGHT);
        for (cmd, _) in &self.sent[..excess] {
            unsafe { msg_send![&**cmd, waitUntilCompleted] }
        }
        // Recycle what finished work held.
        let done = self
            .sent
            .iter()
            .take_while(|(cmd, _)| {
                // Completed (4) or failed (5); `finished` panics on failure.
                let st: usize = unsafe { msg_send![&**cmd, status] };
                st >= 4
            })
            .count();
        for (cmd, hold) in self.sent.drain(..done) {
            Self::finished(&cmd);
            drop(hold);
        }
        self.gpu.pool.lock().unwrap().completed += done as u64;
        self.recycle();
    }

    /// Account a completed command buffer's GPU time; panic if it failed.
    fn finished(cmd: &Id) {
        unsafe {
            let (t0, t1): (f64, f64) = (msg_send![cmd, GPUStartTime], msg_send![cmd, GPUEndTime]);
            let mut busy = GPU_BUSY.lock().unwrap();
            busy.0 += t1 - t0;
            busy.1 += 1;
            drop(busy);
            let status: usize = msg_send![cmd, status];
            if status != 4 {
                // MTLCommandBufferStatusCompleted
                let err: *mut AnyObject = msg_send![cmd, error];
                panic!("Metal command buffer failed: {}", describe(err));
            }
        }
    }

    /// Free dropped buffers that no submitted or open work can still use
    /// (only when no other batch is recording).
    fn recycle(&self) {
        if self.gpu.open.load(Ordering::SeqCst) != 1 {
            return;
        }
        let mut p = self.gpu.pool.lock().unwrap();
        let done = p.completed;
        let (free, keep): (Vec<_>, Vec<_>) = std::mem::take(&mut p.pending)
            .into_iter()
            .partition(|e| e.2 < done);
        p.pending = keep;
        for (c, id, _) in free {
            p.free.entry(c).or_default().push(id);
        }
    }

    /// Wait for every submitted command buffer but the latest, so the CPU
    /// can read their results while the GPU runs the latest.
    pub fn wait_but_last(&mut self) {
        let n = self.sent.len().saturating_sub(1);
        for (cmd, _) in &self.sent[..n] {
            unsafe { msg_send![&**cmd, waitUntilCompleted] }
        }
        for (cmd, hold) in self.sent.drain(..n) {
            Self::finished(&cmd);
            drop(hold);
        }
        self.gpu.pool.lock().unwrap().completed += n as u64;
        self.recycle();
    }

    /// Submit and wait for everything, then continue recording afresh.
    pub fn sync(&mut self) {
        self.flush();
        let n = self.sent.len() as u64;
        for (cmd, hold) in self.sent.drain(..) {
            unsafe {
                let () = msg_send![&cmd, waitUntilCompleted];
            }
            Self::finished(&cmd);
            drop(hold);
        }
        self.gpu.pool.lock().unwrap().completed += n;
        // Everything submitted before is done; if no other batch is recording,
        // nothing can still refer to dropped buffers.
        self.recycle();
        if self.gpu.open.load(Ordering::SeqCst) == 1 {
            let retired = std::mem::take(&mut self.gpu.pool.lock().unwrap().retired);
            drop(retired);
        }
    }
}

impl Drop for Batch<'_> {
    fn drop(&mut self) {
        if self.open {
            unsafe { msg_send![&self.enc, endEncoding] }
        }
        for (cmd, _) in &self.sent {
            unsafe { msg_send![cmd, waitUntilCompleted] }
        }
        self.gpu.open.fetch_sub(1, Ordering::SeqCst);
    }
}

/// `bytes` in page-aligned memory, which `wrap` needs (tests only).
#[cfg(test)]
fn aligned(bytes: &[u8]) -> crate::io::AlignedBuf {
    let mut b = crate::io::AlignedBuf::new(bytes.len());
    b.as_mut_slice()[..bytes.len()].copy_from_slice(bytes);
    b
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kv::Half;
    use crate::quant::f16_to_f32;

    #[test]
    fn gpu_matches_cpu() {
        let Some(gpu) = Gpu::new() else { return };
        let rows = 40;
        // 2048 columns: simdgroups share a row (`split`).
        for (cols, ty) in [512, 2048].into_iter().flat_map(|cols| {
            [
                GgmlType::Q8_0,
                GgmlType::Q4K,
                GgmlType::IQ4NL,
                GgmlType::BF16,
                GgmlType::F32,
                GgmlType::MXFP4,
                GgmlType::Q4_0,
                GgmlType::Q5_0,
                GgmlType::Q6K,
                GgmlType::Q5K,
                GgmlType::F16,
            ]
            .map(|ty| (cols, ty))
        }) {
            let (be, bb) = ty.block().unwrap();
            let mut st = 5u32;
            let mut data: Vec<u8> = (0..rows * cols / be * bb)
                .map(|_| {
                    st = st.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (st >> 24) as u8
                })
                .collect();
            match ty {
                GgmlType::F32 => data.chunks_mut(4).for_each(|b| b[3] = 0x3f),
                GgmlType::BF16 => data.chunks_mut(2).for_each(|b| b[1] = 0x3f),
                GgmlType::F16 => data.chunks_mut(2).for_each(|b| b[1] = 0x3c | b[1] & 0x83),
                GgmlType::MXFP4 => data.chunks_mut(bb).for_each(|b| b[0] = 120 + b[0] % 10),
                GgmlType::Q6K => data.chunks_mut(bb).for_each(|b| b[209] &= 0x3b),
                _ => data.chunks_mut(bb).for_each(|b| {
                    b[1] &= 0x3b;
                    b[3] &= 0x3b;
                }),
            }
            let data = aligned(&data);
            let m = QMatrix::new(ty, rows, cols, &data[..rows * cols / be * bb]);
            let xs: Vec<Vec<f32>> = (0..11)
                .map(|t| {
                    (0..cols)
                        .map(|i| ((i * (t + 1)) as f32 * 0.37).sin())
                        .collect()
                })
                .collect();
            for n in [1, 2, 3, 4, 8, 11] {
                let got = gpu.matmul(&m, &xs[..n]);
                for (x, g) in xs.iter().zip(&got) {
                    let mut want = vec![0.0; rows];
                    m.matvec_f32(x, &mut want);
                    for (a, b) in g.iter().zip(&want) {
                        assert!(
                            (a - b).abs() <= 1e-3 * (1.0 + b.abs()),
                            "{ty:?}: {a} vs {b}"
                        );
                    }
                }
            }
            // Two matrices over 37 and 11 users (tiled) or at most 8 each (`mvid`),
            // user u reading x row (7u) % 11.
            let w = gpu.wrap_matrix(&m);
            for counts in [[37, 11], [2, 1], [3, 4], [8, 5]] {
                let users = counts.iter().sum::<usize>();
                let x = gpu.upload(&xs);
                let mut idx = gpu.buf(users * 4);
                idx.u32s_mut()
                    .iter_mut()
                    .enumerate()
                    .for_each(|(u, o)| *o = (7 * u % 11) as u32);
                let y = gpu.buf(users * rows * 4);
                let mut b = gpu.batch();
                b.matmul_id(&m, &[&w, &w], &counts, x.at(0), Some(idx.at(0)), y.at(0));
                b.run();
                for (u, g) in y.f32s()[..users * rows].chunks(rows).enumerate() {
                    let mut want = vec![0.0; rows];
                    m.matvec_f32(&xs[7 * u % 11], &mut want);
                    for (a, b) in g.iter().zip(&want) {
                        assert!(
                            (a - b).abs() <= 1e-3 * (1.0 + b.abs()),
                            "{ty:?} id: {a} vs {b}"
                        );
                    }
                }
            }
        }
    }

    /// Experts in the residency set give the numbers they gave outside it.
    #[test]
    fn resident_experts_match() {
        let Some(gpu) = Gpu::new() else { return };
        let (rows, cols) = (64, 512);
        let size = rows * cols / 32 * 34;
        let experts: Vec<Arc<Expert>> = (0..2)
            .map(|e| {
                let part = |p: usize| (0..size).map(|i| (i * (e + p + 3)) as u8 % 61).collect();
                let shapes = [(rows, cols); 3];
                Arc::new(Expert::in_memory(
                    GgmlType::Q8_0,
                    shapes,
                    [0, 1, 2].map(part),
                ))
            })
            .collect();
        let x = gpu.upload(&[vec![0.01f32; cols]]);
        let run = || {
            let ws: Vec<_> = experts.iter().map(|e| &gpu.wrap_expert(e)[0]).collect();
            let y = gpu.buf(2 * rows * 4);
            let mut idx = gpu.buf(8);
            idx.u32s_mut()[..2].fill(0);
            let mut b = gpu.batch();
            let m = experts[0].proj(0);
            b.matmul_id(&m, &ws, &[1, 1], x.at(0), Some(idx.at(0)), y.at(0));
            b.run();
            y.f32s()[..2 * rows].to_vec()
        };
        let tables = || {
            let ws: Vec<_> = experts.iter().map(|e| gpu.wrap_expert(e)).collect();
            gpu.expert_tables(0, &ws)[0].f32s().as_ptr()
        };
        let want = run();
        assert_ne!(tables(), tables());
        // More than any device holds.
        assert!(!gpu.keep_resident(experts.clone(), u64::MAX));
        if !gpu.keep_resident(experts.clone(), (6 * size) as u64) {
            return; // before macOS 15
        }
        assert!(gpu.wrap_expert(&experts[1]).iter().all(Wrapped::resident));
        assert!(!gpu.wrap_matrix(&experts[1].proj(0)).resident());
        assert_eq!(run(), want);
        assert_eq!(tables(), tables());
    }

    /// Bytes of `x` as f16, as the caches hold it.
    fn halves(gpu: &Gpu, x: &[f32]) -> Buf {
        let b = gpu.buf(x.len().next_multiple_of(2) * 2);
        // SAFETY: the buffer holds `x.len()` values of two bytes each.
        let h = unsafe { std::slice::from_raw_parts_mut(b.ptr.cast::<Half>(), x.len()) };
        h.iter_mut().zip(x).for_each(|(h, &x)| *h = Half::new(x));
        b
    }

    #[test]
    fn narrow_matches_scalar() {
        let Some(gpu) = Gpu::new() else { return };
        // Every finite f16, the midpoint to the next, values past the range,
        // subnormals and NaN.
        let mut x: Vec<f32> = vec![65504.0, 65520.0, 1e9, -1e9, f32::INFINITY, -0.0, 1e-9];
        for h in 0..0x7bffu16 {
            let (a, b) = (f16_to_f32(h), f16_to_f32(h + 1));
            x.extend([a, -a, (a + b) / 2.0, ((a + b) / 2.0).next_up()]);
        }
        x.push(f32::NAN);
        let (src, dst) = (gpu.upload(&[&x]), gpu.buf(x.len().next_multiple_of(2) * 2));
        let mut b = gpu.batch();
        crate::model::narrow(&mut b, src.at(0), dst.at(0), x.len());
        b.run();
        // SAFETY: the kernel wrote `x.len()` values of two bytes each.
        let got = unsafe { std::slice::from_raw_parts(dst.ptr.cast::<Half>(), x.len()) };
        for (&v, &h) in x.iter().zip(got) {
            if v.is_nan() {
                assert!(f16_to_f32(h.0).is_nan(), "{h:?}");
            } else {
                assert_eq!(h, Half::new(v), "{v}");
            }
        }
    }

    /// Every kernel that reads the caches, against sums done here over the
    /// same f16 values: all keys, a window and list keys, with sinks or an
    /// output gate, and values past the f16 range.
    #[test]
    fn attention_kernels_match_scalar() {
        let Some(gpu) = Gpu::new() else { return };
        let (nh, nkv) = (16, 2);
        let group = nh / nkv;
        let gen_f =
            |n: usize, k: f32| -> Vec<f32> { (0..n).map(|i| (i as f32 * k).sin()).collect() };
        // (hd, t, pos, list keys, chunks for `attn_few`, window of the sink form)
        for (hd, t, pos, use_sel, chunks, sink_window) in [
            (64, 3, 0, false, 1, None),
            (64, 3, 20, false, 4, None),
            (64, 3, 300, false, 16, None),
            (64, 3, 300, true, 16, None),
            (64, 11, 30, false, 2, None),
            (64, 11, 300, true, 4, None),
            (64, 1, 0, false, 1, Some(0)),
            (64, 3, 126, false, 2, Some(128)),
            (64, 1, 300, false, 16, Some(128)),
            (64, 7, 300, false, 16, Some(0)),
            (64, 11, 126, false, 2, Some(128)),
            (128, 1, 128, false, 2, Some(128)),
            (128, 9, 40, false, 2, None),
            (256, 3, 126, false, 3, Some(0)),
            (256, 9, 70, true, 2, None),
            (512, 9, 70, false, 2, Some(0)),
        ] {
            let window: usize = sink_window.unwrap_or(0);
            let keys = pos + t;
            let mut q = gen_f(t * nh * hd, 0.37);
            let mut k = gen_f(keys * nkv * hd, 0.11);
            let mut v = gen_f(keys * nkv * hd, 0.23);
            // Past the range: keys where the queries are 0 (so that no score
            // runs away), values with one sign a dimension.
            q.iter_mut().step_by(hd).for_each(|x| *x = 0.0);
            for (j, key) in k.chunks_mut(hd).enumerate() {
                if j % 7 == 0 {
                    key[0] = 1e9;
                }
            }
            for (j, value) in v.chunks_mut(hd).enumerate() {
                if j % 5 == 0 {
                    value[1] = 1e9;
                    value[2] = f32::NEG_INFINITY;
                }
            }
            let gate = gen_f(t * nh * 2 * hd, 0.05);
            let sinks: Vec<f32> = (0..nh).map(|h| h as f32 - 5.0).collect();
            let lists: Vec<Vec<u32>> = (0..t)
                .map(|ti| {
                    let end = pos + ti + 1;
                    let start = if window == 0 {
                        0
                    } else {
                        end.saturating_sub(window)
                    };
                    (start as u32..end as u32)
                        .filter(|k| !use_sel || k % 3 != 1)
                        .collect()
                })
                .collect();
            let mut sel = gpu.buf(t * keys * 4);
            let mut off = gpu.buf((t + 1) * 4);
            let mut o = 0;
            for (ti, l) in lists.iter().enumerate() {
                off.u32s_mut()[ti] = o as u32;
                sel.u32s_mut()[o..o + l.len()].copy_from_slice(l);
                o += l.len();
            }
            off.u32s_mut()[t] = o as u32;
            // `fattn_union`'s lists: each run of 8 tokens' keys with their mask.
            let runs = t.div_ceil(8);
            let mut usel = gpu.buf(runs * keys * 4);
            let mut uoff = gpu.buf((runs + 1) * 4);
            let mut o = 0;
            for (run, chunk) in lists.chunks(8).enumerate() {
                uoff.u32s_mut()[run] = o as u32;
                for key in 0..keys as u32 {
                    let mask = (chunk.iter().enumerate())
                        .fold(0, |m, (s, l)| m | (l.contains(&key) as u32) << s);
                    if mask != 0 {
                        usel.u32s_mut()[o] = key | mask << 24;
                        o += 1;
                    }
                }
            }
            uoff.u32s_mut()[runs] = o as u32;

            let sink = sink_window.is_some();
            let scale = 1.0 / (hd as f32).sqrt();
            let [qb, gb, sb] = [&q, &gate, &sinks].map(|x| gpu.upload(&[x]));
            let (kb, vb) = (halves(&gpu, &k), halves(&gpu, &v));
            let half =
                |x: &mut Vec<f32>| x.iter_mut().for_each(|x| *x = f16_to_f32(Half::new(*x).0));
            half(&mut k);
            half(&mut v);
            let want: Vec<f32> = (0..t)
                .flat_map(|ti| (0..nh).map(move |h| (ti, h)))
                .flat_map(|(ti, h)| {
                    let at = |x: &[f32], key: u32| {
                        x[(key as usize * nkv + h / group) * hd..][..hd].to_vec()
                    };
                    let qh = &q[(ti * nh + h) * hd..][..hd];
                    let s: Vec<f32> = lists[ti]
                        .iter()
                        .map(|&key| {
                            at(&k, key).iter().zip(qh).map(|(a, b)| a * b).sum::<f32>() * scale
                        })
                        .collect();
                    let first = if sink { sinks[h] } else { f32::MIN };
                    let m = s.iter().fold(first, |a, &b| a.max(b));
                    let mut o = vec![0.0f32; hd];
                    let mut sum = if sink { (sinks[h] - m).exp() } else { 0.0 };
                    for (&key, s) in lists[ti].iter().zip(&s) {
                        let p = (s - m).exp();
                        sum += p;
                        o.iter_mut().zip(at(&v, key)).for_each(|(o, v)| *o += p * v);
                    }
                    let gt = &gate[(ti * nh * 2 + h * 2 + 1) * hd..][..hd];
                    o.into_iter().zip(gt).map(move |(o, g)| {
                        let gate = if sink { 1.0 } else { 1.0 + (-g).exp() };
                        o / sum / gate
                    })
                })
                .collect();
            let check = |name: &str, out: &Buf| {
                for (i, (a, b)) in out.f32s().iter().zip(&want).enumerate() {
                    assert!(
                        (a - b).abs() <= 1e-3 * (1.0 + b.abs()),
                        "{name} hd {hd} pos {pos} t {t} sel {use_sel} window {sink_window:?} \
                         at {i}: {a} vs {b}"
                    );
                }
            };
            let out = || gpu.buf(t * nh * hd * 4);

            if hd <= 256 {
                let few = match hd {
                    64 => "attn_few_64",
                    128 => "attn_few_128",
                    _ => "attn_few_256",
                };
                let part = gpu.buf(t * nh * chunks * hd * 4);
                let ml = gpu.buf(t * nh * chunks * 8);
                let y = out();
                let mut b = gpu.batch();
                b.call(
                    few,
                    &[
                        qb.at(0).into(),
                        kb.at(0).into(),
                        vb.at(0).into(),
                        part.at(0).into(),
                        ml.at(0).into(),
                        sel.at(0).into(),
                        off.at(0).into(),
                        nh.into(),
                        nkv.into(),
                        scale.into(),
                        pos.into(),
                        (use_sel as u32).into(),
                        chunks.into(),
                        window.into(),
                    ],
                    [nkv, t, chunks],
                    hd / 2,
                );
                b.barrier();
                let aux = if sink { &sb } else { &gb };
                b.call(
                    "attn_join",
                    &[
                        part.at(0).into(),
                        ml.at(0).into(),
                        aux.at(0).into(),
                        y.at(0).into(),
                        hd.into(),
                        nh.into(),
                        chunks.into(),
                        (sink as u32).into(),
                    ],
                    [nh, t, 1],
                    hd,
                );
                b.run();
                check("attn_few", &y);
            }
            // The others: `attn` and `fattn` have no lists, the sink ones no
            // gate, `attention` and `fattn_union` no sinks or window.
            if !use_sel {
                let y = out();
                let mut b = gpu.batch();
                crate::model::fattn(
                    &mut b,
                    [qb.at(0), kb.at(0), vb.at(0), y.at(0), sb.at(0), gb.at(0)],
                    hd,
                    nh,
                    nkv,
                    pos,
                    t,
                    window,
                    (sink, !sink),
                    scale,
                );
                b.run();
                check("fattn", &y);
            }
            if sink {
                let y = out();
                let mut b = gpu.batch();
                b.call(
                    "attn",
                    &[
                        qb.at(0).into(),
                        kb.at(0).into(),
                        vb.at(0).into(),
                        y.at(0).into(),
                        sb.at(0).into(),
                        hd.into(),
                        nh.into(),
                        nkv.into(),
                        pos.into(),
                        window.into(),
                        1u32.into(),
                        scale.into(),
                    ],
                    [nh, t, 1],
                    hd.next_multiple_of(32).min(1024),
                );
                b.run();
                check("attn", &y);
            } else if hd <= 256 {
                let y = out();
                let mut b = gpu.batch();
                b.call(
                    "attention",
                    &[
                        qb.at(0).into(),
                        kb.at(0).into(),
                        vb.at(0).into(),
                        gb.at(0).into(),
                        y.at(0).into(),
                        sel.at(0).into(),
                        off.at(0).into(),
                        hd.into(),
                        nh.into(),
                        nkv.into(),
                        pos.into(),
                        (use_sel as u32).into(),
                        scale.into(),
                    ],
                    [nh, t, 1],
                    hd,
                );
                b.run();
                check("attention", &y);
                let union = match hd {
                    64 => "fattn_union_64",
                    128 => "fattn_union_128",
                    _ => "fattn_union_256",
                };
                // A GPU that allows too few threads never runs it.
                if !gpu.allows(union, 4 * hd) {
                    continue;
                }
                let y = out();
                let mut b = gpu.batch();
                let pos0 = if use_sel { u32::MAX } else { pos as u32 };
                b.call(
                    union,
                    &[
                        qb.at(0).into(),
                        kb.at(0).into(),
                        vb.at(0).into(),
                        gb.at(0).into(),
                        y.at(0).into(),
                        usel.at(0).into(),
                        uoff.at(0).into(),
                        nh.into(),
                        nkv.into(),
                        scale.into(),
                        t.into(),
                        pos0.into(),
                    ],
                    [nkv, runs, 1],
                    4 * hd,
                );
                b.run();
                check("fattn_union", &y);
            }
        }
    }
}

#[cfg(test)]
mod latency {
    use super::*;
    #[test]
    #[ignore]
    fn sync_latency() {
        let gpu = Gpu::new().unwrap();
        let n = 34 * 64 * 2048 / 32;
        let data = aligned(&vec![0u8; n]);
        let m = QMatrix::new(GgmlType::Q8_0, 64, 2048, &data[..n]);
        let x = vec![vec![0.5f32; 2048]];
        gpu.matmul(&m, &x);
        let n = 2000;
        let t = std::time::Instant::now();
        for _ in 0..n {
            gpu.matmul(&m, &x);
        }
        eprintln!(
            "matmul round trip {:.1} us",
            t.elapsed().as_secs_f64() * 1e6 / n as f64
        );
        let t = std::time::Instant::now();
        for _ in 0..n {
            let _ = gpu.buf(8192 * 4);
        }
        eprintln!(
            "buf alloc {:.1} us",
            t.elapsed().as_secs_f64() * 1e6 / n as f64
        );
        let t = std::time::Instant::now();
        for _ in 0..n {
            let _ = gpu.wrap_matrix(&m);
        }
        let xb = gpu.upload(&x);
        let yb = gpu.buf(64 * 4);
        for k in [1, 10, 40] {
            let t = std::time::Instant::now();
            for _ in 0..n / 10 {
                let mut b = gpu.batch();
                for _ in 0..k {
                    b.matmul(&m, &gpu.weight(&m), xb.at(0), None, 1, yb.at(0));
                }
                b.run();
            }
            eprintln!(
                "batch of {k} matmuls {:.1} us",
                t.elapsed().as_secs_f64() * 1e6 / (n / 10) as f64
            );
        }
        for (ty, rows, cols) in [
            (GgmlType::Q8_0, 8192, 2048),
            (GgmlType::Q8_0, 2048, 8192),
            (GgmlType::Q4K, 512, 2048),
            (GgmlType::Q8_0, 8192, 256),
        ] {
            let (be, bb) = ty.block().unwrap();
            let size = rows * cols / be * bb;
            let data = aligned(&vec![0x11u8; size]);
            let m = QMatrix::new(ty, rows, cols, &data[..size]);
            let w = gpu.weight(&m);
            let xb = gpu.buf(cols * 4 * 64);
            let yb = gpu.buf(rows * 4 * 64);
            for ntok in [1, 2, 4, 64] {
                let reps = 50;
                let mut b = gpu.batch();
                for _ in 0..reps {
                    b.matmul(&m, &w, xb.at(0), None, ntok, yb.at(0));
                    b.barrier();
                }
                let before = busy().0;
                b.run();
                let dt = (busy().0 - before) / reps as f64;
                eprintln!(
                    "{ty:?} {rows}x{cols} t={ntok}: {:.1} us, {:.1} GB/s",
                    dt * 1e6,
                    size as f64 / dt / 1e9
                );
            }
        }
        eprintln!("wrap {:.1} us", t.elapsed().as_secs_f64() * 1e6 / n as f64);
        let t = std::time::Instant::now();
        for _ in 0..n {
            gpu.batch().run();
        }
        eprintln!(
            "empty batch {:.1} us",
            t.elapsed().as_secs_f64() * 1e6 / n as f64
        );
    }
}

#[cfg(test)]
mod bandwidth {
    use super::*;

    /// Effective read bandwidth of one-token products, many matrices in one
    /// batch (big enough not to sit in the GPU cache):
    /// `cargo test --release --lib bandwidth -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn matvec_bandwidth() {
        let gpu = Gpu::new().unwrap();
        for (ty, rows, cols, n) in [
            (GgmlType::Q8_0, 4096, 2880, 40),
            (GgmlType::MXFP4, 2880, 2880, 60),
            (GgmlType::Q4K, 512, 2048, 400),
            (GgmlType::Q8_0, 12288, 2048, 30),
            (GgmlType::Q8_0, 2048, 4096, 60),
            (GgmlType::Q8_0, 512, 2048, 300),
            (GgmlType::BF16, 260, 8192, 80),
            (GgmlType::Q8_0, 260, 8192, 150),
            (GgmlType::Q8_0, 8192, 256, 150),
            (GgmlType::BF16, 8192, 256, 80),
            (GgmlType::F32, 256, 2048, 80),
            (GgmlType::Q8_0, 248320, 2048, 1),
        ] {
            let (be, bb) = ty.block().unwrap();
            let size = rows * cols / be * bb;
            let data = aligned(&vec![0x11u8; size * n]);
            let x = gpu.upload(&[vec![0.5f32; cols]]);
            let y = gpu.buf(rows * 4 * n);
            let w = gpu.wrap_bytes(&data);
            let m = QMatrix::new(ty, rows, cols, &data[..size]);
            let mut best = f64::MAX;
            for _ in 0..5 {
                let mut b = gpu.batch();
                for i in 0..n {
                    let wi = Wrapped::new(w.0.clone(), w.1 + i * size);
                    b.matmul(&m, &wi, x.at(0), None, 1, y.at(i * rows));
                    // Serial, as in a forward pass.
                    b.barrier();
                }
                let t = std::time::Instant::now();
                b.run();
                best = best.min(t.elapsed().as_secs_f64());
            }
            eprintln!(
                "{ty:?} {rows}x{cols}: {:.0} GB/s",
                (size * n) as f64 / best / 1e9
            );
        }
        // Experts: 8 matrices per product (one token each), as in decode.
        for (ty, rows, cols) in [
            (GgmlType::Q4K, 512, 2048),
            (GgmlType::Q4K, 2048, 512),
            (GgmlType::MXFP4, 2880, 2880),
        ] {
            let (be, bb) = ty.block().unwrap();
            let size = rows * cols / be * bb;
            let (k, n) = (8, 40);
            let data = aligned(&vec![0x11u8; size * k * n]);
            let x = gpu.upload(&[vec![0.5f32; cols]]);
            let y = gpu.buf(rows * 4 * k);
            let w = gpu.wrap_bytes(&data);
            let m = QMatrix::new(ty, rows, cols, &data[..size]);
            let ws: Vec<Wrapped> = (0..k * n)
                .map(|i| Wrapped::new(w.0.clone(), w.1 + i * size))
                .collect();
            let idx = gpu.buf(k * 4);
            let mut best = f64::MAX;
            for _ in 0..5 {
                let mut b = gpu.batch();
                for i in 0..n {
                    let refs: Vec<&Wrapped> = ws[i * k..(i + 1) * k].iter().collect();
                    b.matmul_id(&m, &refs, &[1; 8], x.at(0), Some(idx.at(0)), y.at(0));
                    b.barrier();
                }
                let t = std::time::Instant::now();
                b.run();
                best = best.min(t.elapsed().as_secs_f64());
            }
            eprintln!(
                "mvid x8 {ty:?} {rows}x{cols}: {:.0} GB/s",
                (size * k * n) as f64 / best / 1e9
            );
        }
    }

    #[test]
    fn wraps_while_neighbouring_pages_are_pinned() {
        let Some(g) = Gpu::new() else { return };
        let path = std::env::temp_dir().join(format!("thetaspool-wrap-{}", std::process::id()));
        std::fs::write(&path, vec![1u8; 8 * PAGE]).unwrap();
        let f = crate::io::DirectFile::open(&path).unwrap();
        let (all, part) = (f.map(0, 4 * PAGE), f.map(3 * PAGE as u64, 2 * PAGE));
        let (all, part) = (all.unwrap(), part.unwrap());
        let stop = std::sync::atomic::AtomicBool::new(false);
        std::thread::scope(|s| {
            s.spawn(|| {
                while !stop.load(Ordering::Relaxed) && part.lock() {
                    part.unlock();
                }
            });
            (0..2000).for_each(|_| drop(g.wrap_bytes(&all)));
            stop.store(true, Ordering::Relaxed);
        });
        std::fs::remove_file(path).ok();
    }
}
