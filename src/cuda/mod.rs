//! CUDA (NVIDIA GPU) backend, ADR 7.
//!
//! The driver (`libcuda` / `nvcuda.dll`) and NVRTC are loaded at run time, so
//! the build needs no CUDA toolkit and a machine without them runs on the CPU.
//! Kernels are CUDA C source compiled at start-up for the device found.
//!
//! The GPU has its own memory. Trunk weights are copied to it once, on first
//! use. Routed experts go through a cache of fixed-size VRAM slots (least
//! recently used out), filled from the expert cache in RAM over PCIe: VRAM,
//! then RAM, then SSD. All work runs in order on one stream, so a buffer
//! dropped on the CPU can be reused by later work at once.

use crate::experts::{Expert, Key};
use crate::gguf::GgmlType;
use crate::quant::{QMatrix, int_path};
use rayon::prelude::*;
use std::cmp::Reverse;
use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char, c_void};
use std::io;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, Sender, TryRecvError, channel};
use std::sync::{Arc, Mutex};

/// A shared library and its symbols.
struct Lib(*mut c_void);

impl Lib {
    fn open(names: &[&str]) -> Option<Self> {
        names.iter().find_map(|n| {
            let c = CString::new(*n).ok()?;
            #[cfg(unix)]
            let h = unsafe { libc::dlopen(c.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
            #[cfg(windows)]
            let h = unsafe {
                windows_sys::Win32::System::LibraryLoader::LoadLibraryA(c.as_ptr().cast())
                    as *mut c_void
            };
            (!h.is_null()).then_some(Lib(h))
        })
    }

    /// Symbol `name` as a function pointer of type `T`.
    unsafe fn sym<T: Copy>(&self, name: &str) -> Result<T, String> {
        let c = CString::new(name).unwrap();
        #[cfg(unix)]
        let p = unsafe { libc::dlsym(self.0, c.as_ptr()) };
        #[cfg(windows)]
        let p = unsafe {
            windows_sys::Win32::System::LibraryLoader::GetProcAddress(self.0, c.as_ptr().cast())
                .map_or(std::ptr::null_mut(), |f| f as *mut c_void)
        };
        if p.is_null() {
            return Err(format!("missing symbol {name}"));
        }
        Ok(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&p) })
    }
}

/// A struct of C function pointers loaded from a `Lib`, named as the symbols.
macro_rules! api {
    ($name:ident { $($f:ident: fn($($a:ty),*);)* }) => {
        #[allow(non_snake_case)]
        struct $name {
            $($f: unsafe extern "C" fn($($a),*) -> i32,)*
            _lib: Lib,
        }
        impl $name {
            fn load(lib: Lib) -> Result<Self, String> {
                Ok(Self { $($f: unsafe { lib.sym(stringify!($f))? },)* _lib: lib })
            }
        }
    };
}

pub mod split;

type P = *mut c_void;
/// Each expert's matrix addresses and their shapes, then the experts whose
/// slots are still to be filled.
/// The bytes of experts and the slots they go to.
fn expert_pieces(to: &[(u64, Arc<Expert>)]) -> Vec<(u64, &[u8])> {
    let mut pieces = Vec::with_capacity(3 * to.len());
    for (slot, ex) in to {
        let mut o = *slot;
        for i in 0..3 {
            let p = ex.proj(i).data;
            pieces.push((o, p));
            o += align(p.len()) as u64;
        }
    }
    pieces
}

type Resident = (Vec<[u64; 3]>, [Shape; 3], Vec<(u64, Arc<Expert>)>);

api!(Driver {
    cuInit: fn(u32);
    cuDeviceGet: fn(*mut i32, i32);
    cuDeviceGetAttribute: fn(*mut i32, i32, i32);
    cuDeviceGetName: fn(*mut c_char, i32, i32);
    cuDevicePrimaryCtxRetain: fn(*mut P, i32);
    cuCtxSetCurrent: fn(P);
    cuDevicePrimaryCtxRelease_v2: fn(i32);
    cuMemGetInfo_v2: fn(*mut usize, *mut usize);
    cuMemAlloc_v2: fn(*mut u64, usize);
    cuMemFree_v2: fn(u64);
    cuMemHostAlloc: fn(*mut P, usize, u32);
    cuMemFreeHost: fn(P);
    cuMemcpyHtoDAsync_v2: fn(u64, *const c_void, usize, P);
    cuMemcpyDtoHAsync_v2: fn(*mut c_void, u64, usize, P);
    cuMemcpyDtoDAsync_v2: fn(u64, u64, usize, P);
    cuMemsetD8Async: fn(u64, u8, usize, P);
    cuStreamCreate: fn(*mut P, u32);
    cuStreamDestroy_v2: fn(P);
    cuStreamSynchronize: fn(P);
    cuStreamWaitEvent: fn(P, P, u32);
    cuEventCreate: fn(*mut P, u32);
    cuEventDestroy_v2: fn(P);
    cuEventQuery: fn(P);
    cuEventRecord: fn(P, P);
    cuEventElapsedTime: fn(*mut f32, P, P);
    cuModuleLoadData: fn(*mut P, *const c_void);
    cuModuleGetFunction: fn(*mut P, P, *const c_char);
    cuModuleUnload: fn(P);
    cuLaunchKernel: fn(P, u32, u32, u32, u32, u32, u32, u32, P, *mut P, *mut P);
    cuGetErrorString: fn(i32, *mut *const c_char);
});

api!(Nvrtc {
    nvrtcCreateProgram: fn(*mut P, *const c_char, *const c_char, i32, *const *const c_char, *const *const c_char);
    nvrtcCompileProgram: fn(P, i32, *const *const c_char);
    nvrtcGetProgramLogSize: fn(P, *mut usize);
    nvrtcGetProgramLog: fn(P, *mut c_char);
    nvrtcGetPTXSize: fn(P, *mut usize);
    nvrtcGetPTX: fn(P, *mut c_char);
    nvrtcDestroyProgram: fn(*mut P);
});

const DRIVER: &[&str] = &["libcuda.so.1", "libcuda.so", "nvcuda.dll"];
const NVRTC: &[&str] = &[
    "libnvrtc.so",
    "libnvrtc.so.13",
    "libnvrtc.so.12",
    "libnvrtc.so.11.2",
    "nvrtc64_130_0.dll",
    "nvrtc64_120_0.dll",
    "nvrtc64_112_0.dll",
];

/// Weight types with a matrix kernel, by suffix (`mm_<suffix>`); the order
/// gives the `T_*` ids in kernels.cu.
const TYPES: [(GgmlType, &str); 14] = [
    (GgmlType::F32, "f32"),
    (GgmlType::F16, "f16"),
    (GgmlType::BF16, "bf16"),
    (GgmlType::Q8_0, "q8_0"),
    (GgmlType::Q4_0, "q4_0"),
    (GgmlType::Q4_1, "q4_1"),
    (GgmlType::Q5_0, "q5_0"),
    (GgmlType::Q5_1, "q5_1"),
    (GgmlType::IQ4NL, "iq4_nl"),
    (GgmlType::MXFP4, "mxfp4"),
    (GgmlType::IQ4XS, "iq4_xs"),
    (GgmlType::Q4K, "q4_k"),
    (GgmlType::Q5K, "q5_k"),
    (GgmlType::Q6K, "q6_k"),
];

// Types with `quant::int_path` (int8 activations, as the CPU path) use the
// integer kernels `mmq_*` (`__dp4a`).
/// Rows per warp in `mm_*` of float types (`FR` in kernels.cu).
const FR: usize = 2;
/// Rows per warp in `mmq_*` (`QR` in kernels.cu).
const QR: usize = 2;

/// (Expert, token) pairs from which a call is part of a prompt: 17 tokens,
/// more than a draft.
const PROMPT_USERS: usize = 17 * 8;

const OPS: [&str; 37] = [
    "dn_conv_long",
    "dn_gates",
    "dn_rec_tile",
    "hyper_silu",
    "hyper_mix",
    "inject",
    "moe_inject",
    "inject_norm",
    "row_dot",
    "ple_gate",
    "ple_conv",
    "dn_conv",
    "dn_l2",
    "dn_rec",
    "dn_out",
    "norm_rope",
    "kv_half",
    "index_score",
    "index_select",
    "attention",
    "attention_part",
    "attention_join",
    "attention_oss_part",
    "attention_oss_join",
    "attention4",
    "quant_q8",
    "swiglu",
    "swiglu_oai",
    "rms_norm",
    "add_rows",
    "cat_rows",
    "mtp_cat",
    "to_half",
    "max16",
    "rope",
    "attn",
    "moe_sum",
];

/// Users per block of the matrix kernel (`NT` in kernels.cu).
/// `f32`s as bytes.
fn bytemuck_mut(v: &mut [f32]) -> &mut [u8] {
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr().cast(), size_of_val(v)) }
}

/// Pinned buffer of `start_read`: router logits of a 4096-token prompt, or
/// its rows for the experts that the CPU computes.
const SIDE: usize = 32 << 20;

/// Pinned staging ring for uploads (and downloads, after a sync).
const STAGE: usize = 64 << 20;
/// Pinned ring of a prompt's expert uploads: about one layer's misses.
const FEED: usize = 256 << 20;
const NT: usize = 8;
/// An expert costs the GPU as much as this many of its tokens, before them.
const GPU_BASE: usize = 32;

/// A tiled block covers 64 x 64, so a short matrix needs many users to fill
/// the GPU with blocks.
fn dense_tiled(users: usize, rows: usize) -> bool {
    users >= 256 || (users >= 32 && rows >= 1024)
}

/// The kernel an expert takes for its own number of users: 1, a few, more, or
/// tiled, which costs least from a few users on (sooner for more rows). Never
/// by what else is in the launch, so that a result does not depend on it (the
/// Q4_K ones round alike anyway; others may not).
fn expert_class(users: usize, rows: usize) -> usize {
    match users {
        n if n > 64 => 4,
        n if n > if rows >= 1024 { 2 } else { 4 } => 3,
        0 | 1 => 0,
        2..=4 => 1,
        _ => 2,
    }
}
/// Bytes of one batch on the feed stream: a few ms of PCIe.
const PACE: usize = if cfg!(test) { 1 << 20 } else { 8 << 20 };
/// Copy bytes that are worth a launch of their own: the missed experts run in
/// up to four groups, each as soon as its copies land.
const PART: usize = 16 << 20;
/// Slack beyond the trunk weights and expert slots: activations, KV caches.
const HEADROOM: usize = 1 << 30;
/// Words for `max16`: more than a model has dense matrices.
const MAXES: usize = 4096;
/// Expert slots are allocated this many bytes at a time.
const CHUNK: usize = 64 << 20;
/// Pool buffers from this size are the prompt's: freed when it ends.
const BIG: usize = 16 << 20;

/// The kernel source compiled to PTX for compute capability `arch` (e.g. 75).
pub fn compile(arch: u32) -> Result<Vec<u8>, String> {
    let lib = Lib::open(NVRTC).ok_or("NVRTC (libnvrtc) not found")?;
    let n = Nvrtc::load(lib)?;
    let src = CString::new(include_str!("kernels.cu")).unwrap();
    let opt = CString::new(format!("--gpu-architecture=compute_{arch}")).unwrap();
    let opts = [opt.as_ptr()];
    unsafe {
        let mut prog: P = std::ptr::null_mut();
        let null = std::ptr::null();
        if (n.nvrtcCreateProgram)(
            &mut prog,
            src.as_ptr(),
            c"kernels.cu".as_ptr(),
            0,
            null,
            null,
        ) != 0
        {
            return Err("nvrtcCreateProgram failed".into());
        }
        let rc = (n.nvrtcCompileProgram)(prog, 1, opts.as_ptr());
        let mut len = 0;
        (n.nvrtcGetProgramLogSize)(prog, &mut len);
        let mut log = vec![0u8; len.max(1)];
        (n.nvrtcGetProgramLog)(prog, log.as_mut_ptr().cast());
        let out = if rc != 0 {
            Err(format!(
                "kernels.cu: {}",
                String::from_utf8_lossy(&log).trim_end_matches('\0')
            ))
        } else {
            (n.nvrtcGetPTXSize)(prog, &mut len);
            let mut ptx = vec![0u8; len];
            (n.nvrtcGetPTX)(prog, ptx.as_mut_ptr().cast());
            Ok(ptx)
        };
        (n.nvrtcDestroyProgram)(&mut prog);
        out
    }
}

/// A kernel argument.
#[derive(Clone, Copy)]
pub enum Arg {
    /// A device pointer (0 for none).
    P(u64),
    U(u32),
    F(f32),
}

impl From<u64> for Arg {
    fn from(v: u64) -> Self {
        Arg::P(v)
    }
}
impl From<usize> for Arg {
    fn from(v: usize) -> Self {
        Arg::U(v as u32)
    }
}
impl From<u32> for Arg {
    fn from(v: u32) -> Self {
        Arg::U(v)
    }
}
impl From<f32> for Arg {
    fn from(v: f32) -> Self {
        Arg::F(v)
    }
}
impl From<&DevBuf> for Arg {
    fn from(b: &DevBuf) -> Self {
        Arg::P(b.ptr)
    }
}

/// Free device buffers by size class.
type Pool = Arc<Mutex<HashMap<usize, Vec<u64>>>>;

/// Device memory from the pool; back to the pool when dropped.
pub struct DevBuf {
    ptr: u64,
    class: usize,
    pool: Pool,
}

impl DevBuf {
    pub fn ptr(&self) -> u64 {
        self.ptr
    }
    /// The place `i` f32s in.
    pub fn at(&self, i: usize) -> u64 {
        self.ptr + 4 * i as u64
    }
    /// Size in bytes.
    pub fn bytes(&self) -> usize {
        self.class
    }
}

impl Drop for DevBuf {
    fn drop(&mut self) {
        let mut p = self.pool.lock().unwrap();
        p.entry(self.class).or_default().push(self.ptr);
    }
}

/// Gated activations of an expert.
#[derive(Clone, Copy)]
pub enum Glu {
    SwiGlu,
    /// gpt-oss: `min(g, limit) * sigmoid(alpha * min(g, limit)) * (clamp(u, ±limit) + 1)`.
    SwiGluOai {
        alpha: f32,
        limit: f32,
    },
}

/// An input's int8 form (`quant_q8`): blocks, their scales and sums.
type Quant = Arc<[DevBuf; 3]>;

/// An input's half form (`to_half`): values and each row's inverse scale.
type Half = Arc<[DevBuf; 2]>;

/// Input `x`, and its int8 and half forms once a matrix made them (with the
/// block and row counts).
struct SharedQ {
    x: u64,
    quant: Option<(usize, bool, Quant)>,
    half: Option<(usize, Half)>,
}

/// While held, `x` must not change (see `Cuda::same_x`).
pub struct SameX<'g>(&'g Cuda);

impl Drop for SameX<'_> {
    fn drop(&mut self) {
        *self.0.shared_q.lock().unwrap() = None;
    }
}

/// VRAM slots for routed experts, least recently used out.
#[derive(Default)]
struct Slots {
    /// Most slots to hold.
    max: usize,
    /// Bytes per slot.
    bytes: usize,
    all: Vec<u64>,
    free: Vec<u64>,
    /// The allocations the slots are cut from (first address, one past last).
    chunks: Vec<(u64, u64)>,
    /// Slot and last use of each resident expert.
    map: HashMap<Key, (u64, u64, [Shape; 3])>,
    /// `max` as first set: what a prompt took is given back up to this.
    most: usize,
    tick: u64,
    /// Experts a prompt loaded over others, to be the next ones out.
    passing: Vec<Key>,
    /// The same of those `prefetch` copied: out first only after the call
    /// they are for, or they would be flushed before the ones that stay.
    coming: Vec<Key>,
    hits: u64,
    misses: u64,
}

#[derive(Default)]
struct St {
    /// Trunk weights on the GPU by host address and length; None: no room.
    weights: HashMap<(usize, usize), Option<u64>>,
    /// Tokens each expert got so far: which ones to copy ahead first.
    uses: HashMap<Key, u32>,
    /// Small f32 tensors on the GPU, by name.
    consts: HashMap<String, DevBuf>,
    /// The word `max16` fills for a dense Q8_0 or BF16 weight, by GPU copy:
    /// what the big half tile scales it by.
    scales: HashMap<u64, u64>,
    /// Slot pools: the trunk's experts, and those of the layers from
    /// `big_from` on (the MTP block's Q8_0 ones are twice the size).
    slots: [Slots; 2],
    big_from: usize,
}

/// A resident expert: its slot, the last call that used it, its shapes.
type Entry = (u64, u64, [Shape; 3]);

/// The copies `prefetch` has under way.
struct Ahead {
    /// Returns how many experts at the end of `taken` it did not send.
    thread: std::thread::JoinHandle<usize>,
    pool: usize,
    taken: Taken,
}

/// A reply's copies: experts and their slots, and whose `Arc` keeps the GPU
/// while they are sent.
type Job = (Arc<Cuda>, Vec<(u64, Arc<Expert>)>);

/// The thread that puts a reply's copies on the feed stream, one job at a time
/// in the order given, so the host neither spawns one a layer nor waits for it.
struct Later {
    /// The `Arc` goes with the job, not the thread: an idle worker holds none.
    jobs: Sender<Job>,
    /// One for each job issued; closed when the worker has panicked.
    done: Receiver<()>,
    /// Jobs sent and not yet counted from `done`.
    pending: usize,
    thread: std::thread::JoinHandle<()>,
}

/// Who may give up a slot (`take_slot`), found on the first need: valid while
/// the slots' lock is held and the tick stays. All of the call's residents get
/// the new tick before it is built, so it never names one of them.
type Victims = Option<Oldest>;

/// Those that may go, ordered only as far as they are taken: a reply takes a
/// few of thousands, and a sort of all cost it more than the rest of the call.
/// By (last use, expert, layer): by layer first, ties would go a whole layer
/// after another, the order in which the next token wants them back.
struct Oldest {
    /// `Reverse`, so that the oldest are at the end.
    list: Vec<Reverse<(u64, u16, u16)>>,
    /// How many at the end are in order.
    sorted: usize,
    /// A first batch was ordered: who takes more gets the rest at once.
    more: bool,
}

impl Oldest {
    const FIRST: usize = 16;

    /// The residents that the latest call does not use.
    fn new(s: &Slots) -> Self {
        let old = s.map.iter().filter(|e| (e.1).1 < s.tick);
        Self {
            list: old.map(|(&(l, e), v)| Reverse((v.1, e, l))).collect(),
            sorted: 0,
            more: false,
        }
    }

    fn pop(&mut self) -> Option<Key> {
        if self.sorted == 0 {
            let n = self.list.len();
            let from = match self.more {
                false => n.saturating_sub(Self::FIRST),
                true => 0,
            };
            if from > 0 {
                self.list.select_nth_unstable(from);
            }
            self.list[from..].sort_unstable();
            (self.sorted, self.more) = (n - from, true);
        }
        let Reverse((_, e, l)) = self.list.pop()?;
        self.sorted -= 1;
        Some((l, e))
    }
}

/// Per expert copied ahead: its key, its slot, and the expert that had it.
type Taken = Vec<(Key, u64, Option<(Key, Entry)>)>;

pub struct Cuda {
    d: Driver,
    dev: i32,
    ctx: P,
    module: P,
    stream: P,
    /// `start_read`: its own stream, the event it waits for, its pinned buffer.
    side: (P, P, usize),
    funcs: HashMap<&'static str, P>,
    pool: Pool,
    allocs: AtomicUsize,
    /// Per (layer, context past the indexer's budget): whether it has kernels.
    pub runs: Mutex<HashMap<(usize, bool), bool>>,
    /// A prompt's chunk ran and no smaller batch since.
    prompt: AtomicBool,
    st: Mutex<St>,
    /// Pinned host memory that small uploads go through (address, next free
    /// byte): a copy from pageable memory can wait for the stream.
    stage: Mutex<(usize, usize)>,
    /// A prompt's missing experts go up on their own stream, while the resident
    /// ones run: the stream, the event it records, its pinned ring (0: none).
    feed: (P, P, Mutex<(usize, usize)>),
    /// Whether `feed` got its ring: its lock is held while a copy is staged.
    ringed: bool,
    /// Experts (and their slots) with copies on the feed stream that the main
    /// stream has yet to wait for, or that are still to be put there.
    ahead: Mutex<Vec<(Key, u64)>>,
    /// The thread that puts `prefetch`'s on the feed stream: filling the ring
    /// takes the host as long as the copy, and it has the next layer to launch.
    copying: Mutex<Option<Ahead>>,
    /// The same for a reply's copies (made on first use).
    later: Mutex<Option<Later>>,
    /// Set to have that thread send no more batches.
    stop: AtomicBool,
    /// Measured here, 0 until then: the CPU's seconds per expert and token (an
    /// expert's `n` tokens cost `n + 1` of them), a copy's per byte, and the
    /// GPU's per expert and token (`n + GPU_BASE` of them for one).
    rates: Mutex<(f64, f64, f64, f64)>,
    /// Events before and after a batch on the feed stream, and its bytes
    /// while its time is still to be read (else 0).
    timing: (P, P, Mutex<usize>),
    /// Tests: this many allocations fail, as when VRAM is full.
    #[cfg(test)]
    deny: std::sync::atomic::AtomicUsize,
    /// The int8 form of one input, while several matrices take it (`same_x`).
    shared_q: Mutex<Option<SharedQ>>,
    /// Device name.
    pub name: String,
    /// sm_75 or newer: the `mmq_*_t` kernels (int8 tensor-core products).
    tensor: bool,
    /// SMs of the device.
    sms: usize,
    /// `MAXES` words, one for each matrix in `St::scales`.
    maxes: u64,
}

impl Drop for Cuda {
    /// Give back what this instance took: the tests open many in one process.
    /// Errors are ignored: this may run while a panic unwinds.
    fn drop(&mut self) {
        // The copy threads first. One of them may be dropping the last `Arc`,
        // and cannot join itself.
        let here = std::thread::current().id();
        let later = self.later.get_mut().unwrap_or_else(|e| e.into_inner());
        if let Some(Later { jobs, thread, .. }) = later.take() {
            drop(jobs);
            if thread.thread().id() != here {
                let _ = thread.join();
            }
        }
        let copying = self.copying.get_mut().unwrap_or_else(|e| e.into_inner());
        if let Some(a) = copying.take()
            && a.thread.thread().id() != here
        {
            let _ = a.thread.join();
        }
        self.bind();
        // These hold pool buffers: into the pool before it is emptied.
        *self.shared_q.get_mut().unwrap_or_else(|e| e.into_inner()) = None;
        let st = self.st.get_mut().unwrap_or_else(|e| e.into_inner());
        st.consts.clear();
        let d = &self.d;
        let (side, event, behind) = self.side;
        let (feed, fed, ring) = &mut self.feed;
        let ring = ring.get_mut().unwrap_or_else(|e| e.into_inner()).0;
        let stage = self.stage.get_mut().unwrap_or_else(|e| e.into_inner()).0;
        let mut pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
        let vram = (pool.drain().flat_map(|c| c.1))
            .chain(st.weights.values().flatten().copied())
            .chain(st.slots.iter().flat_map(|s| s.chunks.iter().map(|c| c.0)))
            .chain((self.maxes != 0).then_some(self.maxes));
        // SAFETY: each was made by this instance and is freed once, after its
        // streams are idle. The context is shared: released, not destroyed.
        unsafe {
            for s in [self.stream, side, *feed] {
                (d.cuStreamSynchronize)(s);
            }
            for p in vram {
                (d.cuMemFree_v2)(p);
            }
            for p in [behind, ring, stage] {
                if p != 0 {
                    (d.cuMemFreeHost)(p as P);
                }
            }
            for e in [event, *fed, self.timing.0, self.timing.1] {
                (d.cuEventDestroy_v2)(e);
            }
            for s in [self.stream, side, *feed] {
                (d.cuStreamDestroy_v2)(s);
            }
            (d.cuModuleUnload)(self.module);
            (d.cuDevicePrimaryCtxRelease_v2)(self.dev);
        }
    }
}

// The context and stream may be used from any thread (`bind` makes the
// context current); callers do not run GPU work from two threads at once.
unsafe impl Send for Cuda {}
unsafe impl Sync for Cuda {}

fn align(n: usize) -> usize {
    n.next_multiple_of(256)
}

impl Cuda {
    /// The first NVIDIA GPU, or `None` (no driver, no device, no NVRTC). The
    /// largest expert is `expert_bytes`; the trunk weights take `trunk_bytes`.
    /// `big`: a (layer, expert bytes, experts) with larger experts, which get
    /// slots of their own, so that the others do not pay for their size.
    /// `THETASPOOL_VRAM_GB` caps the VRAM used (default: all free less 0.5 GB).
    pub fn new(
        expert_bytes: usize,
        big: Option<(usize, usize, usize)>,
        trunk_bytes: usize,
    ) -> Option<Self> {
        let d = Driver::load(Lib::open(DRIVER)?).ok()?;
        match Self::init(d, expert_bytes, big, trunk_bytes) {
            Ok(c) => Some(c),
            Err(e) => {
                eprintln!("cuda: {e}; running on the CPU");
                None
            }
        }
    }

    /// Whether a driver finds a device, without setting one up.
    pub fn present() -> bool {
        Lib::open(DRIVER)
            .and_then(|l| Driver::load(l).ok())
            .is_some_and(|d| unsafe { (d.cuInit)(0) } == 0)
    }

    fn init(
        d: Driver,
        expert_bytes: usize,
        big: Option<(usize, usize, usize)>,
        trunk_bytes: usize,
    ) -> Result<Self, String> {
        let err = |what: &str, r: i32| format!("{what} failed ({r})");
        unsafe {
            let r = (d.cuInit)(0);
            if r != 0 {
                // No device, or no driver for it.
                return Err(err("cuInit", r));
            }
            let mut dev = 0;
            (d.cuDeviceGet)(&mut dev, 0);
            let (mut major, mut minor) = (0, 0);
            (d.cuDeviceGetAttribute)(&mut major, 75, dev);
            (d.cuDeviceGetAttribute)(&mut minor, 76, dev);
            let mut sms = 0;
            (d.cuDeviceGetAttribute)(&mut sms, 16, dev);
            let mut name = [0 as c_char; 128];
            (d.cuDeviceGetName)(name.as_mut_ptr(), 128, dev);
            let name = CStr::from_ptr(name.as_ptr()).to_string_lossy().into_owned();
            let mut ctx = std::ptr::null_mut();
            let r = (d.cuDevicePrimaryCtxRetain)(&mut ctx, dev);
            if r != 0 {
                return Err(err("cuDevicePrimaryCtxRetain", r));
            }
            (d.cuCtxSetCurrent)(ctx);
            let tensor = major * 10 + minor >= 75;
            let ptx = compile((major * 10 + minor) as u32)?;
            let mut module = std::ptr::null_mut();
            let r = (d.cuModuleLoadData)(&mut module, ptx.as_ptr().cast());
            if r != 0 {
                // An NVRTC newer than the driver writes PTX the driver cannot read.
                return Err(err(
                    "loading the kernels (is NVRTC newer than the driver?)",
                    r,
                ));
            }
            let mut funcs = HashMap::new();
            let mmq = TYPES.iter().filter(|t| int_path(t.0));
            let names = (TYPES
                .iter()
                .map(|t| t.1)
                .flat_map(|n| ["", "_1", "_4"].map(|k| &*format!("mm_{n}{k}").leak())))
            .chain(["mm_f32_t", "mm_f16_t", "mm_bf16_t"])
            .chain(
                tensor
                    .then_some([
                        "mmq_q8_0_t2",
                        "mmq_q4_k_t128",
                        "mmq_mxfp4_t128",
                        "mm_bf16_h",
                        "mm_bf16_b",
                        "mm_q8_0_b",
                        "attention_h",
                        "attention_h32",
                        "attention_oss",
                        "attention_oss8",
                        "sel_mask",
                    ])
                    .into_iter()
                    .flatten(),
            )
            .chain(
                TYPES
                    .iter()
                    .filter(|t| tensor && int_path(t.0) && t.0 != GgmlType::Q6K)
                    .map(|t| &*format!("mmq_{}_t", t.1).leak()),
            )
            .chain(
                mmq.flat_map(|t| ["", "_1", "_4"].map(|n| format!("mmq_{}{n}", t.1)))
                    .map(|n| &*n.leak()),
            );
            for n in names.chain(OPS) {
                let c = CString::new(n).unwrap();
                let mut f = std::ptr::null_mut();
                let r = (d.cuModuleGetFunction)(&mut f, module, c.as_ptr());
                if r != 0 {
                    return Err(err(n, r));
                }
                funcs.insert(n, f);
            }
            let mut stream = std::ptr::null_mut();
            (d.cuStreamCreate)(&mut stream, 0);
            let (mut side, mut event, mut behind) = Default::default();
            (d.cuStreamCreate)(&mut side, 0);
            (d.cuEventCreate)(&mut event, 0);
            if (d.cuMemHostAlloc)(&mut behind, SIDE, 0) != 0 {
                behind = std::ptr::null_mut();
            }
            let (mut feed, mut fed, mut ring) = Default::default();
            (d.cuStreamCreate)(&mut feed, 0);
            (d.cuEventCreate)(&mut fed, 0);
            let (mut t0, mut t1) = Default::default();
            (d.cuEventCreate)(&mut t0, 0);
            (d.cuEventCreate)(&mut t1, 0);
            if (d.cuMemHostAlloc)(&mut ring, FEED, 0) != 0 {
                ring = std::ptr::null_mut();
            }
            let mut stage = std::ptr::null_mut();
            if (d.cuMemHostAlloc)(&mut stage, STAGE, 0) != 0 {
                stage = std::ptr::null_mut();
            }
            // Taken once, not beside each matrix: an odd size would take the
            // matrix another page of VRAM, which the expert slots count on.
            let mut maxes = 0;
            if (d.cuMemAlloc_v2)(&mut maxes, 4 * MAXES) != 0 {
                maxes = 0;
            }
            let (mut free, mut total) = (0, 0);
            (d.cuMemGetInfo_v2)(&mut free, &mut total);
            let usable = std::env::var("THETASPOOL_VRAM_GB")
                .ok()
                .and_then(|v| v.parse::<f64>().ok())
                .map_or(free.saturating_sub(512 << 20), |g| (g * 1e9) as usize);
            let bytes = align(expert_bytes) + 3 * 256;
            let room = usable.saturating_sub(trunk_bytes + HEADROOM);
            // ponytail: all the large experts, up to 1/8 of the room; share
            // one byte budget if a model has more of them than fit there.
            let (big_from, big_bytes, big_max) = big.map_or((usize::MAX, 0, 0), |(l, b, n)| {
                let b = align(b) + 3 * 256;
                (l, b, n.min(room / 8 / b))
            });
            let max = (room - big_max * big_bytes) / bytes.max(1);
            eprintln!(
                "cuda: {name} (sm_{major}{minor}), {:.1} of {:.1} GB free; room for {} experts ({:.1} GB)",
                free as f64 / 1e9,
                total as f64 / 1e9,
                max + big_max,
                (max * bytes + big_max * big_bytes) as f64 / 1e9
            );
            let pool = |max, bytes| Slots {
                max,
                most: max,
                bytes,
                ..Default::default()
            };
            let gpu = Self {
                allocs: AtomicUsize::new(0),
                runs: Mutex::new(HashMap::new()),
                prompt: AtomicBool::new(false),
                d,
                dev,
                ctx,
                module,
                stream,
                side: (side, event, behind as usize),
                funcs,
                pool: Arc::default(),
                stage: Mutex::new((stage as usize, 0)),
                feed: (feed, fed, Mutex::new((ring as usize, 0))),
                rates: Mutex::default(),
                timing: (t0, t1, Mutex::new(0)),
                #[cfg(test)]
                deny: Default::default(),
                ringed: !ring.is_null(),
                ahead: Mutex::default(),
                copying: Mutex::default(),
                later: Mutex::default(),
                stop: AtomicBool::new(false),
                shared_q: Mutex::new(None),
                st: Mutex::new(St {
                    slots: [pool(max, bytes), pool(big_max, big_bytes)],
                    big_from,
                    ..Default::default()
                }),
                name,
                tensor,
                sms: sms as usize,
                maxes,
            };
            // Before the trunk fills VRAM: the MTP block computes last, and a
            // few MB short sent its experts to the CPU on a first prompt.
            {
                let mut st = gpu.st.lock().unwrap();
                let s = &mut st.slots[1];
                while gpu.grow(s, s.max) {}
            }
            Ok(gpu)
        }
    }

    fn bind(&self) {
        unsafe { (self.d.cuCtxSetCurrent)(self.ctx) };
    }

    fn ok(&self, r: i32, what: &str) {
        if r != 0 {
            let mut s: *const c_char = std::ptr::null();
            unsafe { (self.d.cuGetErrorString)(r, &mut s) };
            let msg = if s.is_null() {
                format!("error {r}")
            } else {
                unsafe { CStr::from_ptr(s) }.to_string_lossy().into_owned()
            };
            panic!("cuda: {what}: {msg}");
        }
    }

    /// Wait for all work so far.
    pub fn sync(&self) {
        self.bind();
        self.ok(unsafe { (self.d.cuStreamSynchronize)(self.stream) }, "sync");
    }

    /// cuMemAlloc, or None when VRAM is full.
    /// Tests: at most `max` expert slots, grown `step` at a time, so VRAM is
    /// held in several chunks.
    #[cfg(test)]
    pub(crate) fn test_slots(&self, max: usize, step: usize) {
        let s = &mut self.st.lock().unwrap().slots[0];
        (s.max, s.most) = (max, max);
        while s.all.len() < max && self.grow(s, (s.all.len() + step).min(max)) {}
    }

    /// Tests: copies cost so much that a reply's misses go to the CPU.
    #[cfg(test)]
    pub(crate) fn test_dear_copies(&self) {
        self.rates.lock().unwrap().1 = 1.0;
    }

    /// Tests: fail the next `n` allocations, after dropping the idle buffers
    /// so that there are some.
    #[cfg(test)]
    pub(crate) fn test_full(&self, n: usize) {
        self.join_copy();
        self.later_issued(true);
        self.drain(0);
        self.deny.store(n, Ordering::Relaxed);
    }

    /// `bytes` of fresh device memory, or None when the GPU has no room.
    fn alloc_raw(&self, bytes: usize) -> Option<u64> {
        self.bind();
        let mut p = 0;
        self.allocs.fetch_add(1, Ordering::Relaxed);
        #[cfg(test)]
        if self.deny.load(Ordering::Relaxed) > 0 {
            self.deny.fetch_sub(1, Ordering::Relaxed);
            return None;
        }
        (unsafe { (self.d.cuMemAlloc_v2)(&mut p, bytes) } == 0).then_some(p)
    }

    /// Free the pool's idle buffers of `from` bytes or more.
    fn drain(&self, from: usize) {
        // The side stream's copies too: they read pool buffers.
        self.sync();
        if self.side.2 != 0 {
            self.ok(unsafe { (self.d.cuStreamSynchronize)(self.side.0) }, "sync");
        }
        for (_, v) in self
            .pool
            .lock()
            .unwrap()
            .iter_mut()
            .filter(|c| *c.0 >= from)
        {
            for p in v.drain(..) {
                let _ = unsafe { (self.d.cuMemFree_v2)(p) };
            }
        }
    }

    /// `bytes` of device memory. Once the experts have taken all of VRAM, give
    /// up as many slots as it needs and no more: the pool keeps what it holds,
    /// so steady decoding stops allocating. Only with no slot left to give are
    /// its idle buffers freed.
    fn alloc_keep(&self, st: &mut St, bytes: usize) -> Option<u64> {
        if let Some(p) = self.alloc_raw(bytes) {
            return Some(p);
        }
        self.sync();
        // A chunk given up below may hold slots that `prefetch` is filling.
        // Without `stop` it sends them all: nothing unsent stays in the map.
        self.join_copy();
        // Likewise a reply's copies, queued ones too (the worker takes no `st`).
        self.later_issued(true);
        self.ok(unsafe { (self.d.cuStreamSynchronize)(self.feed.0) }, "sync");
        loop {
            // Counted, not asked of the driver: what is freed stays in its
            // heaps, where the next allocations come from.
            let mut freed = 0;
            while freed < bytes {
                let Some(n) = self.shed(st) else {
                    self.drain(0);
                    return self.alloc_raw(bytes);
                };
                freed += n;
            }
            if let Some(p) = self.alloc_raw(bytes) {
                return Some(p);
            }
        }
    }

    /// A slot: a free one, else the least recently used one's that the latest
    /// call does not use, its expert back to RAM. `pass`: the key to go out
    /// first again when it took another's place.
    /// Also returns the expert that had the slot.
    fn take_slot(
        &self,
        s: &mut Slots,
        load: Load,
        pass: Option<Key>,
        victims: &mut Victims,
    ) -> Option<(u64, Option<(Key, Entry)>)> {
        if s.free.is_empty() && s.all.len() < s.max && !self.grow(s, s.max) {
            s.max = s.all.len();
        }
        if let Some(slot) = s.free.pop() {
            return Some((slot, None));
        }
        let k = victims.get_or_insert_with(|| Oldest::new(s)).pop()?;
        let old = s.map.remove(&k)?;
        let (slot, _, sh) = old;
        load.give(k, |i, b| {
            let o = sh[..i].iter().map(|m| align(m.bytes()) as u64).sum::<u64>();
            self.read_into(slot + o, b);
        });
        s.passing.extend(pass);
        Some((slot, Some((k, old))))
    }

    /// More slots in one allocation: cuMemAlloc rounds each up to 2 MB, a
    /// tenth and more of an expert. False when there are as many as `max` or
    /// VRAM is full.
    fn grow(&self, s: &mut Slots, max: usize) -> bool {
        // No bytes: the large pool of a model without large experts.
        let n = (CHUNK / s.bytes.max(1))
            .max(1)
            .min(max.saturating_sub(s.all.len()));
        if n == 0 {
            return false;
        }
        let Some(p) = self.alloc_raw(n * s.bytes) else {
            return false;
        };
        let slots = (0..n as u64).map(|i| p + i * s.bytes as u64);
        s.all.extend(slots.clone());
        s.free.extend(slots);
        s.chunks.push((p, p + (n * s.bytes) as u64));
        true
    }

    /// Give up one chunk of expert slots and return its size; None when there
    /// is none to give. The stream must be idle.
    fn shed(&self, st: &mut St) -> Option<usize> {
        let (s, i) = st.slots.iter_mut().find_map(|s| {
            // Not the experts of the latest call: its kernels may still be queued.
            let now = s.tick;
            let used: Vec<u64> = s.map.values().filter(|v| v.1 >= now).map(|v| v.0).collect();
            let i = (0..s.chunks.len()).rev().find(|&i| {
                let (a, b) = s.chunks[i];
                !used.iter().any(|&p| a <= p && p < b)
            })?;
            Some((s, i))
        })?;
        let (a, b) = s.chunks.remove(i);
        let inside = |p: u64| a <= p && p < b;
        s.map.retain(|_, v| !inside(v.0));
        s.all.retain(|&p| !inside(p));
        s.free.retain(|&p| !inside(p));
        s.max = s.all.len();
        let _ = unsafe { (self.d.cuMemFree_v2)(a) };
        Some((b - a) as usize)
    }

    /// A batch of `t` tokens starts.
    pub fn batch(&self, t: usize) {
        if t > 16 {
            self.prompt.store(true, Ordering::Relaxed);
        } else if self.prompt.swap(false, Ordering::Relaxed) {
            self.end_prompt();
        }
    }

    /// The prompt's chunks are over: free its large buffers and take the slots
    /// it borrowed back. Only here, never on a miss.
    fn end_prompt(&self) {
        self.drain(BIG);
        let mut st = self.st.lock().unwrap();
        // The large experts first: they are few.
        for s in st.slots.iter_mut().rev() {
            while self.grow(s, s.most) {}
            s.max = s.all.len();
        }
    }

    /// Calls of cuMemAlloc so far.
    pub fn allocations(&self) -> usize {
        self.allocs.load(Ordering::Relaxed)
    }

    /// A zeroed device buffer of at least `bytes` bytes.
    pub fn buf(&self, bytes: usize) -> DevBuf {
        let b = self.scratch(bytes);
        self.bind();
        self.ok(
            unsafe { (self.d.cuMemsetD8Async)(b.ptr, 0, b.class, self.stream) },
            "memset",
        );
        b
    }

    /// A device buffer of at least `bytes` bytes holding old values: only for
    /// one that is written before it is read. A memset is a driver call, and a
    /// decode token takes thousands of buffers.
    pub fn scratch(&self, bytes: usize) -> DevBuf {
        // Eight classes to each power of two: at most 1/8 of a buffer unused.
        let step = (bytes.max(4096).next_power_of_two() / 16).max(256);
        let class = bytes.max(1).next_multiple_of(step);
        let reused = self.pool.lock().unwrap().get_mut(&class).and_then(Vec::pop);
        // Short of memory: give up expert slots (they refill from RAM).
        let ptr = reused
            // Without the lock, which a caller may hold; with it only once
            // VRAM is full.
            .or_else(|| self.alloc_raw(class))
            .or_else(|| self.alloc_keep(&mut self.st.lock().unwrap(), class))
            .unwrap_or_else(|| panic!("cuda: out of memory for {class} bytes"));
        DevBuf {
            ptr,
            class,
            pool: self.pool.clone(),
        }
    }

    /// Copy `data` to device address `dst`.
    pub fn put<T: Copy>(&self, dst: u64, data: &[T]) {
        if data.is_empty() {
            return;
        }
        self.bind();
        let n = size_of_val(data);
        let mut src = data.as_ptr().cast::<u8>();
        let mut stage = self.stage.lock().unwrap();
        if stage.0 != 0 && n <= STAGE / 4 {
            // Through the pinned ring; when it wraps, earlier copies must be done.
            if stage.1 + n > STAGE {
                self.sync();
                stage.1 = 0;
            }
            let p = (stage.0 + stage.1) as *mut u8;
            unsafe { std::ptr::copy_nonoverlapping(src, p, n) };
            src = p;
            stage.1 += align(n);
        }
        let r = unsafe { (self.d.cuMemcpyHtoDAsync_v2)(dst, src.cast(), n, self.stream) };
        drop(stage);
        self.ok(r, "copy to GPU");
    }

    /// `put` of many pieces: they are copied into the pinned ring on all
    /// threads, which is what a long prompt's experts wait for.
    pub fn put_many(&self, pieces: &[(u64, &[u8])]) {
        self.put_through(pieces, &self.stage, STAGE, self.stream);
    }

    /// `put_many` through the pinned `ring` of `size` bytes, on `stream`.
    fn put_through(
        &self,
        mut pieces: &[(u64, &[u8])],
        ring: &Mutex<(usize, usize)>,
        size: usize,
        stream: P,
    ) -> usize {
        use rayon::prelude::*;
        self.bind();
        // Not the main thread's own uploads: it has the next kernels to
        // launch, and would wait here instead.
        let paced = stream == self.feed.0 && std::thread::current().name() == Some("feed");
        while let Some(&(dst, first)) = pieces.first() {
            let mut stage = ring.lock().unwrap();
            if stage.0 == 0 || first.len() > size / 4 {
                drop(stage);
                self.put(dst, first);
                pieces = &pieces[1..];
                continue;
            }
            // As many as fit in what is left of the ring.
            let mut at = Vec::new();
            let mut end = stage.1;
            for (_, p) in pieces {
                let batch = end - stage.1;
                if end + p.len() > size || at.len() >= 64 || paced && batch >= PACE {
                    break;
                }
                at.push(stage.0 + end);
                end += align(p.len());
            }
            if paced {
                // Whole experts a batch: three pieces each.
                at.truncate(at.len() / 3 * 3);
                end = at
                    .len()
                    .checked_sub(1)
                    .map_or(stage.1, |i| at[i] - stage.0 + align(pieces[i].1.len()));
            }
            if at.is_empty() {
                self.ok(unsafe { (self.d.cuStreamSynchronize)(stream) }, "sync");
                stage.1 = 0;
                continue;
            }
            let (now, rest) = pieces.split_at(at.len());
            now.par_iter().zip(&at).for_each(|((_, p), &a)| {
                // SAFETY: `a` is this piece's own part of the pinned ring.
                unsafe { std::ptr::copy_nonoverlapping(p.as_ptr(), a as *mut u8, p.len()) };
            });
            // Only once the batch before has landed: the GPU copies in the
            // order it was asked, so what the main stream sends to the GPU
            // meanwhile waits for one batch, not for all of them.
            if paced {
                self.ok(unsafe { (self.d.cuStreamSynchronize)(stream) }, "sync");
                if self.stop.load(Ordering::Relaxed) {
                    return pieces.len();
                }
            }
            for (&(dst, p), &a) in now.iter().zip(&at) {
                let r = unsafe {
                    (self.d.cuMemcpyHtoDAsync_v2)(dst, (a as *const u8).cast(), p.len(), stream)
                };
                self.ok(r, "copy to GPU");
            }
            stage.1 = end;
            pieces = rest;
        }
        0
    }

    /// Copy `bytes` from device address `src` to `dst` on the stream.
    pub fn copy_d2d(&self, dst: u64, src: u64, bytes: usize) {
        if bytes == 0 {
            return;
        }
        self.bind();
        let r = unsafe { (self.d.cuMemcpyDtoDAsync_v2)(dst, src, bytes, self.stream) };
        self.ok(r, "copy on GPU");
    }

    /// A new device buffer holding `data`.
    pub fn upload<T: Copy>(&self, data: &[T]) -> DevBuf {
        let b = self.scratch(size_of_val(data));
        self.put(b.ptr, data);
        b
    }

    /// Rows of f32 packed one after another in a new buffer.
    pub fn upload_rows(&self, rows: &[impl AsRef<[f32]>]) -> DevBuf {
        let flat: Vec<f32> = rows
            .iter()
            .flat_map(|r| r.as_ref().iter().copied())
            .collect();
        self.upload(&flat)
    }

    /// The first `n` f32s at `src`, once the work so far has run.
    pub fn read(&self, src: u64, n: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; n];
        self.read_into(src, bytemuck_mut(&mut out));
        out
    }

    /// Start a `read` of `n` f32 that work launched after it does not delay:
    /// it is copied on a side stream once the work so far is done. False when
    /// it cannot (too big). One at a time; `finish_read` takes the values.
    // No lock: the model runs one batch at a time (the server holds its engine).
    pub fn start_read(&self, src: u64, n: usize) -> bool {
        let (side, event, buf) = self.side;
        if buf == 0 || n == 0 || 4 * n > SIDE {
            return false;
        }
        self.bind();
        unsafe {
            self.ok((self.d.cuEventRecord)(event, self.stream), "event");
            self.ok((self.d.cuStreamWaitEvent)(side, event, 0), "wait event");
            let r = (self.d.cuMemcpyDtoHAsync_v2)((buf as *mut u8).cast(), src, 4 * n, side);
            self.ok(r, "copy from GPU");
        }
        true
    }

    pub fn finish_read(&self, n: usize) -> Vec<f32> {
        self.bind();
        self.ok(unsafe { (self.d.cuStreamSynchronize)(self.side.0) }, "sync");
        // SAFETY: the copy of `start_read` is done and filled `n` values.
        unsafe { std::slice::from_raw_parts(self.side.2 as *const f32, n) }.to_vec()
    }

    /// `out.len()` bytes from `src`, waiting for them.
    pub fn read_into(&self, src: u64, out: &mut [u8]) {
        self.bind();
        let n = out.len();
        let mut stage = self.stage.lock().unwrap();
        // Through the pinned ring when it fits: stream order puts this copy
        // after the uploads still reading the ring, and the sync ends them all.
        let pinned = stage.0 != 0 && n <= STAGE;
        let dst = if pinned {
            stage.0 as *mut u8
        } else {
            out.as_mut_ptr()
        };
        if n > 0 {
            let r = unsafe { (self.d.cuMemcpyDtoHAsync_v2)(dst.cast(), src, n, self.stream) };
            self.ok(r, "copy from GPU");
        }
        self.sync();
        if pinned {
            stage.1 = 0;
            unsafe { std::ptr::copy_nonoverlapping(dst, out.as_mut_ptr(), n) };
        }
    }

    /// Whether a matrix has a kernel.
    pub fn supports(&self, m: &QMatrix) -> bool {
        m.cols.is_multiple_of(32) && TYPES.iter().any(|t| t.0 == m.ty)
    }

    /// `m`'s bytes on the GPU, copied on first use and kept; None when it has
    /// no kernel or does not fit.
    pub fn weight(&self, m: &QMatrix) -> Option<u64> {
        if !self.supports(m) {
            return None;
        }
        let key = (m.data.as_ptr() as usize, m.data.len());
        let mut st = self.st.lock().unwrap();
        if let Some(w) = st.weights.get(&key) {
            return *w;
        }
        // The big half tile's scale needs the largest weight: found on the GPU,
        // into a word of `maxes`.
        let step = match m.ty {
            GgmlType::Q8_0 if self.tensor => 34,
            GgmlType::BF16 if self.tensor => 2,
            _ => 0,
        };
        let p = self.alloc_keep(&mut st, m.data.len());
        if let Some(p) = p {
            self.put(p, m.data);
            let at = st.scales.len();
            if let Some(n) = m.data.len().checked_div(step)
                && self.maxes != 0
                && at < MAXES
            {
                let mx = self.maxes + 4 * at as u64;
                self.put(mx, &[0u32]);
                self.max16(p, n, step, mx);
                st.scales.insert(p, mx);
            }
        }
        st.weights.insert(key, p);
        p
    }

    /// The GPU copy of a small f32 tensor named `key`, made by `f` on first use.
    pub fn consts(&self, key: &str, f: impl FnOnce() -> Vec<f32>) -> u64 {
        if let Some(b) = self.st.lock().unwrap().consts.get(key) {
            return b.ptr;
        }
        // Uploaded without the lock: `scratch` takes it when VRAM is full.
        let b = self.upload(&f());
        self.st
            .lock()
            .unwrap()
            .consts
            .entry(key.to_string())
            .or_insert(b)
            .ptr
    }

    /// The largest of the `n` 16-bit floats at `w`, `step` bytes apart, into the
    /// zeroed word at `mx`.
    fn max16(&self, w: u64, n: usize, step: usize, mx: u64) {
        let a: [Arg; 4] = [w.into(), mx.into(), n.into(), step.into()];
        self.launch("max16", [4 * self.sms, 1, 1], 256, &a);
    }

    /// Where `weight` had the matrix at `w` measured. Its own function, so the
    /// lock does not outlive the look-up.
    fn weight_scale(&self, w: u64) -> Option<u64> {
        self.st.lock().unwrap().scales.get(&w).copied()
    }

    /// Whether the tensor core kernels are there.
    pub fn tensor(&self) -> bool {
        self.tensor
    }

    /// Matrices that take `x` while the result is held quantise it once; `x`
    /// must not change until then.
    pub fn same_x(&self, x: u64) -> SameX<'_> {
        *self.shared_q.lock().unwrap() = Some(SharedQ {
            x,
            quant: None,
            half: None,
        });
        SameX(self)
    }

    /// The first `nb` 32-value blocks of `x` as int8.
    fn quant(&self, x: u64, nb: usize, coarse: bool) -> Quant {
        let mut shared = self.shared_q.lock().unwrap();
        let mut slot = shared.as_mut().filter(|s| s.x == x);
        if let Some((n, c, q)) = slot.as_ref().and_then(|s| s.quant.as_ref())
            && *n >= nb
            && *c == coarse
        {
            return q.clone();
        }
        let q = Arc::new([nb * 32, nb * 4, nb * 4].map(|n| self.scratch(n)));
        let a: [Arg; 6] = [
            x.into(),
            (&q[0]).into(),
            (&q[1]).into(),
            (&q[2]).into(),
            nb.into(),
            (coarse as u32).into(),
        ];
        self.launch("quant_q8", [nb.div_ceil(8), 1, 1], 256, &a);
        if let Some(s) = slot.take() {
            s.quant = Some((nb, coarse, q.clone()));
        }
        q
    }

    /// The first `rows` rows of `x` (`cols` wide) in half.
    fn half(&self, x: u64, rows: usize, cols: usize) -> Half {
        let mut shared = self.shared_q.lock().unwrap();
        let mut slot = shared.as_mut().filter(|s| s.x == x);
        if let Some((n, h)) = slot.as_ref().and_then(|s| s.half.as_ref())
            && *n >= rows
        {
            return h.clone();
        }
        let h = Arc::new([rows * cols * 2, rows * 4].map(|n| self.scratch(n)));
        let a: [Arg; 4] = [x.into(), (&h[0]).into(), (&h[1]).into(), cols.into()];
        self.launch("to_half", [rows, 1, 1], 256, &a);
        if let Some(s) = slot.take() {
            s.half = Some((rows, h.clone()));
        }
        h
    }

    /// gpt-oss attention of a few tokens (a reply): the 8 query heads of a KV
    /// head read each key and value once, and the keys are split between thread
    /// blocks. `[q, k, v, out, sinks]`, sinks 0 for none; `hd` a multiple of 4,
    /// at most 128; `nh` = 8 `nkv`; `window` 0 for all the keys.
    pub fn attention_oss_few(
        &self,
        [q, k, v, out, sinks]: [u64; 5],
        [nh, nkv, hd]: [usize; 3],
        t: usize,
        pos: usize,
        window: usize,
        scale: f32,
    ) {
        /// Keys a thread block takes: two rounds of its 128 threads.
        const KEYS: usize = 256;
        let seen = if window > 0 {
            window.min(pos + t)
        } else {
            pos + t
        };
        let parts = seen.div_ceil(KEYS);
        let part = self.scratch(t * nh * parts * (hd + 2) * 4);
        let block = hd.next_multiple_of(32);
        self.launch(
            "attention_oss_part",
            [nh / 8, t, parts],
            2 * block,
            &[
                q.into(),
                k.into(),
                v.into(),
                (&part).into(),
                hd.into(),
                nh.into(),
                nkv.into(),
                pos.into(),
                window.into(),
                scale.into(),
                KEYS.into(),
            ],
        );
        self.launch(
            "attention_oss_join",
            [nh, t, 1],
            block,
            &[
                (&part).into(),
                sinks.into(),
                out.into(),
                hd.into(),
                nh.into(),
                parts.into(),
            ],
        );
    }

    /// `n` f32 keys at `k` and as many values at `v` into their f16 caches at
    /// `kc` and `vc`.
    pub fn kv_half(&self, [k, kc, v, vc]: [u64; 4], n: usize) {
        self.launch(
            "kv_half",
            [n.div_ceil(256), 1, 1],
            256,
            &[k.into(), kc.into(), v.into(), vc.into(), n.into()],
        );
    }

    /// Run kernel `name` on `grid` blocks of `block` threads.
    pub fn launch(&self, name: &str, grid: [usize; 3], block: usize, args: &[Arg]) {
        if grid.contains(&0) {
            return;
        }
        let f = *self
            .funcs
            .get(name)
            .unwrap_or_else(|| panic!("no CUDA kernel {name}"));
        // Each argument in 8 bytes; the driver reads 4 of them for u32 and f32.
        let mut vals: Vec<u64> = args
            .iter()
            .map(|a| match *a {
                Arg::P(p) => p,
                Arg::U(u) => u as u64,
                Arg::F(f) => f.to_bits() as u64,
            })
            .collect();
        let mut ptrs: Vec<P> = vals.iter_mut().map(|v| (v as *mut u64).cast()).collect();
        self.bind();
        let [x, y, z] = grid.map(|g| g as u32);
        let r = unsafe {
            (self.d.cuLaunchKernel)(
                f,
                x,
                y,
                z,
                block as u32,
                1,
                1,
                0,
                self.stream,
                ptrs.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        self.ok(r, name);
    }

    /// `y[u] = m x[idx[u] or u] (+ bias)` for `ntok` users; `w` is `m`'s
    /// bytes on the GPU.
    #[allow(clippy::too_many_arguments)]
    pub fn mm(
        &self,
        m: &QMatrix,
        w: u64,
        x: u64,
        idx: Option<u64>,
        ntok: usize,
        y: u64,
        bias: Option<u64>,
    ) {
        self.mm_kernel(
            m.into(),
            [w, 0, 0],
            (x, ntok),
            idx,
            y,
            [bias.unwrap_or(0), 0],
            ntok,
            ntok,
            dense_tiled(ntok, m.rows),
            1,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn mm_kernel(
        &self,
        m: Shape,
        [w, wtab, off]: [u64; 3],
        (x, xrows): (u64, usize),
        idx: Option<u64>,
        y: u64,
        [bias, bid]: [u64; 2],
        ntok: usize,
        most: usize,
        tiled: bool,
        nmat: usize,
    ) {
        let name = TYPES.iter().find(|t| t.0 == m.ty).expect("matrix type").1;
        let Shape {
            rows,
            cols,
            row_bytes,
            ..
        } = m;
        // Fewer registers for one user per matrix (decode) or a few (a draft's
        // verify): the kernel built for that many is much faster.
        let (few, nt) = match most {
            1 => ("_1", 1),
            2..=4 => ("_4", 4),
            _ => ("", NT),
        };
        // Not for Q6_K: two scales per sub.
        let tiled = tiled && m.ty != GgmlType::Q6K;
        // A dense prompt product with a 256 x 128 block for every SM: the big
        // half tile, one block an SM.
        if matches!(m.ty, GgmlType::Q8_0 | GgmlType::BF16)
            && tiled
            && self.tensor
            && wtab == 0
            && off == 0
            && idx.is_none()
            && cols % 64 == 0
            && rows.div_ceil(256) * ntok.div_ceil(128) >= self.sms
            && let Some(sc) = self.weight_scale(w)
        {
            let half = self.half(x, ntok, cols);
            let [xh, inv] = &*half;
            self.launch(
                &format!("mm_{name}_b"),
                [ntok.div_ceil(128), rows.div_ceil(256), 1],
                256,
                &[
                    w.into(),
                    0u64.into(),
                    0u64.into(),
                    xh.into(),
                    inv.into(),
                    0u64.into(),
                    y.into(),
                    bias.into(),
                    bid.into(),
                    rows.into(),
                    cols.into(),
                    row_bytes.into(),
                    ntok.into(),
                    sc.into(),
                ],
            );
            return;
        }
        if int_path(m.ty) {
            // x as int8 per 32 values, then the integer kernel.
            let quant = self.quant(x, xrows * cols / 32, m.ty == GgmlType::Q4K);
            let [q, d, s] = &*quant;
            // 128 rows a block, when that still leaves every SM a block: the
            // same results, the activations read half as often.
            let wide = m.ty == GgmlType::Q8_0
                && cols % 128 == 0
                && rows > 64
                && rows.div_ceil(128) * most.div_ceil(64) * nmat >= self.sms;
            // And 128 users a block, past 64 of them.
            let long = matches!(m.ty, GgmlType::Q4K | GgmlType::MXFP4) && most > 64;
            let (few, nt, nr) = if tiled && self.tensor {
                let t = match (wide, long) {
                    (true, _) => "_t2",
                    (_, true) => "_t128",
                    _ => "_t",
                };
                (t, if t == "_t128" { 128 } else { 64 }, 64)
            } else {
                (
                    few,
                    nt,
                    8 * if m.ty == GgmlType::Q4K && nt == 4 {
                        4
                    } else {
                        QR
                    },
                )
            };
            self.launch(
                &format!("mmq_{name}{few}"),
                if few == "_t2" {
                    [most.div_ceil(64), rows.div_ceil(128), nmat]
                } else {
                    [rows.div_ceil(nr), most.div_ceil(nt), nmat]
                },
                256,
                &[
                    w.into(),
                    wtab.into(),
                    off.into(),
                    q.into(),
                    d.into(),
                    s.into(),
                    idx.unwrap_or(0).into(),
                    y.into(),
                    bias.into(),
                    bid.into(),
                    rows.into(),
                    cols.into(),
                    row_bytes.into(),
                    ntok.into(),
                ],
            );
            return;
        }
        // BF16 on tensor cores in half, where it would take the float tile.
        if m.ty == GgmlType::BF16
            && tiled
            && self.tensor
            && cols % 16 == 0
            && rows.div_ceil(128) * most.div_ceil(64) * nmat >= self.sms
        {
            self.launch(
                "mm_bf16_h",
                [most.div_ceil(64), rows.div_ceil(128), nmat],
                256,
                &[
                    w.into(),
                    wtab.into(),
                    off.into(),
                    x.into(),
                    idx.unwrap_or(0).into(),
                    y.into(),
                    bias.into(),
                    bid.into(),
                    rows.into(),
                    cols.into(),
                    row_bytes.into(),
                    ntok.into(),
                ],
            );
            return;
        }
        // Float weights and many users: the tiled kernel.
        let (few, nt, nr) = match m.ty {
            GgmlType::F32 | GgmlType::F16 | GgmlType::BF16 if tiled && cols % 16 == 0 => {
                ("_t", 64, 64)
            }
            GgmlType::F32 | GgmlType::F16 | GgmlType::BF16 => (few, nt, 8 * FR),
            _ => (few, nt, 8),
        };
        self.launch(
            &format!("mm_{name}{few}"),
            [rows.div_ceil(nr), most.div_ceil(nt), nmat],
            256,
            &[
                w.into(),
                wtab.into(),
                off.into(),
                x.into(),
                idx.unwrap_or(0).into(),
                y.into(),
                bias.into(),
                bid.into(),
                rows.into(),
                cols.into(),
                row_bytes.into(),
                ntok.into(),
            ],
        );
    }

    /// `m` times each of `xs`, waiting for the result; None when `m` has no
    /// kernel or no room on the GPU.
    pub fn matmul(&self, m: &QMatrix, xs: &[impl AsRef<[f32]>]) -> Option<Vec<Vec<f32>>> {
        let w = self.weight(m)?;
        let x = self.upload_rows(xs);
        let y = self.buf(xs.len() * m.rows * 4);
        self.mm(m, w, x.ptr, None, xs.len(), y.ptr, None);
        let v = self.read(y.ptr, xs.len() * m.rows);
        Some(v.chunks(m.rows).map(<[f32]>::to_vec).collect())
    }

    /// `g = act(g, u)` over `n` values.
    pub fn glu(&self, act: Glu, g: u64, u: u64, n: usize) {
        let grid = [n.div_ceil(256), 1, 1];
        match act {
            Glu::SwiGlu => self.launch("swiglu", grid, 256, &[g.into(), u.into(), n.into()]),
            Glu::SwiGluOai { alpha, limit } => self.launch(
                "swiglu_oai",
                grid,
                256,
                &[g.into(), u.into(), n.into(), alpha.into(), limit.into()],
            ),
        }
    }

    /// The gate, up and down matrices of experts `ids` of `layer` on the
    /// GPU and their shapes. Misses come from `load` (the RAM expert cache),
    /// which then drops them; evicted experts go back to it. So the two
    /// caches hold different experts. None when they cannot all be resident
    /// at once or have no kernel.
    #[allow(clippy::type_complexity)]
    fn resident(
        &self,
        layer: usize,
        ids: &[usize],
        load: Load,
        prompt: bool,
    ) -> io::Result<Option<Resident>> {
        let mut st = self.st.lock().unwrap();
        let pool = (layer >= st.big_from) as usize;
        let s = &mut st.slots[pool];
        if ids.len() > s.max {
            return Ok(None);
        }
        // Only now that the kernels reading them are launched: until then they
        // must count as the latest call's, which `alloc_keep` does not free.
        for k in std::mem::take(&mut s.passing) {
            if let Some(v) = s.map.get_mut(&k) {
                v.1 = 0;
            }
        }
        s.passing = std::mem::take(&mut s.coming);
        s.tick += 1;
        let tick = s.tick;
        let key = |e: usize| (layer as u16, e as u16);
        for &e in ids {
            if let Some(v) = s.map.get_mut(&key(e)) {
                v.1 = tick;
            }
        }
        let missing: Vec<usize> = ids
            .iter()
            .copied()
            .filter(|&e| !s.map.contains_key(&key(e)))
            .collect();
        let mut loaded = if missing.is_empty() {
            vec![]
        } else {
            load.get(layer, &missing)?
        }
        .into_iter();
        let mut out = Vec::with_capacity(ids.len());
        let mut shape = None;
        // A prompt that needs more experts than VRAM holds would replace all
        // of them on every pass. What it loads over another expert goes first
        // out again, so it cycles through a few slots and the rest stay.
        // New experts are copied all at once, after their slots are known.
        let mut loaded_to = Vec::new();
        let mut victims = None;
        let fits = 'all: {
            for &e in ids {
                let (slot, sh) = if let Some(v) = s.map.get(&key(e)) {
                    s.hits += 1;
                    (v.0, v.2)
                } else {
                    s.misses += 1;
                    let ex = loaded.next().expect("loaded expert");
                    if !(0..3).all(|i| self.supports(&ex.proj(i))) {
                        break 'all false;
                    }
                    let sh: [Shape; 3] = [0, 1, 2].map(|i| ex.proj(i).into());
                    let pass = prompt.then(|| key(e));
                    let Some((slot, _)) = self.take_slot(s, load, pass, &mut victims) else {
                        break 'all false;
                    };
                    loaded_to.push((slot, ex.clone()));
                    s.map.insert(key(e), (slot, tick, sh));
                    load.forget(key(e));
                    (slot, sh)
                };
                if *shape.get_or_insert(sh) != sh {
                    break 'all false;
                }
                let a = align(sh[0].bytes()) as u64;
                let b = a + align(sh[1].bytes()) as u64;
                out.push([slot, slot + a, slot + b]);
            }
            true
        };
        if !fits {
            self.await_ahead();
            self.upload_experts(&loaded_to, false);
            return Ok(None);
        }
        Ok(shape.map(|sh| (out, sh, loaded_to)))
    }

    /// Copy experts to their slots; with `aside`, on the feed stream and make
    /// the main stream wait for them there.
    /// Invariant: the feed stream is not ordered after the main one, so `aside`
    /// overwrites an evicted slot at once. That holds only while every caller
    /// has read this layer's router logits back to the host first: that read
    /// waits for all earlier kernels, so for all that read the old slot. A
    /// caller that routes on the GPU must pass `aside` false. A copy queued for
    /// `Later` lands later still: the old key is out of the map by then, so no
    /// kernel launched since reads the old bytes.
    fn upload_experts(&self, to: &[(u64, Arc<Expert>)], aside: bool) {
        let pieces = expert_pieces(to);
        let aside = aside && !pieces.is_empty() && self.ringed;
        if aside {
            // One thread at a time on the feed stream.
            self.later_issued(true);
            self.copy_aside(&pieces);
            self.await_feed();
        } else {
            self.put_many(&pieces);
        }
    }

    /// Copy on the feed stream, and record the event after it.
    /// Returns how many pieces `stop` kept it from sending.
    fn copy_aside(&self, pieces: &[(u64, &[u8])]) -> usize {
        let (feed, fed, ring) = &self.feed;
        let (t0, t1, pending) = &self.timing;
        self.bind();
        self.time_copy();
        // Small batches tell of latency, not of the rate. One at a time: only
        // one thread is here at once.
        let bytes: usize = pieces.iter().map(|p| p.1.len()).sum();
        let time = bytes >= 16 << 20 && *pending.lock().unwrap() == 0;
        if time {
            self.ok(unsafe { (self.d.cuEventRecord)(*t0, *feed) }, "event");
        }
        let left = self.put_through(pieces, ring, FEED, *feed);
        if time {
            self.ok(unsafe { (self.d.cuEventRecord)(*t1, *feed) }, "event");
            let unsent: usize = pieces[pieces.len() - left..]
                .iter()
                .map(|p| p.1.len())
                .sum();
            *pending.lock().unwrap() = bytes - unsent;
        }
        self.ok(unsafe { (self.d.cuEventRecord)(*fed, *feed) }, "event");
        left
    }

    /// Wait until the thread of `prefetch` has put all its copies on the
    /// feed stream. It takes no lock but the ring's.
    fn join_copy(&self) -> Option<(usize, usize, Taken)> {
        let ahead = self.copying.lock().unwrap().take()?;
        let unsent = ahead.thread.join().expect("expert copy thread");
        Some((unsent, ahead.pool, ahead.taken))
    }

    /// Queue a reply's copies.
    fn send_later(self: &Arc<Self>, to: Vec<(u64, Arc<Expert>)>) -> io::Result<()> {
        let mut later = self.later.lock().unwrap();
        if later.is_none() {
            let (jobs, rx) = channel::<Job>();
            let (tx, done) = channel();
            let thread = std::thread::Builder::new()
                .name("later".into())
                .spawn(move || {
                    for (gpu, to) in rx {
                        gpu.copy_aside(&expert_pieces(&to));
                        // The last one if the model went meanwhile: `drop` runs
                        // here, and `done` is closed.
                        drop(gpu);
                        if tx.send(()).is_err() {
                            break;
                        }
                    }
                })?;
            *later = Some(Later {
                jobs,
                done,
                pending: 0,
                thread,
            });
        }
        let l = later.as_mut().unwrap();
        l.jobs.send((self.clone(), to)).expect("expert copy thread");
        l.pending += 1;
        Ok(())
    }

    /// Whether the worker has put all queued copies on the feed stream; `wait`
    /// until it has. Panics if it did.
    fn later_issued(&self, wait: bool) -> bool {
        let mut later = self.later.lock().unwrap();
        let Some(l) = later.as_mut() else {
            return true;
        };
        while l.pending > 0 {
            match l.done.try_recv() {
                Ok(()) => {}
                Err(TryRecvError::Empty) if !wait => return false,
                Err(TryRecvError::Empty) => l.done.recv().expect("expert copy thread"),
                Err(TryRecvError::Disconnected) => panic!("expert copy thread"),
            }
            l.pending -= 1;
        }
        true
    }

    /// Forget the copies in flight if all have landed, without waiting.
    fn landed(&self) {
        // The event tells only of what was issued before it: no thread may
        // still be sending.
        if self.copying.lock().unwrap().is_some() || !self.later_issued(false) {
            return;
        }
        let mut ahead = self.ahead.lock().unwrap();
        if ahead.is_empty() {
            return;
        }
        self.bind();
        match unsafe { (self.d.cuEventQuery)(self.feed.1) } {
            // Not ready.
            600 => {}
            r => {
                self.ok(r, "event query");
                ahead.clear();
            }
        }
    }

    /// Have `prefetch` send no more, and give the slots of the experts that
    /// it did not send back to the experts they held, which are still there.
    pub fn stop_prefetch(&self) {
        self.stop.store(true, Ordering::Relaxed);
        let joined = self.join_copy();
        self.stop.store(false, Ordering::Relaxed);
        let Some((unsent, pool, taken)) = joined else {
            return;
        };
        let mut st = self.st.lock().unwrap();
        let s = &mut st.slots[pool];
        let mut ahead = self.ahead.lock().unwrap();
        for &(key, slot, old) in &taken[taken.len() - unsent..] {
            s.map.remove(&key);
            s.coming.retain(|&k| k != key);
            // This copy's record only: an earlier one to the slot stays.
            if let Some(i) = ahead.iter().rposition(|&a| a == (key, slot)) {
                ahead.remove(i);
            }
            match old {
                Some((k, entry)) => _ = s.map.insert(k, entry),
                None => s.free.push(slot),
            }
        }
    }

    /// `await_feed` for all copies under way or queued: the main stream may
    /// then read and write their slots.
    fn await_ahead(&self) {
        self.join_copy();
        self.later_issued(true);
        self.await_feed();
        self.ahead.lock().unwrap().clear();
    }

    /// Add the timed batch to the copy rate, once it is done.
    fn time_copy(&self) {
        let (t0, t1, pending) = &self.timing;
        let mut bytes = pending.lock().unwrap();
        if *bytes == 0 {
            return;
        }
        self.bind();
        let mut ms = 0.0;
        match unsafe { (self.d.cuEventElapsedTime)(&mut ms, *t0, *t1) } {
            // Not ready.
            600 => return,
            r => self.ok(r, "event time"),
        }
        let byte = f64::from(ms) / 1e3 / *bytes as f64;
        *bytes = 0;
        let mut rates = self.rates.lock().unwrap();
        rates.1 = if rates.1 == 0.0 {
            byte
        } else {
            0.8 * rates.1 + 0.2 * byte
        };
    }

    /// Make the main stream wait for the copies on the feed stream.
    fn await_feed(&self) {
        self.ok(
            unsafe { (self.d.cuStreamWaitEvent)(self.stream, self.feed.1, 0) },
            "wait event",
        );
    }

    /// Before `layer`'s routes are known, while earlier layers compute: copy
    /// its experts that are not in VRAM, the most used first, until VRAM
    /// holds `n` of them. The next `experts` waits for the copies.
    ///
    /// The slots they take were last read by earlier calls of `experts`, which
    /// this layer's router read-back waited for: the latest call's are not
    /// taken (`take_slot`).
    ///
    /// With a CPU split, only those expected to get more tokens than the CPU
    /// takes less time for than their copy: of the layer's `tokens` (chunk
    /// tokens times routes), the share that the expert got so far.
    pub fn prefetch(
        self: &Arc<Self>,
        layer: usize,
        load: Load,
        n: usize,
        tokens: usize,
        split: bool,
    ) -> io::Result<()> {
        self.stop_prefetch();
        // One thread at a time on the feed stream.
        self.later_issued(true);
        // Only from RAM, where eviction needs no copy back.
        if !load.stays() || !self.ringed {
            return Ok(());
        }
        let (cpu, byte, ..) = *self.rates.lock().unwrap();
        let mut st = self.st.lock().unwrap();
        let pool = (layer >= st.big_from) as usize;
        let St { slots, uses, .. } = &mut *st;
        let s = &mut slots[pool];
        let key = |e: usize| (layer as u16, e as u16);
        let all = load.num_experts();
        let mut away: Vec<usize> = (0..all).filter(|&e| !s.map.contains_key(&key(e))).collect();
        let want = n.saturating_sub(all - away.len());
        away.sort_by_key(|&e| std::cmp::Reverse(uses.get(&key(e)).copied()));
        away.truncate(want);
        // Nothing known (a layer's first chunk, no batch timed yet): all.
        let used = |e: usize| uses.get(&key(e)).copied().unwrap_or(0) as f64;
        let total: f64 = (0..all).map(used).sum();
        if split && cpu > 0.0 && byte > 0.0 && total > 0.0 {
            // The CPU takes `cpu (n + 1)` for an expert's `n` tokens.
            let least = byte * s.bytes as f64 / cpu - 1.0;
            away.retain(|&e| used(e) / total * tokens as f64 > least);
        }
        drop(st);
        self.copy_ahead(layer, &away, load, true)
    }

    /// Start copying `layer`'s experts `away` into slots, on the feed stream.
    /// `guess`: ahead of the routes, so they go out again first and
    /// `stop_prefetch` ends it; else all are queued for `Later`, and stay.
    /// No guess may be under way.
    fn copy_ahead(
        self: &Arc<Self>,
        layer: usize,
        away: &[usize],
        load: Load,
        guess: bool,
    ) -> io::Result<()> {
        if away.is_empty() || !self.ringed {
            return Ok(());
        }
        let mut st = self.st.lock().unwrap();
        let pool = (layer >= st.big_from) as usize;
        let s = &mut st.slots[pool];
        let key = |e: usize| (layer as u16, e as u16);
        let mut to = Vec::with_capacity(away.len());
        let mut taken = Vec::with_capacity(away.len());
        let mut victims = None;
        let mut ahead = self.ahead.lock().unwrap();
        let before = s.passing.len();
        for (e, ex) in away.iter().zip(load.get(layer, away)?) {
            if !(0..3).all(|i| self.supports(&ex.proj(i))) {
                break;
            }
            let pass = guess.then(|| key(*e));
            let Some((slot, old)) = self.take_slot(s, load, pass, &mut victims) else {
                break;
            };
            let sh: [Shape; 3] = [0, 1, 2].map(|i| ex.proj(i).into());
            s.map.insert(key(*e), (slot, s.tick, sh));
            load.forget(key(*e));
            to.push((slot, ex));
            taken.push((key(*e), slot, old));
            ahead.push((key(*e), slot));
        }
        if to.is_empty() {
            return Ok(());
        }
        if !guess {
            return self.send_later(to);
        }
        s.coming = s.passing.split_off(before);
        let me = self.clone();
        let copy = std::thread::Builder::new()
            // Only "feed" is paced, and so stoppable (`put_through`).
            .name("feed".into())
            .spawn(move || me.copy_aside(&expert_pieces(&to)) / 3)?;
        *self.copying.lock().unwrap() = Some(Ahead {
            thread: copy,
            pool,
            taken,
        });
        Ok(())
    }

    /// VRAM expert cache (hits, misses, resident experts).
    pub fn expert_stats(&self) -> (u64, u64, usize) {
        let st = self.st.lock().unwrap();
        st.slots.iter().fold((0, 0, 0), |(h, m, n), s| {
            (h + s.hits, m + s.misses, n + s.map.len())
        })
    }

    /// Order a layer's experts for `experts`: those in VRAM, those to copy
    /// up (both by number of users, so that those of one kernel are together),
    /// then those for the CPU to compute meanwhile, whose number is returned.
    /// These are a prompt's missing ones with the fewest tokens, until the
    /// CPU's time meets the copy time of the rest, and only while the copies
    /// take longer than the GPU needs for those it holds. `split`: these experts can
    /// run on this CPU.
    pub fn plan_experts<T>(
        &self,
        layer: usize,
        ids: &mut Vec<usize>,
        users: &mut Vec<Vec<T>>,
        split: bool,
    ) -> usize {
        let total: usize = users.iter().map(Vec::len).sum();
        let (bytes, (mut here, mut away)) = {
            let mut st = self.st.lock().unwrap();
            // Halved each long chunk, so an old topic does not decide long.
            if total >= PROMPT_USERS {
                st.uses
                    .iter_mut()
                    .filter(|e| e.0.0 == layer as u16)
                    .for_each(|e| *e.1 /= 2);
            }
            for (&e, u) in ids.iter().zip(users.iter()) {
                *st.uses.entry((layer as u16, e as u16)).or_default() += u.len() as u32;
            }
            let s = &st.slots[(layer >= st.big_from) as usize];
            let held = |e: &(usize, Vec<T>)| s.map.contains_key(&(layer as u16, e.0 as u16));
            let both = ids.drain(..).zip(users.drain(..));
            (s.bytes, both.partition::<Vec<_>, _>(held))
        };
        // Those still being copied ahead last: the others need no wait.
        let ahead = self.ahead.lock().unwrap().clone();
        let coming = |e: usize| ahead.iter().any(|a| a.0 == (layer as u16, e as u16));
        here.sort_by_key(|e| (coming(e.0), e.1.len()));
        away.sort_by_key(|e| e.1.len());
        let mut cpu = 0;
        if split && total >= PROMPT_USERS && !away.is_empty() {
            self.time_copy();
            let (c, byte, g, _) = *self.rates.lock().unwrap();
            // Zero until a batch was timed: nothing goes to the CPU then.
            let copy = byte * bytes as f64;
            let lead = g * here.iter().map(|e| e.1.len() + GPU_BASE).sum::<usize>() as f64;
            if c == 0.0 {
                // The first batch is there to be timed.
                cpu = away.len().min(rayon::current_num_threads());
            } else {
                let (mut work, mut left) = (0.0, away.len() as f64 * copy);
                for e in &away {
                    let w = c * (e.1.len() + 1) as f64;
                    if left <= lead || w >= copy || work + w > left - copy {
                        break;
                    }
                    work += w;
                    left -= copy;
                    cpu += 1;
                }
            }
        } else if split && !away.is_empty() {
            // A reply's miss holds the GPU for its copy, or a core for its
            // product while the GPU runs the others: the cheaper one. Nothing
            // timed: the CPU, to time it.
            self.time_copy();
            let (_, byte, _, c) = *self.rates.lock().unwrap();
            let copy = byte * bytes as f64;
            cpu = away
                .iter()
                .take_while(|e| c == 0.0 || c * ((e.1.len() + 1) as f64) < copy)
                .count();
            // Only CPU calls time the rate: age it while none runs, so that
            // one slow sample does not keep the CPU off for good.
            if cpu == 0 {
                self.rates.lock().unwrap().3 *= 0.99;
            }
        }
        if split && !away.is_empty() {
            // The GPU path needs one expert.
            cpu = cpu.min(here.len() + away.len() - 1);
        }
        // Uploaded the most users first: they are the GPU's longest work, so
        // the first copies to land hide the rest.
        let mut up = away.split_off(cpu);
        up.reverse();
        for (e, u) in here.into_iter().chain(up).chain(away) {
            ids.push(e);
            users.push(u);
        }
        cpu
    }

    /// The last `ids` of `experts` on the CPU: `x` is the rows of all, `out`
    /// gets theirs.
    fn cpu_group(
        &self,
        (layer, ids, prompt): (usize, &[usize], bool),
        load: Load,
        users: &[Vec<usize>],
        (x, cols): (&[f32], usize),
        out: u64,
    ) -> io::Result<()> {
        let start = std::time::Instant::now();
        let units: usize = users.iter().map(|u| u.len() + 1).sum();
        let exs = load.get(layer, ids)?;
        let xs =
            |u: &Vec<usize>| -> Vec<&[f32]> { u.iter().map(|&t| &x[t * cols..][..cols]).collect() };
        let outs: Vec<Vec<f32>> = if prompt {
            let one = |(ex, u): (&Arc<Expert>, &Vec<usize>)| split::forward(ex, &xs(u));
            exs.par_iter().zip(users).map(one).collect()
        } else {
            split::forward_reply(&exs, &users.iter().map(xs).collect::<Vec<_>>())
        };
        let c = start.elapsed().as_secs_f64() / units as f64;
        let mut rates = self.rates.lock().unwrap();
        let rate = if prompt { &mut rates.0 } else { &mut rates.3 };
        *rate = if *rate == 0.0 {
            c
        } else {
            0.8 * *rate + 0.2 * c
        };
        drop(rates);
        self.put(out, &outs.concat());
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn experts(
        self: &Arc<Self>,
        layer: usize,
        ids: &[usize],
        load: Load,
        users: &[Vec<usize>],
        x: u64,
        act: Glu,
        bias: Option<[u64; 3]>,
        // The last `cpu` experts run on the CPU (`plan_experts`; SwiGLU Q4_K
        // without bias).
        cpu: usize,
    ) -> io::Result<Option<DevBuf>> {
        let gpu = ids.len() - cpu;
        let xrows = users.iter().flatten().max().map_or(0, |&t| t + 1);
        let total: usize = users.iter().map(Vec::len).sum();
        let prompt = total >= PROMPT_USERS;
        // A prompt waits for every copy; a reply only for one to a slot that
        // it uses, so it drops those that landed.
        if !prompt {
            self.landed();
        }
        // Also when the copies were another layer's: a miss below may take
        // one of their slots.
        let ahead = self.ahead.lock().unwrap().clone();
        // Those in VRAM already, when they come first: a prompt runs them while
        // the rest are copied up.
        let lead = {
            let st = self.st.lock().unwrap();
            let s = &st.slots[(layer >= st.big_from) as usize];
            let here = |e: &&usize| {
                let v = s.map.get(&(layer as u16, **e as u16));
                v.is_some_and(|v| ahead.iter().all(|a| a.1 != v.0))
            };
            ids[..gpu].iter().take_while(here).count()
        };
        let resident = self.resident(layer, &ids[..gpu], load, prompt);
        // Not running them here: what comes next may write any slot.
        if !ahead.is_empty() && !matches!(resident, Ok(Some(_))) {
            self.await_ahead();
        }
        let Some((ptrs, sh, fresh)) = resident? else {
            return Ok(None);
        };
        let (ff, d) = (sh[0].rows, sh[2].rows);
        // One set of buffers for both groups: sizes that vary with the split
        // would pile up in the pool and cost expert slots.
        let [gb, ub, yb] = [ff, ff, d].map(|w| self.scratch(total * w * 4));
        let rows: usize = users[..lead].iter().map(Vec::len).sum();
        // Read before this layer's kernels are queued: a read waits for them.
        // On the side stream when it fits, so the kernels do not wait for it.
        let xn = xrows * sh[0].cols;
        let side = cpu > 0 && self.start_read(x, xn);
        let xh = (cpu > 0 && !side).then(|| self.read(x, xn));
        let tables = |r: std::ops::Range<usize>| {
            self.group_tables(&ptrs[r.clone()], &ids[r.clone()], &users[r])
        };
        let run = |r: std::ops::Range<usize>, row: usize, t: &DevBuf| {
            let (ids, users) = (&ids[r.clone()], &users[r]);
            let bufs = [gb.at(row * ff), ub.at(row * ff), yb.at(row * d)];
            self.run_group(sh, ids, users, (x, xrows), act, bias, bufs, t);
        };
        if prompt && lead < gpu {
            // A prompt's misses go up and run in groups. Their tables, and the
            // lead's, are uploaded before any kernel is queued: an upload behind
            // kernels would wait for every copy asked for until they end.
            // The misses in groups by bytes, each launched after its own
            // copies: `fresh` is in the order of `ids`. Each expert's kernel
            // goes by its own users, so the groups do not change results.
            let size = |ex: &Expert| (0..3).map(|i| ex.proj(i).data.len()).sum::<usize>();
            let bytes: usize = fresh.iter().map(|f| size(&f.1)).sum();
            let per = bytes.div_ceil((bytes / PART).clamp(1, 4));
            let (mut from, mut sent, mut next, mut part) = (lead, 0, 0, 0);
            let mut groups = Vec::new();
            for (i, ptr) in ptrs.iter().enumerate().take(gpu).skip(lead) {
                if fresh.get(next).is_some_and(|f| f.0 == ptr[0]) {
                    part += size(&fresh[next].1);
                    next += 1;
                }
                if (per > 0 && part >= per) || i + 1 == gpu {
                    groups.push((from..i + 1, sent..next));
                    (from, sent, part) = (i + 1, next, 0);
                }
            }
            let lead_tables = tables(0..lead);
            let ready: Vec<DevBuf> = groups.iter().map(|g| tables(g.0.clone())).collect();
            // Once, when there are enough to tell: the GPU's time for those.
            let time = lead >= 32 && self.rates.lock().unwrap().2 == 0.0;
            let start = time.then(|| {
                self.sync();
                std::time::Instant::now()
            });
            if lead > 0 {
                run(0..lead, 0, &lead_tables);
            }
            if let Some(start) = start {
                self.sync();
                let units: usize = users[..lead].iter().map(|u| u.len() + GPU_BASE).sum();
                self.rates.lock().unwrap().2 = start.elapsed().as_secs_f64() / units as f64;
            }
            if !ahead.is_empty() {
                self.await_ahead();
            }
            let mut row = rows;
            for ((group, copies), t) in groups.into_iter().zip(&ready) {
                self.upload_experts(&fresh[copies], true);
                run(group.clone(), row, t);
                row += users[group].iter().map(Vec::len).sum::<usize>();
            }
        } else {
            // `ptrs` name the slots read here, those of `fresh` among them,
            // which the main stream writes.
            let busy = || ptrs.iter().any(|p| ahead.iter().any(|a| a.1 == p[0]));
            if !ahead.is_empty() && (prompt || busy()) {
                self.await_ahead();
            }
            self.upload_experts(&fresh, prompt);
            run(0..gpu, 0, &tables(0..gpu));
        }
        if cpu > 0 {
            let xh = xh.unwrap_or_else(|| self.finish_read(xn));
            let at: usize = users[..gpu].iter().map(Vec::len).sum();
            let x = (&xh[..], sh[0].cols);
            self.cpu_group(
                (layer, &ids[gpu..], prompt),
                load,
                &users[gpu..],
                x,
                yb.at(at * d),
            )?;
        }
        Ok(Some(yb))
    }

    /// After a reply's `experts` (same arguments): those the CPU computed up
    /// to VRAM, for their next use. Its own call, to be made once the kernels
    /// that read the output are launched: choosing slots takes the host a
    /// while, and the GPU need not wait for it.
    ///
    /// The victims are still safe then: never slots of the latest call, and
    /// this layer's router read-back waited for all kernels older than it.
    /// Those launched since read the output, not slots, and may only allocate,
    /// which frees no chunk holding a slot of the latest call (`shed`).
    pub fn copy_later(
        self: &Arc<Self>,
        layer: usize,
        ids: &[usize],
        load: Load,
        users: &[Vec<usize>],
        cpu: usize,
    ) -> io::Result<()> {
        let total: usize = users.iter().map(Vec::len).sum();
        if cpu == 0 || total >= PROMPT_USERS || !load.stays() {
            return Ok(());
        }
        self.stop_prefetch();
        self.copy_ahead(layer, &ids[ids.len() - cpu..], load, false)
    }

    /// The small tables of a group's kernels in VRAM. A group that waits for
    /// copies needs them before its copies are asked for: an upload from the
    /// main stream waits for every copy that the GPU has been asked for.
    fn group_tables(&self, ptrs: &[[u64; 3]], ids: &[usize], users: &[Vec<usize>]) -> DevBuf {
        let total: usize = users.iter().map(Vec::len).sum();
        // One upload for all the small tables: the matrices' addresses (a u64
        // as two words), then the users' rows, where each expert's users
        // start, and the expert numbers.
        let n = ids.len();
        let mut tables: Vec<u32> = Vec::with_capacity(8 * n + total + 1);
        for i in 0..3 {
            tables.extend(ptrs.iter().flat_map(|p| [p[i] as u32, (p[i] >> 32) as u32]));
        }
        tables.extend(users.iter().flatten().map(|&t| t as u32));
        let mut end = 0;
        tables.push(end);
        for u in users {
            end += u.len() as u32;
            tables.push(end);
        }
        tables.extend(ids.iter().map(|&e| e as u32));
        self.upload(&tables)
    }

    /// The kernels of `experts` for some of them (their `group_tables` in
    /// `tables`), output to `out`.
    #[allow(clippy::too_many_arguments)]
    fn run_group(
        &self,
        sh: [Shape; 3],
        ids: &[usize],
        users: &[Vec<usize>],
        (x, xrows): (u64, usize),
        act: Glu,
        bias: Option<[u64; 3]>,
        [gb, ub, out]: [u64; 3],
        tables: &DevBuf,
    ) {
        let total: usize = users.iter().map(Vec::len).sum();
        let ff = sh[0].rows;
        let n = ids.len();
        let tab = |i: usize| tables.at(2 * n * i);
        let (idx, off) = (tables.at(6 * n), tables.at(6 * n + total));
        let bid = tables.at(6 * n + total + n + 1);
        let b = |i: usize| bias.map(|t| (t[i], bid));
        let xi = Some(idx);
        // Experts of one class in a row share a launch.
        let mm = |i: usize, x: (u64, usize), xi: Option<u64>, y: u64| {
            let class = |u: &Vec<usize>| expert_class(u.len(), sh[i].rows);
            let mut z = 0;
            for run in users.chunk_by(|a, b| class(a) == class(b)) {
                let at = |p: u64, size: usize| p + (z * size) as u64;
                self.mm_kernel(
                    sh[i],
                    [0, at(tab(i), 8), at(off, 4)],
                    x,
                    xi,
                    y,
                    b(i).map_or([0, 0], |(t, i)| [t, at(i, 4)]),
                    0,
                    run.iter().map(Vec::len).max().unwrap_or(0),
                    class(&run[0]) >= 3,
                    run.len(),
                );
                z += run.len();
            }
        };
        mm(0, (x, xrows), xi, gb);
        mm(1, (x, xrows), xi, ub);
        self.glu(act, gb, ub, total * ff);
        mm(2, (gb, total), None, out);
    }

    /// Each expert's SwiGLU on its users (`users[i]`: rows of `xs` routed to
    /// expert `ids[i]` of `layer`), output per expert, per user; None as for
    /// `experts`.
    pub fn run_experts(
        self: &Arc<Self>,
        layer: usize,
        ids: &[usize],
        load: Load,
        users: &[Vec<usize>],
        xs: &[Vec<f32>],
    ) -> io::Result<Option<Vec<Vec<Vec<f32>>>>> {
        let x = self.upload_rows(xs);
        let Some(yb) = self.experts(layer, ids, load, users, x.ptr, Glu::SwiGlu, None, 0)? else {
            return Ok(None);
        };
        let key = (layer as u16, ids[0] as u16);
        let st = self.st.lock().unwrap();
        let d = st
            .slots
            .iter()
            .find_map(|s| s.map.get(&key))
            .expect("resident")
            .2[2]
            .rows;
        drop(st);
        let total: usize = users.iter().map(Vec::len).sum();
        let y = self.read(yb.ptr, total * d);
        let mut rows = y.chunks(d.max(1)).map(<[f32]>::to_vec);
        Ok(Some(
            users
                .iter()
                .map(|us| rows.by_ref().take(us.len()).collect())
                .collect(),
        ))
    }
}

/// Reads experts (by number, of the layer in question) into RAM.
pub type Load<'a> = &'a crate::experts::ExpertCache;

/// A matrix's type and shape.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Shape {
    ty: GgmlType,
    rows: usize,
    cols: usize,
    row_bytes: usize,
}

impl Shape {
    fn bytes(&self) -> usize {
        self.rows * self.row_bytes
    }
}

impl From<&QMatrix<'_>> for Shape {
    fn from(m: &QMatrix) -> Self {
        Shape {
            ty: m.ty,
            rows: m.rows,
            cols: m.cols,
            row_bytes: m.row_bytes(),
        }
    }
}

impl From<QMatrix<'_>> for Shape {
    fn from(m: QMatrix) -> Self {
        (&m).into()
    }
}

#[cfg(test)]
mod tests {
    /// The least recently used go first, ties spread over layers, and none of
    /// the latest call's.
    #[test]
    fn oldest_first() {
        use super::*;
        let mut s = Slots {
            tick: 3,
            ..Default::default()
        };
        let none = Shape {
            ty: GgmlType::F32,
            rows: 0,
            cols: 0,
            row_bytes: 0,
        };
        // More than the first batch, with ties.
        for i in 0..100u16 {
            let (k, used) = ((i % 3, i), u64::from(i % 7 % 4));
            s.map.insert(k, (0, used, [none; 3]));
        }
        let mut want: Vec<(u64, u16, u16)> = s
            .map
            .iter()
            .filter(|e| (e.1).1 < 3)
            .map(|(&(l, e), v)| (v.1, e, l))
            .collect();
        want.sort_unstable();
        let mut list = Oldest::new(&s);
        let got: Vec<Key> = std::iter::from_fn(|| list.pop()).collect();
        assert_eq!(got, want.iter().map(|v| (v.2, v.1)).collect::<Vec<_>>());
    }

    /// `index_select` against a sort on the host.
    #[test]
    fn index_select_matches_a_sort() {
        use super::*;
        let Some(g) = Cuda::new(1 << 20, None, 0) else {
            eprintln!("no CUDA GPU; skipped");
            return;
        };
        let mut seed = 9u32;
        let mut rand = move |n: u32| {
            seed = seed.wrapping_mul(48271) % 0x7fff_ffff;
            (seed >> 3) % n
        };
        let r = 4usize;
        // Blocks and how many to keep, a token each.
        for tokens in [
            &[(1, 1)][..],
            &[(31, 31), (0, 0), (33, 1), (32, 5)],
            &[(1000, 512), (999, 999), (1001, 1)],
            &[(4097, 512), (5000, 5000)],
        ] {
            let t = tokens.len();
            let most = tokens.iter().map(|x| x.0).max().unwrap_or(0);
            let pos0 = most * r;
            let most = most.next_multiple_of(4);
            // Few values, so many ties; zeros of both signs tie too.
            let values = [-0.0f32, 0.0, 0.5, 1.0, 2.0, 3.5];
            for values in [&values[..], &values[..1]] {
                let score: Vec<f32> = (0..t * most)
                    .map(|_| values[rand(values.len() as u32) as usize])
                    .collect();
                let (mut plan, mut want) = (vec![], Vec::<u32>::new());
                for (ti, &(n, k)) in tokens.iter().enumerate() {
                    plan.extend([want.len() as u32, n as u32, k as u32]);
                    let s = &score[ti * most..][..n];
                    let mut best: Vec<usize> = (0..n).collect();
                    // Stable: ties stay by index.
                    best.sort_by(|&a, &b| s[b].partial_cmp(&s[a]).expect("no NaN"));
                    let keys = best[..k].iter().flat_map(|&j| j * r..(j + 1) * r);
                    want.extend(keys.chain(n * r..pos0 + ti + 1).map(|p| p as u32));
                }
                let (plan, score) = (g.upload(&plan), g.upload(&score));
                let sel = g.upload(&vec![u32::MAX; want.len()]);
                g.launch(
                    "index_select",
                    [most.div_ceil(32).max(1), t, 1],
                    32,
                    &[
                        (&plan).into(),
                        (&score).into(),
                        (&sel).into(),
                        r.into(),
                        pos0.into(),
                        most.into(),
                    ],
                );
                let got = g.read(sel.ptr(), want.len());
                let got: Vec<u32> = got.iter().map(|v| v.to_bits()).collect();
                assert_eq!(got, want, "{tokens:?}");
            }
        }
    }

    /// `x` as a cache holds it, and `x` set to the values so kept.
    fn halves(x: &mut [f32]) -> Vec<crate::kv::Half> {
        let h: Vec<_> = x.iter().map(|&v| crate::kv::Half::new(v)).collect();
        x.iter_mut()
            .zip(&h)
            .for_each(|(x, h)| *x = crate::quant::f16_to_f32(h.0));
        h
    }

    /// Keys past f16's range where the queries are 0 (dimension 1), and values
    /// past it (dimension 2): an infinity would give NaN.
    fn past_f16_range(q: &mut [f32], k: &mut [f32], v: &mut [f32], hd: usize) {
        q.chunks_mut(hd).for_each(|r| r[1] = 0.0);
        k.chunks_mut(hd)
            .enumerate()
            .for_each(|(i, r)| r[1] = if i % 3 == 0 { -1e9 } else { 1e9 });
        v.chunks_mut(hd).for_each(|r| r[2] = 1e9);
    }

    /// The GPU's f32 to f16 against `Half::new`, bit for bit: every finite
    /// f16, the midpoints between them, and what is out of range or no number.
    #[test]
    fn kv_half_matches_the_cpu_narrowing() {
        use super::*;
        use crate::kv::Half;
        use crate::quant::f16_to_f32;
        let Some(g) = Cuda::new(1 << 20, None, 0) else {
            eprintln!("no CUDA GPU; skipped");
            return;
        };
        let mut x: Vec<f32> = (0..0x7bffu16)
            .flat_map(|h| {
                let (a, b) = (f16_to_f32(h), f16_to_f32(h + 1));
                let mid = (a + b) / 2.0;
                let around = [mid.to_bits() - 1, mid.to_bits(), mid.to_bits() + 1];
                [a, -a]
                    .into_iter()
                    .chain(around.map(f32::from_bits))
                    .chain([-mid])
            })
            .collect();
        x.extend([65504.0, 65520.0, -65520.0, 1e9, -1e9, f32::INFINITY]);
        x.extend([f32::NEG_INFINITY, f32::NAN, -f32::NAN, -0.0, 1e-40, -1e-9]);
        // Two caches from one launch, the second in reverse.
        let back: Vec<f32> = x.iter().rev().copied().collect();
        let n = x.len();
        let (a, b) = (g.upload(&x), g.upload(&back));
        let (ha, hb) = (g.buf(n * 2), g.buf(n * 2));
        g.kv_half([a.ptr(), ha.ptr(), b.ptr(), hb.ptr()], n);
        for (from, to) in [(&x, &ha), (&back, &hb)] {
            let mut got = vec![0u8; n * 2];
            g.read_into(to.ptr(), &mut got);
            for (&v, got) in from.iter().zip(got.chunks_exact(2)) {
                let got = u16::from_le_bytes([got[0], got[1]]);
                assert_eq!(got, Half::new(v).0, "{v:e}");
            }
        }
    }

    /// Both copies of an f16 cache: CPU appends go up, GPU appends come back,
    /// and truncation and growth past a buffer keep what is before.
    #[test]
    fn f16_store_syncs_both_ways() {
        use super::*;
        use crate::kv::Half;
        use crate::store::Store;
        let Some(g) = Cuda::new(1 << 20, None, 0).map(Arc::new) else {
            eprintln!("no CUDA GPU; skipped");
            return;
        };
        let (mut k, mut v) = (Store::<Half>::default(), Store::<Half>::default());
        let (mut want_k, mut want_v) = (Vec::<Half>::new(), Vec::<Half>::new());
        // (values to keep, values to add, on the GPU): odd lengths, a
        // truncation on each side, and past the first 1024.
        for (i, &(keep, add, gpu)) in [
            (0, 7, false),
            (7, 5, true),
            (9, 3, false),
            (12, 1001, true),
            (600, 2001, true),
            (2500, 3000, false),
            (3, 9000, true),
            (9003, 1, false),
        ]
        .iter()
        .enumerate()
        {
            let x: Vec<f32> = (0..add).map(|j| (i * 10000 + j) as f32 / 8.0).collect();
            let y: Vec<f32> = x.iter().map(|x| -x).collect();
            want_k.truncate(keep);
            want_v.truncate(keep);
            want_k.extend(x.iter().map(|&x| Half::new(x)));
            want_v.extend(y.iter().map(|&y| Half::new(y)));
            if gpu {
                let (kp, vp) = (k.cuda_append(&g, keep, add), v.cuda_append(&g, keep, add));
                let (a, b) = (g.upload(&x), g.upload(&y));
                let at = 2 * keep as u64;
                g.kv_half([a.ptr(), kp + at, b.ptr(), vp + at], add);
            } else {
                for (s, want) in [(&mut k, &want_k), (&mut v, &want_v)] {
                    s.truncate(keep);
                    s.extend_from_slice(&want[keep..]);
                }
            }
            // The GPU's copy, then the CPU's (which downloads what is new).
            // Every other round reads only the GPU's, so RAM stays stale.
            for (s, want) in [(&mut k, &want_k), (&mut v, &want_v)] {
                let p = s.cuda(&g);
                let mut got = vec![0u8; want.len() * 2];
                g.read_into(p, &mut got);
                let got: Vec<Half> = got
                    .chunks_exact(2)
                    .map(|b| Half(u16::from_le_bytes([b[0], b[1]])))
                    .collect();
                assert_eq!(&got, want, "GPU, step {i}");
                if i % 2 == 0 {
                    assert_eq!(&s[..], &want[..], "CPU, step {i}");
                }
            }
        }
        assert_eq!(&k.clone()[..], &want_k[..]);
        assert_eq!(&v[..], &want_v[..]);
    }

    /// The kernels without tensor cores (`attn`, `attention`, `attention4`,
    /// and the split ones) against float64 over the same f16 values.
    #[test]
    fn f16_attention_matches_float64() {
        use super::*;
        let Some(g) = Cuda::new(1 << 20, None, 0) else {
            eprintln!("no CUDA GPU; skipped");
            return;
        };
        let mut seed = 11u32;
        let mut rand = move || {
            seed = seed.wrapping_mul(48271) % 0x7fff_ffff;
            (seed % 2001) as f32 / 1000.0 - 1.0
        };
        let (nh, nkv) = (8usize, 2usize);
        // A head size that is no multiple of 8, and the largest.
        for (hd, t, pos) in [(36usize, 3usize, 700usize), (64, 5, 0), (256, 2, 300)] {
            let n = pos + t;
            let mut q: Vec<f32> = (0..t * nh * hd).map(|_| rand() * 3.0).collect();
            let mut k: Vec<f32> = (0..n * nkv * hd).map(|_| rand()).collect();
            let mut v: Vec<f32> = (0..n * nkv * hd).map(|_| rand() * 4.0).collect();
            past_f16_range(&mut q, &mut k, &mut v, hd);
            // Values in f16's subnormal range.
            v.chunks_mut(hd).for_each(|r| r[3] *= 1e-5);
            let (kh, vh) = (halves(&mut k), halves(&mut v));
            let gate: Vec<f32> = (0..t * nh * 2 * hd).map(|_| rand()).collect();
            let sinks: Vec<f32> = (0..nh).map(|h| h as f32 / 4.0).collect();
            let (qb, kb, vb) = (g.upload(&q), g.upload(&kh), g.upload(&vh));
            let (gb, sb) = (g.upload(&gate), g.upload(&sinks));
            let scale = 1.0 / (hd as f32).sqrt();
            let block = hd.next_multiple_of(32);
            let check = |name: &str, out: &DevBuf, window: usize, sink: bool, gated: bool| {
                let out = g.read(out.ptr(), t * nh * hd);
                for ti in 0..t {
                    let end = pos + ti + 1;
                    let lo = if window > 0 {
                        end.saturating_sub(window)
                    } else {
                        0
                    };
                    for h in 0..nh {
                        let kvh = h / (nh / nkv);
                        let qr = &q[(ti * nh + h) * hd..][..hd];
                        let s: Vec<f64> = (lo..end)
                            .map(|j| {
                                let kr = &k[(j * nkv + kvh) * hd..][..hd];
                                let dot: f64 = qr
                                    .iter()
                                    .zip(kr)
                                    .map(|(&a, &b)| f64::from(a) * f64::from(b))
                                    .sum();
                                dot * f64::from(scale)
                            })
                            .collect();
                        let sink = if sink {
                            f64::from(sinks[h])
                        } else {
                            f64::NEG_INFINITY
                        };
                        let top = s.iter().copied().fold(sink, f64::max);
                        let total: f64 =
                            (sink - top).exp() + s.iter().map(|s| (s - top).exp()).sum::<f64>();
                        for d in 0..hd {
                            let mut want: f64 = (lo..end)
                                .zip(&s)
                                .map(|(j, s)| {
                                    (s - top).exp() / total * f64::from(v[(j * nkv + kvh) * hd + d])
                                })
                                .sum();
                            if gated {
                                let gt = f64::from(gate[ti * nh * 2 * hd + h * 2 * hd + hd + d]);
                                want /= 1.0 + (-gt).exp();
                            }
                            let got = f64::from(out[(ti * nh + h) * hd + d]);
                            let size = match d {
                                2 => 65504.0,
                                3 => 4e-5,
                                _ => 4.0,
                            };
                            assert!(
                                (got - want).abs() < 2e-3 * size,
                                "{name} hd {hd} t {ti} head {h} dim {d}: {got} != {want}"
                            );
                        }
                    }
                }
            };
            for (window, sink) in [(0usize, false), (128, true)] {
                let out = g.scratch(t * nh * hd * 4);
                g.launch(
                    "attn",
                    [nh, t, 1],
                    block,
                    &[
                        (&qb).into(),
                        (&kb).into(),
                        (&vb).into(),
                        (&out).into(),
                        (&sb).into(),
                        hd.into(),
                        nh.into(),
                        nkv.into(),
                        pos.into(),
                        window.into(),
                        u32::from(sink).into(),
                        scale.into(),
                    ],
                );
                check("attn", &out, window, sink, false);
            }
            let args = |out: &DevBuf| -> Vec<Arg> {
                vec![
                    (&qb).into(),
                    (&kb).into(),
                    (&vb).into(),
                    (&gb).into(),
                    out.into(),
                    0u64.into(),
                    0u64.into(),
                    hd.into(),
                    nh.into(),
                    nkv.into(),
                    pos.into(),
                    0u32.into(),
                    scale.into(),
                ]
            };
            for (name, heads) in [("attention", nh), ("attention4", nh / 4)] {
                let out = g.scratch(t * nh * hd * 4);
                g.launch(name, [heads, t, 1], 2 * block, &args(&out));
                check(name, &out, 0, false, true);
            }
            const KEYS: usize = 128;
            let parts = n.div_ceil(KEYS);
            let part = g.scratch(t * nh * parts * (hd + 2) * 4);
            let out = g.scratch(t * nh * hd * 4);
            let mut a = args(&part);
            a.push(KEYS.into());
            g.launch("attention_part", [nh / 2, t, parts], 2 * block, &a);
            g.launch(
                "attention_join",
                [nh, t, 1],
                block,
                &[
                    (&part).into(),
                    (&gb).into(),
                    (&out).into(),
                    hd.into(),
                    nh.into(),
                    parts.into(),
                ],
            );
            check("attention_part", &out, 0, false, true);
        }
    }

    #[test]
    fn half_attention_matches_float64() {
        use super::*;
        let Some(g) = Cuda::new(1 << 20, None, 0).filter(|g| g.tensor) else {
            eprintln!("no CUDA GPU with tensor cores; skipped");
            return;
        };
        let mut seed = 5u32;
        let mut rand = move || {
            seed = seed.wrapping_mul(48271) % 0x7fff_ffff;
            (seed % 2001) as f32 / 1000.0 - 1.0
        };
        let (nh, nkv) = (16usize, 2usize);
        let mut worst = 0.0f64;
        // The first token alone in a block, a block's edge, many blocks; the
        // large q sizes give scores tens apart.
        for (hd, t, pos, size, select) in [
            (256usize, 17usize, 0usize, 1.0f32, false),
            (256, 40, 100, 6.0, false),
            (64, 70, 33, 1e-4, false),
            (256, 50, 200, 3.0, true),
        ] {
            let n = pos + t;
            let mut q: Vec<f32> = (0..t * nh * hd).map(|_| rand() * size).collect();
            let mut k: Vec<f32> = (0..n * nkv * hd).map(|_| rand()).collect();
            let mut v: Vec<f32> = (0..n * nkv * hd)
                .map(|i| rand() * (1 + i % 7) as f32)
                .collect();
            past_f16_range(&mut q, &mut k, &mut v, hd);
            let (kh, vh) = (halves(&mut k), halves(&mut v));
            let gate: Vec<f32> = (0..t * nh * 2 * hd).map(|_| rand()).collect();
            // Selected keys: some chunks none, every token its own.
            let lists: Vec<Vec<u32>> = (0..t)
                .map(|i| {
                    let last = (pos + i) as u32;
                    let keep = |j: &u32| {
                        !select
                            || *j == last
                            || ((j / 64).is_multiple_of(2) && !(j + i as u32).is_multiple_of(3))
                    };
                    (0..=last).filter(keep).collect()
                })
                .collect();
            let (qb, kb, vb, gb) = (g.upload(&q), g.upload(&kh), g.upload(&vh), g.upload(&gate));
            let out = g.scratch(t * nh * hd * 4);
            let words = n.div_ceil(32);
            let mask = select.then(|| {
                let sel = g.upload(&lists.concat());
                let mut off = vec![0u32];
                lists
                    .iter()
                    .for_each(|l| off.push(off.last().unwrap() + l.len() as u32));
                let off = g.upload(&off);
                let mask = g.scratch(t * words * 4);
                g.launch(
                    "sel_mask",
                    [t, 1, 1],
                    256,
                    &[(&sel).into(), (&off).into(), (&mask).into(), words.into()],
                );
                mask
            });
            let scale = 1.0 / (hd as f32).sqrt();
            g.launch(
                if hd == 256 {
                    "attention_h32"
                } else {
                    "attention_h"
                },
                [nkv, t.div_ceil(16), 1],
                256,
                &[
                    (&qb).into(),
                    (&kb).into(),
                    (&vb).into(),
                    (&gb).into(),
                    (&out).into(),
                    mask.as_ref().map_or(0, DevBuf::ptr).into(),
                    words.into(),
                    hd.into(),
                    nh.into(),
                    nkv.into(),
                    pos.into(),
                    t.into(),
                    scale.into(),
                ],
            );
            let out = g.read(out.ptr(), t * nh * hd);
            for ti in 0..t {
                for h in 0..nh {
                    let kvh = h / (nh / nkv);
                    let row = |x: &[f32], j: usize| x[(j * nkv + kvh) * hd..][..hd].to_vec();
                    let qr = &q[(ti * nh + h) * hd..][..hd];
                    let s: Vec<f64> = lists[ti]
                        .iter()
                        .map(|&j| {
                            let kr = row(&k, j as usize);
                            let dot: f64 = qr
                                .iter()
                                .zip(&kr)
                                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                                .sum();
                            dot * f64::from(scale)
                        })
                        .collect();
                    let top = s.iter().copied().fold(f64::MIN, f64::max);
                    let total: f64 = s.iter().map(|s| (s - top).exp()).sum();
                    let mut want = vec![0.0f64; hd];
                    for (&j, s) in lists[ti].iter().zip(&s) {
                        let p = (s - top).exp() / total;
                        for (w, v) in want.iter_mut().zip(row(&v, j as usize)) {
                            *w += p * f64::from(v);
                        }
                    }
                    for (d, want) in want.iter().enumerate() {
                        let gt = f64::from(gate[ti * nh * 2 * hd + h * 2 * hd + hd + d]);
                        let want = want / (1.0 + (-gt).exp());
                        let got = f64::from(out[(ti * nh + h) * hd + d]);
                        // Of the largest value size there is.
                        let size = if d == 2 { 65504.0 } else { 7.0 };
                        worst = worst.max((got - want).abs() / size);
                    }
                }
            }
            eprintln!("hd {hd} t {t} pos {pos} select {select}: worst so far {worst:.2e}");
        }
        assert!(worst < 5e-3);
    }

    #[test]
    fn half_oss_attention_matches_float64() {
        use super::*;
        let Some(g) = Cuda::new(1 << 20, None, 0).filter(|g| g.tensor) else {
            eprintln!("no CUDA GPU with tensor cores; skipped");
            return;
        };
        let mut seed = 7u32;
        let mut rand = move || {
            seed = seed.wrapping_mul(48271) % 0x7fff_ffff;
            (seed % 2001) as f32 / 1000.0 - 1.0
        };
        let (nh, nkv) = (16usize, 2usize);
        let mut worst = 0.0f64;
        // Contexts of 127, 128 and 129 keys, in one batch and after earlier
        // ones; then a window that starts many chunks in.
        for (hd, window) in [(64usize, 0usize), (64, 128), (96, 0), (96, 128)] {
            for (t, pos) in [
                (127usize, 0usize),
                (128, 0),
                (129, 0),
                (17, 110),
                (18, 110),
                (19, 110),
                (41, 300),
                // A reply's kernel: one part, its edges, and several.
                (1, 0),
                (1, 255),
                (1, 256),
                (3, 255),
                (16, 700),
            ] {
                let n = pos + t;
                let mut q: Vec<f32> = (0..t * nh * hd).map(|_| rand() * 4.0).collect();
                let mut k: Vec<f32> = (0..n * nkv * hd).map(|_| rand()).collect();
                // A spike of its own in each key's value, so that one key too
                // many or too few shows.
                let mut v: Vec<f32> = (0..n * nkv * hd)
                    .map(|i| {
                        let spike = i % hd == i / (nkv * hd) % hd;
                        1.0 + 0.5 * rand() + if spike { 100.0 } else { 0.0 }
                    })
                    .collect();
                past_f16_range(&mut q, &mut k, &mut v, hd);
                let (kh, vh) = (halves(&mut k), halves(&mut v));
                // About the weight of all the keys together.
                let sinks: Vec<f32> = (0..nh).map(|h| 5.0 + h as f32 / 16.0).collect();
                let (qb, kb, vb, sb) =
                    (g.upload(&q), g.upload(&kh), g.upload(&vh), g.upload(&sinks));
                let out = g.scratch(t * nh * hd * 4);
                let scale = 1.0 / (hd as f32).sqrt();
                if t <= 16 {
                    g.attention_oss_few(
                        [qb.ptr(), kb.ptr(), vb.ptr(), out.ptr(), sb.ptr()],
                        [nh, nkv, hd],
                        t,
                        pos,
                        window,
                        scale,
                    );
                } else {
                    g.launch(
                        if hd == 64 {
                            "attention_oss8"
                        } else {
                            "attention_oss"
                        },
                        [nkv, t.div_ceil(16), 1],
                        256,
                        &[
                            (&qb).into(),
                            (&kb).into(),
                            (&vb).into(),
                            (&out).into(),
                            (&sb).into(),
                            hd.into(),
                            nh.into(),
                            nkv.into(),
                            pos.into(),
                            t.into(),
                            window.into(),
                            scale.into(),
                        ],
                    );
                }
                let out = g.read(out.ptr(), t * nh * hd);
                for ti in 0..t {
                    let end = pos + ti + 1;
                    let lo = if window > 0 {
                        end.saturating_sub(window)
                    } else {
                        0
                    };
                    for h in 0..nh {
                        let kvh = h / (nh / nkv);
                        let row = |x: &[f32], j: usize| x[(j * nkv + kvh) * hd..][..hd].to_vec();
                        let qr = &q[(ti * nh + h) * hd..][..hd];
                        let s: Vec<f64> = (lo..end)
                            .map(|j| {
                                let kr = row(&k, j);
                                let dot: f64 = qr
                                    .iter()
                                    .zip(&kr)
                                    .map(|(&a, &b)| f64::from(a) * f64::from(b))
                                    .sum();
                                dot * f64::from(scale)
                            })
                            .collect();
                        let sink = f64::from(sinks[h]);
                        let top = s.iter().copied().fold(sink, f64::max);
                        let total: f64 =
                            (sink - top).exp() + s.iter().map(|s| (s - top).exp()).sum::<f64>();
                        let mut want = vec![0.0f64; hd];
                        for (j, s) in (lo..end).zip(&s) {
                            let p = (s - top).exp() / total;
                            for (w, v) in want.iter_mut().zip(row(&v, j)) {
                                *w += p * f64::from(v);
                            }
                        }
                        // The dimension past f16's range is measured on its own.
                        let size = want
                            .iter()
                            .enumerate()
                            .filter(|&(d, _)| d != 2)
                            .fold(0.0f64, |m, (_, w)| m.max(w.abs()));
                        for (d, want) in want.iter().enumerate() {
                            let got = f64::from(out[(ti * nh + h) * hd + d]);
                            let size = if d == 2 { 65504.0 } else { size };
                            worst = worst.max((got - want).abs() / size);
                        }
                    }
                }
                eprintln!("hd {hd} window {window} t {t} pos {pos}: worst so far {worst:.2e}");
                assert!(worst < 5e-3);
            }
        }
    }

    #[test]
    fn half_tiles_match_exact_sums() {
        use super::*;
        let Some(g) = Cuda::new(1 << 20, None, 0).filter(|g| g.tensor) else {
            eprintln!("no CUDA GPU with tensor cores; skipped");
            return;
        };
        let mut seed = 3u32;
        let mut rand = move || {
            seed = seed.wrapping_mul(48271) % 0x7fffffff;
            seed >> 3
        };
        // Partial blocks of rows, users and columns' rounds. Sizes from 1e-6
        // to 1e3, some rows of zeros.
        let (rows, cols, users) = (300usize, 336usize, 2600usize);
        let value = |i: usize, r: u32| {
            let size = 10f32.powi((i % 10) as i32 - 6);
            if i % 17 == 5 {
                0.0
            } else {
                (r % 2001) as f32 / 1000.0 * size - size
            }
        };
        let w: Vec<f32> = (0..rows * cols)
            .map(|i| {
                let v = value(i / cols + (i % cols) / 48, rand());
                f32::from_bits(v.to_bits() & 0xffff_0000)
            })
            .collect();
        let data: Vec<u8> = w
            .iter()
            .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
            .collect();
        let x: Vec<f32> = (0..users * cols)
            .map(|i| value(i / cols + (i % cols) / 40, rand()))
            .collect();
        let (wb, xb) = (g.upload(&data), g.upload(&x));
        let y = g.buf(users * rows * 4);
        g.launch(
            "mm_bf16_h",
            [users.div_ceil(64), rows.div_ceil(128), 1],
            256,
            &[
                wb.ptr.into(),
                0u64.into(),
                0u64.into(),
                xb.ptr.into(),
                0u64.into(),
                y.ptr.into(),
                0u64.into(),
                0u64.into(),
                rows.into(),
                cols.into(),
                (2 * cols).into(),
                users.into(),
            ],
        );
        let y = g.read(y.ptr, users * rows);
        let mut worst = 0.0f64;
        for u in (0..users).step_by(37).chain([users - 1]) {
            for r in 0..rows {
                let terms =
                    (0..cols).map(|k| f64::from(w[r * cols + k]) * f64::from(x[u * cols + k]));
                let (sum, size) = terms.fold((0.0, 0.0), |(s, a), t| (s + t, a + t.abs()));
                let err = (f64::from(y[u * rows + r]) - sum).abs();
                worst = worst.max(err / size.max(1e-30));
            }
        }
        eprintln!("worst error {worst:.2e} of the sum of magnitudes");
        assert!(worst < 1e-3);
    }

    #[test]
    fn big_tiles_match_exact_sums() {
        use super::*;
        let Some(g) = Cuda::new(1 << 20, None, 0).filter(|g| g.tensor) else {
            eprintln!("no CUDA GPU with tensor cores; skipped");
            return;
        };
        let mut seed = 5u32;
        let mut rand = move || {
            seed = seed.wrapping_mul(48271) % 0x7fffffff;
            seed >> 3
        };
        // Partial blocks of rows and users. Row and activation sizes from 1e-4
        // to 10 (the weights take no scale: they are within half's range).
        let (rows, cols, users) = (300usize, 448usize, 700usize);
        let mut value = |i: usize| {
            let size = 10f32.powi((i % 6) as i32 - 4);
            (rand() % 2001) as f32 / 1000.0 * size - size
        };
        let x: Vec<f32> = (0..users * cols)
            .map(|i| value(i / cols + (i % cols) / 40))
            .collect();
        let bf: Vec<f32> = (0..rows * cols)
            .map(|i| f32::from_bits(value(i / cols).to_bits() & 0xffff_0000))
            .collect();
        let bf_data: Vec<u8> = bf
            .iter()
            .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
            .collect();
        // Q8_0: a block's scale (f16) and 32 int8.
        let scales = [(0x068eu16, 1e-4f32), (0x1419, 1e-3), (0x211f, 1e-2)];
        let (mut q_data, mut q8) = (Vec::new(), Vec::new());
        for i in 0..rows * cols / 32 {
            let (h, _) = scales[i % 3];
            let d = ((h & 1023) as f32 + 1024.0) * 2f32.powi(i32::from(h >> 10) - 25);
            q_data.extend(h.to_le_bytes());
            for k in 0..32 {
                let q = ((i * 31 + k * 7) % 255) as u8 as i8;
                q_data.push(q as u8);
                q8.push(d * f32::from(q));
            }
        }
        let xb = g.upload(&x);
        // Weights far above half's range, and scales down in f16's subnormals.
        let large: Vec<f32> = bf.iter().map(|v| v * 8192.0).collect();
        let large_data: Vec<u8> = large
            .iter()
            .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
            .collect();
        let small = [17u16, 34, 168];
        let (mut s_data, mut s8) = (q_data.clone(), q8.clone());
        for (i, block) in s_data.chunks_mut(34).enumerate() {
            block[..2].copy_from_slice(&small[i % 3].to_le_bytes());
            let d = f32::from(small[i % 3]) * 2f32.powi(-24);
            for (v, &q) in s8[32 * i..][..32].iter_mut().zip(&block[2..]) {
                *v = d * f32::from(q as i8);
            }
        }
        for (name, ty, w, data, row_bytes) in [
            ("mm_bf16_b", GgmlType::BF16, &bf, &bf_data, 2 * cols),
            ("mm_bf16_b", GgmlType::BF16, &large, &large_data, 2 * cols),
            ("mm_q8_0_b", GgmlType::Q8_0, &q8, &q_data, cols / 32 * 34),
            ("mm_q8_0_b", GgmlType::Q8_0, &s8, &s_data, cols / 32 * 34),
        ] {
            let wb = g.upload(data);
            let y = g.buf(users * rows * 4);
            let mx = g.upload(&[0u32]);
            let step = if ty == GgmlType::BF16 { 2 } else { 34 };
            g.max16(wb.ptr, data.len() / step, step, mx.ptr);
            let half = g.half(xb.ptr, users, cols);
            let [xh, inv] = &*half;
            g.launch(
                name,
                [users.div_ceil(128), rows.div_ceil(256), 1],
                256,
                &[
                    wb.ptr.into(),
                    0u64.into(),
                    0u64.into(),
                    xh.into(),
                    inv.into(),
                    0u64.into(),
                    y.ptr.into(),
                    0u64.into(),
                    0u64.into(),
                    rows.into(),
                    cols.into(),
                    row_bytes.into(),
                    users.into(),
                    (&mx).into(),
                ],
            );
            let y = g.read(y.ptr, users * rows);
            let mut worst = 0.0f64;
            for u in (0..users).step_by(13).chain([users - 1]) {
                for r in 0..rows {
                    let terms =
                        (0..cols).map(|k| f64::from(w[r * cols + k]) * f64::from(x[u * cols + k]));
                    let (sum, size) = terms.fold((0.0, 0.0), |(s, a), t| (s + t, a + t.abs()));
                    let err = (f64::from(y[u * rows + r]) - sum).abs();
                    worst = worst.max(err / size.max(1e-30));
                }
            }
            eprintln!("{name}: worst error {worst:.2e} of the sum of magnitudes");
            assert!(worst < 1e-3);
        }
    }

    #[test]
    fn long_q4k_tiles_round_alike() {
        use super::*;
        let Some(g) = Cuda::new(1 << 20, None, 0).filter(|g| g.tensor) else {
            eprintln!("no CUDA GPU with tensor cores; skipped");
            return;
        };
        let (rows, cols) = (200usize, 512usize);
        let data: Vec<u8> = (0..rows * cols / 256 * 144)
            .map(|i| match i % 144 {
                // d and dmin small and finite.
                1 | 3 => 0x11,
                _ => (i * 37 % 61) as u8,
            })
            .collect();
        let w = g.upload(&data);
        // Partial blocks of users: one short of 128, then a few past it.
        for users in [65usize, 127, 150] {
            let x: Vec<f32> = (0..users * cols)
                .map(|i| ((i * 29 % 101) as f32 - 50.0) / 17.0)
                .collect();
            let x = g.upload(&x);
            let run = |name: &str, nt: usize| {
                let y = g.buf(users * rows * 4);
                let quant = g.quant(x.ptr, users * cols / 32, true);
                let [q, d, s] = &*quant;
                g.launch(
                    name,
                    [rows.div_ceil(64), users.div_ceil(nt), 1],
                    256,
                    &[
                        w.ptr.into(),
                        0u64.into(),
                        0u64.into(),
                        q.into(),
                        d.into(),
                        s.into(),
                        0u64.into(),
                        y.ptr.into(),
                        0u64.into(),
                        0u64.into(),
                        rows.into(),
                        cols.into(),
                        (cols / 256 * 144).into(),
                        users.into(),
                    ],
                );
                let out = g.read(y.ptr, users * rows);
                out.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            };
            let (a, b) = (run("mmq_q4_k_t", 64), run("mmq_q4_k_t128", 128));
            assert!(a == b, "{users} users");
        }
    }

    #[test]
    fn mxfp4_tiles_round_alike() {
        use super::*;
        let Some(g) = Cuda::new(1 << 20, None, 0).filter(|g| g.tensor) else {
            eprintln!("no CUDA GPU with tensor cores; skipped");
            return;
        };
        // Partial blocks of rows, users and rounds; rows of 170 bytes from an
        // odd address, so that they start anywhere in a word.
        let (rows, cols, users) = (200usize, 320usize, 150usize);
        let bytes = cols / 32 * 17;
        let mut seed = 7u32;
        let mut data: Vec<u8> = (0..rows * bytes + 17)
            .map(|_| {
                seed = seed.wrapping_mul(48271) % 0x7fffffff;
                (seed >> 11) as u8
            })
            .collect();
        data.chunks_mut(17).for_each(|b| b[0] = 118 + b[0] % 12);
        let x: Vec<f32> = (0..users * cols)
            .map(|i| ((i * 29 % 101) as f32 - 50.0) / 17.0)
            .collect();
        let bias: Vec<f32> = (0..rows).map(|r| r as f32 / 7.0).collect();
        let (w, x, bias) = (g.upload(&data), g.upload(&x), g.upload(&bias));
        for n in [65, users] {
            let run = |name: &str, nu: usize| {
                let y = g.buf(n * rows * 4);
                let quant = g.quant(x.ptr, n * cols / 32, false);
                let [q, d, s] = &*quant;
                g.launch(
                    name,
                    [rows.div_ceil(64), n.div_ceil(nu), 1],
                    256,
                    &[
                        (w.ptr + 17).into(),
                        0u64.into(),
                        0u64.into(),
                        q.into(),
                        d.into(),
                        s.into(),
                        0u64.into(),
                        y.ptr.into(),
                        bias.ptr.into(),
                        0u64.into(),
                        rows.into(),
                        cols.into(),
                        bytes.into(),
                        n.into(),
                    ],
                );
                let out = g.read(y.ptr, n * rows);
                out.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            };
            let want = run("mmq_mxfp4_t", 64);
            assert!(want == run("mmq_mxfp4_t128", 128), "{n} users");
        }
    }

    #[test]
    fn wide_tiles_round_alike() {
        use super::*;
        let Some(g) = Cuda::new(1 << 20, None, 0).filter(|g| g.tensor) else {
            eprintln!("no CUDA GPU with tensor cores; skipped");
            return;
        };
        // Partial blocks of rows and users.
        let (rows, cols, users) = (200usize, 256usize, 150usize);
        let data: Vec<u8> = (0..rows * cols / 32 * 34)
            .map(|i| (i * 37 % 61) as u8)
            .collect();
        let x: Vec<f32> = (0..users * cols)
            .map(|i| ((i * 29 % 101) as f32 - 50.0) / 17.0)
            .collect();
        let (w, x) = (g.upload(&data), g.upload(&x));
        let run = |name: &str, grid: [usize; 3]| {
            let y = g.buf(users * rows * 4);
            let quant = g.quant(x.ptr, users * cols / 32, false);
            let [q, d, s] = &*quant;
            g.launch(
                name,
                grid,
                256,
                &[
                    w.ptr.into(),
                    0u64.into(),
                    0u64.into(),
                    q.into(),
                    d.into(),
                    s.into(),
                    0u64.into(),
                    y.ptr.into(),
                    0u64.into(),
                    0u64.into(),
                    rows.into(),
                    cols.into(),
                    (cols / 32 * 34).into(),
                    users.into(),
                ],
            );
            let out = g.read(y.ptr, users * rows);
            out.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        };
        assert_eq!(run("mmq_q8_0_t", [4, 3, 1]), run("mmq_q8_0_t2", [3, 2, 1]));
    }

    use super::*;

    /// The kernels compile, where NVRTC is installed (no GPU needed).
    #[test]
    fn kernels_compile() {
        if Lib::open(NVRTC).is_none() {
            eprintln!("no NVRTC; skipped");
            return;
        }
        compile(75).unwrap();
    }

    /// The long chunk's recurrence against the per-row one.
    #[test]
    fn dn_rec_tile_matches_dn_rec() {
        let Some(g) = Cuda::new(1 << 20, None, 0) else {
            eprintln!("no CUDA GPU; skipped");
            return;
        };
        let (nk, nv, dk, dv, t) = (2usize, 4usize, 128usize, 128usize, 35usize);
        let c = 2 * nk * dk + nv * dv;
        let mut seed = 1u32;
        let mut rand = |n: usize| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(48271) % 0x7fffffff;
                    seed as f32 / 0x7fffffff as f32 - 0.5
                })
                .collect()
        };
        // q and k small, as L2-normalised ones are: else the state blows up.
        let co: Vec<f32> = rand(t * c).iter().map(|v| v * 0.2).collect();
        let ba = rand(t * 2 * nv);
        let (a, bias, ssm) = (rand(nv), rand(nv), rand(nv * dv * dk));
        let (co, ba, a, bias) = (g.upload(&co), g.upload(&ba), g.upload(&a), g.upload(&bias));
        let run = |tiled: bool| {
            let (s, o) = (g.upload(&ssm), g.scratch(t * nv * dv * 4));
            let gb = g.scratch(2 * t * nv * 4);
            if tiled {
                let args = [
                    (&ba).into(),
                    (&a).into(),
                    (&bias).into(),
                    (&gb).into(),
                    nv.into(),
                    t.into(),
                ];
                g.launch("dn_gates", [(nv * t).div_ceil(256), 1, 1], 256, &args);
                let args = [
                    (&co).into(),
                    (&gb).into(),
                    (&s).into(),
                    (&o).into(),
                    nk.into(),
                    nv.into(),
                    dv.into(),
                    c.into(),
                    t.into(),
                ];
                g.launch("dn_rec_tile", [nv * dv / 64, 1, 1], 256, &args);
            } else {
                let args = [
                    (&co).into(),
                    (&ba).into(),
                    (&s).into(),
                    (&o).into(),
                    (&a).into(),
                    (&bias).into(),
                    nk.into(),
                    nv.into(),
                    dk.into(),
                    dv.into(),
                    c.into(),
                    t.into(),
                    0u64.into(),
                ];
                g.launch("dn_rec", [(nv * dv).div_ceil(4), 1, 1], 128, &args);
            }
            (g.read(o.ptr(), t * nv * dv), g.read(s.ptr(), ssm.len()))
        };
        let (want, got) = (run(false), run(true));
        for (w, g) in [(&want.0, &got.0), (&want.1, &got.1)] {
            for (x, y) in w.iter().zip(g) {
                assert!((x - y).abs() < 1e-4 * (1.0 + x.abs()), "{x} vs {y}");
            }
        }
    }

    /// An expert takes the tiled kernel or not by its users: same bits.
    #[test]
    fn q4k_kernels_round_alike() {
        let Some(g) = Cuda::new(1 << 20, None, 0) else {
            eprintln!("no CUDA GPU; skipped");
            return;
        };
        let mut st = 7u32;
        let mut rand = move || {
            st = st.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            st >> 8
        };
        for (rows, cols) in [(104, 2048), (264, 512)] {
            let data: Vec<u8> = (0..rows * cols / 256 * 144)
                .map(|i| match i % 144 {
                    // d and dmin small and finite.
                    1 | 3 => 0x20,
                    _ => (rand() >> 8) as u8,
                })
                .collect();
            let m = QMatrix::new(GgmlType::Q4K, rows, cols, &data);
            let w = g.upload(&data);
            let x: Vec<f32> = (0..70 * cols)
                .map(|_| (rand() % 2001) as f32 / 1000.0 - 1.0)
                .collect();
            let x = g.upload(&x);
            let run = |users: usize, tiled: bool| {
                let y = g.scratch(users * rows * 4);
                g.mm_kernel(
                    (&m).into(),
                    [w.ptr, 0, 0],
                    (x.ptr, users),
                    None,
                    y.ptr,
                    [0, 0],
                    users,
                    users,
                    tiled,
                    1,
                );
                g.read(y.ptr, users * rows)
            };
            for users in [1, 3, 33, 70] {
                let (a, b) = (run(users, false), run(users, true));
                assert!(a.iter().zip(&b).all(|(a, b)| a.to_bits() == b.to_bits()));
                assert!(a.iter().any(|&v| v != 0.0));
            }
        }
    }

    /// The CPU's product, as the GPU defines it: Q4_K there has one scale per
    /// 256 activations, so the reference is the dequantised weights times x
    /// quantised so.
    fn cpu(m: &QMatrix, x: &[f32], y: &mut [f32]) {
        if m.ty != GgmlType::Q4K {
            return m.matvec(x, y);
        }
        let x: Vec<f32> = x
            .chunks(256)
            .flat_map(|c| {
                let d = c.iter().fold(0.0f32, |a, v| a.max(v.abs())) / 127.0;
                let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
                c.iter().map(move |v| (v * inv).round() * d)
            })
            .collect();
        m.matvec_f32(&x, y);
    }

    #[test]
    fn gpu_matches_cpu() {
        let Some(gpu) = Cuda::new(1 << 20, None, 0) else {
            eprintln!("no CUDA GPU; skipped");
            return;
        };
        let rows = 104;
        // 192: a width the Q8_0 tile cannot read as raw rows.
        for (cols, (ty, _)) in [512, 192].iter().flat_map(|&c| TYPES.map(|t| (c, t))) {
            let (be, bb) = ty.block().unwrap();
            if cols % be != 0 {
                continue;
            }
            let mut st = 5u32;
            let mut data: Vec<u8> = (0..rows * cols / be * bb)
                .map(|_| {
                    st = st.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (st >> 24) as u8
                })
                .collect();
            // Keep scales and floats finite.
            match ty {
                GgmlType::F32 => data.chunks_mut(4).for_each(|b| b[3] = 0x3f),
                GgmlType::F16 => data.chunks_mut(2).for_each(|b| b[1] &= 0x3b),
                GgmlType::BF16 => data.chunks_mut(2).for_each(|b| b[1] = 0x3f),
                GgmlType::MXFP4 => data.chunks_mut(bb).for_each(|b| b[0] = 120 + b[0] % 10),
                GgmlType::Q6K => data.chunks_mut(bb).for_each(|b| b[209] &= 0x3b),
                _ => data.chunks_mut(bb).for_each(|b| {
                    b[1] &= 0x3b;
                    b[3] &= 0x3b;
                }),
            }
            // Kept alive: `weight` caches by host address, which a freed
            // buffer would hand to the next type.
            let data: &'static [u8] = Box::leak(data.into_boxed_slice());
            let m = QMatrix::new(ty, rows, cols, data);
            let xs: Vec<Vec<f32>> = (0..337)
                .map(|t| {
                    (0..cols)
                        .map(|i| ((i * (t + 1)) as f32 * 0.37).sin())
                        .collect()
                })
                .collect();
            // Two matrices with many users each, as experts in a prompt.
            let (w, x) = (gpu.upload(data), gpu.upload(&xs.concat()));
            let wtab = gpu.upload(&[w.ptr; 2]);
            let off = gpu.upload(&[0u32, 300, 337]);
            let y = gpu.scratch(rows * 4 * xs.len());
            gpu.mm_kernel(
                (&m).into(),
                [0, wtab.ptr, off.ptr],
                (x.ptr, xs.len()),
                None,
                y.ptr,
                [0, 0],
                0,
                300,
                true,
                2,
            );
            let got = gpu.read(y.ptr, rows * xs.len());
            for (x, g) in xs.iter().zip(got.chunks(rows)) {
                let mut want = vec![0.0; rows];
                cpu(&m, x, &mut want);
                for (a, b) in g.iter().zip(&want) {
                    assert!(
                        (a - b).abs() <= 1e-3 * (1.0 + b.abs()),
                        "{ty:?} tiled: {a} vs {b}"
                    );
                }
            }
            for n in [1, 3, 11, 70, 300] {
                let got = gpu.matmul(&m, &xs[..n]).unwrap();
                for (x, g) in xs.iter().zip(&got) {
                    let mut want = vec![0.0; rows];
                    // The CPU's integer path where the GPU uses one.
                    cpu(&m, x, &mut want);
                    let err = g
                        .iter()
                        .zip(&want)
                        .map(|(a, b)| (a - b).abs() / (1.0 + b.abs()));
                    let err = err.fold(0.0f32, f32::max);
                    if n == 1 && x == &xs[0] {
                        eprintln!("{ty:?}: largest relative error {err:e}");
                    }
                    for (a, b) in g.iter().zip(&want) {
                        assert!(
                            (a - b).abs() <= 1e-3 * (1.0 + b.abs()),
                            "{ty:?}: {a} vs {b}"
                        );
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod bench {
    use super::*;

    /// Time per one-token product, many matrices in a row:
    /// `cargo test --release --features cuda --lib cuda::bench -- --ignored --nocapture`.
    /// Rounding of the tiled kernels and of the ones below them (asked for 16
    /// users at a time) against f64 sums over the same int8 activations: the
    /// error of each product, over the sum of its terms' magnitudes.
    #[test]
    #[ignore]
    fn tiled_error() {
        let g = Cuda::new(1 << 20, None, 0).unwrap();
        let mut st = 7u32;
        let mut rand = move || {
            st = st.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            st >> 8
        };
        let experts: &[usize] = &[300, 256, 129, 64, 65, 33, 7, 31];
        for (ty, rows, cols, users) in [
            (GgmlType::Q8_0, 260, 2048, &[885][..]),
            (GgmlType::Q4K, 2048, 512, experts),
            (GgmlType::Q4K, 512, 2048, experts),
            (GgmlType::BF16, 260, 8192, &[885]),
            (GgmlType::F32, 260, 2048, &[885]),
        ] {
            let (be, bb) = ty.block().unwrap();
            let nmat = users.len();
            let total: usize = users.iter().sum();
            // Weights of each matrix, with scales of a few hundredths.
            let data: Vec<Vec<u8>> = (0..nmat)
                .map(|_| {
                    let mut d: Vec<u8> = (0..rows * cols / be * bb)
                        .map(|_| (rand() >> 8) as u8)
                        .collect();
                    match ty {
                        GgmlType::F32 => d.chunks_mut(4).for_each(|b| b[3] = 0x3d),
                        GgmlType::BF16 => d.chunks_mut(2).for_each(|b| b[1] = 0x3d),
                        GgmlType::Q8_0 => d.chunks_mut(bb).for_each(|b| b[1] = 0x20 | (b[1] & 3)),
                        _ => d.chunks_mut(bb).for_each(|b| {
                            b[1] = 0x20 | (b[1] & 3);
                            b[3] = 0x24 | (b[3] & 3);
                        }),
                    }
                    d
                })
                .collect();
            // Activations around 1, one in 500 about 100 times that.
            let x: Vec<f32> = (0..total * cols)
                .map(|_| {
                    let v = (rand() % 2001) as f32 / 1000.0 - 1.0;
                    if rand() % 500 == 0 { v * 100.0 } else { v }
                })
                .collect();
            let ws: Vec<DevBuf> = data.iter().map(|d| g.upload(d)).collect();
            let ms: Vec<QMatrix> = data
                .iter()
                .map(|d| QMatrix::new(ty, rows, cols, d))
                .collect();
            let (xb, y) = (g.upload(&x), g.scratch(total * rows * 4));
            let wtab = g.upload(&ws.iter().map(|w| w.ptr).collect::<Vec<_>>());
            let mut off = vec![0u32];
            users
                .iter()
                .for_each(|&n| off.push(off[off.len() - 1] + n as u32));
            let offs = g.upload(&off);
            let most = *users.iter().max().unwrap();
            if nmat == 1 {
                g.mm(&ms[0], ws[0].ptr, xb.ptr, None, total, y.ptr, None);
            } else {
                g.mm_kernel(
                    (&ms[0]).into(),
                    [0, wtab.ptr, offs.ptr],
                    (xb.ptr, total),
                    None,
                    y.ptr,
                    [0, 0],
                    0,
                    most,
                    dense_tiled(most, rows),
                    nmat,
                );
            }
            let tiled = g.read(y.ptr, total * rows);
            let mut old = Vec::with_capacity(total * rows);
            for (z, w) in ws.iter().enumerate() {
                for u in (off[z] as usize..off[z + 1] as usize).step_by(16) {
                    let n = 16.min(off[z + 1] as usize - u);
                    let y = g.scratch(n * rows * 4);
                    g.mm(&ms[z], w.ptr, xb.at(u * cols), None, n, y.ptr, None);
                    old.extend(g.read(y.ptr, n * rows));
                }
            }
            // x as the kernels see it.
            let seen: Vec<f64> = if int_path(ty) {
                x.chunks(32)
                    .flat_map(|c| {
                        let sc = c.iter().fold(0.0f32, |a, v| a.max(v.abs())) / 127.0;
                        let inv = if sc > 0.0 { 1.0 / sc } else { 0.0 };
                        c.iter().map(move |v| sc as f64 * (v * inv).round() as f64)
                    })
                    .collect()
            } else {
                x.iter().map(|&v| v as f64).collect()
            };
            let mut stat = [[0.0f64; 3]; 2];
            let mut worst = [(0, 0); 2];
            let mut w = vec![0.0f32; cols];
            for z in 0..nmat {
                for r in 0..rows {
                    let row = &data[z][r * cols / be * bb..];
                    for (b, w) in w.chunks_mut(be).enumerate() {
                        crate::quant::dequant_block(ty, &row[b * bb..], w);
                    }
                    for u in off[z] as usize..off[z + 1] as usize {
                        let (mut sum, mut abs) = (0.0f64, 0.0f64);
                        for (&w, &x) in w.iter().zip(&seen[u * cols..]) {
                            sum += w as f64 * x;
                            abs += (w as f64 * x).abs();
                        }
                        for (k, got) in [&tiled, &old].iter().enumerate() {
                            let e = (got[u * rows + r] as f64 - sum) / abs;
                            stat[k][0] += e.abs();
                            stat[k][1] += e;
                            if e.abs() > stat[k][2] {
                                stat[k][2] = e.abs();
                                worst[k] = (r, u);
                            }
                        }
                    }
                }
            }
            let n = (total * rows) as f64;
            for (k, name) in ["tiled", "old"].iter().enumerate() {
                let [mean, bias, max] = stat[k];
                eprintln!(
                    "{ty:?} {rows}x{cols} {name}: mean {:.2e} bias {:+.2e} max {max:.2e} at {:?}",
                    mean / n,
                    bias / n,
                    worst[k]
                );
            }
        }
    }

    #[test]
    #[ignore]
    fn matvec_time() {
        let g = Cuda::new(1 << 20, None, 0).unwrap();
        // (type, rows, cols, matrices): the shapes of Qwen4-35B-A3B; 8
        // matrices are a layer's routed experts.
        let only = std::env::var("BENCH").unwrap_or_default();
        for (ty, rows, cols, nmat) in [
            (GgmlType::Q8_0, 12288, 2048, 1),
            (GgmlType::Q8_0, 2048, 4096, 1),
            (GgmlType::Q8_0, 512, 2048, 1),
            (GgmlType::Q8_0, 260, 8192, 1),
            (GgmlType::Q8_0, 8192, 256, 1),
            (GgmlType::Q4K, 512, 2048, 8),
            (GgmlType::Q4K, 2048, 512, 8),
            (GgmlType::BF16, 260, 8192, 1),
            (GgmlType::BF16, 8192, 256, 1),
            (GgmlType::F32, 256, 2048, 1),
        ] {
            let name = format!("{ty:?} {rows}x{cols}x{nmat}");
            if !name.contains(&only) {
                continue;
            }
            let (be, bb) = ty.block().unwrap();
            let data = vec![0x11u8; rows * cols / be * bb];
            let m = QMatrix::new(ty, rows, cols, &data);
            let w = g.upload(&data);
            let wtab = g.upload(&vec![w.ptr; nmat]);
            for ntok in [1, 2, 4, 8, 39, 885] {
                // Experts: each matrix has `ntok` users of its own.
                if nmat > 1 && ntok > 39 {
                    continue;
                }
                let x = g.upload(&vec![0.5f32; cols * ntok * nmat]);
                let y = g.scratch(rows * 4 * ntok * nmat);
                let off = g.upload(&(0..=nmat).map(|i| (i * ntok) as u32).collect::<Vec<_>>());
                let run = || {
                    if nmat == 1 {
                        g.mm(&m, w.ptr, x.ptr, None, ntok, y.ptr, None);
                    } else {
                        g.mm_kernel(
                            (&m).into(),
                            [0, wtab.ptr, off.ptr],
                            (x.ptr, ntok * nmat),
                            None,
                            y.ptr,
                            [0, 0],
                            0,
                            ntok,
                            dense_tiled(ntok, rows),
                            nmat,
                        );
                    }
                };
                run();
                g.sync();
                let t = std::time::Instant::now();
                let mut n = 0;
                while t.elapsed().as_secs_f64() < 0.1 {
                    (0..4).for_each(|_| run());
                    g.sync();
                    n += 4;
                }
                let dt = t.elapsed().as_secs_f64() / n as f64;
                eprintln!(
                    "{name} t={ntok}: {:.3} ms, {:.0} GB/s, {:.2} TMAC/s",
                    dt * 1e3,
                    (data.len() * nmat) as f64 / dt / 1e9,
                    (rows * cols * ntok * nmat) as f64 / dt / 1e12
                );
            }
        }
        let t = std::time::Instant::now();
        for _ in 0..200 {
            g.read(g.upload(&[1.0f32; 16]).ptr, 16);
        }
        eprintln!(
            "round trip {:.1} us",
            t.elapsed().as_secs_f64() * 1e6 / 200.0
        );
    }
}
