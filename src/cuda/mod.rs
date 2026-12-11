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

use crate::experts::Key;
use crate::gguf::GgmlType;
use crate::quant::{QMatrix, int_path};
use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char, c_void};
use std::io;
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

type P = *mut c_void;

api!(Driver {
    cuInit: fn(u32);
    cuDeviceGet: fn(*mut i32, i32);
    cuDeviceGetAttribute: fn(*mut i32, i32, i32);
    cuDeviceGetName: fn(*mut c_char, i32, i32);
    cuDevicePrimaryCtxRetain: fn(*mut P, i32);
    cuCtxSetCurrent: fn(P);
    cuMemGetInfo_v2: fn(*mut usize, *mut usize);
    cuMemAlloc_v2: fn(*mut u64, usize);
    cuMemFree_v2: fn(u64);
    cuMemHostAlloc: fn(*mut P, usize, u32);
    cuMemcpyHtoDAsync_v2: fn(u64, *const c_void, usize, P);
    cuMemcpyDtoHAsync_v2: fn(*mut c_void, u64, usize, P);
    cuMemcpyDtoDAsync_v2: fn(u64, u64, usize, P);
    cuMemsetD8Async: fn(u64, u8, usize, P);
    cuStreamCreate: fn(*mut P, u32);
    cuStreamSynchronize: fn(P);
    cuModuleLoadData: fn(*mut P, *const c_void);
    cuModuleGetFunction: fn(*mut P, P, *const c_char);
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
/// Rows per warp in `mmq_*` (`QR` in kernels.cu).
const QR: usize = 2;

const OPS: [&str; 21] = [
    "hyper_silu",
    "hyper_mix",
    "inject",
    "moe_inject",
    "inject_norm",
    "row_dot",
    "dn_conv",
    "dn_l2",
    "dn_rec",
    "dn_out",
    "norm_rope",
    "attention",
    "quant_q8",
    "swiglu",
    "swiglu_oai",
    "rms_norm",
    "add_rows",
    "cat_rows",
    "rope",
    "attn",
    "moe_sum",
];

/// Users per block of the matrix kernel (`NT` in kernels.cu).
/// `f32`s as bytes.
fn bytemuck_mut(v: &mut [f32]) -> &mut [u8] {
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr().cast(), size_of_val(v)) }
}

/// Pinned staging ring for uploads (and downloads, after a sync).
const STAGE: usize = 64 << 20;
const NT: usize = 8;
/// Slack beyond the trunk weights and expert slots: activations, KV caches.
const HEADROOM: usize = 1 << 30;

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

/// VRAM slots for routed experts, least recently used out.
#[derive(Default)]
struct Slots {
    /// Most slots to hold.
    max: usize,
    /// Bytes per slot.
    bytes: usize,
    all: Vec<u64>,
    free: Vec<u64>,
    /// Slot and last use of each resident expert.
    map: HashMap<Key, (u64, u64, [Shape; 3])>,
    tick: u64,
    hits: u64,
    misses: u64,
}

#[derive(Default)]
struct St {
    /// Trunk weights on the GPU by host address and length; None: no room.
    weights: HashMap<(usize, usize), Option<u64>>,
    /// Small f32 tensors on the GPU, by name.
    consts: HashMap<String, DevBuf>,
    slots: Slots,
}

pub struct Cuda {
    d: Driver,
    ctx: P,
    stream: P,
    funcs: HashMap<&'static str, P>,
    pool: Pool,
    st: Mutex<St>,
    /// Pinned host memory that small uploads go through (address, next free
    /// byte): a copy from pageable memory can wait for the stream.
    stage: Mutex<(usize, usize)>,
    /// Device name.
    pub name: String,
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
    /// `THETASPOOL_VRAM_GB` caps the VRAM used (default: all free less 0.5 GB).
    pub fn new(expert_bytes: usize, trunk_bytes: usize) -> Option<Self> {
        let d = Driver::load(Lib::open(DRIVER)?).ok()?;
        match Self::init(d, expert_bytes, trunk_bytes) {
            Ok(c) => Some(c),
            Err(e) => {
                eprintln!("cuda: {e}; running on the CPU");
                None
            }
        }
    }

    fn init(d: Driver, expert_bytes: usize, trunk_bytes: usize) -> Result<Self, String> {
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
            let mut name = [0 as c_char; 128];
            (d.cuDeviceGetName)(name.as_mut_ptr(), 128, dev);
            let name = CStr::from_ptr(name.as_ptr()).to_string_lossy().into_owned();
            let mut ctx = std::ptr::null_mut();
            let r = (d.cuDevicePrimaryCtxRetain)(&mut ctx, dev);
            if r != 0 {
                return Err(err("cuDevicePrimaryCtxRetain", r));
            }
            (d.cuCtxSetCurrent)(ctx);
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
                .map(|n| &*format!("mm_{n}").leak()))
            .chain(
                mmq.flat_map(|t| [format!("mmq_{}", t.1), format!("mmq_{}_1", t.1)])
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
            let mut stage = std::ptr::null_mut();
            if (d.cuMemHostAlloc)(&mut stage, STAGE, 0) != 0 {
                stage = std::ptr::null_mut();
            }
            let (mut free, mut total) = (0, 0);
            (d.cuMemGetInfo_v2)(&mut free, &mut total);
            let usable = std::env::var("THETASPOOL_VRAM_GB")
                .ok()
                .and_then(|v| v.parse::<f64>().ok())
                .map_or(free.saturating_sub(512 << 20), |g| (g * 1e9) as usize);
            let bytes = align(expert_bytes) + 3 * 256;
            let max = usable.saturating_sub(trunk_bytes + HEADROOM) / bytes.max(1);
            eprintln!(
                "cuda: {name} (sm_{major}{minor}), {:.1} of {:.1} GB free; room for {max} experts ({:.1} GB)",
                free as f64 / 1e9,
                total as f64 / 1e9,
                (max * bytes) as f64 / 1e9
            );
            Ok(Self {
                d,
                ctx,
                stream,
                funcs,
                pool: Arc::default(),
                stage: Mutex::new((stage as usize, 0)),
                st: Mutex::new(St {
                    slots: Slots {
                        max,
                        bytes,
                        ..Default::default()
                    },
                    ..Default::default()
                }),
                name,
            })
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

    /// `bytes` of fresh device memory, or None when the GPU has no room.
    fn alloc_raw(&self, bytes: usize) -> Option<u64> {
        self.bind();
        let mut p = 0;
        if unsafe { (self.d.cuMemAlloc_v2)(&mut p, bytes) } == 0 {
            return Some(p);
        }
        // Give pooled buffers back and try once more.
        self.sync();
        for (_, v) in self.pool.lock().unwrap().drain() {
            for p in v {
                let _ = unsafe { (self.d.cuMemFree_v2)(p) };
            }
        }
        (unsafe { (self.d.cuMemAlloc_v2)(&mut p, bytes) } == 0).then_some(p)
    }

    /// `bytes` of device memory for a long-lived use, making room by giving
    /// up expert slots if needed.
    fn alloc_keep(&self, st: &mut St, bytes: usize) -> Option<u64> {
        loop {
            if let Some(p) = self.alloc_raw(bytes) {
                return Some(p);
            }
            let s = &mut st.slots;
            // Not the experts of the latest call: its kernels may still be queued.
            let now = s.tick;
            let victim = s.free.pop().or_else(|| {
                let k = *s
                    .map
                    .iter()
                    .filter(|e| (e.1).1 < now)
                    .min_by_key(|e| (e.1).1)?
                    .0;
                s.map.remove(&k).map(|v| v.0)
            })?;
            s.all.retain(|&p| p != victim);
            s.max = s.all.len();
            self.sync();
            let _ = unsafe { (self.d.cuMemFree_v2)(victim) };
        }
    }

    /// A zeroed device buffer of at least `bytes` bytes.
    pub fn buf(&self, bytes: usize) -> DevBuf {
        let class = bytes.max(256).next_power_of_two();
        let reused = self.pool.lock().unwrap().get_mut(&class).and_then(Vec::pop);
        // Short of memory: give up expert slots (they refill from RAM).
        let ptr = reused
            .or_else(|| self.alloc_raw(class))
            .or_else(|| self.alloc_keep(&mut self.st.lock().unwrap(), class))
            .unwrap_or_else(|| panic!("cuda: out of memory for {class} bytes"));
        self.bind();
        self.ok(
            unsafe { (self.d.cuMemsetD8Async)(ptr, 0, class, self.stream) },
            "memset",
        );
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
        let b = self.buf(size_of_val(data));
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
        let p = self.alloc_keep(&mut st, m.data.len());
        if let Some(p) = p {
            self.put(p, m.data);
        }
        st.weights.insert(key, p);
        p
    }

    /// The GPU copy of a small f32 tensor named `key`, made by `f` on first use.
    pub fn consts(&self, key: &str, f: impl FnOnce() -> Vec<f32>) -> u64 {
        let mut st = self.st.lock().unwrap();
        if let Some(b) = st.consts.get(key) {
            return b.ptr;
        }
        let b = self.upload(&f());
        let p = b.ptr;
        st.consts.insert(key.to_string(), b);
        p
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
        nmat: usize,
    ) {
        let name = TYPES.iter().find(|t| t.0 == m.ty).expect("matrix type").1;
        let Shape {
            rows,
            cols,
            row_bytes,
            ..
        } = m;
        if int_path(m.ty) {
            // x as int8 per 32 values, then the integer kernel.
            let nb = xrows * cols / 32;
            let (q, d, s) = (self.buf(nb * 32), self.buf(nb * 4), self.buf(nb * 4));
            let a: [Arg; 5] = [x.into(), (&q).into(), (&d).into(), (&s).into(), nb.into()];
            self.launch("quant_q8", [nb.div_ceil(8), 1, 1], 256, &a);
            // One user per matrix (decode): the variant with fewer registers.
            let (one, nt) = if most == 1 { ("_1", 1) } else { ("", NT) };
            self.launch(
                &format!("mmq_{name}{one}"),
                [rows.div_ceil(8 * QR), most.div_ceil(nt), nmat],
                256,
                &[
                    w.into(),
                    wtab.into(),
                    off.into(),
                    (&q).into(),
                    (&d).into(),
                    (&s).into(),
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
        self.launch(
            &format!("mm_{name}"),
            [rows.div_ceil(8), most.div_ceil(NT), nmat],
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
    ) -> io::Result<Option<(Vec<[u64; 3]>, [Shape; 3])>> {
        let mut st = self.st.lock().unwrap();
        let s = &mut st.slots;
        if ids.len() > s.max {
            return Ok(None);
        }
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
        for &e in ids {
            let (slot, sh) = if let Some(v) = s.map.get(&key(e)) {
                s.hits += 1;
                (v.0, v.2)
            } else {
                s.misses += 1;
                let ex = loaded.next().expect("loaded expert");
                if !(0..3).all(|i| self.supports(&ex.proj(i))) {
                    return Ok(None);
                }
                let sh: [Shape; 3] = [0, 1, 2].map(|i| ex.proj(i).into());
                let mut slot = s.free.pop();
                if slot.is_none() && s.all.len() < s.max {
                    slot = self.alloc_raw(s.bytes);
                    match slot {
                        Some(p) => s.all.push(p),
                        None => s.max = s.all.len(),
                    }
                }
                let slot = slot.or_else(|| {
                    // Least recently used, not used by this call; back to RAM.
                    let k = *s
                        .map
                        .iter()
                        .filter(|e| (e.1).1 < tick)
                        .min_by_key(|e| (e.1).1)?
                        .0;
                    let (slot, _, sh) = s.map.remove(&k)?;
                    load.give(k, |i, b| {
                        let o = sh[..i].iter().map(|m| align(m.bytes()) as u64).sum::<u64>();
                        self.read_into(slot + o, b);
                    });
                    Some(slot)
                });
                let Some(slot) = slot else { return Ok(None) };
                let mut o = slot;
                for i in 0..3 {
                    let p = ex.proj(i).data;
                    self.put(o, p);
                    o += align(p.len()) as u64;
                }
                s.map.insert(key(e), (slot, tick, sh));
                load.forget(key(e));
                (slot, sh)
            };
            if *shape.get_or_insert(sh) != sh {
                return Ok(None);
            }
            let a = align(sh[0].bytes()) as u64;
            let b = a + align(sh[1].bytes()) as u64;
            out.push([slot, slot + a, slot + b]);
        }
        Ok(shape.map(|sh| (out, sh)))
    }

    /// VRAM expert cache (hits, misses, resident experts).
    pub fn expert_stats(&self) -> (u64, u64, usize) {
        let st = self.st.lock().unwrap();
        (st.slots.hits, st.slots.misses, st.slots.map.len())
    }

    /// Experts `ids` of `layer` on their users: gate and up products, then
    /// `act`, then down products. `users[i]` lists the rows of `x` routed to
    /// expert `ids[i]`; experts not in VRAM are read through `load`. With
    /// `bias` ([gate, up, down] tables), expert `ids[i]` adds row `ids[i]`.
    /// Returns the outputs, one row per (expert, user) in that order; None
    /// when an expert has no kernel or there is no room.
    #[allow(clippy::too_many_arguments)]
    pub fn experts(
        &self,
        layer: usize,
        ids: &[usize],
        load: Load,
        users: &[Vec<usize>],
        x: u64,
        act: Glu,
        bias: Option<[u64; 3]>,
    ) -> io::Result<Option<DevBuf>> {
        let xrows = users.iter().flatten().max().map_or(0, |&t| t + 1);
        let Some((ptrs, sh)) = self.resident(layer, ids, load)? else {
            return Ok(None);
        };
        let (ff, d) = (sh[0].rows, sh[2].rows);
        let total: usize = users.iter().map(Vec::len).sum();
        let most = users.iter().map(Vec::len).max().unwrap_or(0);
        let idx: Vec<u32> = users.iter().flatten().map(|&t| t as u32).collect();
        let mut off = vec![0u32];
        for u in users {
            off.push(off.last().unwrap() + u.len() as u32);
        }
        let tab = |i: usize| self.upload(&ptrs.iter().map(|p| p[i]).collect::<Vec<u64>>());
        let tabs = [tab(0), tab(1), tab(2)];
        let (idx, off) = (self.upload(&idx), self.upload(&off));
        let bid = self.upload(&ids.iter().map(|&e| e as u32).collect::<Vec<_>>());
        let b = |i: usize| bias.map(|t| (t[i], bid.ptr));
        let (gb, ub, yb) = (
            self.buf(total * ff * 4),
            self.buf(total * ff * 4),
            self.buf(total * d * 4),
        );
        let n = ids.len();
        let xi = Some(idx.ptr);
        let mm = |i: usize, x: (u64, usize), xi: Option<u64>, y: u64| {
            self.mm_kernel(
                sh[i],
                [0, tabs[i].ptr, off.ptr],
                x,
                xi,
                y,
                b(i).map_or([0, 0], |(t, i)| [t, i]),
                0,
                most,
                n,
            )
        };
        mm(0, (x, xrows), xi, gb.ptr);
        mm(1, (x, xrows), xi, ub.ptr);
        self.glu(act, gb.ptr, ub.ptr, total * ff);
        mm(2, (gb.ptr, total), None, yb.ptr);
        Ok(Some(yb))
    }

    /// Each expert's SwiGLU on its users (`users[i]`: rows of `xs` routed to
    /// expert `ids[i]` of `layer`), output per expert, per user; None as for
    /// `experts`.
    pub fn run_experts(
        &self,
        layer: usize,
        ids: &[usize],
        load: Load,
        users: &[Vec<usize>],
        xs: &[Vec<f32>],
    ) -> io::Result<Option<Vec<Vec<Vec<f32>>>>> {
        let x = self.upload_rows(xs);
        let Some(yb) = self.experts(layer, ids, load, users, x.ptr, Glu::SwiGlu, None)? else {
            return Ok(None);
        };
        let d = self.st.lock().unwrap().slots.map[&(layer as u16, ids[0] as u16)].2[2].rows;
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

    #[test]
    fn gpu_matches_cpu() {
        let Some(gpu) = Cuda::new(1 << 20, 0) else {
            eprintln!("no CUDA GPU; skipped");
            return;
        };
        let (rows, cols) = (40, 512);
        for (ty, _) in TYPES {
            let (be, bb) = ty.block().unwrap();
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
            let xs: Vec<Vec<f32>> = (0..11)
                .map(|t| {
                    (0..cols)
                        .map(|i| ((i * (t + 1)) as f32 * 0.37).sin())
                        .collect()
                })
                .collect();
            for n in [1, 3, 11] {
                let got = gpu.matmul(&m, &xs[..n]).unwrap();
                for (x, g) in xs.iter().zip(&got) {
                    let mut want = vec![0.0; rows];
                    // The CPU's integer path where the GPU uses one.
                    m.matvec(x, &mut want);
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
    #[test]
    #[ignore]
    fn matvec_time() {
        let g = Cuda::new(1 << 20, 0).unwrap();
        for (ty, rows, cols) in [
            (GgmlType::Q8_0, 12288, 2048),
            (GgmlType::Q8_0, 2048, 4096),
            (GgmlType::Q4K, 512, 2048),
            (GgmlType::Q4K, 2048, 512),
            (GgmlType::Q6K, 2048, 512),
            (GgmlType::MXFP4, 2880, 2880),
        ] {
            let (be, bb) = ty.block().unwrap();
            let data = vec![0x11u8; rows * cols / be * bb];
            let m = QMatrix::new(ty, rows, cols, &data);
            let w = g.upload(&data);
            let x = g.upload(&vec![0.5f32; cols * 8]);
            let y = g.buf(rows * 4 * 8);
            for ntok in [1, 8] {
                let n = 200;
                g.sync();
                let t = std::time::Instant::now();
                for _ in 0..n {
                    g.mm(&m, w.ptr, x.ptr, None, ntok, y.ptr, None);
                }
                g.sync();
                let dt = t.elapsed().as_secs_f64() / n as f64;
                eprintln!(
                    "{ty:?} {rows}x{cols} t={ntok}: {:.1} us, {:.0} GB/s",
                    dt * 1e6,
                    data.len() as f64 / dt / 1e9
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
